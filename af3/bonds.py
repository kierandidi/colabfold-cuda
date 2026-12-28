"""Bond lengths of a native fold, by class (mainchain, side chain, peptide, nucleic, ligand): the rms of each
bond's length against its ideal, the ideals from the reference conformers (amino acids) and - for ligands,
nucleotides and modified residues - the CCD's own bond list and ideal coordinates.

    python3 af3/bonds.py <fold.pdb> [CODE,CODE...]

prints one line, `mainchain 0.012 (512)  sidechain ...  ligand -`, which the gates read.

A port of LocalFold's tools/gpu/bond-geometry.js (bondGeometry, bondReport, componentBonds) and the parts of
shared/af3/featurise/ccd-component.js it reads (ccdUrl, loopOf, parseCcdComponent), held to them on the same
folds. The standard library only: a Mac's system python3 has no numpy (af3/score.py says why that matters).

🔴 A PAIR IS BONDED IF THE IDEAL CONFORMER PUTS IT WITHIN 1.95 A - the bar is the geometry the featuriser hands
the model (reference-conformers.json, beside this file), not a second table that can disagree with it. A
component with no conformer is a ligand, and its bonds must be GIVEN (the dictionary's): guessing them from the
prediction would score the fold against itself and always pass.
"""
import json
import math
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BONDED_ANGSTROMS = 1.95          # an ideal-conformer distance at or below this is a covalent bond
PEPTIDE_ANGSTROMS = 1.329        # the peptide C(i)-N(i+1), which no single residue's conformer contains
PEPTIDE_BROKEN = 2.5             # past this, consecutive residues are not bonded - a chain break or a gap
MAINCHAIN = {"N", "CA", "C", "O", "OXT"}
NUCLEIC = {"A", "C", "G", "U", "DA", "DC", "DG", "DT", "I", "DI", "N"}   # a base is not reported as a ligand
ONE_LETTER = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
              "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
              "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "UNK": "X"}
CLASSES = ("mainchain", "sidechain", "peptide", "nucleic", "ligand")


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])


def number(text):
    """JavaScript's Number() of a fixed-width field: blank is 0."""
    text = text.strip()
    return float(text) if text else 0.0


def ideal_bonds(conformer, cache, code):
    """The bonded pairs of one residue type and their ideal lengths, from the reference conformer."""
    if code in cache:
        return cache[code]
    atoms = conformer.get("internal") or conformer.get("nTerminal") or []
    bonds = []
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            ideal = distance(atoms[i]["pos"], atoms[j]["pos"])
            if ideal <= BONDED_ANGSTROMS:
                bonds.append((atoms[i]["name"], atoms[j]["name"], ideal))
    cache[code] = bonds
    return bonds


def parse_pdb_residues(text):
    """ATOM/HETATM records, in file order, grouped into residues."""
    residues, previous = [], None
    for line in text.split("\n"):
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        name, code, chain = line[12:16].strip(), line[17:20].strip(), line[21:22]
        num = number(line[22:26])
        pos = (number(line[30:38]), number(line[38:46]), number(line[46:54]))
        key = (chain, num, line[26:27], code)  # the insertion code distinguishes residues at the same number
        if key != previous:
            previous = key
            current = {"code": code, "chain": chain, "number": num, "atoms": {}}
            residues.append(current)
        current["atoms"][name] = pos
    return residues


def ccd_url(code):
    upper = code.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{1,5}", upper):
        raise ValueError(f"{code} is not a CCD code: expected 1-5 letters or digits")
    return f"https://files.rcsb.org/ligands/download/{upper}.cif"


def unquote_cif(v):
    """Strip one matching pair of outer mmCIF quotes without truncating unquoted primed names like C1'."""
    return v[1:-1] if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"') else v


def loop_of(text, prefix):
    """The column names of an mmCIF category and its rows - a one-row category is written unlooped (an ion's)."""
    columns, rows, single = [], [], {}
    in_header = in_body = False
    for line in re.split(r"\r?\n", text):
        t = line.strip()
        if t.startswith(prefix + "."):
            if in_body:
                break
            parts = re.split(r"\s+", t[len(prefix) + 1:])
            columns.append(parts[0])
            if len(parts) > 1:
                single[parts[0]] = " ".join(parts[1:])
            in_header = True
            continue
        if not in_header:
            continue
        if t == "" or t.startswith("#"):
            continue
        low = t.lower()
        if t.startswith("_") or low == "loop_" or low.startswith(("data_", "save_", "stop_", "global_")):
            break
        fields = [unquote_cif(v) for v in re.findall(r"'[^']*'|\"[^\"]*\"|\S+", t)]
        if len(fields) != len(columns):         # a row is one line with every column
            if in_body:
                break
            continue
        in_body = True
        rows.append(fields)
    if not rows and single:
        rows.append([unquote_cif(single.get(c, "")) for c in columns])
    return columns, rows


def parse_float(v):
    """parseFloat: the leading number, else NaN."""
    m = re.match(r"\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", v or "")
    return float(m.group(0)) if m else math.nan


def component_atoms_and_bonds(text):
    """A component's heavy atoms (name, x, y, z) and its bonds (atom index pairs): the ideal conformer, else the
    model coordinates centred on the heavy atoms, one frame for the whole component; a lone atom at the origin."""
    m = re.search(r"_chem_comp\.id\s+(\S+)", text)
    if not m:
        raise ValueError("this mmCIF has no _chem_comp.id")
    code = m.group(1).replace("'", "").replace('"', "")
    cols, rows = loop_of(text, "_chem_comp_atom")
    at = lambda row, name: row[cols.index(name)] if name in cols else None
    heavy = [r for r in rows if (at(r, "type_symbol") or "").upper() not in ("H", "D")]
    monatomic = len(heavy) == 1
    ideal = all(math.isfinite(parse_float(at(r, f"pdbx_model_Cartn_{a}_ideal"))) for r in heavy for a in "xyz")
    centre = {"x": 0.0, "y": 0.0, "z": 0.0}
    if not ideal and not monatomic:
        for a in "xyz":
            centre[a] = sum(parse_float(at(r, f"model_Cartn_{a}")) for r in heavy) / len(heavy)

    def coordinate(row, a):
        v = parse_float(at(row, f"pdbx_model_Cartn_{a}_ideal" if ideal else f"model_Cartn_{a}"))
        if math.isfinite(v):
            return v if ideal else math.floor((v - centre[a]) * 1000 + 0.5) / 1000   # Math.round
        if monatomic:
            return 0.0
        raise ValueError(f"{code} has no usable {a} coordinate")

    by_name, atoms = {}, []
    for row in heavy:
        name = at(row, "atom_id") or ""
        by_name[name] = len(atoms)
        atoms.append((name, coordinate(row, "x"), coordinate(row, "y"), coordinate(row, "z")))
    if not atoms:
        raise ValueError(f"{code} has no heavy atoms")
    bcols, brows = loop_of(text, "_chem_comp_bond")
    bat = lambda row, name: row[bcols.index(name)] if name in bcols else None
    bonds = []
    for row in brows:
        a, b = by_name.get(bat(row, "atom_id_1")), by_name.get(bat(row, "atom_id_2"))
        if a is not None and b is not None:      # (a bond to a hydrogen is not one here)
            bonds.append((a, b))
    return atoms, bonds


def component_bonds(atoms, bonds):
    """The bonded pairs of a CCD component and their ideal lengths, from its bond list - none where its ideal
    coordinates are all zero (the dictionary carries some), rather than a table of noise."""
    if max((max(abs(x), abs(y), abs(z)) for _, x, y, z in atoms), default=0) == 0:
        return []
    out = []
    for a, b in bonds:
        ideal = distance(atoms[a][1:], atoms[b][1:])
        if ideal > 0:
            out.append((atoms[a][0], atoms[b][0], ideal))
    return out


def bond_geometry(pdb, conformers, components):
    """Per-class rms error (A) and bond counts; `components` is code -> component_bonds' table."""
    residues = parse_pdb_residues(pdb)
    cache, classes = {}, {k: [] for k in CLASSES}
    for index, residue in enumerate(residues):
        conformer = conformers.get(ONE_LETTER.get(residue["code"], ""))
        if conformer is None:
            for a, b, ideal in components.get(residue["code"], []):
                first, second = residue["atoms"].get(a), residue["atoms"].get(b)
                if first is not None and second is not None:
                    classes["nucleic" if residue["code"] in NUCLEIC else "ligand"].append(distance(first, second) - ideal)
            continue
        for a, b, ideal in ideal_bonds(conformer, cache, residue["code"]):
            first, second = residue["atoms"].get(a), residue["atoms"].get(b)
            if first is not None and second is not None:
                kind = "mainchain" if a in MAINCHAIN and b in MAINCHAIN else "sidechain"
                classes[kind].append(distance(first, second) - ideal)
        nxt = residues[index + 1] if index + 1 < len(residues) else None
        if nxt is None or nxt["chain"] != residue["chain"]:
            continue
        carbon, nitrogen = residue["atoms"].get("C"), nxt["atoms"].get("N")
        if carbon is None or nitrogen is None:
            continue
        seen = distance(carbon, nitrogen)
        if seen <= PEPTIDE_BROKEN:               # a chain break is not a wrong bond length
            classes["peptide"].append(seen - PEPTIDE_ANGSTROMS)
    return {k: (math.sqrt(sum(v * v for v in vs) / len(vs)) if vs else None, len(vs)) for k, vs in classes.items()}


def to_fixed3(x):
    """JavaScript's toFixed(3): the nearer of two neighbours, the larger on an exact tie."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(x).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def bond_report(result):
    return "  ".join(f"{k} -" if result[k][0] is None else f"{k} {to_fixed3(result[k][0])} ({result[k][1]})"
                     for k in CLASSES)


def main():
    pdb_path = sys.argv[1]
    codes = sys.argv[2] if len(sys.argv) > 2 else ""
    with open(os.path.join(HERE, "reference-conformers.json")) as f:
        conformers = json.load(f)
    components = {}
    for code in codes.split(","):
        code = code.strip().upper()
        if not code or code in components:
            continue
        with urllib.request.urlopen(ccd_url(code), timeout=60) as r:
            components[code] = component_bonds(*component_atoms_and_bonds(r.read().decode()))
    with open(pdb_path) as f:
        print(bond_report(bond_geometry(f.read(), conformers, components)))


if __name__ == "__main__":
    main()
