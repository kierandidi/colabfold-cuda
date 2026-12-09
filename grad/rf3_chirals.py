"""RoseTTAFold3's chirality centres for an example's components (its denoiser's chirality term, rf3chiral.cuh): atomworks'
own GetRDKitChiralCenters and AddAF3ChiralFeatures rule, per component - the CCD code's RDKit molecule with a generated
conformer (_get_rdkit_mols_with_conformers), its tetrahedral centres (get_rdkit_chiral_centers), and each centre's plane
pairs with the ideal angle signed by that conformer (get_rf2aa_chiral_features, take_first_chiral_subordering false as
RF3's datasets set it) - written by atom name, for train-rf3 to map onto each draw's atoms as atomworks maps a
residue's (a centre whose four atoms the residue has; a code atomworks has no molecule for has none). A mirror image's
MIRn has its source's centres with the angles negated, as RF3's renamed L:0 gets from its mirrored atoms.

    ~/venv_rf3/bin/python grad/rf3_chirals.py <example dir>      (its conformers.txt and example.txt, make_of3_example.py's)

Writes <example dir>/chirals.txt - `code c i j k angle` - and adds chirals= to example.txt's lines; for a --mirror
example run it on <example dir>/mirror too.
"""
import os
import re
import sys

import torch
from atomworks.io.tools.rdkit import atom_array_from_rdkit
from atomworks.ml.transforms.af3_reference_molecule import _get_rdkit_mols_with_conformers
from atomworks.ml.transforms.chirals import get_rf2aa_chiral_features
from atomworks.ml.transforms.rdkit_utils import get_rdkit_chiral_centers

d = sys.argv[1]
components = lambda at: [line.split()[3] for line in open(os.path.join(at, "conformers.txt")) if line.startswith("component ")]
codes = sorted(set(components(d)))
# (a MIRn's source: the same line of the entry's own conformers.txt, one folder up)
source = {c: components(os.path.join(d, os.pardir))[components(d).index(c)] for c in codes if re.fullmatch(r"MIR\d+", c)}
mols = _get_rdkit_mols_with_conformers({source.get(c, c): 1 for c in codes}, timeout=None)
centres = get_rdkit_chiral_centers({c: m for c, m in mols.items() if m is not None})
lines, none = [], []
for code in codes:
    src, sign = source.get(code, code), -1 if code in source else 1
    m = mols.get(src)
    if m is None: none.append(code); continue
    conf = atom_array_from_rdkit(m, conformer_id=0, remove_hydrogens=False)
    feats = get_rf2aa_chiral_features(centres.get(src, []), torch.tensor(conf.coord), take_first_chiral_subordering=False)
    for row in feats:
        lines.append(f"{code} " + " ".join(str(conf.atom_name[int(i)]) for i in row[:4]) + f" {sign * float(row[4]):.9g}")
with open(os.path.join(d, "chirals.txt"), "w") as f: f.write("\n".join(lines) + ("\n" if lines else ""))
ex = os.path.join(d, "example.txt")
if os.path.exists(ex):
    out = [l if " chirals=" in l else f"{l} chirals={os.path.abspath(os.path.join(d, 'chirals.txt'))}" for l in open(ex).read().splitlines() if l]
    open(ex, "w").write("\n".join(out) + "\n")
print(f"{len(lines)} chirality rows over {len(codes) - len(none)} components"
      + (f" ({', '.join(none)}: no molecule, none)" if none else "") + f" -> {os.path.join(d, 'chirals.txt')}")
