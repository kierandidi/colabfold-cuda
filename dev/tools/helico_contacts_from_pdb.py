"""A three-state contact file for cf-af3 --model=helico from a crystal chain (af3/gate.py's helico-5caj-contacts).

    python3 dev/tools/helico_contacts_from_pdb.py <pdb> <chain> > fixtures/<name>.contacts

Residues numbered as af3/gate.py's chain_sequence reads the chain (each CA'd residue once, in file order, from 1).
A pair at least 6 apart is listed `present` when its CB atoms (CA for glycine) are within 8 A; nothing else is
listed, so every other pair is UNKNOWN - a predictor's list (the deployment path), here a perfect one.
"""
import math, sys

pdb, chain = sys.argv[1], sys.argv[2]
order, atoms = [], {}
for line in open(pdb):
    if not line.startswith(("ATOM", "HETATM")) or line[21] != chain:
        continue
    key, name = line[22:27], line[12:16].strip()
    if name == "CA" and key not in atoms:
        order.append(key); atoms[key] = {}
    if key in atoms and name in ("CA", "CB"):
        atoms[key].setdefault(name, (float(line[30:38]), float(line[38:46]), float(line[46:54])))
rep = [atoms[k].get("CB", atoms[k]["CA"]) for k in order]
n = len(rep)
print("# %s chain %s: %d residues; CB (CA for Gly) within 8 A and |i - j| >= 6, present - every other pair unknown" % (pdb.split("/")[-1], chain, n))
for i in range(n):
    for j in range(i + 6, n):
        if math.dist(rep[i], rep[j]) < 8.0:
            print("%d %d" % (i + 1, j + 1))
