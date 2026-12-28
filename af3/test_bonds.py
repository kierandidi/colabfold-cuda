import os
import sys
import unittest

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

import bonds


SAMPLE_NUCLEOTIDE_CIF = """data_DA
_chem_comp.id DA
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1' C 0.000 0.000 0.000
"C2'" C 1.520 0.000 0.000
'O3' O 2.950 0.000 0.000
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
C1' "C2'"
"C2'" 'O3'
"""


class BondsCifQuoteTests(unittest.TestCase):
    def test_unquoted_primed_atom_names_are_preserved(self):
        atoms, atom_bonds = bonds.component_atoms_and_bonds(SAMPLE_NUCLEOTIDE_CIF)
        names = [a[0] for a in atoms]
        self.assertEqual(names, ["C1'", "C2'", "O3"])
        self.assertEqual(atom_bonds, [(0, 1), (1, 2)])
        ideal = bonds.component_bonds(atoms, atom_bonds)
        self.assertEqual([(a, b) for a, b, _ in ideal], [("C1'", "C2'"), ("C2'", "O3")])

    def test_single_row_unlooped_primed_name(self):
        single_cif = "_chem_comp_atom.atom_id C1'\n_chem_comp_atom.type_symbol C\n"
        cols, rows = bonds.loop_of(single_cif, "_chem_comp_atom")
        self.assertEqual(cols, ["atom_id", "type_symbol"])
        self.assertEqual(rows, [["C1'", "C"]])

    def test_star_comment_lines_inside_loop_do_not_truncate_or_inject_rows(self):
        cif_with_comments = """data_DA
_chem_comp.id DA
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
# a five token comment line
C1' C 0.000 0.000 0.000
# comment mid loop
"C2'" C 1.520 0.000 0.000
# #
'O3' O 2.950 0.000 0.000
#
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
# two words
C1' "C2'"
# mid-bond comment
"C2'" 'O3'
#
"""
        atoms, atom_bonds = bonds.component_atoms_and_bonds(cif_with_comments)
        self.assertEqual([a[0] for a in atoms], ["C1'", "C2'", "O3"])
        self.assertEqual(atom_bonds, [(0, 1), (1, 2)])


if __name__ == "__main__":
    unittest.main()
