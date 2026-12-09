"""Confidence token identity uses the same authored labels as the output CIF."""
from types import SimpleNamespace

from colabfold_cuda.annotated_cif import _authored_token_residue_ids


def test_multichain_atomized_tokens_and_ligand():
    inp = SimpleNamespace(
        chains=[SimpleNamespace(id="long_chain", sequence="ASG"),
                SimpleNamespace(id="B", sequence="AG"), SimpleNamespace(id="ligand")],
        residue_numbering={"long_chain": (3, 6, 9), "B": (9, 12)},
        model_residue_numbering={"long_chain": (1, 2, 5), "B": (1, 2)},
    )
    assert _authored_token_residue_ids(inp,
        ["long_chain", "long_chain", "long_chain", "long_chain", "B", "B", "ligand"],
        [1, 2, 2, 5, 1, 2, 4]) == [3, 6, 6, 9, 9, 12, 4]


def test_dense_defaults_and_model_only_gaps():
    inp = SimpleNamespace(chains=[SimpleNamespace(id="A", sequence="AG")],
                          residue_numbering=None, model_residue_numbering=None)
    assert _authored_token_residue_ids(inp, ["A", "A"], [1, 2]) == [1, 2]
    inp.model_residue_numbering = {"A": (1, 5)}
    assert _authored_token_residue_ids(inp, ["A", "A"], [1, 5]) == [1, 2]
    inp.residue_numbering = {"A": (9, 12)}
    inp.model_residue_numbering = None
    assert _authored_token_residue_ids(inp, ["A", "A"], [1, 2]) == [9, 12]
