"""Exercise native publication using a completed worker response without a GPU."""

import json
import threading
from types import SimpleNamespace

import pytest
from alphafold3.common.folding_input import Input, ProteinChain
from alphafold3.cpp import cif_dict
from colabfold_cuda import annotated_cif as bridge


@pytest.mark.parametrize('model,port', [('alphafold3', 'af3'), ('af2_ptm', 'af2'), ('bioemu2', 'bioemu2')])
@pytest.mark.parametrize('full_outputs', [True, False])
def test_native_output_publication(tmp_path, monkeypatch, model, port, full_outputs):
    inp = Input(name='prediction', rng_seeds=(7,), chains=[
        ProteinChain(id=chain, sequence=sequence, ptms=(), unpaired_msa='', paired_msa='', templates=())
        for chain, sequence in [('X', 'A'), ('Y', 'G')]],
        residue_numbering={'X': (7,), 'Y': (9,)},
        model_residue_numbering={'X': (1,), 'Y': (1,)},
        bonded_atom_pairs=((('X', 7, 'N'), ('Y', 9, 'C')),), bonded_atom_orders=('doub',))
    runner = bridge.ModelRunner.__new__(bridge.ModelRunner)
    runner.model, runner.port, runner.esm, runner.family = model, port, False, 'af3'
    runner.cuda_dir = runner.weights = tmp_path
    runner.ccd = tmp_path / 'components.cif'
    runner.timeout, runner.num_recycles, runner.environment = 1, 3, {}
    runner.directory = tmp_path / 'worker'
    runner.directory.mkdir()
    runner.serial, runner._lock = 0, threading.Lock()
    output = tmp_path / 'result'
    native = ['X', 'Y'] if port == 'bioemu2' else ['A', 'B']
    has_confidence = port != 'bioemu2'
    raw = {
        'data_': ['prediction'], '_atom_site.id': ['1', '2'],
        '_atom_site.label_asym_id': native, '_atom_site.label_seq_id': ['7', '9'],
        '_atom_site.auth_seq_id': ['7', '9'], '_atom_site.label_comp_id': ['ALA', 'GLY'],
        '_atom_site.label_atom_id': ['N', 'C'], '_atom_site.Cartn_x': ['1', '4'],
        '_atom_site.Cartn_y': ['2', '5'], '_atom_site.Cartn_z': ['3', '6'],
        '_atom_site.B_iso_or_equiv': ['50', '90'] if has_confidence else ['?', '?'],
        '_struct_conn.id': ['link1'], '_struct_conn.conn_type_id': ['covale'],
        '_struct_conn.pdbx_value_order': ['?'],
    }
    for partner, chain, residue, atom in [(1, native[0], '7', 'N'), (2, native[1], '9', 'C')]:
        for field, value in [('label_asym_id', chain), ('label_seq_id', residue), ('label_atom_id', atom)]:
            raw[f'_struct_conn.ptnr{partner}_{field}'] = [value]
    full = dict(token_chain_ids=native, token_res_ids=[7, 9] if port in {'af2', 'bioemu2'} else [1, 1],
                atom_plddts=[12, 34] if has_confidence else [None, None],
                pae=[[1, 3], [5, 7]] if has_confidence else [[None, None], [None, None]])

    def complete(_predicate):
        (output / 'prediction_model.cif').write_text(cif_dict.CifDict(raw).to_string())
        (output / 'prediction_model_confidences.json').write_text(json.dumps(full))
        (output / 'prediction_model_summary_confidences.json').write_text(json.dumps(
            dict(chain_ids=native, ptm=.8 if has_confidence else None, chain_ptm=[0, 0])))
        (runner.directory / f'{runner.serial:08}.done').write_text('0')

    runner._wait = complete
    monkeypatch.setattr(bridge.subprocess, 'run', lambda *_args, **_kwargs: SimpleNamespace(returncode=0))
    if port == 'bioemu2':
        from alphafold3.model.pipeline import bioemu2_physicality
        monkeypatch.setattr(bioemu2_physicality, 'annotate',
                            lambda results, _: results[0].metadata.update(physicality={'status': 'passed'}))
    if full_outputs:
        runner.predict(inp, output)  # Full output remains the public default.
    else:
        runner.predict(inp, output, save_full_outputs=False)

    published = dict(cif_dict.from_string((output / 'prediction_model.cif').read_text()))
    assert published['_atom_site.label_asym_id'] == ['X', 'Y']
    assert published['_struct_conn.ptnr1_label_asym_id'] == ['X']
    assert published['_struct_conn.pdbx_value_order'] == ['doub']
    for field in ('id', 'label_seq_id', 'label_atom_id', 'Cartn_x', 'Cartn_y', 'Cartn_z', 'B_iso_or_equiv'):
        assert published['_atom_site.' + field] == raw['_atom_site.' + field]
    summary = json.loads((output / 'prediction_summary_confidences.json').read_text())
    assert summary['chain_ids'] == ['X', 'Y']
    assert summary['overall_plddt'] == (.7 if has_confidence else None)
    assert summary['overall_pae'] == (4. if has_confidence else None)
    assert summary['chain_pair_pae'] == ([[1., 3.], [5., 7.]] if has_confidence else None)
    confidence_path = output / 'prediction_confidences.json'
    assert confidence_path.exists() == full_outputs
    assert not (output / 'prediction_model_confidences.json').exists()
    if full_outputs:
        confidence = json.loads(confidence_path.read_text())
        assert confidence['token_chain_ids'] == ['X', 'Y']
        assert confidence['atom_chain_ids'] == ['X', 'Y']
        assert confidence['token_res_ids'] == [7, 9]
        assert confidence['pae'] == full['pae']
        assert confidence['atom_plddts'] == ([50., 90.] if has_confidence else [None, None])
    if not has_confidence:
        assert all(summary[key] is None for key in ('chain_pair_pae_min', 'chain_pair_iptm', 'chain_ptm', 'chain_iptm'))
        assert json.loads((output / 'prediction_physicality.json').read_text()) == {'status': 'passed'}
