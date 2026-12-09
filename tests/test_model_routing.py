"""The public bridge retains conditioning and selects each port's own protocol."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from alphafold3.common.folding_input import Input, ProteinChain
from colabfold_cuda import annotated_cif as bridge


@pytest.mark.parametrize('model,port,companion', [
    ('af3', 'af3', None), ('chai1', 'af3', 'esm2'),
    ('esmfold2_1', 'ef2', 'esmc'), ('esmfold2_lm600m', 'ef2', 'esmc_600m'),
    ('esmfold2_lm300m', 'ef2', 'esmc_300m'), ('bioemu2', 'bioemu2', None),
    ('af2_ptm', 'af2', None), ('af2_multimer', 'af2', None),
])
def test_native_port_protocol(tmp_path, monkeypatch, model, port, companion):
    weights = tmp_path / model
    weights.mkdir()
    (weights / 'model.idx').write_text('')
    if companion:
        (tmp_path / companion).mkdir()
    monkeypatch.setattr(bridge.runtime, 'runtime_directory', lambda _: tmp_path)
    monkeypatch.setattr(bridge.runtime, 'ccd_path', lambda _: tmp_path / 'components.cif')
    monkeypatch.setattr(bridge.ModelRunner, '_wait', lambda *_: None)
    calls = []
    def spawn(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(poll=lambda: 0)
    monkeypatch.setattr(bridge.subprocess, 'Popen', spawn)
    with bridge.ModelRunner(model, weights, num_recycles=None) as runner:
        assert Path(calls[0][0]).name == f'cf-{port}'
        if companion:
            assert any(str(tmp_path / companion) in flag for flag in calls[0])
        if port in {'af2', 'bioemu2'}:
            assert '--no-fp8' not in calls[0]
            assert not any(flag.startswith('--msa-draw=') for flag in calls[0])
        if model == 'chai1':
            assert '--chai-second-order' in calls[0]
            assert f'--recycles={runner.num_recycles + 1}' in calls[0]
        assert runner.num_recycles is not None
        if port != 'af2':
            expected = getattr(bridge.model_registry.get(model), 'sampler', {}).get('steps', 200)
            assert f'--steps={expected}' in calls[0]


def test_af2_msa_forwarding(tmp_path, monkeypatch):
    chains = [ProteinChain(id=chain, sequence='AG', ptms=(),
                           unpaired_msa=f'>query\nAG\n>{chain}\nA-\n', paired_msa='', templates=())
              for chain in ['A', 'B']]
    inp = Input(name='msa', chains=chains, rng_seeds=(7,),
                residue_numbering={'A': (3, 6), 'B': (9, 12)},
                model_residue_numbering={'A': (1, 2), 'B': (1, 5)})
    runner = bridge.ModelRunner.__new__(bridge.ModelRunner)
    runner.port, runner.esm = 'af2', False
    runner.cuda_dir = runner.weights = tmp_path
    runner.ccd = tmp_path / 'components.cif'
    runner.timeout, runner.num_recycles, runner.environment = 1, 3, {}
    class StopAfterFeaturisation(Exception):
        pass
    commands = []
    def stop(command, **kwargs):
        commands.append(command)
        raise StopAfterFeaturisation
    monkeypatch.setattr(bridge.subprocess, 'run', stop)
    with pytest.raises(StopAfterFeaturisation):
        runner._predict(inp, tmp_path / 'result')
    command, = commands
    paths = next(flag.split('=', 1)[1].split(',') for flag in command if flag.startswith('--a3m='))
    assert [Path(path).read_text() for path in paths] == [chain.unpaired_msa for chain in chains]
    assert '--recycles=3' in command
    payload = json.loads((tmp_path / 'result/cuda_input/job.json').read_text())
    assert payload['residueNumbering'] == {'A': [3, 6], 'B': [9, 12]}
    assert payload['modelResidueNumbering'] == {'A': [1, 2], 'B': [1, 5]}
    assert all('unpairedMsa' not in entry['protein'] for entry in payload['sequences'])


def test_jax_only_model_refused_before_native_start(monkeypatch):
    def forbidden(*_):
        raise AssertionError('A JAX-only model must not inspect or launch a native runtime')
    monkeypatch.setattr(bridge.runtime, 'runtime_directory', forbidden)
    with pytest.raises(ValueError, match='no native CUDA port'):
        bridge.ModelRunner('openfold3', '/unused')
