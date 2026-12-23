"""Parametrized Round-4 red-team and RFD4P regression matrix for colabfold-cuda.

Tier-0 tests run on CPU (static invariants always; CLI refusal matrix whenever ./cf-*
binaries are built). Tier-1 GPU tests run when COLABFOLD_GPU_TESTS=1 and
COLABFOLD_WEIGHTS_DIR points to a directory containing ported model weights.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
GPU_ENABLED = os.environ.get("COLABFOLD_GPU_TESTS") == "1"
WEIGHTS_ROOT = Path(os.environ.get("COLABFOLD_WEIGHTS_DIR", ""))


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


# ------------------------------------------------------------------ Tier-0: static invariants

@pytest.mark.parametrize(
    ("rel", "required"),
    [
        ("af3/src/common.cuh", ["struct JobFailure", "lfFailJob", "strictIntFlag", "strictDoubleFlag"]),
        ("af3/src/af3.cu", ['strictIntFlag("--steps"', 'strictDoubleFlag("--sigma-max"', 'strictDoubleFlag("--recycle-tolerance"']),
        ("af3/src/sampler.cuh", ['strictDoubleFlag("--step-scale"', 'strictDoubleFlag("--motif-until"', 'strictDoubleFlag("--multistep-below"']),
        ("af2/src/af2.cu", ['strictIntFlag("--recycles"', 'strictDoubleFlag("--tolerance"']),
        ("ef2/src/ef2.cu", ['strictIntFlag("--steps"', 'strictIntFlag("--passes"', 'strictIntFlag("--inputs-window"']),
        ("bioemu2/src/bioemu2.cu", ['strictIntFlag("--steps"', 'strictDoubleFlag("--step-scale"', 'strictIntFlag("--passes"']),
        ("bioemu2/src/sampler.cuh", ["out of range"]),
        ("rfd4p/src/lt16.cuh", ["cublasLtMatmulDescDestroy"]),
        ("rfd4p/src/chirality.cuh", ["MAX_CHIRAL_SLOTS"]),
        ("rfd4p/src/pairbias.cuh", ["FORGET_HOOKS"]),
        ("rfd4p/src/trunk.cuh", ["eps"]),
        ("rfd4p/src/decoder.cuh", ["dimHead"]),
        ("rfd4p/src/encoder.cuh", ["dimHead"]),
    ],
)
def test_static_hardening_and_generality_markers(rel: str, required: list[str]) -> None:
    text = _read(rel)
    for token in required:
        assert token in text, f"{rel} missing expected token: {token}"


def test_serve_jobs_catches_job_failure() -> None:
    text = _read("af3/src/common.cuh")
    assert "catch (const JobFailure&" in text
    assert "catch (const std::exception&" in text


def test_ef2_small_models_keep_200_step_default() -> None:
    text = _read("ef2/src/ef2.cu")
    assert "200" in text
    assert not re.search(r"lm600m.*steps\s*=\s*(?!200)\d+", text)


@pytest.mark.parametrize(
    ("rel", "forbidden"),
    [
        ("rfd4p/src/pairbias.cuh", r"D\s*!=\s*32"),
        ("rfd4p/src/trunk.cuh", r"D\s*!=\s*32"),
        ("rfd4p/src/decoder.cuh", r"D\s*!=\s*32"),
        ("rfd4p/src/encoder.cuh", r"D\s*!=\s*32"),
    ],
)
def test_rfd4p_no_hardcoded_head_dim_32(rel: str, forbidden: str) -> None:
    assert not re.search(forbidden, _read(rel)), f"{rel} still hardcodes {forbidden}"


# ------------------------------------------------------------------ Tier-0: CLI refusal matrix

_INVALID_FLAGS: dict[str, tuple[bool, tuple[str, ...]]] = {
    "cf-af3": (True, (
        "--step-scale=nan", "--step-scale=-1", "--step-scale=0", "--step-scale=1.5abc",
        "--sigma-max=0", "--sigma-max=-5", "--sigma-max=nan", "--sigma-max=inf",
        "--recycle-tolerance=nan", "--recycle-tolerance=-0.1",
        "--schedule-split=nan:2", "--schedule-split=10:0", "--schedule-split=10:2x",
        "--steps=0", "--steps=-3", "--steps=5abc", "--recycles=-1", "--recycles=2x",
        "--samples=0", "--samples=-2", "--memory=0", "--memory=nan",
        "--motif-until=nan", "--motif-until=-1", "--multistep-below=nan", "--multistep-below=-1",
    )),
    "cf-af2": (True, ("--recycles=-1", "--recycles=3x", "--tolerance=-0.5", "--tolerance=nan", "--tolerance=inf")),
    "cf-ef2": (True, (
        "--steps=0", "--steps=-1", "--steps=5abc", "--passes=0", "--passes=-2", "--passes=2x",
        "--samples=0", "--samples=65", "--seed=-1", "--seed=7x",
        "--inputs-window=-1", "--inputs-window=4x", "--msa-draw=bogus",
    )),
    "cf-bioemu2": (True, (
        "--steps=1", "--steps=0", "--steps=-2", "--steps=5abc", "--samples=-1", "--samples=2x",
        "--step-scale=0", "--step-scale=-1", "--step-scale=nan", "--step-scale=inf",
        "--passes=0", "--passes=-1", "--seed=-1", "--seed=1x",
    )),
    "cf-rfd4p": (False, (
        "--designs=0", "--designs=-1", "--designs=2x", "--seed=-1", "--seed=1x",
        "--recycles=0", "--recycles=-1", "--repeat=-1",
    )),
}

CLI_INVALID_CASES = [
    (binary, (["dummy_in", flag] if needs_pos else [flag]))
    for binary, (needs_pos, flags) in _INVALID_FLAGS.items()
    for flag in flags
]


@pytest.mark.parametrize(
    ("binary", "args"),
    CLI_INVALID_CASES,
    ids=[f"{b}:{a[-1]}" for b, a in CLI_INVALID_CASES],
)
def test_cli_rejects_malformed_flags(binary: str, args: list[str], tmp_path: Path) -> None:
    exe = ROOT / binary
    if not exe.exists():
        pytest.skip(f"{binary} not built in {ROOT}")
    proc = subprocess.run([str(exe), *args], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert proc.returncode > 0, f"{binary} {args} exited {proc.returncode}: {proc.stderr}"
    assert proc.stderr.strip(), f"{binary} {args} produced empty stderr"


# ------------------------------------------------------------------ Tier-1: GPU --serve & smoke tests

def _wait_serving(proc: subprocess.Popen[str], log_path: Path, timeout_s: float = 120.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        if "serving" in txt:
            return
        if proc.poll() is not None:
            raise AssertionError(f"server exited early rc={proc.returncode}: {txt[-400:]}")
        time.sleep(0.05)
    raise AssertionError(f"server timed out waiting for serving: {log_path.read_text(errors='replace')[-400:]}")


def _submit_serve_job(proc: subprocess.Popen[str], serve_dir: Path, name: str, input_dir: Path, flags: list[str], timeout_s: float = 180.0) -> tuple[int, str, bool]:
    tmp, job, done, log = serve_dir / f"{name}.tmp", serve_dir / f"{name}.job", serve_dir / f"{name}.done", serve_dir / f"{name}.log"
    tmp.write_text("\n".join([str(input_dir), *flags]) + "\n", encoding="utf-8")
    tmp.rename(job)
    deadline = time.monotonic() + timeout_s
    while not done.exists():
        if proc.poll() is not None:
            return proc.returncode or 1, (log.read_text(errors="replace") if log.exists() else ""), False
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {done}")
        time.sleep(0.05)
    return int(done.read_text(encoding="utf-8").strip()), (log.read_text(errors="replace") if log.exists() else ""), proc.poll() is None


def _find_weights(*candidates: str) -> Path | None:
    if not WEIGHTS_ROOT.is_dir():
        return None
    return next((WEIGHTS_ROOT / rel for rel in candidates if (WEIGHTS_ROOT / rel).exists()), None)


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
@pytest.mark.parametrize(
    ("port", "binary", "bad_flags"),
    [
        ("af3", "cf-af3", ["--step-scale=nan"]),
        ("af2", "cf-af2", ["--tolerance=nan"]),
        ("ef2", "cf-ef2", ["--steps=5abc"]),
        ("bioemu2", "cf-bioemu2", ["--step-scale=nan"]),
    ],
)
def test_gpu_serve_survives_bad_job(port: str, binary: str, bad_flags: list[str], tmp_path: Path) -> None:
    exe, feat_bin = ROOT / binary, ROOT / "cpp/featurise/featurise"
    if not exe.exists() or not feat_bin.exists():
        pytest.skip(f"{binary} or cpp/featurise/featurise not built")

    seq = "ACDEFGHIKLMNPQRSTVWY"
    job_json = tmp_path / "tiny.json"
    job_json.write_text(
        json.dumps({"name": "tiny", "modelSeeds": [1], "dialect": "alphafold3", "version": 2,
                    "sequences": [{"protein": {"id": "A", "sequence": seq}}]}),
        encoding="utf-8",
    )
    feat_dir = tmp_path / f"feat_{port}"

    if port == "af3":
        w = _find_weights("protenix2", "boltz2", "rosettafold3", "af3am-protenix2", "af3am-boltz2", "af3am-af3")
        if w is None:
            pytest.skip("no AF3-family weights found under COLABFOLD_WEIGHTS_DIR")
        fam = "protenix2" if "protenix" in w.name else "boltz2" if "boltz" in w.name else "rosettafold3" if "rosetta" in w.name else "af3"
        feat_tool, feat_args = "af3-featurise", [str(feat_dir), "--no-weights", f"--family={fam}", f"--job={job_json}"]
        server_cmd = [str(exe), str(feat_dir), f"--weights={w}", f"--family={fam}", "--steps=4", "--recycles=1", "--samples=1"]
    elif port == "af2":
        w = _find_weights("model_1_ptm", "alphafold2/model_1_ptm", "alphafold2/model_3_ptm")
        if w is None:
            pytest.skip("no AF2 weights found under COLABFOLD_WEIGHTS_DIR")
        feat_tool, feat_args = "af2-featurise", [str(feat_dir), f"--weights={w}", f"--sequence={seq}", "--recycles=0"]
        server_cmd = [str(exe), str(feat_dir), f"--weights={w}", "--recycles=0"]
    elif port == "ef2":
        w = _find_weights("esmfold2_lm300m", "esmfold2_lm600m", "esmfold2_fast", "esmfold2/esmfold2_lm300m")
        esmc = _find_weights("esmc_300m", "esmc_600m", "lm/esmc_300m")
        if w is None or esmc is None:
            pytest.skip("no EF2 + ESMC weights found under COLABFOLD_WEIGHTS_DIR")
        feat_tool, feat_args = "ef2-featurise", [str(feat_dir), f"--job={job_json}"]
        server_cmd = [str(exe), str(feat_dir), f"--weights={w}", f"--esmc-weights={esmc}", "--steps=4", "--passes=1", "--samples=1"]
    else:
        w = _find_weights("bioemu2", "model-bioemu2")
        if w is None:
            pytest.skip("no BioEmu2 weights found under COLABFOLD_WEIGHTS_DIR")
        feat_tool, feat_args = "bioemu2-featurise", [str(feat_dir), f"--job={job_json}"]
        server_cmd = [str(exe), str(feat_dir), f"--weights={w}", "--steps=4", "--passes=1", "--samples=1"]

    r = subprocess.run([feat_tool, *feat_args], executable=str(feat_bin), cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"{feat_tool} failed: {r.stderr[-300:]}"

    serve_dir, srv_log = tmp_path / f"serve_{port}", tmp_path / f"serve_{port}.log"
    serve_dir.mkdir()
    with srv_log.open("w", encoding="utf-8") as lf:
        server = subprocess.Popen([*server_cmd, f"--serve={serve_dir}"], cwd=tmp_path, stdout=lf, stderr=subprocess.STDOUT, text=True)
        try:
            _wait_serving(server, srv_log, 120.0)
            out1, out2 = tmp_path / f"{port}_ok1.pdb", tmp_path / f"{port}_ok2.pdb"
            rc1, log1, alive1 = _submit_serve_job(server, serve_dir, "01_ok", feat_dir, [f"--out={out1}"])
            assert rc1 == 0 and alive1 and out1.exists() and out1.stat().st_size > 0, log1

            rc_bad, _, alive_bad = _submit_serve_job(server, serve_dir, "02_badflag", feat_dir, [*bad_flags, f"--out={tmp_path / 'bad.pdb'}"])
            assert rc_bad != 0 and alive_bad, f"{binary} server died on bad flag"

            rc_miss, _, alive_miss = _submit_serve_job(server, serve_dir, "03_missing", tmp_path / "no_such_dir", [f"--out={tmp_path / 'miss.pdb'}"])
            assert rc_miss != 0 and alive_miss, f"{binary} server died on missing input dir"

            rc2, log2, alive2 = _submit_serve_job(server, serve_dir, "04_recover", feat_dir, [f"--out={out2}"])
            assert rc2 == 0 and alive2 and out2.exists() and out2.stat().st_size > 0, log2
        finally:
            if server.poll() is None:
                qtmp, qjob = serve_dir / "~quit.tmp", serve_dir / "~quit.job"
                qtmp.write_text("quit\n", encoding="utf-8")
                qtmp.rename(qjob)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
@pytest.mark.parametrize(
    ("name", "D", "H", "P", "norm_type", "tri_gate", "pair_write", "use_qkln", "opt_heads", "biases"),
    [
        ("std_h32_rms_sig_had", 64, 2, 64, 0, 0, 0, 1, True, False),
        ("gen_h64_ln_silu_sum", 128, 2, 64, 1, 1, 1, 0, False, True),
        ("single_only_h64_ln", 128, 2, 0, 1, 0, 0, 0, False, True),
    ],
)
def test_gpu_rfd4p_synthetic_generality(
    name: str, D: int, H: int, P: int, norm_type: int, tri_gate: int, pair_write: int,
    use_qkln: int, opt_heads: bool, biases: bool, tmp_path: Path,
) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")
    import array

    def write_bundle(folder: Path, meta: dict[str, float], tensors: dict[str, list[float]]) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        idx_lines = [f"m {k} {v}\n" for k, v in meta.items()]
        words = array.array("f")
        for k, vals in tensors.items():
            off = len(words)
            words.extend(vals)
            idx_lines.append(f"t {k} {off} {len(vals)}\n")
        (folder / "model.idx").write_text("".join(idx_lines), encoding="utf-8")
        (folder / "model.bin").write_bytes(words.tobytes())

    n, C, PC, TRI, F, LAT, CLS = 8, 32, (32 if P else 0), (32 if P else 0), 16, 8, 16
    ones = lambda k: [1.0] * k
    small = lambda k: [0.01 * ((i % 7) - 3) for i in range(k)]

    in_meta = {
        "meta/n": n, "meta/tokenDim": D, "meta/pairDim": P, "meta/condDim": C,
        "meta/pairCondDim": PC, "meta/triMultC": TRI, "meta/nheads": H, "meta/nlayers": 2,
        "meta/updatePairEveryN": 1, "meta/useTriMult": int(P > 0), "meta/updatePairRepr": int(P > 0),
        "meta/seqReadoutClasses": CLS, "meta/latentDim": LAT, "meta/nTokenTypes": 7,
        "meta/normType": norm_type, "meta/triMultGate": tri_gate, "meta/pairWrite": pair_write,
        "meta/useQkln": use_qkln, "meta/seqFeatDim": F, "meta/condFeatDim": F,
        "meta/pairFeatDim": F if P else 0, "meta/pairCondFeatDim": F if P else 0,
        "meta/nRecycle": 2 if opt_heads else 1,
    }
    in_t = {"in/mask": ones(n), "in/seq": small(n * F), "in/cond0": small(n * F), "in/cond1": small(n * F)}
    if P:
        in_t["in/pair"] = small(n * n * F)
        in_t["in/pairCond"] = small(F)

    wt: dict[str, list[float]] = {
        "w/nn.cond_factory.linear_out.weight": small(C * F),
        "w/nn.init_repr_factory.linear_out.weight": small(D * F),
        "w/nn.ca_linear.0.weight": ones(D), "w/nn.ca_linear.1.weight": small(3 * D),
        "w/nn.local_latents_linear.0.weight": ones(D), "w/nn.local_latents_linear.1.weight": small(LAT * D),
    }
    for tc in ("nn.transition_c_1", "nn.transition_c_2"):
        wt[f"w/{tc}.swish_linear.0.weight"] = small(4 * C * C)
        wt[f"w/{tc}.linear_out.weight"] = small(C * 2 * C)
    if P:
        wt["w/nn.pair_repr_builder.init_repr_factory.linear_out.weight"] = small(P * F)
        wt["w/nn.pair_repr_builder.init_repr_factory.ln_out.weight"] = ones(P)
        wt["w/nn.pair_repr_builder.cond_factory.linear_out.weight"] = small(PC * F)
        wt["w/nn.pair_repr_builder.cond_factory.ln_out.weight"] = ones(PC)
        wt["w/nn.pair_repr_builder.adaln.norm_cond.weight"] = ones(PC)
        wt["w/nn.pair_repr_builder.adaln.to_gamma.0.weight"] = small(P * PC)
        wt["w/nn.pair_repr_builder.adaln.to_gamma.0.bias"] = small(P)
        wt["w/nn.pair_repr_builder.adaln.to_beta.weight"] = small(P * PC)
    if opt_heads:
        wt["w/nn.s_cycle_norm.weight"] = ones(D)
        wt["w/nn.s_cycle_proj.weight"] = small(D * D)
        if P:
            wt["w/nn.z_cycle_norm.weight"] = ones(P)
            wt["w/nn.z_cycle_proj.weight"] = small(P * P)
        wt["w/nn.sequence_readout.0.weight"] = ones(D)
        wt["w/nn.sequence_readout.1.weight"] = small(CLS * D)
        wt["w/nn.insertion_q_proj.weight"] = small(D * D)
        wt["w/nn.insertion_k_proj.weight"] = small(D * D)
    for i in range(2):
        lp = f"w/nn.transformer_layers.{i}"
        for sub in ("mhba.adaln", "transition.adaln"):
            wt[f"{lp}.{sub}.norm_cond.weight"] = ones(C)
            wt[f"{lp}.{sub}.to_gamma.0.weight"] = small(D * C)
            wt[f"{lp}.{sub}.to_gamma.0.bias"] = small(D)
            wt[f"{lp}.{sub}.to_beta.weight"] = small(D * C)
        for sub in ("mhba.scale_output", "transition.scale_output"):
            wt[f"{lp}.{sub}.to_adaln_zero_gamma.0.weight"] = small(D * C)
            wt[f"{lp}.{sub}.to_adaln_zero_gamma.0.bias"] = small(D)
        wt[f"{lp}.mhba.mha.to_qkv.weight"] = small(3 * D * D)
        wt[f"{lp}.mhba.mha.to_g.weight"] = small(D * D)
        wt[f"{lp}.mhba.mha.to_out_node.weight"] = small(D * D)
        if use_qkln:
            wt[f"{lp}.mhba.mha.q_layer_norm.weight"] = ones(D)
            wt[f"{lp}.mhba.mha.k_layer_norm.weight"] = ones(D)
        if P:
            wt[f"{lp}.mhba.mha.pair_norm.weight"] = ones(P)
            wt[f"{lp}.mhba.mha.to_bias.weight"] = small(H * P)
        wt[f"{lp}.transition.transition.swish_linear.0.weight"] = small(4 * D * D)
        wt[f"{lp}.transition.transition.linear_out.weight"] = small(D * 2 * D)
        if biases:
            wt[f"{lp}.mhba.mha.to_qkv.bias"] = small(3 * D)
            wt[f"{lp}.mhba.mha.to_out_node.bias"] = small(D)
            wt[f"{lp}.transition.transition.swish_linear.0.bias"] = small(4 * D)
            if P:
                wt[f"{lp}.mhba.mha.pair_norm.bias"] = small(P)
                wt[f"{lp}.mhba.mha.to_bias.bias"] = small(H)
        if P:
            pp = f"w/nn.pair_update_layers.{i}"
            wt[f"{pp}.layer_norm_in.weight"] = ones(D)
            wt[f"{pp}.linear_x.weight"] = small(2 * P * D)
            for tm in ("tri_mult_out", "tri_mult_in"):
                wt[f"{pp}.{tm}.layer_norm_in.weight"] = ones(P)
                wt[f"{pp}.{tm}.linear_a_p.weight"] = small(TRI * P)
                wt[f"{pp}.{tm}.linear_a_g.weight"] = small(TRI * P)
                wt[f"{pp}.{tm}.linear_b_p.weight"] = small(TRI * P)
                wt[f"{pp}.{tm}.linear_b_g.weight"] = small(TRI * P)
                wt[f"{pp}.{tm}.linear_g.weight"] = small(P * P)
                wt[f"{pp}.{tm}.layer_norm_out.weight"] = ones(TRI)
                wt[f"{pp}.{tm}.linear_z.weight"] = small(P * TRI)
                if biases:
                    wt[f"{pp}.{tm}.layer_norm_in.bias"] = small(P)
                    wt[f"{pp}.{tm}.layer_norm_out.bias"] = small(TRI)
                    wt[f"{pp}.{tm}.linear_z.bias"] = small(P)
            wt[f"{pp}.transition_out.layer_norm.weight"] = ones(P)
            wt[f"{pp}.transition_out.linear_1.weight"] = small(2 * P * P)
            wt[f"{pp}.transition_out.linear_2.weight"] = small(P * 2 * P)
            if biases:
                wt[f"{pp}.transition_out.layer_norm.bias"] = small(P)
                wt[f"{pp}.transition_out.linear_1.bias"] = small(2 * P)
                wt[f"{pp}.transition_out.linear_2.bias"] = small(P)

    in_dir, w_dir = tmp_path / f"{name}_in", tmp_path / f"{name}_w"
    write_bundle(in_dir, in_meta, in_t)
    write_bundle(w_dir, {}, wt)
    for mode_flags in (["--f32"], []):
        r = subprocess.run([str(exe), str(in_dir), f"--weights={w_dir}", *mode_flags],
                           cwd=tmp_path, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, f"{name} {mode_flags} failed: {r.stderr[-400:]}"


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_multidesign_smoke(tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    w = _find_weights("model-rfd4p-int8", "rfd4p")
    job = ROOT / "cpp/rfd4p/featurise/gate-oracle-ppi.json"
    if not exe.exists() or w is None or not job.exists():
        pytest.skip("cf-rfd4p binary, weights, or fixture missing")
    out = tmp_path / "design.pdb"
    r = subprocess.run(
        [str(exe), f"--weights={w}", f"--job={job}", "--designs=2", "--seed=7", f"--out={out}"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-500:]
    created = list(tmp_path.glob("design*.pdb")) + list(tmp_path.glob("design*.cif"))
    assert len(created) >= 2 and all(p.stat().st_size > 0 for p in created), created
