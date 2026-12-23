"""Parametrized Round-4 red-team and RFD4P regression matrix for colabfold-cuda.

Tier-0 tests run on CPU (static invariants always; CLI refusal matrix whenever ./cf-*
binaries are built). Tier-1 GPU tests run when COLABFOLD_GPU_TESTS=1; synthetic RFD4P
GPU tests need only ./cf-rfd4p, while --serve and multi-design tests also use weights
under COLABFOLD_WEIGHTS_DIR.
"""
from __future__ import annotations

import array
import ctypes
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
GPU_ENABLED = os.environ.get("COLABFOLD_GPU_TESTS") == "1"
_WEIGHTS_ENV = os.environ.get("COLABFOLD_WEIGHTS_DIR", "").strip()
WEIGHTS_ROOT = Path(_WEIGHTS_ENV) if _WEIGHTS_ENV else None


def _gpu_cc() -> int:
    """Query visible CUDA device 0's compute capability via CUDA runtime/driver."""
    for lib in ("libcudart.so", "/usr/local/cuda/lib64/libcudart.so", "libcudart.so.12", "libcudart.so.13"):
        try:
            rt = ctypes.CDLL(lib)
        except OSError:
            continue
        fn = rt.cudaDeviceGetAttribute
        fn.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        fn.restype = ctypes.c_int
        maj, mn = ctypes.c_int(0), ctypes.c_int(0)
        if fn(ctypes.byref(maj), 75, 0) == 0 and fn(ctypes.byref(mn), 76, 0) == 0:
            return maj.value * 10 + mn.value
    for lib in ("libcuda.so.1", "libcuda.so"):
        try:
            cu = ctypes.CDLL(lib)
        except OSError:
            continue
        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuInit.restype = ctypes.c_int
        if cu.cuInit(0) != 0:
            continue
        dev = ctypes.c_int(0)
        cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu.cuDeviceGet.restype = ctypes.c_int
        if cu.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            continue
        fn = cu.cuDeviceGetAttribute
        fn.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        fn.restype = ctypes.c_int
        maj, mn = ctypes.c_int(0), ctypes.c_int(0)
        if fn(ctypes.byref(maj), 75, dev) == 0 and fn(ctypes.byref(mn), 76, dev) == 0:
            return maj.value * 10 + mn.value
    return 0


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
        ("rfd4p/src/trunk.cuh", ["eps", "flashGridHalfSupported"]),
        ("rfd4p/src/decoder.cuh", ["dimHead", "flashGridHalfSupported", "prepareAePair"]),
        ("rfd4p/src/encoder.cuh", ["dimHead", "elDim", "prepareAePair"]),
        ("rfd4p/src/fp8.cuh", ["non-finite weight", "non-finite bias"]),
        ("plm/esmc.cuh", ["!int8 && fp8Tensor()", "lfExit(1)"]),
        ("af3/src/pairtrack.cuh", ['releaseScratch({ "trib." })']),
        ("af3/src/confidence.cuh", ["fp32ConfidenceBlocks", 'M.flag("trunk.dialect.msaFree") ? 34 : 19', "confidenceGlobalNorm"]),
        ("af3/src/atom.cuh", ["predDenseAtomMask", "cyclicPeriod"]),
        ("af3/src/diffusion.cuh", ["F != 449"]),
        ("af3/src/sampler.cuh", ["struct SampleKey"]),
        ("af3/src/af3.cu", ["pairOntoRank0", "hostFence()"]),
        ("af2/src/templates.cuh", ["sameChain"]),
        ("af2/src/af2.cu", ["ca < 0 || cb < 0", "seqMask"]),
        ("bioemu2/src/bioemu2.cu", ["--resampling-group-size=", "rigidAlign", "steeredFold", "struct DevBuf", "struct FkcGuard"]),
        ("rfd4p/src/bundle.cuh", ["readBlobMetaRecord", "unknown norm_type", "meta/absCoors", "meta/outParamBb", "strictOptStr"]),
        ("rfd4p/src/sampler.cuh", ["int param = 0", "1.0 - t + 1e-5"]),
        ("rfd4p/src/trunk.cuh", ["triInBiasMask", "triBiasBits"]),
        ("rfd4p/src/rfd4p.cu", ["aeBlockNormType", "postprocessDecoded", 'M.meta("meta/absCoors", 0)']),
    ],
)
def test_static_hardening_and_generality_markers(rel: str, required: list[str]) -> None:
    text = _read(rel)
    for token in required:
        assert token in text, f"{rel} missing expected token: {token}"


def test_rfd4p_triin_has_no_per_call_weight_map_lookups() -> None:
    text = _read("rfd4p/src/triin.cuh")
    body = text.split("inline bool triIn(", 1)[1]
    assert "hasW(" not in body, "triIn() must use precomputed hasInBias instead of per-call hasW lookups"


@pytest.mark.parametrize(
    ("visible", "expect_zero"),
    [
        ("", True),
        ("-1", True),
        ("99", True),
        (None, False),
    ],
)
def test_gpu_cc_honors_cuda_visible_devices(visible: str | None, expect_zero: bool) -> None:
    if not expect_zero and not GPU_ENABLED:
        pytest.skip("set COLABFOLD_GPU_TESTS=1 to probe live visible GPU")
    env = dict(os.environ)
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT / 'tests')!r}); "
        "import test_redteam_matrix as m; print(m._gpu_cc())"
    )
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=15)
    assert r.returncode == 0, r.stderr
    cc = int(r.stdout.strip())
    if expect_zero:
        assert cc == 0, f"expected cc=0 for CUDA_VISIBLE_DEVICES={visible!r}, got {cc}"
    else:
        assert cc >= 70, f"expected real SM >= 70 for inherited CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')!r}, got {cc}"


def test_gpu_cc_falls_back_to_driver_on_cudart_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FailingCudart:
        @staticmethod
        def cudaDeviceGetAttribute(_out: object, _attr: int, _dev: int) -> int:
            return 35  # cudaErrorInsufficientDriver

    class _WorkingDriver:
        @staticmethod
        def cuInit(_flags: int) -> int:
            return 0

        @staticmethod
        def cuDeviceGet(out: object, _ordinal: int) -> int:
            ctypes.cast(out, ctypes.POINTER(ctypes.c_int))[0] = 0
            return 0

        @staticmethod
        def cuDeviceGetAttribute(out: object, attr: int, _dev: int) -> int:
            ctypes.cast(out, ctypes.POINTER(ctypes.c_int))[0] = 8 if attr == 75 else 6
            return 0

    def _fake_cdll(name: str) -> object:
        if "cudart" in name:
            return _FailingCudart()
        if "libcuda" in name:
            return _WorkingDriver()
        raise OSError(name)

    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll)
    assert _gpu_cc() == 86


def test_serve_jobs_catches_job_failure() -> None:
    text = _read("af3/src/common.cuh")
    assert "catch (const JobFailure&" in text
    assert "catch (const std::exception&" in text


def test_ef2_small_models_keep_200_step_default() -> None:
    sampler_hdr = _read("ef2/src/sampler.cuh")
    assert re.search(r"struct\s+SamplerSettings\s*\{\s*int\s+steps\s*=\s*200\s*;", sampler_hdr), (
        "ef2/src/sampler.cuh must default SamplerSettings::steps to 200"
    )
    ef2_src = _read("ef2/src/ef2.cu")
    assert "SamplerSettings sampler;" in ef2_src
    # Only warm-up (w.sampler.steps = 2) should overwrite steps directly; no model-size cap.
    step_writes = re.findall(r"\b(\w+)\.sampler\.steps\s*=", ef2_src)
    assert all(var == "w" for var in step_writes), f"unexpected sampler.steps overrides: {step_writes}"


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

def _flag_token(flag: str) -> str:
    return flag.split("=", 1)[0]


_INVALID_FLAGS: dict[str, tuple[str, ...]] = {
    "cf-af3": (
        "--step-scale=nan", "--step-scale=-1", "--step-scale=0", "--step-scale=1.5abc",
        "--sigma-max=0", "--sigma-max=-5", "--sigma-max=nan", "--sigma-max=inf",
        "--recycle-tolerance=nan", "--recycle-tolerance=-0.1",
        "--schedule-split=nan:2", "--schedule-split=10:0", "--schedule-split=10:2x", "--schedule-split=10:2147483647",
        "--steps=0", "--steps=-3", "--steps=5abc", "--steps=2147483647",
        "--recycles=-1", "--recycles=2x", "--recycles=2147483647",
        "--samples=0", "--samples=-2", "--memory=0", "--memory=nan",
        "--motif-until=nan", "--motif-until=-1", "--multistep-below=nan", "--multistep-below=-1",
    ),
    "cf-af2": (
        "--recycles=-1", "--recycles=3x", "--recycles=2147483647",
        "--tolerance=-0.5", "--tolerance=nan", "--tolerance=inf",
    ),
    "cf-ef2": (
        "--steps=0", "--steps=-1", "--steps=5abc", "--steps=2147483647",
        "--passes=0", "--passes=-2", "--passes=2x", "--passes=2147483647",
        "--samples=0", "--samples=65", "--seed=-1", "--seed=7x",
        "--inputs-window=-1", "--inputs-window=4x", "--inputs-window=2147483647",
        "--msa-draw=bogus",
    ),
    "cf-bioemu2": (
        "--steps=1", "--steps=0", "--steps=-2", "--steps=5abc", "--steps=2147483647",
        "--samples=-1", "--samples=2x",
        "--step-scale=0", "--step-scale=-1", "--step-scale=nan", "--step-scale=inf",
        "--passes=0", "--passes=-1", "--passes=2147483647",
        "--resampling-group-size=0", "--resampling-group-size=-1", "--resampling-group-size=2x",
        "--resampling-group-size=2147483647",
        "--seed=-1", "--seed=1x",
    ),
    "cf-rfd4p": (
        "--designs=0", "--designs=-1", "--designs=2x", "--designs=2147483647",
        "--seed=-1", "--seed=1x",
    ),
}

CLI_INVALID_CASES: list[tuple[str, list[str], str]] = [
    (binary, ["dummy_in", flag], _flag_token(flag))
    for binary, flags in _INVALID_FLAGS.items()
    for flag in flags
] + [
    ("cf-rfd4p", ["--job=dummy.json", "--designs=0"], "--designs"),
    ("cf-rfd4p", ["--job=dummy.json", "--designs=2147483647"], "--designs"),
    ("cf-rfd4p", ["--job=dummy.json", "--seed=-1"], "--seed"),
    ("cf-bioemu2", ["dummy_in", "--sampler=edm_gd", "--samples=5", "--resampling-group-size=2"], "--resampling-group-size"),
    ("cf-bioemu2", ["dummy_in", "--sampler=edm_fk", "--samples=5", "--resampling-group-size=2"], "--resampling-group-size"),
    ("cf-bioemu2", ["dummy_in", "--sampler=edm_fkc", "--samples=5", "--resampling-group-size=2"], "--resampling-group-size"),
]


@pytest.mark.parametrize(
    ("binary", "args", "expected_flag"),
    CLI_INVALID_CASES,
    ids=[f"{b}:{a[0]}:{a[-1]}" for b, a, _ in CLI_INVALID_CASES],
)
def test_cli_rejects_malformed_flags(binary: str, args: list[str], expected_flag: str, tmp_path: Path) -> None:
    exe = ROOT / binary
    if not exe.exists():
        pytest.skip(f"{binary} not built in {ROOT}")
    proc = subprocess.run([str(exe), *args], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert proc.returncode > 0, f"{binary} {args} exited {proc.returncode}: {proc.stderr}"
    err = proc.stderr.strip()
    assert err, f"{binary} {args} produced empty stderr"
    assert "usage:" not in err.lower(), f"{binary} {args} hit usage fallback instead of flag parser: {err}"
    assert expected_flag in err or expected_flag.lstrip("-") in err.lower(), (
        f"{binary} {args} stderr did not mention {expected_flag}: {err}"
    )


def test_rfd4p_valid_flags_control(tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")
    proc = subprocess.run(
        [str(exe), "dummy_in", "--designs=2", "--seed=7"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode > 0
    assert "--weights=<dir> is required" in proc.stderr, (
        f"valid RFD4P flags should reach --weights check, got: {proc.stderr}"
    )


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


def _submit_serve_job(
    proc: subprocess.Popen[str],
    serve_dir: Path,
    name: str,
    input_dir: Path,
    flags: list[str],
    timeout_s: float = 180.0,
) -> tuple[int, str, bool]:
    tmp = serve_dir / f"{name}.tmp"
    job = serve_dir / f"{name}.job"
    done = serve_dir / f"{name}.done"
    log = serve_dir / f"{name}.log"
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
    if WEIGHTS_ROOT is None or not WEIGHTS_ROOT.is_dir():
        return None
    return next((WEIGHTS_ROOT / rel for rel in candidates if (WEIGHTS_ROOT / rel).exists()), None)


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
@pytest.mark.parametrize(
    ("port", "binary", "bad_flag_sets"),
    [
        ("af3", "cf-af3", [["--step-scale=nan"], ["--steps=4", "--schedule-split=10:4"]]),
        ("af2", "cf-af2", [["--tolerance=nan"]]),
        ("ef2", "cf-ef2", [["--steps=5abc"]]),
        ("bioemu2", "cf-bioemu2", [["--step-scale=nan"]]),
    ],
)
def test_gpu_serve_survives_bad_job(port: str, binary: str, bad_flag_sets: list[list[str]], tmp_path: Path) -> None:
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

            for idx, bad_flags in enumerate(bad_flag_sets):
                rc_bad, _, alive_bad = _submit_serve_job(
                    server, serve_dir, f"02_bad_{idx}", feat_dir, [*bad_flags, f"--out={tmp_path / f'bad_{idx}.pdb'}"]
                )
                assert rc_bad != 0 and alive_bad, f"{binary} server died on bad job {bad_flags}"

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


# ------------------------------------------------------------------ Tier-1: synthetic RFD4P GPU tests

def _write_bundle(
    folder: Path,
    meta: dict[str, float],
    tensors: dict[str, list[float]],
    int_tensors: dict[str, list[int]] | None = None,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    idx_lines = [f"m {k} {v}\n" for k, v in meta.items()]
    buf = bytearray()
    for k, vals in tensors.items():
        off = len(buf) // 4
        buf.extend(array.array("f", vals).tobytes())
        idx_lines.append(f"t {k} {off} {len(vals)}\n")
    for k, vals in (int_tensors or {}).items():
        off = len(buf) // 4
        buf.extend(array.array("i", vals).tobytes())
        idx_lines.append(f"i {k} {off} {len(vals)}\n")
    (folder / "model.idx").write_text("".join(idx_lines), encoding="utf-8")
    (folder / "model.bin").write_bytes(bytes(buf))


def _write_zst_blob(
    blob_path: Path,
    tensors: dict[str, list[float]],
    meta_manifest: str | None = None,
    shapes: dict[str, tuple[int, ...]] | None = None,
    split_override: dict[str, tuple[str, str]] | None = None,
) -> None:
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        pytest.skip("zstd CLI not installed")
    raw = bytearray()
    def _rec(scope: str, name: str, dtype: str, shape: tuple[int, ...], payload: bytes) -> None:
        sb, nb, db = scope.encode(), name.encode(), dtype.encode()
        raw.extend(struct.pack("<5i", len(sb), len(nb), len(db), len(shape), len(payload)))
        raw.extend(sb + nb + db)
        for d in shape:
            raw.extend(struct.pack("<i", d))
        raw.extend(payload)
    if meta_manifest is not None:
        mb = meta_manifest.encode("utf-8")
        _rec("__meta__", "__manifest__", "bytes", (len(mb),), mb)
    for k, vals in tensors.items():
        key = k[2:] if k.startswith("w/") else k
        if split_override and k in split_override:
            scope, name = split_override[k]
        elif split_override and key in split_override:
            scope, name = split_override[key]
        else:
            scope, name = key.rsplit(".", 1)
        shape = (
            shapes[k] if shapes and k in shapes
            else (shapes[key] if shapes and key in shapes else (len(vals),))
        )
        payload = array.array("f", vals).tobytes()
        _rec(scope, name, "float32", shape, payload)
    proc = subprocess.run([zstd_bin, "-q", "-f", "-o", str(blob_path)], input=bytes(raw), check=False)
    assert proc.returncode == 0, f"zstd failed rc={proc.returncode}"


def _read_f32(path: Path) -> list[float]:
    arr = array.array("f")
    arr.frombytes(path.read_bytes())
    return list(arr)


def _rel_rms(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b) and len(a) > 0
    num = sum((x - y) ** 2 for x, y in zip(a, b))
    den = sum(y * y for y in b)
    return math.sqrt(num / max(den, 1e-12))


def _build_synthetic_rfd4p(
    base_dir: Path,
    *,
    n: int = 8,
    D: int = 64,
    H: int = 2,
    P: int = 64,
    nlayers: int = 2,
    every_n: int = 1,
    norm_type: int = 0,
    tri_gate: int = 0,
    pair_write: int = 0,
    use_qkln: int = 1,
    opt_heads: bool = True,
    biases: bool = False,
    tri_biases: bool = False,
    recycle_buckets: int = 0,
    pair_layers: tuple[int, ...] | None = None,
    meta_overrides: dict[str, float] | None = None,
    in_overrides: dict[str, list[float]] | None = None,
    weight_overrides: dict[str, list[float]] | None = None,
) -> tuple[Path, Path]:
    C, PC, TRI, F, LAT, CLS = 32, (32 if P else 0), (32 if P else 0), 16, 8, 16
    ones = lambda k: [1.0] * k
    small = lambda k: [0.02 * ((i % 7) - 3) + 0.005 for i in range(k)]

    in_meta = {
        "meta/n": n, "meta/tokenDim": D, "meta/pairDim": P, "meta/condDim": C,
        "meta/pairCondDim": PC, "meta/triMultC": TRI, "meta/nheads": H, "meta/nlayers": nlayers,
        "meta/updatePairEveryN": every_n, "meta/useTriMult": int(P > 0), "meta/updatePairRepr": int(P > 0),
        "meta/seqReadoutClasses": CLS, "meta/latentDim": LAT, "meta/nTokenTypes": 7,
        "meta/normType": norm_type, "meta/triMultGate": tri_gate, "meta/pairWrite": pair_write,
        "meta/useQkln": use_qkln, "meta/seqFeatDim": F, "meta/condFeatDim": F,
        "meta/pairFeatDim": F if P else 0, "meta/pairCondFeatDim": F if P else 0,
        "meta/nRecycle": max(recycle_buckets, 2 if opt_heads else 1),
    }
    if recycle_buckets > 0:
        in_meta["meta/recycleCondDim"] = recycle_buckets
    if meta_overrides:
        in_meta.update(meta_overrides)
    in_t = {"in/mask": ones(n), "in/seq": small(n * F), "in/cond0": small(n * F), "in/cond1": small(n * F)}
    for b in range(recycle_buckets):
        in_t[f"in/condRem{b}"] = [0.02 * (((i + 3 * b) % 7) - 3) + 0.01 * b for i in range(n * F)]
    if P:
        in_t["in/pair"] = small(n * n * F)
        in_t["in/pairCond"] = small(F)
    if in_overrides:
        in_t.update(in_overrides)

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

    active_pair_layers = set(range(nlayers) if pair_layers is None else pair_layers)
    for i in range(nlayers):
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
        if P and i in active_pair_layers:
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
                if tri_biases:
                    for tb in ("linear_a_p", "linear_a_g", "linear_b_p", "linear_b_g"):
                        wt[f"{pp}.{tm}.{tb}.bias"] = [0.15 + 0.01 * (j % 5) for j in range(TRI)]
                    wt[f"{pp}.{tm}.linear_g.bias"] = [0.2 for _ in range(P)]
                    wt[f"{pp}.{tm}.linear_z.bias"] = [0.12 for _ in range(P)]
            wt[f"{pp}.transition_out.layer_norm.weight"] = ones(P)
            wt[f"{pp}.transition_out.linear_1.weight"] = small(2 * P * P)
            wt[f"{pp}.transition_out.linear_2.weight"] = small(P * 2 * P)
            if biases:
                wt[f"{pp}.transition_out.layer_norm.bias"] = small(P)
                wt[f"{pp}.transition_out.linear_1.bias"] = small(2 * P)
                wt[f"{pp}.transition_out.linear_2.bias"] = small(P)

    if weight_overrides:
        wt.update(weight_overrides)

    in_dir, w_dir = base_dir / "in", base_dir / "w"
    _write_bundle(in_dir, in_meta, in_t)
    _write_bundle(w_dir, {}, wt)
    return in_dir, w_dir


def _assert_finite_nondegenerate(dump_dir: Path, has_pair: bool) -> dict[str, list[float]]:
    names = ["bbCa.f32", "localLatents.f32", "s.f32"] + (["z.f32"] if has_pair else [])
    out: dict[str, list[float]] = {}
    for fname in names:
        vals = _read_f32(dump_dir / fname)
        assert vals, f"{fname} is empty"
        assert all(math.isfinite(v) for v in vals), f"{fname} contains non-finite values"
        assert max(abs(v) for v in vals) > 1e-6, f"{fname} is degenerate (all near zero)"
        out[fname] = vals
    return out


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
@pytest.mark.parametrize(
    ("name", "n", "D", "H", "P", "norm_type", "tri_gate", "pair_write", "use_qkln", "opt_heads", "biases"),
    [
        ("std_h32_rms_sig_had", 8, 64, 2, 64, 0, 0, 0, 1, True, False),
        ("gen_h64_ln_silu_sum", 8, 128, 2, 64, 1, 1, 1, 0, False, True),
        ("single_only_h64_ln", 8, 128, 2, 0, 1, 0, 0, 0, False, True),
        ("odd_padded_h24_fallback", 9, 48, 2, 256, 0, 0, 0, 1, False, False),
        ("head48_f32_and_fast", 8, 96, 2, 64, 1, 0, 0, 1, False, True),
    ],
)
def test_gpu_rfd4p_synthetic_generality(
    name: str, n: int, D: int, H: int, P: int, norm_type: int, tri_gate: int, pair_write: int,
    use_qkln: int, opt_heads: bool, biases: bool, tmp_path: Path,
) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    in_dir, w_dir = _build_synthetic_rfd4p(
        tmp_path / name,
        n=n, D=D, H=H, P=P, norm_type=norm_type, tri_gate=tri_gate,
        pair_write=pair_write, use_qkln=use_qkln, opt_heads=opt_heads, biases=biases,
    )
    dumps: dict[str, dict[str, list[float]]] = {}
    for tag, mode_flags in (("f32", ["--f32"]), ("fast", [])):
        dpath = tmp_path / f"{name}_{tag}"
        r = subprocess.run(
            [str(exe), str(in_dir), f"--weights={w_dir}", f"--dump-sample={dpath}", *mode_flags],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"{name} {mode_flags} failed: {r.stderr[-400:]}"
        dumps[tag] = _assert_finite_nondegenerate(dpath, has_pair=(P > 0))

    for fname in dumps["f32"]:
        rr = _rel_rms(dumps["fast"][fname], dumps["f32"][fname])
        assert rr < 5e-2, f"{name} {fname} fast vs f32 relRMS too large: {rr:.3e}"

    if n % 2 == 1 and P > 0:
        dpath_poison = tmp_path / f"{name}_poison"
        env = {**os.environ, "LF_POISON_SCRATCH": "1"}
        r = subprocess.run(
            [str(exe), str(in_dir), f"--weights={w_dir}", f"--dump-sample={dpath_poison}"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"{name} poisoned scratch failed: {r.stderr[-400:]}"
        poisoned = _assert_finite_nondegenerate(dpath_poison, has_pair=True)
        for fname in poisoned:
            rr = _rel_rms(poisoned[fname], dumps["fast"][fname])
            assert rr < 1e-4, f"{name} poisoned scratch leaked into {fname}: relRMS={rr:.3e}"


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_schedule_every_n_excludes_unscheduled_layers(tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    # nlayers=3, every_n=2 => ONLY layer 0 should run pairUpdate (layer 1 skipped by everyN, layer 2 is final layer).
    in_a, w_a = _build_synthetic_rfd4p(tmp_path / "only0", n=8, D=64, H=2, P=64, nlayers=3, every_n=2, pair_layers=(0,))
    in_b, w_b = _build_synthetic_rfd4p(
        tmp_path / "all3", n=8, D=64, H=2, P=64, nlayers=3, every_n=2, pair_layers=(0, 1, 2),
        weight_overrides={
            "w/nn.pair_update_layers.1.linear_x.weight": [10.0] * (2 * 64 * 64),
            "w/nn.pair_update_layers.2.linear_x.weight": [10.0] * (2 * 64 * 64),
        },
    )
    dump_a, dump_b = tmp_path / "dump_only0", tmp_path / "dump_all3"
    for in_d, w_d, out_d in ((in_a, w_a, dump_a), (in_b, w_b, dump_b)):
        r = subprocess.run(
            [str(exe), str(in_d), f"--weights={w_d}", "--f32", f"--dump-sample={out_d}"],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, r.stderr[-400:]

    vals_a = _assert_finite_nondegenerate(dump_a, has_pair=True)
    vals_b = _assert_finite_nondegenerate(dump_b, has_pair=True)
    for fname in vals_a:
        assert vals_a[fname] == vals_b[fname], f"unscheduled pair update layers affected {fname}"


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
@pytest.mark.parametrize(
    ("bad_key", "bad_val"),
    [
        ("w/nn.pair_update_layers.0.transition_out.linear_1.weight", float("nan")),
        ("w/nn.pair_update_layers.0.transition_out.linear_1.bias", float("inf")),
    ],
)
def test_gpu_rfd4p_rejects_nonfinite_fp8_weights(bad_key: str, bad_val: float, tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")
    if bad_key.endswith(".weight") and _gpu_cc() < 89:
        pytest.skip("FP8 weight quantization requires sm_89+")

    P = 64
    bad_len = 2 * P * P if bad_key.endswith(".weight") else 2 * P
    bad_arr = [0.01] * bad_len
    bad_arr[0] = bad_val
    in_dir, w_dir = _build_synthetic_rfd4p(
        tmp_path / "nonfin", n=8, D=64, H=2, P=P, biases=True, weight_overrides={bad_key: bad_arr},
    )
    env = {**os.environ, "LF_FORCE_RFD4P_FP8": "1"}
    r = subprocess.run(
        [str(exe), str(in_dir), f"--weights={w_dir}"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode != 0, f"expected non-zero exit for non-finite {bad_key}, got rc=0"
    assert "non-finite" in r.stderr.lower(), f"expected non-finite diagnostic, got: {r.stderr[-400:]}"


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_fp8_finite_control(tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")
    in_dir, w_dir = _build_synthetic_rfd4p(tmp_path / "fp8_ok", n=8, D=64, H=2, P=64, biases=True)
    out_dir = tmp_path / "fp8_dump"
    env = {**os.environ, "LF_FORCE_RFD4P_FP8": "1"}
    r = subprocess.run(
        [str(exe), str(in_dir), f"--weights={w_dir}", f"--dump-sample={out_dir}"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, f"finite FP8 control failed: {r.stderr[-400:]}"
    _assert_finite_nondegenerate(out_dir, has_pair=True)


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
    created = sorted(list(tmp_path.glob("design*.pdb")) + list(tmp_path.glob("design*.cif")))
    assert len(created) >= 2 and all(p.stat().st_size > 0 for p in created), created
    assert created[0].read_bytes() != created[1].read_bytes(), "design 1 and design 2 produced identical outputs"


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_tri_mult_biases_and_recycle_buckets(tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    shifted = [5.0 * ((i % 5) - 2) for i in range(8 * 16)]
    in_no, w_no = _build_synthetic_rfd4p(tmp_path / "no_tb", n=8, D=64, H=2, P=64, tri_biases=False, recycle_buckets=3)
    in_tb, w_tb = _build_synthetic_rfd4p(tmp_path / "with_tb", n=8, D=64, H=2, P=64, tri_biases=True, recycle_buckets=3)
    in_c0, w_c0 = _build_synthetic_rfd4p(
        tmp_path / "shifted_c0", n=8, D=64, H=2, P=64, tri_biases=True, recycle_buckets=3,
        in_overrides={"in/cond0": shifted},
    )
    in_b0, w_b0 = _build_synthetic_rfd4p(
        tmp_path / "shifted_b0", n=8, D=64, H=2, P=64, tri_biases=True, recycle_buckets=3,
        in_overrides={"in/condRem0": shifted},
    )
    in_b1, w_b1 = _build_synthetic_rfd4p(
        tmp_path / "shifted_b1", n=8, D=64, H=2, P=64, tri_biases=True, recycle_buckets=3,
        in_overrides={"in/condRem1": shifted},
    )
    in_b2, w_b2 = _build_synthetic_rfd4p(
        tmp_path / "shifted_b2", n=8, D=64, H=2, P=64, tri_biases=True, recycle_buckets=3,
        in_overrides={"in/condRem2": shifted},
    )
    in_4p, w_4p = _build_synthetic_rfd4p(
        tmp_path / "p4_base", n=8, D=64, H=2, P=64, tri_biases=True, recycle_buckets=3,
        meta_overrides={"meta/nRecycle": 4},
    )
    in_4p_b2, w_4p_b2 = _build_synthetic_rfd4p(
        tmp_path / "p4_b2", n=8, D=64, H=2, P=64, tri_biases=True, recycle_buckets=3,
        meta_overrides={"meta/nRecycle": 4},
        in_overrides={"in/condRem2": shifted},
    )
    dumps: dict[str, dict[str, list[float]]] = {}
    for tag, idir, wdir, flags in (
        ("no_f32", in_no, w_no, ["--f32"]),
        ("tb_f32", in_tb, w_tb, ["--f32"]),
        ("tb_fast", in_tb, w_tb, []),
        ("c0_f32", in_c0, w_c0, ["--f32"]),
        ("b0_f32", in_b0, w_b0, ["--f32"]),
        ("b1_f32", in_b1, w_b1, ["--f32"]),
        ("b2_f32", in_b2, w_b2, ["--f32"]),
        ("p4_f32", in_4p, w_4p, ["--f32"]),
        ("p4_b2_f32", in_4p_b2, w_4p_b2, ["--f32"]),
    ):
        dpath = tmp_path / f"dump_{tag}"
        r = subprocess.run(
            [str(exe), str(idir), f"--weights={wdir}", f"--dump-sample={dpath}", *flags],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"{tag} failed: {r.stderr[-400:]}"
        dumps[tag] = _assert_finite_nondegenerate(dpath, has_pair=True)

    for fname in dumps["tb_f32"]:
        assert _rel_rms(dumps["tb_fast"][fname], dumps["tb_f32"][fname]) < 5e-2
    assert _rel_rms(dumps["tb_f32"]["z.f32"], dumps["no_f32"]["z.f32"]) > 1e-2, "6 triangle biases had no effect"
    # On 3-pass recycle: pass 0 uses unconditioned cond0, pass 1 uses condRem1, pass 2 uses condRem0.
    assert _rel_rms(dumps["c0_f32"]["s.f32"], dumps["tb_f32"]["s.f32"]) > 1e-5, "pass-0 cond0 had no effect on s"
    assert _rel_rms(dumps["c0_f32"]["bbCa.f32"], dumps["tb_f32"]["bbCa.f32"]) > 1e-5, "pass-0 cond0 had no effect on bbCa"
    assert _rel_rms(dumps["b1_f32"]["bbCa.f32"], dumps["tb_f32"]["bbCa.f32"]) > 1e-5, "pass-1 condRem1 had no effect"
    assert _rel_rms(dumps["b0_f32"]["bbCa.f32"], dumps["tb_f32"]["bbCa.f32"]) > 1e-5, "pass-2 condRem0 had no effect"
    assert _rel_rms(dumps["b2_f32"]["bbCa.f32"], dumps["tb_f32"]["bbCa.f32"]) == 0.0, "condRem2 should be unused on 3 passes"
    # On 4-pass recycle: pass 1 has remaining=2 and uses condRem2.
    assert _rel_rms(dumps["p4_b2_f32"]["bbCa.f32"], dumps["p4_f32"]["bbCa.f32"]) > 1e-5, "condRem2 had no effect on 4 passes"


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
@pytest.mark.parametrize(
    ("mode", "expect_err"),
    [
        ("wrapped_manifest_json", None),
        ("blob_meta_manifest", None),
        ("bad_norm_type", "unknown norm_type"),
        ("bad_norm_type_int", "invalid nn.norm_type"),
        ("bad_out_param", "unknown output_parameterization"),
        ("bad_out_param_bool", "invalid output_parameterization.bb_ca"),
        ("bad_out_param_nonobj", "invalid output_parameterization"),
        ("bad_decoder_bool", "invalid nn_ae.decoder"),
        ("bad_nn_list", "invalid nn"),
        ("bad_ae_config_str", "invalid autoencoder_config"),
        ("bad_encoder_bool", "invalid nn_ae.encoder"),
    ],
)
def test_gpu_rfd4p_bundle_config_and_refusals(mode: str, expect_err: str | None, tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    in_dir, w_dir = _build_synthetic_rfd4p(
        tmp_path / mode, n=8, D=64, H=2, P=64, norm_type=1, pair_write=1, use_qkln=1, opt_heads=True,
    )
    # Read back synthetic weights from w_dir and repackage into a .bin.zst bundle.
    wt: dict[str, list[float]] = {}
    raw_bin = (w_dir / "model.bin").read_bytes()
    for line in (w_dir / "model.idx").read_text(encoding="utf-8").splitlines():
        kind, name, off_s, len_s = line.split()
        if kind == "t":
            off, ln = int(off_s), int(len_s)
            wt[name] = list(array.array("f", raw_bin[off * 4 : (off + ln) * 4]))

    cfg_inner: dict[str, object] = {
        "nn": {
            "nlayers": 2, "token_dim": 64, "nheads": 2, "pair_repr_dim": 64,
            "dim_cond": 32, "tri_mult_c": 32, "update_pair_repr": True,
            "update_pair_repr_every_n": 1, "use_qkln": True, "use_tri_mult": True,
            "sequence_readout": {"num_classes": 16}, "latent_z_dim": 8,
            # Omit norm_type, pair_write, pair_cond_factory_dim to verify stock defaults!
        },
        "autoencoder_config": {
            "nn_ae": {
                "latent_z_dim": 8, "n_residue_types": 16, "n_token_types": 7,
                "decoder": {"nlayers": 1, "token_dim": 64, "nheads": 2, "pair_repr_dim": 0, "dim_cond": 32},
            }
        },
    }
    if mode == "bad_norm_type":
        cfg_inner["nn"]["norm_type"] = "group_norm"  # type: ignore[index]
    elif mode == "bad_norm_type_int":
        cfg_inner["nn"]["norm_type"] = 7  # type: ignore[index]
    elif mode == "bad_out_param":
        cfg_inner["nn"]["output_parameterization"] = {"bb_ca": "eps"}  # type: ignore[index]
    elif mode == "bad_out_param_bool":
        cfg_inner["nn"]["output_parameterization"] = {"bb_ca": False}  # type: ignore[index]
    elif mode == "bad_out_param_nonobj":
        cfg_inner["nn"]["output_parameterization"] = "v"  # type: ignore[index]
    elif mode == "bad_decoder_bool":
        cfg_inner["autoencoder_config"]["nn_ae"]["decoder"] = False  # type: ignore[index]
    elif mode == "bad_nn_list":
        cfg_inner["nn"] = []
    elif mode == "bad_ae_config_str":
        cfg_inner["autoencoder_config"] = "bad"
    elif mode == "bad_encoder_bool":
        cfg_inner["autoencoder_config"]["nn_ae"]["encoder"] = False  # type: ignore[index]

    cfg_text = json.dumps({"config": cfg_inner} if mode == "wrapped_manifest_json" else cfg_inner)
    blob_dir = tmp_path / f"blob_{mode}"
    blob_dir.mkdir()
    _write_zst_blob(
        blob_dir / "rfd4p.f32.bin.zst",
        wt,
        meta_manifest=cfg_text if mode == "blob_meta_manifest" else None,
    )
    if mode == "wrapped_manifest_json":
        (blob_dir / "manifest.json").write_text(cfg_text, encoding="utf-8")
    elif mode != "blob_meta_manifest":
        (blob_dir / "config.json").write_text(cfg_text, encoding="utf-8")

    out_dir = tmp_path / f"dump_{mode}"
    r = subprocess.run(
        [str(exe), str(in_dir), f"--int8={blob_dir}", "--f32", f"--dump-sample={out_dir}"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    if expect_err is not None:
        assert r.returncode != 0, f"{mode} unexpectedly succeeded"
        assert expect_err in r.stderr.lower(), f"expected '{expect_err}', got: {r.stderr[-400:]}"
    else:
        assert r.returncode == 0, f"{mode} failed: {r.stderr[-400:]}"
        _assert_finite_nondegenerate(out_dir, has_pair=True)


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
@pytest.mark.parametrize("has_cond_feats", [False, True])
def test_gpu_rfd4p_decoder_pair_and_cond_refusal(has_cond_feats: bool, tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    n, D, H, P, C, LAT, NRES, NTT, TTDIM, SEQDIM, PF = 8, 64, 2, 32, 32, 8, 12, 9, 12, 10, 8
    FDIM = 3 + LAT + TTDIM + SEQDIM
    ones = lambda k: [1.0] * k
    small = lambda k: [0.02 * ((i % 7) - 3) + 0.005 for i in range(k)]

    in_dir, w_dir = _build_synthetic_rfd4p(
        tmp_path / f"dec_{int(has_cond_feats)}",
        n=n, D=D, H=H, P=0, nlayers=1, norm_type=0, opt_heads=False,
        meta_overrides={
            "meta/nTokenTypes": NTT, "meta/nResidueTypes": NRES,
            "meta/decLayers": 1, "meta/decTokenDim": D, "meta/decHeads": H,
            "meta/decPairDim": P, "meta/decCondDim": C, "meta/decNormType": 0,
            "meta/decUseAttnPairBias": 1, "meta/decPairFeatDim": PF,
            "meta/decFeatDim": FDIM, "meta/decHasCondFeats": int(has_cond_feats),
        },
        in_overrides={
            "in/caNm": small(n * 3), "in/zLatent": small(n * LAT),
            "in/attnMask": ones(n), "in/decPair": small(n * n * PF),
        },
    )
    # Append int32 tensors required by decoder (`in/tokenType`, `in/decSeq`).
    idx_path, bin_path = in_dir / "model.idx", in_dir / "model.bin"
    raw = bytearray(bin_path.read_bytes())
    extra_idx = []
    for k, vals in (("in/tokenType", [i % NTT for i in range(n)]), ("in/decSeq", [i % NRES for i in range(n)])):
        off = len(raw) // 4
        raw.extend(array.array("i", vals).tobytes())
        extra_idx.append(f"i {k} {off} {len(vals)}\n")
    idx_path.write_text(idx_path.read_text(encoding="utf-8") + "".join(extra_idx), encoding="utf-8")
    bin_path.write_bytes(bytes(raw))

    # Append synthetic AE decoder weights (pair track + RMS blocks + unconditional LayerNorm heads).
    dp = "w/autoencoder.decoder"
    dwt: dict[str, list[float]] = {
        f"{dp}.transition_c_1.swish_linear.0.weight": small(4 * C * C),
        f"{dp}.transition_c_1.linear_out.weight": small(C * 2 * C),
        f"{dp}.transition_c_2.swish_linear.0.weight": small(4 * C * C),
        f"{dp}.transition_c_2.linear_out.weight": small(C * 2 * C),
        f"{dp}.pair_rep_factory.linear_out.weight": small(P * PF),
        f"{dp}.pair_rep_factory.ln_out.weight": ones(P),
        f"{dp}.init_repr_factory.feat_creators.2.embedding.weight": small(NTT * TTDIM),
        f"{dp}.init_repr_factory.feat_creators.3.embedding.weight": small(NRES * SEQDIM),
        f"{dp}.init_repr_factory.linear_out.weight": small(D * FDIM),
        f"{dp}.transformer_layers.0.mhba.adaln.norm_cond.weight": ones(C),
        f"{dp}.transformer_layers.0.mhba.adaln.to_gamma.0.weight": small(D * C),
        f"{dp}.transformer_layers.0.mhba.adaln.to_gamma.0.bias": small(D),
        f"{dp}.transformer_layers.0.mhba.adaln.to_beta.weight": small(D * C),
        f"{dp}.transformer_layers.0.transition.adaln.norm_cond.weight": ones(C),
        f"{dp}.transformer_layers.0.transition.adaln.to_gamma.0.weight": small(D * C),
        f"{dp}.transformer_layers.0.transition.adaln.to_gamma.0.bias": small(D),
        f"{dp}.transformer_layers.0.transition.adaln.to_beta.weight": small(D * C),
        f"{dp}.transformer_layers.0.mhba.scale_output.to_adaln_zero_gamma.0.weight": small(D * C),
        f"{dp}.transformer_layers.0.mhba.scale_output.to_adaln_zero_gamma.0.bias": small(D),
        f"{dp}.transformer_layers.0.transition.scale_output.to_adaln_zero_gamma.0.weight": small(D * C),
        f"{dp}.transformer_layers.0.transition.scale_output.to_adaln_zero_gamma.0.bias": small(D),
        f"{dp}.transformer_layers.0.mhba.mha.node_norm.weight": ones(D),
        f"{dp}.transformer_layers.0.mhba.mha.to_qkv.weight": small(3 * D * D),
        f"{dp}.transformer_layers.0.mhba.mha.to_g.weight": small(D * D),
        f"{dp}.transformer_layers.0.mhba.mha.to_out_node.weight": small(D * D),
        f"{dp}.transformer_layers.0.mhba.mha.pair_norm.weight": ones(P),
        f"{dp}.transformer_layers.0.mhba.mha.to_bias.weight": small(H * P),
        f"{dp}.transformer_layers.0.transition.transition.swish_linear.0.weight": small(4 * D * D),
        f"{dp}.transformer_layers.0.transition.transition.linear_out.weight": small(D * 2 * D),
        f"{dp}.logit_linear.0.weight": ones(D), f"{dp}.logit_linear.0.bias": small(D),
        f"{dp}.logit_linear.1.weight": small(NRES * D),
        f"{dp}.struct_linear.0.weight": ones(D), f"{dp}.struct_linear.0.bias": small(D),
        f"{dp}.struct_linear.1.weight": small(111 * D),
        f"{dp}.atom_presence_linear.0.weight": ones(D), f"{dp}.atom_presence_linear.0.bias": small(D),
        f"{dp}.atom_presence_linear.1.weight": small(37 * D),
    }
    w_idx, w_bin = w_dir / "model.idx", w_dir / "model.bin"
    w_raw = bytearray(w_bin.read_bytes())
    w_extra = []
    for k, vals in dwt.items():
        off = len(w_raw) // 4
        w_raw.extend(array.array("f", vals).tobytes())
        w_extra.append(f"t {k} {off} {len(vals)}\n")
    w_idx.write_text(w_idx.read_text(encoding="utf-8") + "".join(w_extra), encoding="utf-8")
    w_bin.write_bytes(bytes(w_raw))

    out_dir = tmp_path / f"dump_dec_{int(has_cond_feats)}"
    r = subprocess.run(
        [str(exe), str(in_dir), f"--weights={w_dir}", "--f32", f"--dump-sample={out_dir}"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    if has_cond_feats:
        assert r.returncode != 0, "expected fail-fast on non-empty AE feats_cond_seq"
        assert "feats_cond_seq" in r.stderr.lower(), f"got: {r.stderr[-400:]}"
    else:
        assert r.returncode == 0, f"decoder with pair track failed: {r.stderr[-400:]}"
        for fname in ("dlogits.f32", "dcoors.f32", "dpresence.f32"):
            vals = _read_f32(out_dir / fname)
            assert vals and all(math.isfinite(v) for v in vals) and max(abs(v) for v in vals) > 1e-6


def _append_tensors(
    d: Path,
    f32: dict[str, list[float]] | None = None,
    i32: dict[str, list[int]] | None = None,
    meta: dict[str, float] | None = None,
) -> None:
    idx_path, bin_path = d / "model.idx", d / "model.bin"
    raw = bytearray(bin_path.read_bytes()) if bin_path.exists() else bytearray()
    lines = idx_path.read_text(encoding="utf-8").splitlines() if idx_path.exists() else []
    if f32:
        for k, vals in f32.items():
            off = len(raw) // 4
            raw.extend(array.array("f", vals).tobytes())
            lines.append(f"t {k} {off} {len(vals)}")
    if i32:
        for k, vals in i32.items():
            off = len(raw) // 4
            raw.extend(array.array("i", vals).tobytes())
            lines.append(f"i {k} {off} {len(vals)}")
    if meta:
        for k, v in meta.items():
            lines.append(f"m {k} {v}")
    idx_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    bin_path.write_bytes(bytes(raw))


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_missing_multibucket_recycle_fails_fast(tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")
    in_dir, w_dir = _build_synthetic_rfd4p(
        tmp_path / "missing_rem", n=8, D=64, H=2, P=64,
        meta_overrides={"meta/recycleCondDim": 3, "meta/nRecycle": 3},
    )
    r = subprocess.run(
        [str(exe), str(in_dir), f"--weights={w_dir}", "--f32"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode != 0, "expected fail-fast when recycleCondDim>1 lacks condRem* and recycleCondOff"
    assert "recycle_remaining" in r.stderr.lower() and "condrem" in r.stderr.lower(), r.stderr[-400:]


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
@pytest.mark.parametrize(
    ("enc_el_meta", "expect_err"),
    [
        ({}, None),
        ({"meta/elDim": 8}, None),
        ({"meta/encElDim": 12}, "overlaps next feature block"),
        ({"meta/encOffAbs": 32}, "overlaps next feature block"),
    ],
)
def test_gpu_rfd4p_encoder_eldim_non_last_block(
    enc_el_meta: dict[str, float], expect_err: str | None, tmp_path: Path
) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")
    # Place atom37_element_charge_embedding BEFORE atom37_coords so (fdim - offElCh) is divisible
    # by 37 and previously produced elDim=12 instead of 8, overlapping atom37_coords.
    n, D, H, C, LAT, TTDIM, ELDIM, CHDIM, NEL, NCH, NTT = 4, 32, 2, 16, 8, 32, 8, 16, 120, 11, 7
    off_elch = TTDIM
    off_abs = off_elch + 37 * (ELDIM + CHDIM)
    fdim = off_abs + 148
    ones = lambda k: [1.0] * k
    small = lambda k: [0.02 * ((i % 7) - 3) + 0.005 for i in range(k)]

    tag = "ok" if not enc_el_meta else next(iter(enc_el_meta)).replace("/", "_")
    in_dir, w_dir = _build_synthetic_rfd4p(
        tmp_path / f"enc_{tag}", n=n, D=D, H=H, P=0, nlayers=1, norm_type=1, opt_heads=False,
        meta_overrides={
            "meta/nTokenTypes": NTT, "meta/encLayers": 1, "meta/encTokenDim": D,
            "meta/encHeads": H, "meta/encPairDim": 0, "meta/encCondDim": C,
            "meta/encFeatDim": fdim, "meta/encTtDim": TTDIM, "meta/encChargeDim": CHDIM,
            "meta/encOffAbs": off_abs, "meta/encOffRel": -1, "meta/encOffChain": -1,
            "meta/encOffBonds": -1, "meta/encOffElCh": off_elch,
            "meta/encTtCreator": 0, "meta/encElChCreator": 1,
            **enc_el_meta,
        },
        in_overrides={"in/attnMask": ones(n)},
    )
    _append_tensors(in_dir, i32={"in/tokenType": [i % NTT for i in range(n)]})
    enc_dir = tmp_path / f"enc_in_{tag}"
    enc_dir.mkdir()
    _append_tensors(
        enc_dir,
        f32={
            "e/coorsNm": small(n * 37 * 3), "e/atomMask": ones(n * 37),
            "e/chainIid": [0.0] * n, "e/bondCounts": [0.0] * (n * 37 * 4), "e/emit": ones(n),
        },
        i32={
            "e/element": [i % NEL for i in range(n * 37)],
            "e/charge": [i % NCH for i in range(n * 37)],
        },
    )
    ep = "w/autoencoder.encoder"
    _append_tensors(
        w_dir,
        f32={
            f"{ep}.transition_c_1.swish_linear.0.weight": small(4 * C * C),
            f"{ep}.transition_c_1.linear_out.weight": small(C * 2 * C),
            f"{ep}.transition_c_2.swish_linear.0.weight": small(4 * C * C),
            f"{ep}.transition_c_2.linear_out.weight": small(C * 2 * C),
            f"{ep}.init_repr_factory.feat_creators.0.embedding.weight": small(NTT * TTDIM),
            f"{ep}.init_repr_factory.feat_creators.1.element_embedding.weight": small(NEL * ELDIM),
            f"{ep}.init_repr_factory.feat_creators.1.charge_embedding.weight": small(NCH * CHDIM),
            f"{ep}.init_repr_factory.linear_out.weight": small(D * fdim),
            f"{ep}.transformer_layers.0.mhba.adaln.norm_cond.weight": ones(C),
            f"{ep}.transformer_layers.0.mhba.adaln.to_gamma.0.weight": small(D * C),
            f"{ep}.transformer_layers.0.mhba.adaln.to_gamma.0.bias": small(D),
            f"{ep}.transformer_layers.0.mhba.adaln.to_beta.weight": small(D * C),
            f"{ep}.transformer_layers.0.transition.adaln.norm_cond.weight": ones(C),
            f"{ep}.transformer_layers.0.transition.adaln.to_gamma.0.weight": small(D * C),
            f"{ep}.transformer_layers.0.transition.adaln.to_gamma.0.bias": small(D),
            f"{ep}.transformer_layers.0.transition.adaln.to_beta.weight": small(D * C),
            f"{ep}.transformer_layers.0.mhba.scale_output.to_adaln_zero_gamma.0.weight": small(D * C),
            f"{ep}.transformer_layers.0.mhba.scale_output.to_adaln_zero_gamma.0.bias": small(D),
            f"{ep}.transformer_layers.0.transition.scale_output.to_adaln_zero_gamma.0.weight": small(D * C),
            f"{ep}.transformer_layers.0.transition.scale_output.to_adaln_zero_gamma.0.bias": small(D),
            f"{ep}.transformer_layers.0.mhba.mha.node_norm.weight": ones(D),
            f"{ep}.transformer_layers.0.mhba.mha.node_norm.bias": [0.0] * D,
            f"{ep}.transformer_layers.0.mhba.mha.to_qkv.weight": small(3 * D * D),
            f"{ep}.transformer_layers.0.mhba.mha.to_g.weight": small(D * D),
            f"{ep}.transformer_layers.0.mhba.mha.to_out_node.weight": small(D * D),
            f"{ep}.transformer_layers.0.transition.transition.swish_linear.0.weight": small(4 * D * D),
            f"{ep}.transformer_layers.0.transition.transition.linear_out.weight": small(D * 2 * D),
            f"{ep}.latent_decoder_mean_n_log_scale.0.weight": ones(D),
            f"{ep}.latent_decoder_mean_n_log_scale.0.bias": [0.0] * D,
            f"{ep}.latent_decoder_mean_n_log_scale.1.weight": small(2 * LAT * D),
        },
    )
    r = subprocess.run(
        [str(exe), str(in_dir), f"--weights={w_dir}", f"--encoder={enc_dir}", "--f32"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    if expect_err is not None:
        assert r.returncode != 0, "expected encoder elDim overlap failure"
        assert expect_err in r.stderr.lower(), r.stderr[-400:]
    else:
        assert r.returncode == 0, f"encoder with non-last el/ch block failed: {r.stderr[-400:]}"


def _build_synthetic_decoder_case(
    base_dir: Path,
    *,
    meta_extra: dict[str, float] | None = None,
    dec_pair_len: int | None = None,
    dec_pair_vals: list[float] | None = None,
    attn_mask: list[float] | None = None,
    lin_out_cols: int | None = None,
    include_to_bias: bool = True,
    omit_to_bias_layers: set[int] | None = None,
    include_pair_update: bool = False,
    include_tt_creator: bool = True,
    tt_creator_slot: int = 2,
    seq_creator_slot: int = 3,
    ntt: int = 9,
    nres: int = 12,
    ttdim: int = 12,
    seqdim: int = 10,
    lin_out_col_perm: list[int] | None = None,
    token_type_vals: list[int] | None = None,
    dec_seq_vals: list[int] | None = None,
    nlayers: int = 1,
) -> tuple[Path, Path]:
    n, D, H, P, C, LAT, NRES, NTT, TTDIM, SEQDIM, PF, TRI = 6, 64, 2, 32, 32, 8, nres, ntt, ttdim, seqdim, 8, 16
    fdim = 3 + LAT + (TTDIM if include_tt_creator else 0) + SEQDIM
    ones = lambda k: [1.0] * k
    small = lambda k: [0.03 * ((i % 7) - 3) + 0.01 for i in range(k)]

    meta: dict[str, float] = {
        "meta/nTokenTypes": NTT, "meta/nResidueTypes": NRES,
        "meta/decLayers": nlayers, "meta/decTokenDim": D, "meta/decHeads": H,
        "meta/decPairDim": P, "meta/decCondDim": C, "meta/decNormType": 0,
        "meta/decUseAttnPairBias": 1, "meta/decPairFeatDim": PF,
        "meta/decTriMultC": TRI, "meta/decUseTriMult": 1, "meta/decPairWrite": 1,
        "meta/decFeatDim": fdim,
    }
    if meta_extra:
        meta.update(meta_extra)
    pair_len = n * n * PF if dec_pair_len is None else dec_pair_len
    pair_data = dec_pair_vals if dec_pair_vals is not None else small(pair_len)
    in_dir, w_dir = _build_synthetic_rfd4p(
        base_dir, n=n, D=D, H=H, P=0, nlayers=1, norm_type=0, opt_heads=False,
        meta_overrides=meta,
        in_overrides={
            "in/caNm": small(n * 3), "in/zLatent": small(n * LAT),
            "in/attnMask": attn_mask if attn_mask is not None else ones(n),
            "in/decPair": pair_data,
        },
    )
    _append_tensors(
        in_dir,
        i32={
            "in/tokenType": token_type_vals if token_type_vals is not None else [i % NTT for i in range(n)],
            "in/decSeq": dec_seq_vals if dec_seq_vals is not None else [i % NRES for i in range(n)],
        },
    )
    dp = "w/autoencoder.decoder"
    cols = fdim if lin_out_cols is None else lin_out_cols
    lin_out_w = small(D * cols)
    if lin_out_col_perm is not None:
        assert len(lin_out_col_perm) == cols
        lin_out_w = [lin_out_w[r * cols + src_c] for r in range(D) for src_c in lin_out_col_perm]
    dwt: dict[str, list[float]] = {
        f"{dp}.transition_c_1.swish_linear.0.weight": small(4 * C * C),
        f"{dp}.transition_c_1.linear_out.weight": small(C * 2 * C),
        f"{dp}.transition_c_2.swish_linear.0.weight": small(4 * C * C),
        f"{dp}.transition_c_2.linear_out.weight": small(C * 2 * C),
        f"{dp}.pair_rep_factory.linear_out.weight": small(P * PF),
        f"{dp}.pair_rep_factory.ln_out.weight": ones(P),
        f"{dp}.init_repr_factory.feat_creators.{seq_creator_slot}.embedding.weight": small(NRES * SEQDIM),
        f"{dp}.init_repr_factory.linear_out.weight": lin_out_w,
        f"{dp}.logit_linear.0.weight": ones(D), f"{dp}.logit_linear.0.bias": small(D),
        f"{dp}.logit_linear.1.weight": small(NRES * D),
        f"{dp}.struct_linear.0.weight": ones(D), f"{dp}.struct_linear.0.bias": small(D),
        f"{dp}.struct_linear.1.weight": small(111 * D),
        f"{dp}.atom_presence_linear.0.weight": ones(D), f"{dp}.atom_presence_linear.0.bias": small(D),
        f"{dp}.atom_presence_linear.1.weight": small(37 * D),
    }
    if include_tt_creator:
        dwt[f"{dp}.init_repr_factory.feat_creators.{tt_creator_slot}.embedding.weight"] = small(NTT * TTDIM)
    for i in range(nlayers):
        tp = f"{dp}.transformer_layers.{i}"
        dwt.update({
            f"{tp}.mhba.adaln.norm_cond.weight": ones(C),
            f"{tp}.mhba.adaln.to_gamma.0.weight": small(D * C),
            f"{tp}.mhba.adaln.to_gamma.0.bias": small(D),
            f"{tp}.mhba.adaln.to_beta.weight": small(D * C),
            f"{tp}.transition.adaln.norm_cond.weight": ones(C),
            f"{tp}.transition.adaln.to_gamma.0.weight": small(D * C),
            f"{tp}.transition.adaln.to_gamma.0.bias": small(D),
            f"{tp}.transition.adaln.to_beta.weight": small(D * C),
            f"{tp}.mhba.scale_output.to_adaln_zero_gamma.0.weight": small(D * C),
            f"{tp}.mhba.scale_output.to_adaln_zero_gamma.0.bias": small(D),
            f"{tp}.transition.scale_output.to_adaln_zero_gamma.0.weight": small(D * C),
            f"{tp}.transition.scale_output.to_adaln_zero_gamma.0.bias": small(D),
            f"{tp}.mhba.mha.node_norm.weight": ones(D),
            f"{tp}.mhba.mha.to_qkv.weight": small(3 * D * D),
            f"{tp}.mhba.mha.to_g.weight": small(D * D),
            f"{tp}.mhba.mha.to_out_node.weight": small(D * D),
            f"{tp}.mhba.mha.pair_norm.weight": ones(P),
            f"{tp}.transition.transition.swish_linear.0.weight": small(4 * D * D),
            f"{tp}.transition.transition.linear_out.weight": small(D * 2 * D),
        })
        if include_to_bias and (not omit_to_bias_layers or i not in omit_to_bias_layers):
            dwt[f"{tp}.mhba.mha.to_bias.weight"] = small(H * P)
        if include_pair_update and i == 0:
            pp = f"{dp}.pair_update_layers.{i}"
            dwt.update({
                f"{pp}.layer_norm_in.weight": ones(D),
                f"{pp}.linear_x.weight": small(2 * P * D),
                f"{pp}.transition_out.layer_norm.weight": ones(P),
                f"{pp}.transition_out.linear_1.weight": small(2 * P * P),
                f"{pp}.transition_out.linear_2.weight": small(P * 2 * P),
            })
            for tm in ("tri_mult_out", "tri_mult_in"):
                dwt.update({
                    f"{pp}.{tm}.layer_norm_in.weight": ones(P),
                    f"{pp}.{tm}.linear_a_p.weight": small(TRI * P),
                    f"{pp}.{tm}.linear_a_g.weight": small(TRI * P),
                    f"{pp}.{tm}.linear_b_p.weight": small(TRI * P),
                    f"{pp}.{tm}.linear_b_g.weight": small(TRI * P),
                    f"{pp}.{tm}.linear_g.weight": small(P * P),
                    f"{pp}.{tm}.layer_norm_out.weight": ones(TRI),
                    f"{pp}.{tm}.linear_z.weight": small(P * TRI),
                })
    _append_tensors(w_dir, f32=dwt)
    return in_dir, w_dir


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
@pytest.mark.parametrize(
    ("case", "kwargs", "expect_err"),
    [
        ("stale_dec_feat_dim", {"meta_extra": {"meta/decFeatDim": 23}}, None),
        ("mismatched_linear_out", {"lin_out_cols": 23}, "feature width mismatch"),
        ("missing_pair_bias_weights", {"include_to_bias": False}, "pair track enabled"),
        ("truncated_dec_pair", {"dec_pair_len": 16}, "pair features length"),
    ],
)
def test_gpu_rfd4p_decoder_fdim_and_pair_guards(
    case: str, kwargs: dict[str, object], expect_err: str | None, tmp_path: Path
) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")
    in_dir, w_dir = _build_synthetic_decoder_case(tmp_path / case, **kwargs)  # type: ignore[arg-type]
    out_dir = tmp_path / f"dump_{case}"
    r = subprocess.run(
        [str(exe), str(in_dir), f"--weights={w_dir}", "--f32", f"--dump-sample={out_dir}"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    if expect_err is not None:
        assert r.returncode != 0, f"{case} unexpectedly succeeded"
        assert expect_err in r.stderr.lower(), f"{case} stderr: {r.stderr[-400:]}"
    else:
        assert r.returncode == 0, f"{case} failed: {r.stderr[-400:]}"
        vals = _read_f32(out_dir / "dlogits.f32")
        assert vals and all(math.isfinite(v) for v in vals) and max(abs(v) for v in vals) > 1e-6


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_decoder_pair_update_config_honored(tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")
    dumps: dict[str, list[float]] = {}
    for tag, meta_extra in (
        ("tri1_sum", {"meta/decUseTriMult": 1, "meta/decPairWrite": 1}),
        ("tri0_sum", {"meta/decUseTriMult": 0, "meta/decPairWrite": 1}),
        ("tri1_had", {"meta/decUseTriMult": 1, "meta/decPairWrite": 0}),
    ):
        in_dir, w_dir = _build_synthetic_decoder_case(
            tmp_path / tag, meta_extra=meta_extra, include_pair_update=True, nlayers=2,
        )
        out_dir = tmp_path / f"dump_{tag}"
        r = subprocess.run(
            [str(exe), str(in_dir), f"--weights={w_dir}", "--f32", f"--dump-sample={out_dir}"],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"{tag} failed: {r.stderr[-400:]}"
        dumps[tag] = _read_f32(out_dir / "dlogits.f32")
        assert all(math.isfinite(v) for v in dumps[tag])
    assert _rel_rms(dumps["tri1_sum"], dumps["tri0_sum"]) > 1e-6, "AE useTriMult had no effect"
    assert _rel_rms(dumps["tri1_sum"], dumps["tri1_had"]) > 1e-6, "AE pairWrite had no effect"


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
@pytest.mark.parametrize("case", ["abs_coors_legacy_vs_bundle", "truncated_cond_rem", "sparse_truncated_cond_rem1", "oob_cond_seq"])
def test_gpu_rfd4p_generate_abs_coors_and_bounds(case: str, tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    n, D, H, C, LAT, F, NRES, NTT, TTDIM = 4, 32, 2, 16, 8, 16, 16, 7, 12
    steps = 2
    fdim = 3 + LAT + TTDIM
    ones = lambda k: [1.0] * k
    zeros = lambda k: [0.0] * k
    small = lambda k: [0.02 * ((i % 7) - 3) + 0.005 for i in range(k)]

    in_dir, w_dir = _build_synthetic_rfd4p(
        tmp_path / case, n=n, D=D, H=H, P=0, nlayers=1, norm_type=1, opt_heads=True,
        meta_overrides={
            "meta/nTokenTypes": NTT, "meta/nResidueTypes": NRES, "meta/seqReadoutClasses": NRES,
            "meta/decLayers": 1, "meta/decTokenDim": D, "meta/decHeads": H,
            "meta/decPairDim": 0, "meta/decCondDim": C, "meta/decNormType": 1,
            "meta/decFeatDim": fdim,
            "meta/recycleCondDim": 2 if case in ("truncated_cond_rem", "sparse_truncated_cond_rem1") else 1,
        },
        in_overrides={"in/attnMask": ones(n)},
    )
    _append_tensors(in_dir, i32={"in/tokenType": [0] * n})
    dp = "w/autoencoder.decoder"
    # Zero struct_linear weights so decoder emits 0.0 for all atoms:
    # absCoors=0 -> non-CA atom = 0 + CA*10 (matches CA); absCoors=1 -> non-CA atom = 0.0!
    _append_tensors(
        w_dir,
        f32={
            f"{dp}.transition_c_1.swish_linear.0.weight": small(4 * C * C),
            f"{dp}.transition_c_1.linear_out.weight": small(C * 2 * C),
            f"{dp}.transition_c_2.swish_linear.0.weight": small(4 * C * C),
            f"{dp}.transition_c_2.linear_out.weight": small(C * 2 * C),
            f"{dp}.init_repr_factory.feat_creators.2.embedding.weight": small(NTT * TTDIM),
            f"{dp}.init_repr_factory.linear_out.weight": small(D * fdim),
            f"{dp}.transformer_layers.0.mhba.adaln.norm_cond.weight": ones(C),
            f"{dp}.transformer_layers.0.mhba.adaln.to_gamma.0.weight": small(D * C),
            f"{dp}.transformer_layers.0.mhba.adaln.to_gamma.0.bias": small(D),
            f"{dp}.transformer_layers.0.mhba.adaln.to_beta.weight": small(D * C),
            f"{dp}.transformer_layers.0.transition.adaln.norm_cond.weight": ones(C),
            f"{dp}.transformer_layers.0.transition.adaln.to_gamma.0.weight": small(D * C),
            f"{dp}.transformer_layers.0.transition.adaln.to_gamma.0.bias": small(D),
            f"{dp}.transformer_layers.0.transition.adaln.to_beta.weight": small(D * C),
            f"{dp}.transformer_layers.0.mhba.scale_output.to_adaln_zero_gamma.0.weight": small(D * C),
            f"{dp}.transformer_layers.0.mhba.scale_output.to_adaln_zero_gamma.0.bias": small(D),
            f"{dp}.transformer_layers.0.transition.scale_output.to_adaln_zero_gamma.0.weight": small(D * C),
            f"{dp}.transformer_layers.0.transition.scale_output.to_adaln_zero_gamma.0.bias": small(D),
            f"{dp}.transformer_layers.0.mhba.mha.node_norm.weight": ones(D),
            f"{dp}.transformer_layers.0.mhba.mha.node_norm.bias": zeros(D),
            f"{dp}.transformer_layers.0.mhba.mha.to_qkv.weight": small(3 * D * D),
            f"{dp}.transformer_layers.0.mhba.mha.to_g.weight": small(D * D),
            f"{dp}.transformer_layers.0.mhba.mha.to_out_node.weight": small(D * D),
            f"{dp}.transformer_layers.0.transition.transition.swish_linear.0.weight": small(4 * D * D),
            f"{dp}.transformer_layers.0.transition.transition.linear_out.weight": small(D * 2 * D),
            f"{dp}.logit_linear.0.weight": ones(D), f"{dp}.logit_linear.0.bias": zeros(D),
            f"{dp}.logit_linear.1.weight": small(NRES * D),
            f"{dp}.struct_linear.0.weight": ones(D), f"{dp}.struct_linear.0.bias": zeros(D),
            f"{dp}.struct_linear.1.weight": zeros(111 * D),
            f"{dp}.atom_presence_linear.0.weight": ones(D), f"{dp}.atom_presence_linear.0.bias": zeros(D),
            f"{dp}.atom_presence_linear.1.weight": zeros(37 * D),
            f"{dp}.atom_presence_linear.1.bias": ones(37),
        },
    )

    gen_dir = tmp_path / f"gen_{case}"
    gen_dir.mkdir()
    allowed = [1] * (NTT * NRES)
    legal = [1] * (NRES * 37)
    cond_seq = [NRES] + [0] * (n - 1) if case == "oob_cond_seq" else [1] * n
    gen_f32: dict[str, list[float]] = {
        "g/emitBb": ones(n), "g/emitLl": ones(n),
        "g/cond": small(steps * n * F), "g/cond1": small(steps * n * F),
        # Non-zero initial noise so CA != (0, 0, 0).
        "g/noise": [0.5 + 0.1 * (i % 5) for i in range(512)],
    }
    if case == "truncated_cond_rem":
        gen_f32["g/condRem0"] = small(n * F)  # only 1 step instead of 2!
    elif case == "sparse_truncated_cond_rem1":
        gen_f32["g/condRem1"] = small(n * F)  # condRem0 absent, condRem1 truncated!
    _append_tensors(
        gen_dir,
        f32=gen_f32,
        i32={
            "g/depths": [1] * steps,
            "g/stochastic": [1] * (2 * steps),
            "g/coordCond": [0] * n,
            "g/moleculeIid": [0] * n,
            "g/condSeq": cond_seq,
            "g/coordGroup": [-1] * (n * 37),
            "g/allowedTypes": allowed,
            "g/atom37Legal": legal,
            "g/chainOf": [0] * n,
            "g/isInsertion": [0] * n,
            "g/crdSource": [-1] * (n * 37),
        },
        meta={
            "meta/steps": steps, "meta/centeringScale": 1.0,
            "meta/nCrd": 0, "meta/crdOff": -1,
        },
    )
    atom_names = ["N", "CA", "C", "CB", "O"] + [f"A{k}" for k in range(5, 37)]
    res_names = ["ALA"] * NRES
    (gen_dir / "names.txt").write_text(" ".join(atom_names) + "\n" + " ".join(res_names) + "\n", encoding="utf-8")

    if case in ("truncated_cond_rem", "sparse_truncated_cond_rem1", "oob_cond_seq"):
        r = subprocess.run(
            [str(exe), str(in_dir), f"--weights={w_dir}", f"--generate={gen_dir}", "--f32",
             f"--out={tmp_path / 'bad.pdb'}"],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode != 0, f"{case} unexpectedly succeeded"
        want = (
            "condrem0" if case == "truncated_cond_rem"
            else ("condrem1" if case == "sparse_truncated_cond_rem1" else "condseq")
        )
        assert want in r.stderr.lower(), f"{case} stderr: {r.stderr[-400:]}"
        return

    # Legacy configless export (no meta/absCoors, no config.json): absCoors must default to 0 (CA-relative).
    pdb_legacy = tmp_path / "legacy.pdb"
    r0 = subprocess.run(
        [str(exe), str(in_dir), f"--weights={w_dir}", f"--generate={gen_dir}", "--f32", f"--out={pdb_legacy}"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r0.returncode == 0, f"legacy generate failed: {r0.stderr[-400:]}"

    # Bundle with config.json omitting abs_coors: absCoors must default to stock 1 (absolute).
    wt: dict[str, list[float]] = {}
    raw_bin = (w_dir / "model.bin").read_bytes()
    for line in (w_dir / "model.idx").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts[0] == "t":
            off, ln = int(parts[2]), int(parts[3])
            wt[parts[1]] = list(array.array("f", raw_bin[off * 4 : (off + ln) * 4]))
    blob_dir = tmp_path / "blob_abs"
    blob_dir.mkdir()
    _write_zst_blob(blob_dir / "rfd4p.f32.bin.zst", wt)
    (blob_dir / "config.json").write_text(json.dumps({
        "nn": {
            "nlayers": 1, "token_dim": D, "nheads": H, "pair_repr_dim": 0, "dim_cond": 32,
            "update_pair_repr": False, "use_tri_mult": False, "use_qkln": True, "norm_type": "layer_norm",
            "sequence_readout": {"num_classes": NRES}, "latent_z_dim": LAT,
        },
        "autoencoder_config": {
            "nn_ae": {
                "latent_z_dim": LAT, "n_residue_types": NRES, "n_token_types": NTT,
                "decoder": {
                    "nlayers": 1, "token_dim": D, "nheads": H, "pair_repr_dim": 0, "dim_cond": C,
                    "norm_type": "layer_norm",
                },
            }
        },
    }), encoding="utf-8")
    pdb_bundle = tmp_path / "bundle.pdb"
    r1 = subprocess.run(
        [str(exe), str(in_dir), f"--int8={blob_dir}", f"--generate={gen_dir}", "--f32", f"--out={pdb_bundle}"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r1.returncode == 0, f"bundle generate failed: {r1.stderr[-400:]}"

    def _first_n_and_ca(pdb_path: Path) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        atoms: dict[str, tuple[float, float, float]] = {}
        for line in pdb_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("ATOM"):
                aname = line[12:16].strip()
                if aname not in atoms:
                    atoms[aname] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        return atoms["N"], atoms["CA"]

    n_leg, ca_leg = _first_n_and_ca(pdb_legacy)
    n_bun, ca_bun = _first_n_and_ca(pdb_bundle)
    assert max(abs(c) for c in ca_leg) > 1.0
    # Legacy absCoors=0: N = 0 + CA -> matches CA.
    assert all(abs(a - b) < 1e-2 for a, b in zip(n_leg, ca_leg)), (n_leg, ca_leg)
    # Bundle absCoors=1: N = 0.0 -> at origin, distinct from CA.
    assert max(abs(c) for c in n_bun) < 1e-2 and max(abs(c) for c in ca_bun) > 1.0, (n_bun, ca_bun)


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_ae_pair_mask_excludes_context_tokens(tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    n, PF, NRES = 6, 8, 12
    attn_mask = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    base_pair = [0.03 * ((i % 7) - 3) + 0.01 for i in range(n * n * PF)]
    pert_pair = list(base_pair)
    for i in range(n):
        for j in range(n):
            if i >= 4 or j >= 4:
                off = (i * n + j) * PF
                for k in range(PF):
                    pert_pair[off + k] += 25.0

    outs: dict[str, list[float]] = {}
    for tag, pv in (("base", base_pair), ("pert", pert_pair)):
        in_dir, w_dir = _build_synthetic_decoder_case(
            tmp_path / tag, attn_mask=attn_mask, dec_pair_vals=pv,
            include_pair_update=True, nlayers=2,
        )
        out_dir = tmp_path / f"dump_{tag}"
        r = subprocess.run(
            [str(exe), str(in_dir), f"--weights={w_dir}", "--f32", f"--dump-sample={out_dir}"],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"{tag} failed: {r.stderr[-400:]}"
        outs[tag] = _read_f32(out_dir / "dlogits.f32")

    live_diff = max(abs(a - b) for a, b in zip(outs["base"][: 4 * NRES], outs["pert"][: 4 * NRES]))
    assert live_diff == 0.0, f"context tokens excluded from attnMask perturbed live logits by {live_diff}"


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
@pytest.mark.parametrize("split_mode", ["slash_weight", "dot_weight"])
def test_gpu_rfd4p_bundle_encoder_eldim_record_layouts(split_mode: str, tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    # Use non-default elDim=10 with element+charge BEFORE atom37_coords and omit element_emb_dim
    # from config.json; loadBlob must extract shape[1]=10 for BOTH record split layouts.
    n, D, H, C, LAT, TTDIM, ELDIM, CHDIM, NEL, NCH, NTT = 4, 32, 2, 16, 8, 32, 10, 16, 120, 11, 7
    off_elch = TTDIM
    off_abs = off_elch + 37 * (ELDIM + CHDIM)
    fdim = off_abs + 148
    ones = lambda k: [1.0] * k
    small = lambda k: [0.02 * ((i % 7) - 3) + 0.005 for i in range(k)]

    in_dir, w_dir = _build_synthetic_rfd4p(
        tmp_path / split_mode, n=n, D=D, H=H, P=0, nlayers=1, norm_type=1, opt_heads=False,
        meta_overrides={
            "meta/nTokenTypes": NTT, "meta/encLayers": 1, "meta/encTokenDim": D,
            "meta/encHeads": H, "meta/encPairDim": 0, "meta/encCondDim": C,
            "meta/encFeatDim": fdim, "meta/encTtDim": TTDIM, "meta/encChargeDim": CHDIM,
            "meta/encOffAbs": off_abs, "meta/encOffRel": -1, "meta/encOffChain": -1,
            "meta/encOffBonds": -1, "meta/encOffElCh": off_elch,
            "meta/encTtCreator": 0, "meta/encElChCreator": 1,
        },
        in_overrides={"in/attnMask": ones(n)},
    )
    _append_tensors(in_dir, i32={"in/tokenType": [i % NTT for i in range(n)]})
    enc_dir = tmp_path / f"enc_{split_mode}"
    enc_dir.mkdir()
    _append_tensors(
        enc_dir,
        f32={
            "e/coorsNm": small(n * 37 * 3), "e/atomMask": ones(n * 37),
            "e/chainIid": [0.0] * n, "e/bondCounts": [0.0] * (n * 37 * 4), "e/emit": ones(n),
        },
        i32={"e/element": [i % NEL for i in range(n * 37)], "e/charge": [i % NCH for i in range(n * 37)]},
    )
    wt: dict[str, list[float]] = {}
    raw_bin = (w_dir / "model.bin").read_bytes()
    for line in (w_dir / "model.idx").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts[0] == "t":
            off, ln = int(parts[2]), int(parts[3])
            wt[parts[1]] = list(array.array("f", raw_bin[off * 4 : (off + ln) * 4]))
    ep = "w/autoencoder.encoder"
    el_key = f"{ep}.init_repr_factory.feat_creators.1.element_embedding.weight"
    wt.update({
        f"{ep}.transition_c_1.swish_linear.0.weight": small(4 * C * C),
        f"{ep}.transition_c_1.linear_out.weight": small(C * 2 * C),
        f"{ep}.transition_c_2.swish_linear.0.weight": small(4 * C * C),
        f"{ep}.transition_c_2.linear_out.weight": small(C * 2 * C),
        f"{ep}.init_repr_factory.feat_creators.0.embedding.weight": small(NTT * TTDIM),
        el_key: small(NEL * ELDIM),
        f"{ep}.init_repr_factory.feat_creators.1.charge_embedding.weight": small(NCH * CHDIM),
        f"{ep}.init_repr_factory.linear_out.weight": small(D * fdim),
        f"{ep}.transformer_layers.0.mhba.adaln.norm_cond.weight": ones(C),
        f"{ep}.transformer_layers.0.mhba.adaln.to_gamma.0.weight": small(D * C),
        f"{ep}.transformer_layers.0.mhba.adaln.to_gamma.0.bias": small(D),
        f"{ep}.transformer_layers.0.mhba.adaln.to_beta.weight": small(D * C),
        f"{ep}.transformer_layers.0.transition.adaln.norm_cond.weight": ones(C),
        f"{ep}.transformer_layers.0.transition.adaln.to_gamma.0.weight": small(D * C),
        f"{ep}.transformer_layers.0.transition.adaln.to_gamma.0.bias": small(D),
        f"{ep}.transformer_layers.0.transition.adaln.to_beta.weight": small(D * C),
        f"{ep}.transformer_layers.0.mhba.scale_output.to_adaln_zero_gamma.0.weight": small(D * C),
        f"{ep}.transformer_layers.0.mhba.scale_output.to_adaln_zero_gamma.0.bias": small(D),
        f"{ep}.transformer_layers.0.transition.scale_output.to_adaln_zero_gamma.0.weight": small(D * C),
        f"{ep}.transformer_layers.0.transition.scale_output.to_adaln_zero_gamma.0.bias": small(D),
        f"{ep}.transformer_layers.0.mhba.mha.node_norm.weight": ones(D),
        f"{ep}.transformer_layers.0.mhba.mha.node_norm.bias": [0.0] * D,
        f"{ep}.transformer_layers.0.mhba.mha.to_qkv.weight": small(3 * D * D),
        f"{ep}.transformer_layers.0.mhba.mha.to_g.weight": small(D * D),
        f"{ep}.transformer_layers.0.mhba.mha.to_out_node.weight": small(D * D),
        f"{ep}.transformer_layers.0.transition.transition.swish_linear.0.weight": small(4 * D * D),
        f"{ep}.transformer_layers.0.transition.transition.linear_out.weight": small(D * 2 * D),
        f"{ep}.latent_decoder_mean_n_log_scale.0.weight": ones(D),
        f"{ep}.latent_decoder_mean_n_log_scale.0.bias": [0.0] * D,
        f"{ep}.latent_decoder_mean_n_log_scale.1.weight": small(2 * LAT * D),
    })
    split_ov = (
        {el_key: ("autoencoder.encoder.init_repr_factory.feat_creators.1.element_embedding", "weight")}
        if split_mode == "slash_weight"
        else {el_key: ("autoencoder.encoder.init_repr_factory.feat_creators.1", "element_embedding.weight")}
    )
    blob_dir = tmp_path / f"blob_{split_mode}"
    blob_dir.mkdir()
    _write_zst_blob(
        blob_dir / "rfd4p.f32.bin.zst", wt, shapes={el_key: (NEL, ELDIM)}, split_override=split_ov,
    )
    (blob_dir / "config.json").write_text(json.dumps({
        "nn": {
            "nlayers": 1, "token_dim": D, "nheads": H, "pair_repr_dim": 0, "dim_cond": 32,
            "update_pair_repr": False, "use_tri_mult": False, "use_qkln": True,
            "norm_type": "layer_norm", "latent_z_dim": LAT,
        },
        "autoencoder_config": {
            "nn_ae": {
                "latent_z_dim": LAT, "n_residue_types": 16, "n_token_types": NTT,
                "decoder": {"nlayers": 1, "token_dim": D, "nheads": H, "pair_repr_dim": 0, "dim_cond": C},
                "encoder": {
                    "nlayers": 1, "token_dim": D, "nheads": H, "pair_repr_dim": 0, "dim_cond": C,
                    "norm_type": "layer_norm",
                },
            }
        },
    }), encoding="utf-8")
    r = subprocess.run(
        [str(exe), str(in_dir), f"--int8={blob_dir}", f"--encoder={enc_dir}", "--f32"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, f"{split_mode} failed: {r.stderr[-400:]}"


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_decoder_creator_role_matching(tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    # [CA, latent, conditioned residue] with 12x10 table in slot 2 and NO token_type creator.
    base_tt = [0, 1, 2, 3, 4, 5]
    pert_tt = [8, 7, 6, 5, 4, 3]
    base_seq = [1, 2, 3, 4, 5, 6]
    pert_seq = [11, 10, 9, 8, 7, 6]

    outs: dict[str, list[float]] = {}
    for tag, tt_v, sq_v, extra_meta in (
        ("configless_base", base_tt, base_seq, None),
        ("configless_pert_tt", pert_tt, base_seq, None),
        ("configless_pert_seq", base_tt, pert_seq, None),
        ("explicit_meta", base_tt, base_seq, {"meta/decTtCreator": -1, "meta/decSeqCreator": 2}),
    ):
        in_dir, w_dir = _build_synthetic_decoder_case(
            tmp_path / tag,
            include_tt_creator=False,
            seq_creator_slot=2,
            token_type_vals=tt_v,
            dec_seq_vals=sq_v,
            meta_extra=extra_meta,
        )
        out_dir = tmp_path / f"dump_{tag}"
        r = subprocess.run(
            [str(exe), str(in_dir), f"--weights={w_dir}", "--f32", f"--dump-sample={out_dir}"],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"{tag} failed: {r.stderr[-400:]}"
        outs[tag] = _read_f32(out_dir / "dlogits.f32")
        assert all(math.isfinite(v) for v in outs[tag])

    assert outs["configless_base"] == outs["explicit_meta"]
    assert outs["configless_base"] == outs["configless_pert_tt"], "token_type should not affect seq-only decoder"
    assert _rel_rms(outs["configless_base"], outs["configless_pert_seq"]) > 1e-4, "cond_residue_type had no effect"


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_ae_missing_later_layer_to_bias_fails_fast(tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")
    in_dir, w_dir = _build_synthetic_decoder_case(
        tmp_path / "miss_l1_bias", nlayers=2, omit_to_bias_layers={1},
    )
    r = subprocess.run(
        [str(exe), str(in_dir), f"--weights={w_dir}", "--f32"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode != 0, "expected fail-fast when layer 1 omits to_bias.weight"
    assert "to_bias.weight" in r.stderr.lower() and "layer 1" in r.stderr.lower(), r.stderr[-400:]


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_ae_omitted_tri_mult_c_inferred_from_weights(tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    in_dir, w_dir = _build_synthetic_decoder_case(
        tmp_path / "infer_tri", include_pair_update=True, nlayers=2,
    )
    wt: dict[str, list[float]] = {}
    raw_bin = (w_dir / "model.bin").read_bytes()
    for line in (w_dir / "model.idx").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts[0] == "t":
            off, ln = int(parts[2]), int(parts[3])
            wt[parts[1]] = list(array.array("f", raw_bin[off * 4 : (off + ln) * 4]))
    blob_dir = tmp_path / "blob_infer_tri"
    blob_dir.mkdir()
    _write_zst_blob(blob_dir / "rfd4p.f32.bin.zst", wt)
    (blob_dir / "config.json").write_text(json.dumps({
        "nn": {
            "nlayers": 1, "token_dim": 64, "nheads": 2, "pair_repr_dim": 0, "dim_cond": 32,
            "update_pair_repr": False, "use_tri_mult": False, "use_qkln": True,
            "norm_type": "rmsnorm", "latent_z_dim": 8,
        },
        "autoencoder_config": {
            "nn_ae": {
                "latent_z_dim": 8, "n_residue_types": 12, "n_token_types": 9,
                "decoder": {
                    # Omit tri_mult_c deliberately; weights have TRI=16, P=32 (not default 256).
                    "nlayers": 2, "token_dim": 64, "nheads": 2, "pair_repr_dim": 32,
                    "dim_cond": 32, "norm_type": "rmsnorm", "use_attn_pair_bias": True,
                    "use_tri_mult": True, "pair_write": "sum",
                },
            }
        },
    }), encoding="utf-8")
    out_dir = tmp_path / "dump_infer_tri"
    r = subprocess.run(
        [str(exe), str(in_dir), f"--int8={blob_dir}", "--f32", f"--dump-sample={out_dir}"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, f"omitted AE tri_mult_c inference failed: {r.stderr[-400:]}"
    vals = _read_f32(out_dir / "dlogits.f32")
    assert vals and all(math.isfinite(v) for v in vals) and max(abs(v) for v in vals) > 1e-6


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_sparse_malformed_in_cond_rem_fails_fast(tmp_path: Path) -> None:
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")
    in_dir, w_dir = _build_synthetic_rfd4p(
        tmp_path / "sparse_rem1", n=8, D=64, H=2, P=64,
        meta_overrides={"meta/recycleCondDim": 3, "meta/nRecycle": 3},
        in_overrides={"in/condRem1": [0.1, 0.2, 0.3, 0.4]},  # condRem0 absent, condRem1 truncated!
    )
    r = subprocess.run(
        [str(exe), str(in_dir), f"--weights={w_dir}", "--f32"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode != 0, "expected fail-fast on truncated in/condRem1 even when in/condRem0 is absent"
    assert "in/condrem1" in r.stderr.lower(), r.stderr[-400:]


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_decoder_dynamic_ca_and_latent_offsets(tmp_path: Path) -> None:
    """Moving token_type before ca_coors_nm with matching linear_out column permutation preserves logits."""
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    # Canonical column order: ca [0..3), latent [3..11), token_type [11..23), cond_residue_type [23..33).
    ref_in, ref_w = _build_synthetic_decoder_case(tmp_path / "canon")
    ref_out = tmp_path / "dump_canon"
    r = subprocess.run(
        [str(exe), str(ref_in), f"--weights={ref_w}", "--f32", f"--dump-sample={ref_out}"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, f"canonical decoder failed: {r.stderr[-400:]}"
    ref_logits = _read_f32(ref_out / "dlogits.f32")
    assert ref_logits and all(math.isfinite(v) for v in ref_logits)

    # Permuted order: token_type [0..12), ca [12..15), latent [15..23), cond_residue_type [23..33).
    perm = list(range(11, 23)) + list(range(0, 3)) + list(range(3, 11)) + list(range(23, 33))

    # 1) Explicit meta/dec*Off overrides.
    off_in, off_w = _build_synthetic_decoder_case(
        tmp_path / "explicit_off",
        tt_creator_slot=0,
        seq_creator_slot=3,
        lin_out_col_perm=perm,
        meta_extra={
            "meta/decCaOff": 12,
            "meta/decLatOff": 15,
            "meta/decTtOff": 0,
            "meta/decSeqOff": 23,
        },
    )
    off_out = tmp_path / "dump_explicit_off"
    r = subprocess.run(
        [str(exe), str(off_in), f"--weights={off_w}", "--f32", f"--dump-sample={off_out}"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, f"explicit-offset decoder failed: {r.stderr[-400:]}"
    off_logits = _read_f32(off_out / "dlogits.f32")
    max_d = max(abs(a - b) for a, b in zip(ref_logits, off_logits))
    assert max_d < 1e-5, f"explicit-offset decoder drifted from canonical: max|d|={max_d}"

    # 2) Configless slot order (feat_creators.0=token_type, feat_creators.3=cond_residue_type).
    slot_in, slot_w = _build_synthetic_decoder_case(
        tmp_path / "slot_order",
        tt_creator_slot=0,
        seq_creator_slot=3,
        lin_out_col_perm=perm,
    )
    slot_out = tmp_path / "dump_slot_order"
    r = subprocess.run(
        [str(exe), str(slot_in), f"--weights={slot_w}", "--f32", f"--dump-sample={slot_out}"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, f"slot-order decoder failed: {r.stderr[-400:]}"
    slot_logits = _read_f32(slot_out / "dlogits.f32")
    max_d = max(abs(a - b) for a, b in zip(ref_logits, slot_logits))
    assert max_d < 1e-5, f"slot-order decoder drifted from canonical: max|d|={max_d}"

    # 3) Bundle config.json decoder.feats_seq = ["token_type", "ca_coors_nm", "local_latents", "cond_residue_type"].
    wt: dict[str, list[float]] = {}
    raw_bin = (slot_w / "model.bin").read_bytes()
    for line in (slot_w / "model.idx").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts[0] == "t":
            off, ln = int(parts[2]), int(parts[3])
            wt[parts[1]] = list(array.array("f", raw_bin[off * 4 : (off + ln) * 4]))
    blob_dir = tmp_path / "blob_feats_seq"
    blob_dir.mkdir()
    _write_zst_blob(blob_dir / "rfd4p.f32.bin.zst", wt)
    (blob_dir / "config.json").write_text(json.dumps({
        "nn": {
            "nlayers": 1, "token_dim": 64, "nheads": 2, "pair_repr_dim": 0, "dim_cond": 32,
            "update_pair_repr": False, "use_tri_mult": False, "use_qkln": True,
            "norm_type": "rmsnorm", "latent_z_dim": 8,
        },
        "autoencoder_config": {
            "nn_ae": {
                "latent_z_dim": 8, "n_residue_types": 12, "n_token_types": 9,
                "decoder": {
                    "nlayers": 1, "token_dim": 64, "nheads": 2, "pair_repr_dim": 32,
                    "dim_cond": 32, "norm_type": "rmsnorm", "use_attn_pair_bias": True,
                    "use_tri_mult": True, "tri_mult_c": 16, "pair_write": "sum",
                    "feats_seq": ["token_type", "ca_coors_nm", "local_latents", "cond_residue_type"],
                },
            }
        },
    }), encoding="utf-8")
    cfg_out = tmp_path / "dump_feats_seq"
    r = subprocess.run(
        [str(exe), str(slot_in), f"--int8={blob_dir}", "--f32", f"--dump-sample={cfg_out}"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, f"feats_seq bundle decoder failed: {r.stderr[-400:]}"
    cfg_logits = _read_f32(cfg_out / "dlogits.f32")
    max_d = max(abs(a - b) for a, b in zip(ref_logits, cfg_logits))
    assert max_d < 1e-5, f"feats_seq bundle decoder drifted from canonical: max|d|={max_d}"


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_decoder_ambiguous_two_creators_and_partial_lock(tmp_path: Path) -> None:
    """Two unnamed creator tables matching both assignments fail fast; locking either role disambiguates."""
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    # ntt=6, nres=8, ttdim=8 (len=48), seqdim=6 (len=48): both (a=tt,b=seq) and (a=seq,b=tt) sum to remDim=14.
    amb_in, amb_w = _build_synthetic_decoder_case(
        tmp_path / "ambig_two", ntt=6, nres=8, ttdim=8, seqdim=6,
    )
    r = subprocess.run(
        [str(exe), str(amb_in), f"--weights={amb_w}", "--f32"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode != 0, "expected fail-fast on ambiguous two unnamed decoder creator tables"
    assert "ambiguous" in r.stderr.lower(), r.stderr[-400:]

    # Providing ONLY meta/decSeqCreator (or ONLY meta/decTtCreator) locks that role and infers the other.
    outs: dict[str, list[float]] = {}
    for tag, extra in (
        ("both", {"meta/decTtCreator": 2, "meta/decSeqCreator": 3}),
        ("only_seq", {"meta/decSeqCreator": 3}),
        ("only_tt", {"meta/decTtCreator": 2}),
    ):
        in_dir, w_dir = _build_synthetic_decoder_case(
            tmp_path / f"partial_{tag}", ntt=6, nres=8, ttdim=8, seqdim=6, meta_extra=extra,
        )
        out_dir = tmp_path / f"dump_partial_{tag}"
        r = subprocess.run(
            [str(exe), str(in_dir), f"--weights={w_dir}", "--f32", f"--dump-sample={out_dir}"],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"{tag} failed: {r.stderr[-400:]}"
        outs[tag] = _read_f32(out_dir / "dlogits.f32")
        assert all(math.isfinite(v) for v in outs[tag])

    assert outs["only_seq"] == outs["both"], "locking only meta/decSeqCreator did not infer token_type creator"
    assert outs["only_tt"] == outs["both"], "locking only meta/decTtCreator did not infer seq creator"


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_decoder_partial_offsets_respect_slot_order_and_reject_ambiguity(tmp_path: Path) -> None:
    """Partial meta/dec*Off resolves remaining blocks in exact creator slot order and rejects ambiguity/conflicts."""
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    # Canonical column order: ca [0..3), latent [3..11), token_type [11..23), seq [23..33).
    ref_in, ref_w = _build_synthetic_decoder_case(tmp_path / "canon")
    ref_out = tmp_path / "dump_canon"
    r = subprocess.run(
        [str(exe), str(ref_in), f"--weights={ref_w}", "--f32", f"--dump-sample={ref_out}"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, f"canonical decoder failed: {r.stderr[-400:]}"
    ref_logits = _read_f32(ref_out / "dlogits.f32")

    # Target order: [latent:8 (0..8), token_type:12 (8..20), CA:3 (20..23), seq:10 (23..33)]
    # with ttSlot=1, seqSlot=3, and ONLY meta/decCaOff=20 supplied (no meta/decLatOff).
    perm = list(range(3, 11)) + list(range(11, 23)) + list(range(0, 3)) + list(range(23, 33))
    outs: dict[str, list[float]] = {}
    for tag, extra in (
        ("partial_ca_only", {"meta/decCaOff": 20}),
        ("ca_and_lat", {"meta/decCaOff": 20, "meta/decLatOff": 0}),
    ):
        in_dir, w_dir = _build_synthetic_decoder_case(
            tmp_path / tag,
            tt_creator_slot=1,
            seq_creator_slot=3,
            lin_out_col_perm=perm,
            meta_extra=extra,
        )
        out_dir = tmp_path / f"dump_{tag}"
        r = subprocess.run(
            [str(exe), str(in_dir), f"--weights={w_dir}", "--f32", f"--dump-sample={out_dir}"],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"{tag} failed: {r.stderr[-400:]}"
        outs[tag] = _read_f32(out_dir / "dlogits.f32")
        max_d = max(abs(a - b) for a, b in zip(ref_logits, outs[tag]))
        assert max_d < 1e-5, f"{tag} drifted from canonical: max|d|={max_d}"
    assert outs["partial_ca_only"] == outs["ca_and_lat"]

    # Partial offset conflicting with creator slot order (ttSlot=1 cannot start at offset 0).
    bad_conflict_in, bad_conflict_w = _build_synthetic_decoder_case(
        tmp_path / "conflict_off",
        tt_creator_slot=1,
        seq_creator_slot=3,
        meta_extra={"meta/decTtOff": 0},
    )
    r = subprocess.run(
        [str(exe), str(bad_conflict_in), f"--weights={bad_conflict_w}", "--f32"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode != 0, "expected fail-fast on partial offset conflicting with creator slot order"
    assert "conflict" in r.stderr.lower(), r.stderr[-400:]

    # Partial offset leaving remaining blocks ambiguous (ttSlot=2, seqSlot=3, only seqOff=23 leaves ca vs lat free).
    bad_amb_in, bad_amb_w = _build_synthetic_decoder_case(
        tmp_path / "ambig_off",
        tt_creator_slot=2,
        seq_creator_slot=3,
        meta_extra={"meta/decSeqOff": 23},
    )
    r = subprocess.run(
        [str(exe), str(bad_amb_in), f"--weights={bad_amb_w}", "--f32"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode != 0, "expected fail-fast on ambiguous partial decoder feature offsets"
    assert "ambiguous" in r.stderr.lower(), r.stderr[-400:]

    # Sparse slot indices (ttSlot=0, seqSlot=4 with 4 active blocks): slot 0 MUST stay at position 0.
    # [tt:12 (0..12), latent:8 (12..20), CA:3 (20..23), seq:10 (23..33)] with only meta/decCaOff=20 succeeds.
    sparse_perm = list(range(11, 23)) + list(range(3, 11)) + list(range(0, 3)) + list(range(23, 33))
    sp_in, sp_w = _build_synthetic_decoder_case(
        tmp_path / "sparse_ok",
        tt_creator_slot=0,
        seq_creator_slot=4,
        lin_out_col_perm=sparse_perm,
        meta_extra={"meta/decCaOff": 20},
    )
    sp_out = tmp_path / "dump_sparse_ok"
    r = subprocess.run(
        [str(exe), str(sp_in), f"--weights={sp_w}", "--f32", f"--dump-sample={sp_out}"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, f"sparse slot partial offset failed: {r.stderr[-400:]}"
    sp_logits = _read_f32(sp_out / "dlogits.f32")
    max_d = max(abs(a - b) for a, b in zip(ref_logits, sp_logits))
    assert max_d < 1e-5, f"sparse slot layout drifted from canonical: max|d|={max_d}"

    # Sparse slot conflict: ttSlot=0 cannot accept caOff=0, latOff=3 (partial OR full explicit offsets).
    for tag, bad_meta in (
        ("sparse_conflict", {"meta/decCaOff": 0, "meta/decLatOff": 3}),
        ("sparse_conflict_all4", {"meta/decCaOff": 0, "meta/decLatOff": 3, "meta/decTtOff": 11, "meta/decSeqOff": 23}),
    ):
        sp_bad_in, sp_bad_w = _build_synthetic_decoder_case(
            tmp_path / tag,
            tt_creator_slot=0,
            seq_creator_slot=4,
            meta_extra=bad_meta,
        )
        r = subprocess.run(
            [str(exe), str(sp_bad_in), f"--weights={sp_bad_w}", "--f32"],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode != 0, f"{tag}: expected fail-fast when sparse ttSlot=0 conflicts with {bad_meta}"
        assert "conflict" in r.stderr.lower(), r.stderr[-400:]


@pytest.mark.skipif(not GPU_ENABLED, reason="set COLABFOLD_GPU_TESTS=1 for GPU verification")
def test_gpu_rfd4p_decoder_joint_creator_offset_disambiguation_and_meta_validation(tmp_path: Path) -> None:
    """Two ambiguous creator tables disambiguate via meta/dec*Off, and invalid float/negative meta fails fast."""
    exe = ROOT / "cf-rfd4p"
    if not exe.exists():
        pytest.skip("cf-rfd4p not built")

    # Two 48-element unnamed tables at slots 1 & 3, ntt=6 (ttDim=8), nres=8 (seqDim=6), latent=8, fdim=25.
    # Canonical order: ca [0..3), lat [3..11), tt [11..19), seq [19..25).
    # Target order: lat [0..8), tt [8..16), ca [16..19), seq [19..25) -> uniquely forces slot 1 = tt.
    perm = list(range(3, 11)) + list(range(11, 19)) + list(range(0, 3)) + list(range(19, 25))
    outs: dict[str, list[float]] = {}
    for tag, extra in (
        ("explicit_roles", {"meta/decTtCreator": 1, "meta/decSeqCreator": 3, "meta/decTtOff": 8}),
        ("joint_offset_only", {"meta/decTtOff": 8}),
    ):
        in_dir, w_dir = _build_synthetic_decoder_case(
            tmp_path / tag,
            tt_creator_slot=1,
            seq_creator_slot=3,
            ntt=6,
            nres=8,
            ttdim=8,
            seqdim=6,
            lin_out_col_perm=perm,
            meta_extra=extra,
        )
        out_dir = tmp_path / f"dump_{tag}"
        r = subprocess.run(
            [str(exe), str(in_dir), f"--weights={w_dir}", "--f32", f"--dump-sample={out_dir}"],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode == 0, f"{tag} failed: {r.stderr[-400:]}"
        outs[tag] = _read_f32(out_dir / "dlogits.f32")
        assert all(math.isfinite(v) for v in outs[tag])
    assert max(abs(a - b) for a, b in zip(outs["explicit_roles"], outs["joint_offset_only"])) < 1e-5

    # Joint offset solver still rejects conflicting (ttOff=5) and truly ambiguous (ttOff=17) offsets.
    for tag, tt_off, needle in (("joint_conflict", 5, "conflict"), ("joint_ambig", 17, "ambiguous")):
        bad_in, bad_w = _build_synthetic_decoder_case(
            tmp_path / tag,
            tt_creator_slot=1,
            seq_creator_slot=3,
            ntt=6,
            nres=8,
            ttdim=8,
            seqdim=6,
            meta_extra={"meta/decTtOff": tt_off},
        )
        r = subprocess.run(
            [str(exe), str(bad_in), f"--weights={bad_w}", "--f32"],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode != 0, f"{tag}: expected fail-fast"
        assert needle in r.stderr.lower(), r.stderr[-400:]

    # Reject fractional and negative (below -1 sentinel) meta/dec*Off and meta/dec*Creator values.
    for tag, key, bad_val in (
        ("frac_ca_off", "meta/decCaOff", 20.5),
        ("neg2_ca_off", "meta/decCaOff", -2),
        ("frac_tt_creator", "meta/decTtCreator", 1.5),
        ("neg2_tt_creator", "meta/decTtCreator", -2),
    ):
        bad_in, bad_w = _build_synthetic_decoder_case(
            tmp_path / tag,
            meta_extra={key: bad_val},
        )
        r = subprocess.run(
            [str(exe), str(bad_in), f"--weights={bad_w}", "--f32"],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert r.returncode != 0, f"{tag}: expected fail-fast for {key}={bad_val}"
        assert key.lower() in r.stderr.lower(), r.stderr[-400:]
