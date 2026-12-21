"""Check the inference flags after build.sh ef2. --full adds the 6B model, --gpus=2 the sharded fold."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from served import served, split, weights

BIN = str(ROOT / "cf-ef2")
SEQ = "GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE"
INPUT = f"--sequence={SEQ[:40]}:{SEQ[40:]}"
FLAGS = ["--steps=8", "--passes=2", "--seed=7"]
EXPORT = ["--distogram-logits", "--confidence-arrays"]


def run(work, *args, error=None):
    result = subprocess.run([BIN, *args], cwd=work, text=True, capture_output=True, timeout=240)
    if error:
        assert result.returncode and error in result.stderr, (args, result.stderr)
    elif result.returncode:
        raise RuntimeError(f"{args}: {result.stdout}\n{result.stderr}")


def arrays(work, gpus):
    (work / "plain").mkdir()
    args = [INPUT, *FLAGS, f"--gpus={gpus}"]
    run(work, *args, "--out=plain/export.cif")
    assert not list(work.rglob("*.npy"))
    frames = ["--frames=frames"] if gpus == 1 else []
    run(work, *args, *EXPORT, "--lm-mask-rate=0", "--lm-dropout=0", *frames, "--out=export.cif")
    for suffix in (".cif", "_confidences.json", "_summary_confidences.json"):
        assert (work / ("plain/export" + suffix)).read_bytes() == (work / ("export" + suffix)).read_bytes(), suffix
    run(work, *args, "--distogram-logits", "--lm-dropout=0.3", "--out=drop.cif")
    assert not np.array_equal(np.load(work / "drop_distogram_logits.npy"),
                              np.load(work / "export_distogram_logits.npy"))
    n = len(SEQ)
    conf = json.loads((work / "plain/export_confidences.json").read_text())
    summary = json.loads((work / "plain/export_summary_confidences.json").read_text())

    def load(name, shape):
        a = np.load(work / f"export_{name}.npy")
        assert a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all(), name
        return a

    np.testing.assert_allclose(load("plddt", (n,)) * 100, conf["token_plddts"], atol=0.0051)
    np.testing.assert_allclose(load("pae", (n, n)), conf["pae"], atol=0.0051)
    for key in ("ptm", "iptm"):
        np.testing.assert_allclose(load(key, ()), summary[key], atol=0.000051)
    pairs = load("pair_chains_iptm", (2, 2))
    assert np.all((pairs >= 0) & (pairs <= 1))
    assert not np.allclose(pairs, pairs.T)  # The JSON's symmetric interface scores would lose a direction here.
    # With two chains the best off-diagonal anchor gives the global ipTM.
    np.testing.assert_allclose(max(pairs[0, 1], pairs[1, 0]), load("iptm", ()), atol=1e-6)
    logits = load("distogram_logits", (n, n, 128))
    # cuBLAS can reduce in different orders on ranks with different numbers of rows.
    np.testing.assert_allclose(logits, logits.swapaxes(0, 1), rtol=1e-5, atol=1e-4)
    mass = np.exp(logits - logits.max(axis=-1, keepdims=True))
    contacts = mass[:, :, :15].sum(axis=-1) / mass.sum(axis=-1)  # 128 bins, centres below 8 A
    np.testing.assert_allclose(contacts, conf["contact_probs"], atol=0.0051)
    if frames:
        frame = np.fromfile(work / "frames/contacts-00-of-01.u8", np.uint8).reshape(n, n)
        np.testing.assert_allclose(frame / 255, contacts, atol=1 / 255)
    (work / "blocked_distogram_logits.npy").mkdir()
    run(work, *args, "--distogram-logits", "--out=blocked.cif", error="blocked_distogram_logits.npy")


def resident(work, model="ef2-fast-600m", inputs=(INPUT,), controls=()):
    trunk, tower = weights(model)
    server = [BIN, "-", f"--weights={trunk}", f"--esmc-weights={tower}", "--warm=96,800"]
    features, _ = split(inputs)
    feat = [str(ROOT / "cpp/featurise/ef2-featurise"), "{dir}", f"--weights={trunk}", *features]
    cases = []
    for name, extra in [("base", []), ("masked", ["--lm-mask-rate=0.5", *controls, *EXPORT])]:
        out = work / (name + ".pdb")
        run(work, f"--model={model}", *inputs, *FLAGS, *extra, f"--out={out}")
        cases.append((name, feat, FLAGS + extra, str(out)))
    assert (work / "base.pdb").read_bytes() != (work / "masked.pdb").read_bytes()
    problems = served("ef2", server, cases, str(work))
    assert not problems, problems
    files = work / "served-ef2"
    assert not list(files.glob("base-*.npy"))
    assert len(list(files.glob("masked-1_*.npy"))) == 6
    for path in files.glob("masked-1_*.npy"):
        np.testing.assert_array_equal(np.load(path), np.load(work / path.name.replace("masked-1_", "masked_")))


def batch(work):
    (work / "jobs").write_text(f"first.pdb {INPUT}\nsecond.pdb --sequence={SEQ}\n")
    run(work, "--batch=jobs", *FLAGS, "--confidence-arrays")
    for stem, chains in [("first", 2), ("second", 1)]:
        assert np.load(work / f"{stem}_pair_chains_iptm.npy").shape == (chains, chains)
        assert not (work / f"{stem}_distogram_logits.npy").exists()
    assert np.load(work / "second_iptm.npy") == 0
    np.testing.assert_allclose(np.load(work / "second_pair_chains_iptm.npy")[0, 0],
                               np.load(work / "second_ptm.npy"), atol=1e-6)


def full(work, gpus):
    msa = work / "query.a3m"
    msa.write_text(f">q\n{SEQ}\n>r\n{SEQ[::-1]}\n>s\n{SEQ[1:]}A\n")
    inputs = [f"--sequence={SEQ}", f"--a3m={msa}"]
    args = ["--model=ef2", *inputs, *FLAGS, f"--gpus={gpus}", "--distogram-logits"]
    for name, extra in [("default", []), ("explicit", ["--lm-dropout=0.3", "--msa-max-depth=1024",
                                                       "--msa-column-mask-rate=0.1"]),
                        ("depth", ["--msa-max-depth=2"]), ("columns", ["--msa-column-mask-rate=1"]),
                        ("dropout", ["--lm-dropout=0"]), ("mask", ["--lm-mask-rate=1"]),
                        ("drop_all", ["--lm-dropout=1"]), ("both", ["--lm-dropout=1", "--lm-mask-rate=1"])]:
        run(work, *args, *extra, f"--out={name}.pdb")
        data = np.load(work / f"{name}_distogram_logits.npy")
        assert data.shape == (len(SEQ), len(SEQ), 64) and np.isfinite(data).all()
        if name == "default":
            reference = data
        else:
            assert np.array_equal(reference, data) == (name == "explicit"), name
    # Dropping the entire LM pair makes the fold independent of the ESM-C mask.
    np.testing.assert_array_equal(np.load(work / "drop_all_distogram_logits.npy"), np.load(work / "both_distogram_logits.npy"))

    # 721 tokens cross the projection chunk boundary. On two GPUs one rank has two chunks, the other one.
    seq = (SEQ * 11)[:721]
    chains = f"{seq[:137]}:{seq[137:400]}:{seq[400:]}"
    run(work, "--model=ef2", f"--sequence={chains}", *FLAGS, *EXPORT, f"--gpus={gpus}", "--out=large.pdb")
    logits = np.load(work / "large_distogram_logits.npy", mmap_mode="r")
    assert logits.shape == (len(seq), len(seq), 64)
    contacts = np.asarray(json.loads((work / "large_confidences.json").read_text())["contact_probs"])
    for i in range(0, len(seq), 32):
        block = logits[i:i + 32]
        mass = np.exp(block - block.max(axis=-1, keepdims=True))
        np.testing.assert_allclose(mass[:, :, :19].sum(axis=-1) / mass.sum(axis=-1), contacts[i:i + 32], atol=0.0051)
    pairs = np.load(work / "large_pair_chains_iptm.npy")
    assert pairs.shape == (3, 3) and np.all((pairs > 0) & (pairs <= 1))
    resident(work, "ef2", inputs, ["--lm-dropout=0.2", "--msa-max-depth=2", "--msa-column-mask-rate=0.3"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--gpus", type=int, default=1)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for flag in ("--lm-mask-rate=nan", "--lm-dropout=-1", "--msa-column-mask-rate=1.1",
                     "--lm-mask-rate=0.1x", "--msa-max-depth=0", "--msa-max-depth=3.5", "--msa-max-depth=9999999999"):
            run(work, "-", flag, error=flag.split("=")[0] + " requires")
        run(work, INPUT, "--msa-max-depth=2", error="MSA encoder")
        arrays(work, args.gpus)
        resident(work)
        batch(work)
        if args.full:
            full(work, args.gpus)
    print("ESMFold2 inference checks passed")
