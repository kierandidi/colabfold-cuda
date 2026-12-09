#!/usr/bin/env python3
"""MarinFold's gate, natively: every case through ./cf-mfold from the exported weights alone - no Python model, no
torch.

    python3 mfold/gate.py [--write] [--only=<case or arm>] [--weights=<dir>] [--tmp=<dir>]

Three arms:

  contacts    the four cases in data/cases.jsonl, each scored against its ConFind contacts with MarinFold's own
              metric (precision in the top L/5, L/2 and L over pairs |i - j| >= 6, both truths), and held to its
              recorded signature. A case must also clear a floor far below its baseline, so a port that loads but
              predicts noise fails even before a baseline exists.
  repeat      one case folded twice in two fresh processes: byte-identical scores. The port must not carry a seed,
              a clock or an address into its answer.
  refusals    inputs the port must refuse by name - a sequence too short to hold a pair, one past contacts-v1's
              2000-index ring, an unknown flag, a missing weights directory.

🔴 WHAT THIS DOES NOT DO: hold the port to MarinFold's Python. That is a separate check with torch installed -
`cf-mfold --probe=<ids>` writes lp1 and lp2 for an explicit prompt, which `marinfold`'s own backend reproduces
(measured: correlation 0.998 and 0.9994, the residual that path's bf16 probabilities). This gate is what a change
here must not move: the contacts this binary predicts for these four sequences.

🔴 A BASELINE IS ONE MACHINE'S (gate_baseline.py). Another card sums the attention in another order and settles a
place or two down the ranking, so a moved number on a different GPU is a question, not a failure.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import gate_baseline

BINARY = os.path.join(os.path.dirname(HERE), "cf-mfold")
CASES = os.path.join(HERE, "data", "cases.jsonl")
# a port that loads its weights and predicts noise scores about 0.1 here; every case is above 0.45 on both truths
FLOOR = 0.35
TOL = 0.02      # (the attention's order of summation moves a borderline pair between runs of different builds)


def cases():
    return [json.loads(line) for line in open(CASES)]


def run(seq, out, weights, extra=()):
    cmd = [BINARY, "--seq=" + seq, "--out=" + out, "--name=gate"]
    if weights:
        cmd.append("--weights=" + weights)
    cmd += list(extra)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=1800)


def precision(pairs, truth, L, cut):
    """MarinFold's: the fraction of the top `cut` predicted pairs that are contacts (pairs are 1-based)."""
    want = {(int(i), int(j)) for i, j in truth}
    top = pairs[:cut]
    return sum(1 for i, j in top if (i - 1, j - 1) in want) / max(1, len(top))


def contacts_arm(only, weights, tmp):
    rows, bad = {}, []
    for c in cases():
        if only and only not in ("contacts", c["case"]):
            continue
        out = os.path.join(tmp, c["case"])
        r = run(c["sequence"], out, weights)
        path = os.path.join(out, "contacts.json")
        if not os.path.exists(path):
            bad.append("%s: no contacts.json (%s)" % (c["case"], (r.stderr or r.stdout).strip()[-200:]))
            continue
        d = json.load(open(path))
        if d["n_residues"] != c["L"]:
            bad.append("%s: %d residues, not %d" % (c["case"], d["n_residues"], c["L"]))
            continue
        pairs = [tuple(p) for p in d["pairs"]]
        sig = {}
        for truth, name in ((c["contacts_full"], "full"), (c["contacts_native"], "native")):
            for cut, label in ((max(1, c["L"] // 5), "L5"), (max(1, c["L"] // 2), "L2"), (c["L"], "L")):
                sig["%s_%s" % (name, label)] = round(precision(pairs, truth, c["L"], cut), 4)
        rows[c["case"]] = sig
        if sig["full_L5"] < FLOOR:
            bad.append("%s: full P@L/5 %.3f is under the floor %.2f - the port is not predicting contacts"
                       % (c["case"], sig["full_L5"], FLOOR))
        print("  %-8s L=%3d  full %.3f / %.3f / %.3f   native %.3f / %.3f / %.3f"
              % (c["case"], c["L"], sig["full_L5"], sig["full_L2"], sig["full_L"],
                 sig["native_L5"], sig["native_L2"], sig["native_L"]))
    return rows, bad


def repeat_arm(only, weights, tmp):
    if only and only != "repeat":
        return []
    c = cases()[0]
    a, b = os.path.join(tmp, "rep-a"), os.path.join(tmp, "rep-b")
    run(c["sequence"], a, weights)
    run(c["sequence"], b, weights)
    try:
        x, y = open(os.path.join(a, "score.npy"), "rb").read(), open(os.path.join(b, "score.npy"), "rb").read()
    except OSError as e:
        return ["repeat: %s" % e]
    print("  %s folded twice: %s" % (c["case"], "identical" if x == y else "DIFFERENT"))
    return [] if x == y else ["repeat: two folds of %s differ" % c["case"]]


def refusals_arm(only, weights, tmp):
    if only and only != "refusals":
        return []
    seq = cases()[0]["sequence"]
    want = [("MKFLV", "too short", ["too short"]),
            ("A" * 2001, "past the ring", ["ring"]),
            (seq, "unknown flag", ["unknown flag"], ["--nonsense"]),
            (seq, "no weights", ["export them first"], [], "/nonexistent-weights")]
    bad = []
    for spec in want:
        s, label, expect = spec[0], spec[1], spec[2]
        extra = spec[3] if len(spec) > 3 else []
        w = spec[4] if len(spec) > 4 else weights
        r = run(s, os.path.join(tmp, "refuse"), w, extra)
        said = (r.stderr or "") + (r.stdout or "")
        ok = r.returncode != 0 and any(e in said for e in expect)
        print("  %-14s %s" % (label, "refused" if ok else "NOT REFUSED"))
        if not ok:
            bad.append("refusals: %s was not refused by name (exit %d)" % (label, r.returncode))
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true", help="re-record this machine's baseline")
    p.add_argument("--only", default="", help="one arm (contacts, repeat, refusals) or one case")
    p.add_argument("--weights", default="", help="the exported weights (default weights/mfold/ beside the binary)")
    p.add_argument("--tmp", default="/tmp/mfold-gate")
    a = p.parse_args()
    if not os.path.exists(BINARY):
        sys.exit("no %s: build it first with `bash build.sh mfold`" % BINARY)
    os.makedirs(a.tmp, exist_ok=True)
    path = gate_baseline.cuda_baseline(HERE, write=a.write)
    base = json.load(open(path)) if os.path.exists(path) else {}

    print("contacts")
    rows, bad = contacts_arm(a.only, a.weights, a.tmp)
    print("repeat")
    bad += repeat_arm(a.only, a.weights, a.tmp)
    print("refusals")
    bad += refusals_arm(a.only, a.weights, a.tmp)

    if a.write:
        base.update(rows)
        json.dump(base, open(path, "w"), indent=1, sort_keys=True)
        print("wrote %s" % path)
    else:
        for case, sig in rows.items():
            was = base.get(case)
            if not was:
                print("  (%s has no baseline: --write records it)" % case)
                continue
            for k, v in sig.items():
                if math.isnan(v) or abs(v - was.get(k, v)) > TOL:
                    bad.append("%s %s: %.4f, baseline %.4f" % (case, k, v, was.get(k, float("nan"))))
    if bad:
        print("\nFAILED")
        for b in bad:
            print("  " + b)
        sys.exit(1)
    print("\nok")


if __name__ == "__main__":
    main()
