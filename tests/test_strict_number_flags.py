"""Verify strict integer flag parsing (--steps, --passes, --inputs-window, --recycles) across cf-af3, cf-bioemu2, cf-ef2.

Malformed or out-of-range values must exit 1 with an explicit diagnostic before loading weights or touching disk.

    python3 tests/test_strict_number_flags.py
"""
from pathlib import Path
import subprocess


def check_rejected(binary: Path, base_args: list[str], flag: str, bad_values: tuple[str, ...]):
    for val in bad_values:
        arg = f"{flag}={val}"
        r = subprocess.run([str(binary), *base_args, arg], capture_output=True, text=True, timeout=30)
        assert r.returncode == 1, f"{binary.name} {arg}: expected rc=1, got {r.returncode}\nstderr={r.stderr}"
        assert flag in r.stderr, f"{binary.name} {arg}: expected {flag!r} in stderr, got:\n{r.stderr}"


def main():
    root = Path(__file__).resolve().parents[1]
    common_bad = ("", " 5", "5 ", "+5", "-1", "0x10", "5x", "999999999999999")

    ef2 = root / "cf-ef2"
    if ef2.exists():
        check_rejected(ef2, ["nonexistent_input_dir"], "--steps", (*common_bad, "0", "100001"))
        check_rejected(ef2, ["nonexistent_input_dir"], "--passes", (*common_bad, "0", "1001"))
        check_rejected(ef2, ["nonexistent_input_dir"], "--inputs-window", (*common_bad, "1", "100001"))

    bioemu2 = root / "cf-bioemu2"
    if bioemu2.exists():
        check_rejected(bioemu2, ["nonexistent_input_dir"], "--steps", (*common_bad, "0", "1", "100001"))
        check_rejected(bioemu2, ["nonexistent_input_dir"], "--passes", (*common_bad, "0", "1001"))

    af3 = root / "cf-af3"
    if af3.exists():
        check_rejected(af3, ["nonexistent_input_dir"], "--steps", (*common_bad, "0", "100001"))
        check_rejected(af3, ["nonexistent_input_dir"], "--recycles", (*common_bad, "1001"))

    print("strict_number_flags: ok")


if __name__ == "__main__":
    main()
