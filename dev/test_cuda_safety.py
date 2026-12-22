#!/usr/bin/env python3
"""CPU-runnable regression suite for CUDA kernel safety and parity fixes.

Runs without nvcc or a GPU:
  1. Compiles and executes dev/test_cuda_safety.cpp with g++ (-std=c++17 -O2 -Wall -Wextra -Werror).
  2. Verifies every .cu translation unit sees af3/src/common.cuh before any header using lfSatHalf*.
  3. Verifies source invariants for all 11 audit fixes, sm_75 safety, and CUDA 12.2/13 pragma bracing.
"""
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

MODIFIED_HEADERS = [
    "af2/src/evoformer.cuh",
    "af2/src/globalattn.cuh",
    "af2/src/ops.cuh",
    "af3/src/atom.cuh",
    "af3/src/common.cuh",
    "af3/src/diffusion.cuh",
    "af3/src/elementwise.cuh",
    "af3/src/flash.cuh",
    "af3/src/flash_tc5.cuh",
    "af3/src/pairtrack.cuh",
    "af3/src/structural.cuh",
    "af3/src/triblocked.cuh",
    "af3/src/trunk.cuh",
    "bioemu2/src/denoise_call.cuh",
    "bioemu2/src/layers.cuh",
    "bioemu2/src/net.cuh",
    "bioemu2/src/trunk.cuh",
    "ef2/src/diffusion.cuh",
    "ef2/src/msa.cuh",
    "plm/esm2.cuh",
    "plm/esmc.cuh",
    "rfd4p/src/ops.cuh",
    "rfd4p/src/pairbias.cuh",
]

INC_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)


def walk_includes(path: Path, seen=None, order=None):
    if seen is None:
        seen = set()
    if order is None:
        order = []
    path = path.resolve()
    if path in seen or not path.exists():
        return order
    seen.add(path)
    text = path.read_text(errors="ignore")
    for m in INC_RE.finditer(text):
        inc = (path.parent / m.group(1)).resolve()
        if inc.exists():
            walk_includes(inc, seen, order)
    order.append(path)
    return order


class TestCudaSafety(unittest.TestCase):
    def test_cpp_regression_suite(self):
        src = ROOT / "dev/test_cuda_safety.cpp"
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "test_cuda_safety"
            subprocess.run(
                ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
                check=True,
                capture_output=True,
                text=True,
            )
            res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            self.assertIn("ALL 10 C++ regression suites PASSED", res.stdout)

    def test_include_graph_common_before_sat_half_users(self):
        common = (ROOT / "af3/src/common.cuh").resolve()
        elem = (ROOT / "af3/src/elementwise.cuh").resolve()
        users = {(ROOT / rel).resolve() for rel in MODIFIED_HEADERS if "lfSatHalf" in (ROOT / rel).read_text()}
        checked = 0
        for cu in sorted(ROOT.rglob("*.cu")):
            if "cpp/" in str(cu.relative_to(ROOT)):
                continue
            order = walk_includes(cu)
            hit = [p for p in order if p in users and p != common]
            if not hit:
                continue
            checked += 1
            self.assertIn(common, order, f"{cu.relative_to(ROOT)} misses af3/src/common.cuh")
            cidx = order.index(common)
            for p in hit:
                if p == elem:
                    continue  # elementwise.cuh is included at the bottom of common.cuh after lfSatHalf*
                self.assertGreater(
                    order.index(p),
                    cidx,
                    f"{cu.relative_to(ROOT)} includes {p.relative_to(ROOT)} before af3/src/common.cuh",
                )
        self.assertGreater(checked, 0)

    def test_fix_source_invariants(self):
        def text(rel: str) -> str:
            return (ROOT / rel).read_text()

        # 1.1 & 1.2: OpenDDE structural.cuh
        st = text("af3/src/structural.cuh")
        self.assertIn("static LF_TLS std::set<std::string> moved;", st)
        self.assertIn("restored.insert(k);", st)
        self.assertIn("residueTokens ? nullptr : M.i(\"structural.parent\")", st)

        # 1.3 & 4.4: diffusion.cuh
        df = text("af3/src/diffusion.cuh")
        self.assertIn("addExtraBiasHalfK(half* out, const float* B, int heads, int n, int row0, int rows, int stride)", df)
        self.assertIn("B[(size_t)(row0 + i) * n + j] * LOG2E", df)
        self.assertIn("addExtraBiasHalf(sp.p[k], heads, n, tc.stride, row0, rowsB)", df)
        self.assertIn("FORGET_HOOKS.push_back([] { seen.clear(); });", df)
        self.assertIn("if (seenGen != SCRATCH_RELEASES)", df)

        # 2.1: BioEmu2 zInitTermsK
        self.assertIn("else if (k >= 2 && k <= 4)", text("bioemu2/src/trunk.cuh"))

        # 2.5: BioEmu2 64-bit indexing
        dc = text("bioemu2/src/denoise_call.cuh")
        self.assertIn("storeVec4<half>(xh, t,", dc)
        self.assertIn("if (RN <= UINT32_MAX)", dc)
        self.assertIn("void storeVec4(TY* dst, size_t c4,", text("bioemu2/src/net.cuh"))

        # 4.1: AF3 fillMsaRows empty MSA
        tr = text("af3/src/trunk.cuh")
        self.assertIn("*t.hostQuery = !chosen.empty() && chosen[0] == 0;", tr)
        self.assertIn("if (bytes) {", tr)

        # 4.2: AF3 addGridK 64-bit tr == true
        pt = text("af3/src/pairtrack.cuh")
        self.assertGreaterEqual(pt.count("if (total <= UINT32_MAX)"), 2)

        # 4.5: Attention NaN guards
        self.assertIn("Ls > 0.f ? A / Ls : 0.f", text("af2/src/globalattn.cuh"))
        ops2 = text("af2/src/ops.cuh")
        self.assertIn("sum > 0.f ? a / sum : 0.f", ops2)
        self.assertIn("L > 0.f ? A / L : 0.f", ops2)
        fl = text("af3/src/flash.cuh")
        self.assertIn("float c0 = (n0 > -INFINITY) ? exp2f(m0 - n0) : 0.f;", fl)
        self.assertIn("float inv0 = lsum0 > 0.f ? 1.f / lsum0 : 0.f", fl)
        tc5 = text("af3/src/flash_tc5.cuh")
        self.assertIn("const float ref = mx > -INFINITY ? mx - OFF : 0.f;", tc5)
        self.assertIn("const float inv = sumv > 0.f ? 1.f / sumv : 0.f;", tc5)

        # 4.6: AF2 biasFromProj*K lower + upper clamp
        evo = text("af2/src/evoformer.cuh")
        self.assertEqual(evo.count("fminf(fmaxf(v * LOG2E, -6e4f), 6e4f)"), 2)

        # 4.8: lfSatHalf* helper definition (sm_75 safe, no inline PTX) and fromF<T> F8 compatibility
        cm = text("af3/src/common.cuh")
        m = re.search(r"float lfSatHalfF\(float v\).*?half2 lfSatHalf2\(float lo, float hi\)\s*\{[^}]+\}", cm, re.S)
        self.assertIsNotNone(m)
        self.assertNotIn("asm(", m.group(0))
        self.assertIn("else if constexpr (std::is_same_v<T, half>) return lfSatHalf(v);", cm)
        self.assertIn("else return (T)v;", cm)

    def test_no_raw_unsaturating_fp16_in_patched_section_48_files(self):
        # Every dynamic float -> fp16 conversion in the patched Section 4.8 files should saturate
        # (constant literals like 0.f / 65504.f, explicit [-6e4f, 6e4f] clamps, and lfSatHalf* definitions excepted).
        raw_re = re.compile(r"\b(__float2half|__floats2half2_rn)\s*\(([^;]*)\)")
        allowed = (
            "lfSatHalfF(",
            "0.f",
            "65504.f",
            "fminf(fmaxf(",
            "__float2half(t0)",
            "__float2half(t1)",
            "__float2half(fmaxf(mx[",
            "exp2f(v.x)",        # softmax probability <= 1.0
            "1.f / (1.f + __expf(",  # sigmoid in [0, 1]
            "acc[0], acc[1]",    # mma1688hEmu hardware fp16 MMA emulation
        )
        check_files = [
            "af2/src/evoformer.cuh",
            "af2/src/globalattn.cuh",
            "af3/src/atom.cuh",
            "af3/src/common.cuh",
            "af3/src/diffusion.cuh",
            "af3/src/elementwise.cuh",
            "af3/src/flash.cuh",
            "af3/src/triblocked.cuh",
            "af3/src/trunk.cuh",
            "bioemu2/src/layers.cuh",
            "bioemu2/src/net.cuh",
            "ef2/src/diffusion.cuh",
            "ef2/src/msa.cuh",
            "plm/esm2.cuh",
            "plm/esmc.cuh",
            "rfd4p/src/ops.cuh",
            "rfd4p/src/pairbias.cuh",
        ]
        # Host-side small weight setup in rfd4p/src/pairbias.cuh (host std::vector<half>, not device kernel)
        # is outside device kernels; check device kernels and all modified sites.
        offenders = []
        for rel in check_files:
            lines = (ROOT / rel).read_text().splitlines()
            for lineno, line in enumerate(lines, 1):
                s = line.strip()
                if s.startswith("//") or "std::vector<half>" in line or "q[(size_t)" in line:
                    continue
                for m in raw_re.finditer(line):
                    args = m.group(2)
                    if any(tok in m.group(0) or tok in args for tok in allowed):
                        continue
                    offenders.append(f"{rel}:{lineno}: {s}")
        self.assertEqual(offenders, [], "Unexpected raw float->fp16 casts:\n" + "\n".join(offenders))

    def test_no_braceless_if_else_before_pragma_in_diff(self):
        # Guard against the CUDA 12.2 / CUDA 13 miscompile documented in CLAUDE.md.
        for rel in MODIFIED_HEADERS:
            lines = (ROOT / rel).read_text().splitlines()
            for i in range(1, len(lines)):
                if "#pragma" in lines[i]:
                    prev = re.sub(r"//.*", "", lines[i - 1]).rstrip()
                    if re.search(r"\b(if\s+constexpr|else)\b", prev) and not prev.endswith(("{", "}", ";")):
                        self.fail(f"Braceless if constexpr/else before pragma at {rel}:{i}: {lines[i - 1]}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
