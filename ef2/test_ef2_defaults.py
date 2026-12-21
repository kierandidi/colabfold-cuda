"""Regression tests for cf-ef2 default trunk pass policy (CUDA & Metal)."""
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
IS_METAL = (HERE / "main.mm").is_file()
INC_DIR = HERE if IS_METAL else HERE / "src"
DRIVER = HERE / ("main.mm" if IS_METAL else "src/ef2.cu")
RUN_POLICY_H = INC_DIR / "run_policy.h"
CHECK_INFERENCE_PY = HERE / "check_inference.py"


def test_ef2_normal_fold_defaults_match_biohub_and_synthyra_tiers():
    """Released Parcae models default to 21 trunk passes; experimental !parcae models default to 4."""
    src = DRIVER.read_text()
    assert 'M.has("meta/loops") ? (int)M.meta("meta/loops") + 1 : 4' not in src, (
        f"{DRIVER.name} still falls back directly to meta/loops + 1 instead of resolveTrunkPasses()"
    )
    assert "resolveTrunkPasses(" in src, f"{DRIVER.name} must delegate trunk pass selection to resolveTrunkPasses()"
    assert RUN_POLICY_H.is_file(), f"{RUN_POLICY_H} must define resolveTrunkPasses()"

    cpp = r'''
#include "run_policy.h"
#include <cassert>
#include <iostream>
int main() {
  using namespace ef2_policy;
  static_assert(RUN_DEFAULT_PASSES == 21);
  // Released Biohub (parcae=true) normal folds default to Biohub's 21 passes even with meta/loops = 3.
  assert(resolveTrunkPasses(/*requested=*/0, /*oracle=*/false, /*warm=*/false, /*hasMetaLoops=*/true, /*metaLoops=*/3, /*parcae=*/true) == 21);
  assert(resolveTrunkPasses(0, false, false, false, 0, true) == 21);
  // Default parcae argument preserves released-model (21 pass) policy.
  assert(resolveTrunkPasses(0, false, false, true, 3) == 21);
  // Experimental Synthyra (!parcae) normal folds keep checkpoint meta/loops + 1 (4 passes).
  assert(resolveTrunkPasses(0, false, false, true, 3, false) == 4);
  assert(resolveTrunkPasses(0, false, false, false, 0, false) == 4);
  // Explicit --passes=N always wins on both tiers and oracle checks.
  assert(resolveTrunkPasses(4, false, false, true, 3, true) == 4);
  assert(resolveTrunkPasses(8, false, false, true, 3, false) == 8);
  assert(resolveTrunkPasses(10, true, false, true, 3, true) == 10);
  // Oracle checks preserve the bundle's meta/loops + 1 (or 4) seam count when --passes is unset.
  assert(resolveTrunkPasses(0, true, false, true, 3, true) == 4);
  assert(resolveTrunkPasses(0, true, false, true, 20, true) == 21);
  assert(resolveTrunkPasses(0, true, false, true, 1, true) == 2);
  assert(resolveTrunkPasses(0, true, false, false, 0, true) == 4);
  // Warm-up folds stay bounded (2 passes) regardless of tier or explicit passes.
  assert(resolveTrunkPasses(0, false, true, true, 3, true) == 2);
  assert(resolveTrunkPasses(21, false, true, true, 3, true) == 2);
  assert(resolveTrunkPasses(0, false, true, true, 3, false) == 2);
  std::cout << "ef2 run_policy tests passed\n";
}
'''
    with tempfile.TemporaryDirectory() as tmp:
        src_cpp = Path(tmp) / "test_run_policy.cpp"
        bin_path = Path(tmp) / "test_run_policy"
        src_cpp.write_text(cpp)
        subprocess.run(
            ["c++", "-std=c++17", "-O2", "-I", str(INC_DIR), str(src_cpp), "-o", str(bin_path)],
            check=True,
        )
        out = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
        assert "ef2 run_policy tests passed" in out.stdout


def test_ef2_serve_and_defaults_flag_preserve_override_semantics():
    """Explicit --passes=N in cold or served mode stays honored; --defaults stays accepted."""
    src = DRIVER.read_text()
    assert re.search(r'!strcmp\((?:argv\[i\]|a), "--defaults"\)', src)
    assert 'else if (f == "--defaults")' in src
    assert 'else if (!f.compare(0, 9, "--passes="))' in src


def test_check_inference_no_stale_lm_dropout_refusal():
    """check_inference.py must not assert that --lm-dropout=0 errors on ef2-fast-600m."""
    chk = CHECK_INFERENCE_PY.read_text()
    assert 'error="released model"' not in chk
    assert '"--lm-dropout=0"' in chk
    assert '"--lm-dropout=0.3"' in chk


if __name__ == "__main__":
    test_ef2_normal_fold_defaults_match_biohub_and_synthyra_tiers()
    test_ef2_serve_and_defaults_flag_preserve_override_semantics()
    test_check_inference_no_stale_lm_dropout_refusal()
    print(f"OK: {DRIVER.relative_to(HERE.parent)}")
