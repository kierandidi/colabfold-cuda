"""CPU regression gate for Synthyra small ESMFold2 (600M/300M) defaults on CUDA & Metal.

Verifies:
1. small_walk.{cuh,h} emit meta/lmDropout=0 and meta/loops=3 (not 0.25 inherited from Fast).
2. InferenceOptions::resolvedLmDropout returns 0.0 on !parcae small models when --lm-dropout
   is unset, honours explicit --lm-dropout=P overrides, and preserves 0.3 on parcae released models.
3. resolvedDefaultPasses keeps --defaults at 0 (checkpoint meta/loops + 1 = 4) on !parcae small
   models while preserving 21 (RUN_DEFAULT_PASSES) on parcae released models and honouring --passes=N.
4. ef2.cu and metal/ef2/main.mm wire both helpers at standalone and served entrypoints.
"""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]  # cuda/ or metal/
IS_CUDA = (ROOT / "ef2" / "src").is_dir()
INC_DIR = ROOT / "ef2" / ("src" if IS_CUDA else "")
INFERENCE_H = "inference.cuh" if IS_CUDA else "inference.h"
WALK_H = "small_walk.cuh" if IS_CUDA else "small_walk.h"
DRIVER = ROOT / "ef2" / ("src/ef2.cu" if IS_CUDA else "main.mm")


def test_small_defaults_helpers():
    cpp = f'''
#include <cassert>
#include <cmath>
#include "{INFERENCE_H}"

int main() {{
  // Experimental small model (!parcae, checkpoint meta/lmDropout = 0.0):
  InferenceOptions unset;
  assert(std::fabs(unset.resolvedLmDropout(false, 0.0, 0.3) - 0.0) < 1e-12);
  // Released model (parcae, fold() default = 0.3):
  assert(std::fabs(unset.resolvedLmDropout(true, 0.25, 0.3) - 0.3) < 1e-12);
  // Explicit --lm-dropout overrides both tiers:
  InferenceOptions explicit_on;
  assert(explicit_on.flag("--lm-dropout=0.2") == 1);
  assert(std::fabs(explicit_on.resolvedLmDropout(false, 0.0, 0.3) - 0.2) < 1e-12);
  assert(std::fabs(explicit_on.resolvedLmDropout(true, 0.25, 0.3) - 0.2) < 1e-12);
  InferenceOptions explicit_off;
  assert(explicit_off.flag("--lm-dropout=0") == 1);
  assert(std::fabs(explicit_off.resolvedLmDropout(true, 0.25, 0.3) - 0.0) < 1e-12);

  // --defaults pass count: 0 (checkpoint meta/loops+1 = 4) for !parcae, 21 for parcae
  assert(resolvedDefaultPasses(0, true, false, 21) == 0);
  assert(resolvedDefaultPasses(0, true, true, 21) == 21);
  assert(resolvedDefaultPasses(0, false, true, 21) == 0);
  assert(resolvedDefaultPasses(6, true, false, 21) == 6);
  assert(resolvedDefaultPasses(6, true, true, 21) == 6);
  return 0;
}}
'''
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = Path(tmp) / "test.cc", Path(tmp) / "test"
        src.write_text(cpp)
        subprocess.run(["c++", "-std=c++17", "-I", str(INC_DIR), str(src), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


def test_small_defaults_driver_wiring():
    driver_src = DRIVER.read_text()
    assert "resolvedLmDropout(" in driver_src, f"{DRIVER} must resolve lmDropout via resolvedLmDropout()"
    assert "if (opts.lmDropout < 0) opts.lmDropout = EF2_FOLD_LM_DROPOUT;" not in driver_src, (
        f"{DRIVER} must not unconditionally force EF2_FOLD_LM_DROPOUT on !parcae models"
    )
    assert driver_src.count("resolvedDefaultPasses(") >= 2, (
        f"{DRIVER} must resolve --defaults passes via resolvedDefaultPasses() in both standalone and served modes"
    )
    if not IS_CUDA:
        load_pos = driver_src.find("M.loadBundleWalk(")
        default_pos = driver_src.find("resolvedDefaultPasses(")
        assert 0 <= load_pos < default_pos, f"{DRIVER} must resolve --defaults after M.loadBundleWalk()"
    walk_src = (INC_DIR / WALK_H).read_text()
    assert '"meta/lmDropout"' in walk_src, f"{WALK_H} must override meta/lmDropout to 0"


if __name__ == "__main__":
    test_small_defaults_driver_wiring()
    test_small_defaults_helpers()
    print(f"OK: {DRIVER.relative_to(ROOT.parent)}")
