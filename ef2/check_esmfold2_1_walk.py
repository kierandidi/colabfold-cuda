"""CPU regression gate: ESMFold2.1 / ESMFold2.1-Fast weight walk metadata parity.

biohub/ESMFold2.1 and biohub/ESMFold2.1-Fast ship with num_loops=20 (21 trunk
passes) and structure_head.inference_num_steps=68 in config.json. Aliasing them
to walk_esmfold2() / walk_esmfold2_fast() inherits ESMFold2.0's stale
meta/loops=3 and meta/samplerSteps=14.
"""
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
METAL = (HERE / "main.mm").is_file()
INC_DIR = HERE if METAL else HERE / "src"
WALK_HEADER = "small_walk.h" if METAL else "small_walk.cuh"
DRIVER_SRC = HERE / ("main.mm" if METAL else "src/ef2.cu")


def parse_walk(lines):
  meta = {}
  body = []
  for line in lines:
    parts = line.split()
    if parts[0] == "m" and parts[1].startswith("meta/"):
      meta[parts[1]] = parts[2]
    else:
      body.append(line)
  return meta, body


def verify_esmfold2_1_walk():
  driver = DRIVER_SRC.read_text()
  assert not re.search(
      r'base\s*==\s*"esmfold2"\s*\|\|\s*base\s*==\s*"esmfold2_1"', driver
  ), f"{DRIVER_SRC}: esmfold2_1 must not alias walk_esmfold2() (meta/loops=3)"
  assert not re.search(
      r'base\s*==\s*"esmfold2_fast"\s*\|\|\s*base\s*==\s*"esmfold2_1_fast"', driver
  ), f"{DRIVER_SRC}: esmfold2_1_fast must not alias walk_esmfold2_fast() (meta/loops=3)"
  assert "is_known_esmfold2_base(" in driver, f"{DRIVER_SRC}: expected is_known_esmfold2_base() guard"
  assert "walk_esmfold2_for_base(" in driver, f"{DRIVER_SRC}: expected walk_esmfold2_for_base() dispatch"

  cpp = f"""#include <cassert>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "walks.inc"
#include "{WALK_HEADER}"

static void dump(const char* tag, const std::vector<std::string>& lines) {{
  std::cout << "=== " << tag << " ===\\n";
  for (const auto& l : lines) std::cout << l << "\\n";
}}

int main() {{
  const std::map<std::string, std::vector<long long>> empty;
  assert(is_known_esmfold2_base("esmfold2"));
  assert(is_known_esmfold2_base("esmfold2_fast"));
  assert(is_known_esmfold2_base("esmfold2_1"));
  assert(is_known_esmfold2_base("esmfold2_1_fast"));
  assert(is_known_esmfold2_base("esmfold2_lm600m"));
  assert(is_known_esmfold2_base("esmfold2_lm300m"));
  assert(!is_known_esmfold2_base("unknown_model"));

  assert(walk_esmfold2_for_base("esmfold2", empty) == walk_esmfold2());
  assert(walk_esmfold2_for_base("esmfold2_fast", empty) == walk_esmfold2_fast());
  assert(walk_esmfold2_for_base("esmfold2_1", empty) == walk_esmfold2_1(false));
  assert(walk_esmfold2_for_base("esmfold2_1_fast", empty) == walk_esmfold2_1(true));

  bool threw = false;
  try {{ (void)walk_esmfold2_for_base("unknown_model", empty); }}
  catch (const std::runtime_error&) {{ threw = true; }}
  assert(threw);

  dump("esmfold2", walk_esmfold2());
  dump("esmfold2_fast", walk_esmfold2_fast());
  dump("esmfold2_1", walk_esmfold2_1(false));
  dump("esmfold2_1_fast", walk_esmfold2_1(true));
}}
"""
  with tempfile.TemporaryDirectory() as tmp:
    code = Path(tmp) / "gate.cc"
    exe = Path(tmp) / "gate"
    code.write_text(cpp)
    subprocess.run(
        ["c++", "-std=c++17", "-O2", "-I", str(INC_DIR), str(code), "-o", str(exe)],
        check=True,
    )
    out = subprocess.check_output([str(exe)], text=True).splitlines()

  walks = {}
  cur = None
  for line in out:
    if line.startswith("=== ") and line.endswith(" ==="):
      cur = line[4:-4]
      walks[cur] = []
    else:
      walks[cur].append(line)

  reports = []
  for base_name, v21_name in (("esmfold2", "esmfold2_1"), ("esmfold2_fast", "esmfold2_1_fast")):
    base_meta, base_body = parse_walk(walks[base_name])
    v21_meta, v21_body = parse_walk(walks[v21_name])
    assert base_meta["meta/loops"] == "3", (base_name, base_meta["meta/loops"])
    assert base_meta["meta/samplerSteps"] == "14", (base_name, base_meta["meta/samplerSteps"])
    assert v21_meta["meta/loops"] == "20", (v21_name, v21_meta["meta/loops"])
    assert int(v21_meta["meta/loops"]) + 1 == 21
    assert v21_meta["meta/samplerSteps"] == "68", (v21_name, v21_meta["meta/samplerSteps"])
    for k, v in base_meta.items():
      if k not in ("meta/loops", "meta/samplerSteps"):
        assert v21_meta[k] == v, (v21_name, k, v21_meta[k], v)
    assert set(v21_meta.keys()) == set(base_meta.keys())
    assert v21_body == base_body, f"{v21_name}: tensor walk diverged from {base_name}"
    reports.append(dict(
        model=v21_name,
        meta_loops=int(v21_meta["meta/loops"]),
        default_passes=int(v21_meta["meta/loops"]) + 1,
        meta_sampler_steps=int(v21_meta["meta/samplerSteps"]),
        walk_lines=len(walks[v21_name]),
        tensor_lines_identical_to_2_0=True,
    ))
  return reports


def test_esmfold2_1_walk_metadata_and_dispatch():
  reports = verify_esmfold2_1_walk()
  assert len(reports) == 2


if __name__ == "__main__":
  print(json.dumps(verify_esmfold2_1_walk(), indent=2))
