"""CPU gate: compile the actual small ESM walk and check every source/view bound.

Input JSON holds {"shapes": {model: {source_name: [dimensions]}}}, extracted
from the released blobs and their LM NPZ shims. No GPU or model values needed.
"""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
shapes = json.loads(Path(sys.argv[1]).read_text())["shapes"]
reports = []
for model in ("esmfold2_lm600m", "esmfold2_lm300m"):
    source = shapes[model]
    init = ",\n".join("{" + json.dumps(k) + ",{" + ",".join(map(str, v)) + "}}" for k, v in source.items())
    cpp = '#include <iostream>\n#include <vector>\n#include <string>\n#include "walks.inc"\n#include "small_walk.cuh"\n'
    cpp += 'int main(){std::map<std::string,std::vector<long long>> s={' + init + '};\n'
    cpp += 'for(auto& l:walk_esmfold2_small(s,' + ("true" if "600" in model else "false") + '))std::cout<<l<<"\\n";}\n'
    with tempfile.TemporaryDirectory() as tmp:
        code, exe = Path(tmp) / "gate.cc", Path(tmp) / "gate"
        code.write_text(cpp)
        subprocess.run(["c++", "-std=c++17", "-I", str(root / "src"), str(code), "-o", str(exe)], check=True)
        lines = subprocess.check_output([str(exe)], text=True).splitlines()
    targets, metadata = set(), {}
    for line in lines:
        t = line.split(); kind, name = t[:2]
        if kind == "m":
            metadata[name] = float(t[2]); continue
        targets.add(name)
        if kind == "b":
            src, first, n = t[2], int(t[3]), int(t[4])
            assert src in source and 0 <= first < first + n <= math.prod(source[src]), line
        elif kind == "p":
            n, op, rank = int(t[2]), t[3], int(t[4]); assert op in ("v", "x", "i", "o"), line
            dims = list(map(int, t[5:5 + rank])); pos = 5 + rank
            dst = int(t[pos]); strides = list(map(int, t[pos + 1:pos + 1 + rank])); pos += rank + 1
            def bounds(start, stride):
                offsets = [(d - 1) * s for d, s in zip(dims, stride)]
                return start + sum(min(x, 0) for x in offsets), start + sum(max(x, 0) for x in offsets)
            low, high = bounds(dst, strides); assert 0 <= low <= high < n, line
            for _ in range(0 if op == "o" else 2 if op == "x" else 1):
                src, off = t[pos], int(t[pos + 1]); strides = list(map(int, t[pos + 2:pos + 2 + rank])); pos += rank + 2
                low, high = bounds(off, strides)
                assert src in source and 0 <= low <= high < math.prod(source[src]), line
        else:
            assert kind in ("z", "c"), line
    assert not any(n.startswith(("f/coda/", "f/lmEncoder/", "f/confidence/paeNorm/")) for n in targets)
    assert "f/recycle/decay" not in targets and "f/readout" not in targets
    assert metadata["meta/msaFeatures"] == 0 and metadata["meta/samplerSteps"] == 15
    assert metadata["meta/lmDropout"] == 0, f"expected meta/lmDropout == 0 for {model}, got {metadata.get('meta/lmDropout')}"
    assert metadata["f/confidence/distanceEmbedding#0"] == 128
    reports.append(dict(model=model, tensors=len(targets), walk_lines=len(lines), all_source_and_view_bounds_valid=True))
print(json.dumps(reports, indent=2))
