"""A bridge-only wheel must never inherit a previous native build payload."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

source = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix="colabfold-wheel-rebuild-") as tmp:
    root = Path(tmp)
    for name in ("setup.py", "pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(source / name, root / name)
    shutil.copytree(source / "colabfold_cuda", root / "colabfold_cuda", ignore=shutil.ignore_patterns("__pycache__", "_native"))
    environment = dict(os.environ)
    environment.pop("COLABFOLD_CUDA_RUNTIME", None)
    # The pure-wheel build directory is the stale destination at issue.
    native = root / "build/lib/colabfold_cuda/_native"
    native.mkdir(parents=True)
    (native / "cf-af3").write_bytes(b"stale ELF placeholder")
    subprocess.run([sys.executable, "-m", "build", "--wheel", "--no-isolation"], cwd=root, env=environment, check=True)
    wheel, = (root / "dist").glob("*.whl")
    assert wheel.name.endswith("-py3-none-any.whl"), wheel
    with zipfile.ZipFile(wheel) as archive:
        assert not any("/_native/" in name for name in archive.namelist()), archive.namelist()
        assert "colabfold_cuda/annotated_cif.py" in archive.namelist()
    assert not native.exists()
print("PASS: bridge-only wheel excludes stale native payload")
