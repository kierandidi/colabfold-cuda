"""Locate an installed native runtime and its CUDA shared libraries."""

import json
import os
from pathlib import Path
import site


def runtime_directory(path: str | Path | None = None) -> Path:
    """Prefer an explicit checkout, then the runtime shipped in a platform wheel."""
    named = path or os.environ.get("COLABFOLD_CUDA_DIR")
    candidates = [Path(named)] if named else [Path(__file__).parent / "_native", Path(__file__).parent.parent]
    for candidate in candidates:
        if (candidate / "cpp/featurise/featurise").is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "No ColabFold CUDA runtime found. Install a native platform wheel, or build "
        "a checkout with 'bash build.sh af3 ef2 af2 bioemu2' and pass cuda_dir.")


def ccd_path(path: str | Path | None = None) -> Path:
    """Use the shared adapter's installed full CCD unless explicitly overridden."""
    named = path or os.environ.get("COLABFOLD_CUDA_CCD")
    if named:
        result = Path(named)
    else:
        data = os.environ.get("LIBCIFPP_DATA_DIR")
        candidates = ([Path(data) / "components.cif"] if data else []) + [
            Path(p) / "share/libcifpp/components.cif" for p in site.getsitepackages()]
        result = next((p for p in candidates if p.is_file()), candidates[-1])
    if not result.is_file():
        raise FileNotFoundError("CCD not found. Run 'build_data' once, or pass ccd='/path/to/components.cif'.")
    return result.resolve()


def subprocess_environment() -> dict[str, str]:
    """Find cuBLAS installed by pip without requiring a CUDA toolkit on PATH."""
    environment = os.environ.copy()
    paths = [str(Path(p) / "nvidia/cublas/lib") for p in site.getsitepackages()
             if (Path(p) / "nvidia/cublas/lib").is_dir()]
    if paths:
        environment["LD_LIBRARY_PATH"] = ":".join([*paths, *([environment["LD_LIBRARY_PATH"]] if environment.get("LD_LIBRARY_PATH") else [])])
    return environment


def main() -> None:
    """Print installed native paths and build provenance without initializing a GPU."""
    root = runtime_directory()
    manifest = root / "runtime.json"
    print(json.dumps({"runtime": str(root), "manifest": json.loads(manifest.read_text()) if manifest.exists() else None}, indent=2))
