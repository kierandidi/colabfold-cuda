"""Build a Python bridge wheel, optionally containing an explicitly built runtime.

Set COLABFOLD_CUDA_RUNTIME to a built checkout for a Linux native wheel. CUDA
compilation and weight downloads never happen implicitly during pip installation.
"""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py
from wheel.bdist_wheel import bdist_wheel


NATIVE = os.environ.get("COLABFOLD_CUDA_RUNTIME")
PORTS = ("af3", "ef2", "af2", "bioemu2")
TOOLS = ("af3-featurise", "ef2-featurise", "af2-featurise", "bioemu2-featurise",
         "fetch-weights", "resolve-templates", "chem-probe", "msa-search")


class BuildPy(build_py):
    def run(self):
        super().run()
        destination = Path(self.build_lib) / "colabfold_cuda/_native"
        # A checkout may build a native wheel and then a bridge-only wheel.
        # setuptools reuses build_lib, so remove this generated payload first.
        if destination.exists():
            shutil.rmtree(destination)
        if not NATIVE:
            return
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise RuntimeError("Native wheels must be built on Linux x86_64")
        source = Path(NATIVE).resolve()
        files = [*(f"cf-{port}" for port in PORTS), "cpp/featurise/featurise"]
        provenance = {"platform": "linux_x86_64", "cuda_major": 12, "source_sha256": {}, "architecture_stamps": {}}
        # The native weight loaders dlopen libzstd, so ELF dependency scanning alone
        # cannot collect it. Include the library and its redistribution notice.
        zstd = os.environ.get("COLABFOLD_CUDA_ZSTD")
        candidates = [Path(zstd)] if zstd else [Path(p) for p in (
            "/usr/lib/x86_64-linux-gnu/libzstd.so.1", "/usr/lib64/libzstd.so.1", "/lib64/libzstd.so.1")]
        library = next((p for p in candidates if p.is_file()), None)
        notice = Path(os.environ.get("COLABFOLD_CUDA_ZSTD_LICENSE", "/usr/share/doc/libzstd1/copyright"))
        if library is None or not notice.is_file():
            raise RuntimeError("Set COLABFOLD_CUDA_ZSTD and COLABFOLD_CUDA_ZSTD_LICENSE to libzstd and its license")
        (destination / "lib").mkdir(parents=True, exist_ok=True)
        shutil.copy2(library, destination / "lib/libzstd.so.1")
        shutil.copy2(notice, destination / "lib/ZSTD-LICENSE")
        provenance["source_sha256"]["lib/libzstd.so.1"] = hashlib.sha256(library.read_bytes()).hexdigest()
        for name in files:
            original = source / name
            if not original.is_file() or original.read_bytes()[:5] != b"\x7fELF\x02":
                raise RuntimeError(f"Missing Linux 64-bit executable: {original}")
            provenance["source_sha256"][name] = hashlib.sha256(original.read_bytes()).hexdigest()
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)
            target.chmod(0o755)
            # Remove build-machine absolute paths. pip supplies cuBLAS alongside
            # this package; the Python launcher also finds it in editable installs.
            cublas = os.path.relpath(Path(self.build_lib) / "nvidia/cublas/lib", target.parent)
            libraries = os.path.relpath(destination / "lib", target.parent)
            subprocess.run(["patchelf", "--set-rpath", f"$ORIGIN/{cublas}:$ORIGIN/{libraries}", str(target)], check=True)
            stamp = source / (name + ".arch")
            if stamp.exists():
                provenance["architecture_stamps"][name] = stamp.read_text().strip()
        for name in TOOLS:
            shutil.copy2(destination / "cpp/featurise/featurise", destination / "cpp/featurise" / name)
        shutil.copy2(Path(__file__).parent / "LICENSE", destination / "LICENSE")
        (destination / "runtime.json").write_text(json.dumps(provenance, indent=2) + "\n")


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return bool(NATIVE)


class BinaryWheel(bdist_wheel):
    def get_tag(self):
        python, abi, target = super().get_tag()
        return ("py3", "none", target) if NATIVE else (python, abi, target)


setup(cmdclass={"build_py": BuildPy, "bdist_wheel": BinaryWheel}, distclass=BinaryDistribution)
