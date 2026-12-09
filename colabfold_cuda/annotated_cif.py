"""Use the shared annotated-CIF adapter with one resident native CUDA model."""

import json
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from alphafold3.common.annotated_cif import annotated_cif_to_input
from alphafold3.common.folding_input import Input
from biotite.structure.io.pdbx import CIFFile


def _authored_token_residue_ids(fold_input: Input, chain_ids: list[str], residue_ids: list[int]) -> list[int]:
    """Restore output labels for each token, including atomized polymer residues."""
    numbering = fold_input.residue_numbering or {}
    model_numbering = fold_input.model_residue_numbering or {}
    by_chain = {}
    for chain in fold_input.chains:
        if not hasattr(chain, "sequence"):
            continue
        dense = range(1, len(chain.sequence) + 1)
        by_chain[chain.id] = dict(zip(model_numbering.get(chain.id, dense),
                                      numbering.get(chain.id, dense), strict=True))
    return [by_chain[chain][residue] if chain in by_chain else residue
            for chain, residue in zip(chain_ids, residue_ids, strict=True)]


class ModelRunner:
    """Keep weights resident while folding successive inputs, including batches."""

    def __init__(self, model: str, model_dir: str | Path, *, cuda_dir: str | Path,
                 ccd: str | Path, esmc_dir: str | Path | None = None,
                 num_recycles: int = 5, num_sampling_steps: int = 200,
                 num_diffusion_samples: int = 1, timeout: float = 1200):
        self.model = model
        self.cuda_dir = Path(cuda_dir).resolve()
        self.ccd = Path(ccd).resolve()
        self.weights = Path(model_dir).resolve()
        self.timeout = timeout
        self.esm = model.startswith("esmfold2")
        self.port = "ef2" if self.esm else "af3"
        self.family = "af3" if model == "alphafold3" else model
        if self.esm and num_diffusion_samples != 1:
            raise ValueError("The CUDA ESMFold2 bridge accepts one diffusion sample per job")
        self._temporary = tempfile.TemporaryDirectory(prefix="colabfold-cuda-")
        self.directory = Path(self._temporary.name)
        self.log_path = self.directory / "server.log"
        self.log = self.log_path.open("w")
        self.serial = 0
        self.process = None
        bundles = ([f"--fold-bundle={self.weights}", f"--esmc-bundle={Path(esmc_dir).resolve()}"]
                   if self.esm and esmc_dir else [f"--bundle={self.weights}", f"--family={self.family}"])
        if self.esm and not esmc_dir:
            self.close()
            raise ValueError("esmc_dir is required for ESMFold2")
        flags = ["--exact", "--no-fp8", "--update=euler", "--schedule=karras",
                 f"--steps={num_sampling_steps}",
                 f"--passes={num_recycles + 1}" if self.esm else f"--recycles={num_recycles}",
                 "--msa-draw=native" if self.esm else "--msa-draw=pass"]
        if not self.esm:
            flags.append(f"--samples={num_diffusion_samples}")
        try:
            self.process = subprocess.Popen(
                [str(self.cuda_dir / f"cf-{self.port}"), "-", *bundles, *flags, f"--serve={self.directory}"],
                stdout=self.log, stderr=subprocess.STDOUT,
            )
            self._wait(lambda: "serving" in self.log_path.read_text())
        except BaseException:
            self.close()
            raise

    def _wait(self, completed: Callable[[], bool]) -> None:
        """Wait for the current request, surfacing crashes and bounded timeouts."""
        deadline = time.monotonic() + self.timeout
        while not completed():
            if self.process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f"CUDA worker stopped or timed out:\n{self.log_path.read_text()[-4000:]}")
            time.sleep(0.01)

    def predict(self, fold_input: Input, output_dir: str | Path) -> None:
        """Fold one shared input and write a CIF plus AF3-style confidence JSON."""
        if any(kind != "covale" for kind in fold_input.bonded_atom_types or ()):
            raise ValueError("CUDA does not yet distinguish coordination from covalent bonds")
        if len(fold_input.rng_seeds) != 1:
            raise ValueError("Give one seed per CUDA job")
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        data = output / "cuda_input"
        data.mkdir()
        source = data / "job.json"
        payload = json.loads(fold_input.to_json())
        payload["sequences"] = [chain.to_dict() for chain in fold_input.chains]
        for entry in payload["sequences"]:
            protein = entry.get("protein")
            if protein and protein["id"] in fold_input.coordinate_template_chains:
                for template in protein["templates"]:
                    template["coordinateTarget"] = True
        if fold_input.residue_numbering:
            payload["residueNumbering"] = fold_input.residue_numbering
        if fold_input.model_residue_numbering:
            payload["modelResidueNumbering"] = fold_input.model_residue_numbering
        source.write_text(json.dumps(payload))
        command = [str(self.cuda_dir / "cpp/featurise" / f"{self.port}-featurise"), str(data),
                   f"--job={source}", f"--ccd={self.ccd}", f"--seed={fold_input.rng_seeds[0]}"]
        command += ([f"--fold-bundle={self.weights}"] if self.esm else ["--no-weights", f"--family={self.family}"])
        with (data / "featurise.log").open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=self.timeout, check=False)
        if result.returncode:
            raise RuntimeError((data / "featurise.log").read_text()[-4000:])
        destination = output / f"{fold_input.name}_model.cif"
        self.serial += 1
        job = self.directory / f"{self.serial:08}"
        job.with_suffix(".tmp").write_text(f"{data}\n--out={destination}\n--seed={fold_input.rng_seeds[0]}\n")
        job.with_suffix(".tmp").rename(job.with_suffix(".job"))
        self._wait(lambda: job.with_suffix(".done").exists())
        if int(job.with_suffix(".done").read_text()) != 0:
            raise RuntimeError(job.with_suffix(".log").read_text()[-4000:])
        cif = CIFFile.read(destination)
        sites = cif.block["atom_site"]
        full_path = destination.with_name(f"{destination.stem}_confidences.json")
        confidence = json.loads(full_path.read_text())
        native_ids = list(dict.fromkeys(confidence["token_chain_ids"]))
        # C++ numbers polymers first and ligands afterward; restore the caller's chain IDs.
        chains = [c for c in fold_input.chains if hasattr(c, "sequence")] + list(fold_input.ligands)
        chain_ids = dict(zip(native_ids, [c.id for c in chains], strict=True))
        for category_name, category in cif.block.items():
            for field, column in list(category.items()):
                if field.endswith("asym_id") or (category_name == "struct_asym" and field == "id"):
                    category[field] = [chain_ids[value] for value in column.as_array(str)]
        cif.write(destination)
        coordinates = np.column_stack([sites[f"Cartn_{axis}"].as_array(float) for axis in "xyz"])
        if not len(coordinates) or not np.isfinite(coordinates).all():
            raise ValueError("CUDA returned missing or nonfinite coordinates")
        for suffix in ("confidences", "summary_confidences"):
            src = destination.with_name(f"{destination.stem}_{suffix}.json")
            dst = output / f"{fold_input.name}_{suffix}.json"
            if suffix == "confidences":
                confidence["token_chain_ids"] = [chain_ids[c] for c in confidence["token_chain_ids"]]
                confidence["token_res_ids"] = _authored_token_residue_ids(
                    fold_input, confidence["token_chain_ids"], confidence["token_res_ids"])
                confidence["atom_plddts"] = sites["B_iso_or_equiv"].as_array(float).tolist()
                confidence["atom_chain_ids"] = sites["label_asym_id"].as_array(str).tolist()
                src.write_text(json.dumps(confidence))
            else:
                summary = json.loads(src.read_text())
                if "chain_ids" in summary:
                    summary["chain_ids"] = [chain_ids[c] for c in summary["chain_ids"]]
                src.write_text(json.dumps(summary))
            src.rename(dst)

    def fold(self, cif: str | Path, output_dir: str | Path, *, seed: int = 1) -> None:
        """Translate an annotated CIF once, then predict through the native backend."""
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        self.predict(annotated_cif_to_input(cif, model=self.model, rng_seeds=(seed,),
                     prepared_path=output / "prepared_input.cif"), output)

    def close(self) -> None:
        """Release the resident GPU process and its private request directory."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()
        self._temporary.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
