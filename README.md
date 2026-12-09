# colabfold-cuda

Protein structure prediction on an NVIDIA GPU: AlphaFold 2, AlphaFold 3 and the models built on it, ESMFold2
and BioEmu2, as native CUDA programs. Each model is one command at the top of the checkout (`./cf-af3`, `./cf-af2`,
`./cf-ef2`, ...). You give it a sequence or an AlphaFold 3 job file and it writes a structure with its confidence
scores. It downloads the weights the first time, featurises the input and runs the alignment search if asked, all
in one process. Nothing else needs installing: no Python, no Node, no PyTorch or JAX.

These are the native backends of [LocalFold](https://github.com/sokrypton/localfold), whose web page and Colab
notebook fold through them. This repository also stands alone.

Implementing everything in standalone C++ and CUDA, dropping Python, JAX and PyTorch altogether, grew out of
discussions with [Milot Mirdita](https://github.com/milot-mirdita) and
[Christian Dallago](https://github.com/sacdallago), and we all converged on it. Their own Pallas and CUDA
implementations then set the daily targets this one was pushed against.

How it was built, and how it compares with the original implementations (AlphaFold2, OpenFold3 and the AlphaFold 3
lineage, on an A100 and a GH200): **[the case studies](https://sokrypton.github.io/colabfold-cuda/)**.

## What is here

| Command | What it runs | Source and reference |
|---|---|---|
| `./cf-af3` | AlphaFold 3 and nine models built on it: Boltz-2, Chai-1, Protenix-2, IntelliFold-2, RoseTTAFold3, OpenDDE, OpenDDE-v2, OpenBind-0, Mol-1. Proteins, DNA, RNA, ligands (CCD or SMILES), glycans, modified residues, covalent bonds, templates | [`af3/`](af3/README.md) |
| `./cf-af2` | AlphaFold 2: the five monomer models and the five multimer models | [`af2/`](af2/README.md) |
| `./cf-ef2` | ESMFold2: a fold from the sequence alone, no alignment (fast models on ESM-C 600M and 300M, and the released models on ESM-C 6B) | [`ef2/`](ef2/README.md) |
| `./cf-bioemu2` | BioEmu2: an ensemble of structures rather than one | [`bioemu2/`](bioemu2/README.md) |
| `./cf-rfd4p` | RFD4-Proteina, a design model | [`rfd4p/`](rfd4p/README.md) |
| `./cf-msap` | MSA Pairformer: residue contacts from an alignment | [`msap/`](msap/README.md) |
| `./cf-mfold` | MarinFold: residue contacts from the sequence alone, no alignment (a 1.5B Qwen3 decoder) | [`mfold/`](mfold/README.md) |
| `grad/train-of3`* | Training (experimental): the backward pass of every port, and OpenFold3's training recipe for the AF3 lineage | [`grad/`](grad/README.md) |
| `grad/train-boltz2`* | Training (experimental): Boltz-2's own recipe, its structure and confidence stages | [`grad/`](grad/README.md) |
| `grad/train-protenix`* | Training (experimental): Protenix's own recipe for Protenix-2 | [`grad/`](grad/README.md) |
| `cf-af2 --relax` | AlphaFold 2's amber relax on the GPU; also an OpenMM plugin for molecular dynamics (omm) | [`omm/`](omm/README.md) |
| | ESM-C and ESM2, the language models ESMFold2 and Chai-1 read (a library) | [`plm/`](plm/README.md) |
| | The featurisers (a job JSON in, each port's input out), the weight fetcher, and the C++ shared with [colabfold-metal](https://github.com/sokrypton/colabfold-metal) | `cpp/` |

`build.sh` builds the `cf-` commands into the top of the checkout. The starred training commands, omm's
molecular-dynamics tools and the OpenMM plugin are built by hand, with the commands in their READMEs. Each folder
holds a method's source and its README: every option, what each model takes, its outputs, its accuracy and its
speed. The seven `cf-` ports also have a regression gate (`gate.py`; MSA Pairformer's is its README's check).
Development notes are in [`dev/`](dev/README.md).

## What you need

- **Linux with an NVIDIA GPU**, a T4 or newer (compute capability 7.5 and up: T4, A10, L4, A100, H100, RTX, Blackwell).
  `nvidia-smi` should list it.
- **The CUDA toolkit**, 12.x or 13.x (12.8 or newer for Blackwell: B200, RTX 50-series, RTX PRO 6000), which provides
  `nvcc`, cuBLAS and the CUPTI headers (`nvcc --version` to check), and a driver that supports it.
- **`g++`** with C++17 (g++ 9 or newer); **`curl`** and **`gzip`** for the weight downloads and the alignment search;
  and **libzstd** (`libzstd1`, already installed on most distributions), which reads the AlphaFold 3-lineage and
  BioEmu2 weights.
- **Disk for the weights**, downloaded the first time a model is used into `~/.cache/localfold`: 74-117 MB for an
  AlphaFold 2 model, about 350 MB for ESMFold2's default model, and for an AlphaFold 3-lineage model about twice its
  290-800 MB download, since it is kept compressed and decompressed (Chai-1's ESM2 language model adds about 5 GB).
  ESMFold2's two large released models add about 6.5 GB; BioEmu2 about 1 GB; RFD4-Proteina about 470 MB.
- Python 3 only to run the gates (the regression tests).

## Install

```
git clone https://github.com/sokrypton/colabfold-cuda
cd colabfold-cuda
bash build.sh                       # ./cf-af3, ./cf-af2 and ./cf-ef2 for the GPU in this machine
bash build.sh bioemu2 rfd4p msap    # the others, by name, when you want them
```

- A build takes a few minutes (about 3 on a many-core machine, longer on a two-core Colab VM). `build.sh` says what it
  is compiling and, at the end, which binaries are ready; if a build fails it prints the end of its log
  (`/tmp/localfold-cuda-build.log`).
- It rebuilds only what changed, so run it again after `git pull`.
- To build for other GPUs, or on a machine without one: `bash build.sh --archs="75 80 89"` (compute capabilities).
- The featurisers alone (no GPU, no CUDA toolkit): `bash build.sh featurise`.
- On Google Colab, `bash colab_setup.sh --accept-model-terms=alphafold3` builds `cf-af3`, `cf-af2` and `cf-ef2` and
  fetches their weights in one step. The flag accepts AlphaFold 3's terms (below): without it the build completes
  but the script stops, with an error, at AlphaFold 3's weights.

## Your first fold

```
./cf-af3 --job=fixtures/af3-jobs/kras_g12c_sotorasib.json --out=kras.pdb
SEQ=GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE     # 6MRR, 68 residues
./cf-af3 --sequence=$SEQ --model=boltz2 --search --out=6mrr.pdb
./cf-af2 --sequence=$SEQ --search --out=6mrr-af2.pdb
./cf-ef2 --sequence=$SEQ --out=6mrr-ef2.pdb
bash build.sh bioemu2 && ./cf-bioemu2 --sequence=$SEQ --samples=10 --out=6mrr-ensemble.pdb
```

- The first `cf-af3` fold with the default model asks you to accept DeepMind's AlphaFold 3 terms (y/N). Without a
  terminal (a script, Colab) it stops and asks for `--accept-model-terms=alphafold3` instead.

- `--model=` picks the checkpoint, `--search` fetches alignments and templates from the ColabFold MMseqs2 server,
  and `--help` lists everything else.
- Besides the PDB (or mmCIF), a fold writes AlphaFold 3-style confidence files: pLDDT, PAE, pTM, and ipTM for a
  complex (and, from `cf-af3`, the ranking score).
- The KRAS job above takes about 1.6 s on an A100 once its weights are on disk.
- Many AF3 folds: `./cf-af3 --batch=<file>` folds every line (`<out.pdb> <input flags>`) in one process, and
  `./cf-af3 --serve=<dir>` keeps a model loaded so each `./cf-af3 --server=<dir> --job=...` is a warm fold (about
  0.5 s for a small protein).

## Annotated CIF inputs (optional Python bridge)

The bridge shares chemistry, coordinate targets, MSA references and model names
with [colabfold-jax](https://github.com/sokrypton/colabfold-jax/pull/26).
`supported_models()` lists the 19 native folding models: ten AF3-family models,
six ESMFold2 variants, BioEmu2, AF2 PTM and AF2 Multimer. AF2's `model_name` selects
any of its five checkpoints per family. JAX-only models fail before starting a
CUDA process and can be run with the shared JAX runner instead.

Install a native platform wheel together with the matching shared adapter wheel,
then run `build_data` once for the full chemical component dictionary. The
qualified Linux artifacts below use Python 3.12:

```sh
python -m pip install \
  /path/to/alphafold3_colabfold-3.1.5-cp312-cp312-linux_x86_64.whl \
  /path/to/colabfold_cuda-0.1.0-py3-none-linux_x86_64.whl
build_data
colabfold-cuda-runtime
```

Use a separate Python 3.12 environment for this wheel pair. Do not also install
`alphafold3-open` there: both distributions supply the `alphafold3` import
namespace. The native wheel declares the shared adapter's `annotated-cif` extra
and pip cuBLAS dependency; an additional host CUDA toolkit is unnecessary.

For a reproducible review installation, retain the qualified AtomWorks wheel
and dependency lock alongside this pair. Development and public AtomWorks
wheels may have the same version label; identify the intended artifact by
its hash. A public CUDA release must follow a shared JAX release containing
this adapter API and its `annotated-cif` extra, then declare that tested
minimum JAX version. An unconstrained dependency on an older published JAX
wheel does not supply unreleased APIs. Keep using the matching review
wheels until that release prerequisite is satisfied.

Run `build_data` before importing the inference runner. It downloads the full
CCD and builds the lookup files that inference imports require.

The full CCD bootstrap needs CPU memory independently of GPU inference. An
installation check with 52,351 components exceeded an 8 GB allocation while
writing its CCD pickle; the same dictionary completed with 16 GB. Budget at
least that tested allocation for bootstrap, and keep the installed data for
later offline runs. A failed conversion does not require redownloading an
already complete `components.cif`.

For an offline installation, copy a previously downloaded **full** CCD into the
new environment, then build its lookup files locally:

```sh
site_dir=$(python -c 'import site; print(site.getsitepackages()[0])')
mkdir -p "$site_dir/share/libcifpp"
cp /path/to/full/components.cif "$site_dir/share/libcifpp/components.cif"
build_data
```

`LIBCIFPP_DATA_DIR=/path/to/full/ccd build_data` also accepts an external full
dictionary. Keep that directory configured for native inference, or copy the
dictionary into the environment as above. Do not substitute a small per-input
CCD: `build_data` explicitly refuses partial dictionaries.

For offline package installation, retain both qualified wheels, their complete
dependency wheelhouse and a requirements file with exact artifact hashes:

```sh
python -m pip install --no-index --find-links /path/to/wheelhouse \
  --require-hashes -r requirements.lock
```

Python, the full CCD and model weights must be supplied separately; package
version numbers alone do not identify a review build.

Successive review wheels can have the same package versions. A normal pip install,
including `--upgrade`, can then leave the older build installed. Prefer a fresh
environment for each qualified pair. To replace only the pair in an environment
whose dependencies already match the qualified requirements, use:

```sh
python -m pip install --force-reinstall --no-deps \
  /path/to/alphafold3_colabfold-3.1.5-cp312-cp312-linux_x86_64.whl \
  /path/to/colabfold_cuda-0.1.0-py3-none-linux_x86_64.whl
```

`--no-deps` does not update dependencies. If requirements changed, create a fresh
environment from the qualified wheelhouse and lock instead. Check the installed
runtime manifest with `colabfold-cuda-runtime` after replacement.

Native compressed weights expand once into a sibling `<weights-file>.raw`
directory. Allow write access and disk space for that first extraction before
mounting weights read-only. A complete cache can then be reused without writes.
Keep weights and their cache together at an immutable, versioned path.
Concurrent extraction is locked; a process killed during extraction leaves an
unpublished `.raw.part.*` directory, and retry builds a separate complete cache.
These abandoned directories consume disk space. Preserve them for diagnosis,
and remove them only after confirming that no extraction is using them.

The platform wheel contains the four native folding executables, CPU featurizers
and libzstd. pip supplies cuBLAS. It needs an NVIDIA driver and a GPU supported by
the wheel's architecture manifest; no CUDA compiler is required at runtime.
An installation from source without a native runtime remains a Python bridge and
requires a separately built checkout:

```sh
bash build.sh af3 ef2 af2 bioemu2
python -m pip install -e .
```

For a source installation that remains usable after leaving the checkout,
install non-editably with the compiled runtime included:

```sh
COLABFOLD_CUDA_RUNTIME="$PWD" python -m pip install .
```

This packages the already built executables; it does not compile CUDA during
installation. The matching shared adapter must still be installed from its
qualified wheel or source revision. Check installed paths with
`colabfold-cuda-runtime`, and retain wheel/source hashes alongside qualification
results.

The CUDA source distribution contains the Python bridge and needs that explicit
compiled runtime to produce a native wheel. Building the shared JAX adapter from
its source distribution compiles its C++ extension and fetches pinned CMake
dependencies. Use the prepared wheelhouse for offline installation.

```python
from colabfold_cuda.annotated_cif import ModelRunner, supported_models

with ModelRunner("protenix2", "/weights/protenix2", num_recycles=9) as runner:
    for name in ("design1", "design2"):
        runner.fold(f"{name}.cif.zst", f"results/{name}", seed=1)
```

Pass `cuda_dir` or `COLABFOLD_CUDA_DIR` to use a checkout. `ccd` or
`COLABFOLD_CUDA_CCD` overrides the dictionary installed by `build_data`.
For Chai-1, place `esm2` beside the model's weight directory or pass `esm_dir`.
ESMFold2 similarly discovers `esmc`, `esmc_600m` or `esmc_300m` using the model
registry, with `esmc_dir` as an explicit override. AF2 accepts a converted
`model.bin`/`model.idx` directory or a parent containing `af2_<model_name>`;
`dev/tools/af2/export_weights.py` converts the original parameter NPZ files.

One process retains weights and handles successive, possibly differently sized
jobs. Calls on one runner are serialized; independent runners can execute
concurrently. Outputs contain native CIF and confidence JSON with authored chain
and residue identities. BioEmu2 has no confidence head: its pLDDT, PAE and pTM
remain null. Coordinate targets are soft protein templates and are rejected by
models whose registry declares templates unsupported. Unsupported chemistry,
MSAs and bond types produce explicit errors. Polymer labels must increase within
1–9999. The bridge uses native exact mode with FP32 model weights and one seed
per job. Internal precision follows each native model family; exact mode does
not imply that every intermediate operation uses FP32.

`runner.predict(fold_input, output_dir, save_full_outputs=False)` and
`runner.fold(cif, output_dir, save_full_outputs=False)` omit the full confidence
JSON while retaining the structure, summary and any physicality report. Full
outputs remain the default. The shared JAX output boundary supplies authored
metadata for matching emitted bonds, embedded custom CCD references and the
same confidence aggregates (pLDDT 0–1, PAE Angstroms; unavailable values are null).
It does not add missing atoms or bonds.

Rebuild all four ports after changing C++ featurization sources. Each predictor
links that code through `standalone.o`; replacing only the external exporter
leaves direct `--job` execution on older features. Package the predictors and
exporter from the same build.

To build a native wheel on Linux x86_64 after compiling all four ports:

```sh
python -m pip install build
COLABFOLD_CUDA_RUNTIME="$PWD" python -m build --wheel
```

Build isolation installs `patchelf` to replace build-machine RUNPATHs with relative
paths. The build records source SHA256 hashes and GPU architecture stamps in
`colabfold_cuda/_native/runtime.json`. For non-Debian build hosts, set
`COLABFOLD_CUDA_ZSTD` and `COLABFOLD_CUDA_ZSTD_LICENSE` to the library and its
redistribution notice. The reviewed wheel is tagged `linux_x86_64` for direct
installation; that tag is not accepted for a public Linux wheel on PyPI. A public
release needs a build on the intended portable Linux baseline, an audited
dependency policy, and validation on its supported Linux and GPU targets.

With cuBLAS discoverable in the audit environment, the review exercised this
repair command:

```sh
auditwheel show dist/colabfold_cuda-0.1.0-py3-none-linux_x86_64.whl
auditwheel repair --plat manylinux_2_35_x86_64 \
  --exclude libcublas.so.12 --exclude libcublasLt.so.12 \
  --wheel-dir repaired dist/colabfold_cuda-0.1.0-py3-none-linux_x86_64.whl
auditwheel show repaired/colabfold_cuda-0.1.0-py3-none-manylinux_2_35_x86_64.whl
```

The exclusions retain the dependency on pip's `nvidia-cublas-cu12`; they do not
make the wheel self-contained. Although repair writes a manylinux tag,
`auditwheel show` still classifies this payload as `linux_x86_64` because cuBLAS
is external. This is a diagnostic repair, not a release-qualified PyPI wheel.
The inspected host symbols require the manylinux 2.35 baseline; older Linux
support needs a rebuild against older system libraries. Reviewed H200 wheel
payloads contain `sm_90a` cubins and PTX 8.7 targeting `sm_90`, with no code
compatible with A100 (`sm_80`). A100 requires a separate compatible build and
execution qualification; PTX presence does not qualify newer GPUs or drivers.

H200 execution and Apptainer checks apply to their recorded artifact hashes,
not to subsequent rebuilds or all-model accuracy. Docker execution has not been
qualified. This repository does not automatically publish wheels or download
weights.

## Speed

On an A100-SXM4-40GB, warm, against each model's own released code at matched settings; the ranges cover the lengths
in each README's table (68 residues up to 512 or 1,044, depending on the model):

| Command | Reference | Speed-up |
|---|---|---:|
| `cf-af2` | ColabFold 1.6.3, plain JAX | 7.8-12x |
| `cf-af2` | ColabFold 1.6.3 with its fast kernels (colabfold-kernels 0.10) | 1.2-2.1x |
| `cf-af3 --model=af3` | AlphaFold 3 (JAX) | 4.1-4.5x |
| `cf-af3`, the other eight models | each model's PyTorch code (Boltz-2, Protenix-2, Chai-1, ...) | 3.1-91x |
| `cf-ef2` | biohub's `esm` package (PyTorch) | 1.9-11x |
| `cf-bioemu2` | BioEmu2 (PyTorch) | 4.3-8.9x |
| `cf-rfd4p` | RFD4-Proteina (PyTorch, compiled) | 5.6x |
| `cf-msap` | MSA Pairformer (PyTorch, bf16 with cuEquivariance) | 2.4-2.7x |

The per-length tables, settings and reference versions are in each README's Speed section. This repository's
binaries were last timed on 2026-11-30; the references in November 2026.

## Weights and their terms

A model's weights download the first time it is used, into `~/.cache/localfold` (or `--weights-dir=<dir>`), where
every binary - and LocalFold, and colabfold-metal on a Mac - finds the same copy. They come from the bundles LocalFold
publishes and from
[af3-any-model](https://huggingface.co/sokrypton/af3-any-model).

**The weights are not this repository's, and each carries its authors' licence.** Check it before any use beyond
research:

- **AlphaFold 3** is Google DeepMind's, for academic non-commercial use only. The first download asks you to accept
  the [terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md); passing
  `--accept-model-terms=alphafold3` (to `cf-af3` or `cpp/featurise/fetch-weights`) accepts them.
- **AlphaFold 2** is under DeepMind's
  [CC BY 4.0 parameters licence](https://github.com/google-deepmind/alphafold/blob/main/WEIGHTS_LICENSE).
- **RFD4-Proteina**'s weights are [BSD 3-Clause](https://huggingface.co/nvidia/RFD4-Proteina/blob/main/LICENSE) (the Institute for Protein Design, University of
  Washington; released by NVIDIA). It reads LocalFold's published int8 bundle (fetched the first time, or
  `--int8=`) or float32 weights exported from NVIDIA's checkpoint. See [`rfd4p/README.md`](rfd4p/README.md).
- **OpenDDE-v2** (`--model=opendde_v2`) is Aureka's, under the
  [OpenDDE-v2 Community License](https://huggingface.co/sokrypton/af3-any-model/blob/main/opendde/LICENSE-OpenDDE-v2.md):
  free for research and internal use; **running it as a service for others needs prior notice to Aureka**
  (ai@aureka.com). Its converted weights carry that licence and a notice of what the conversion changed.
- **BioEmu2** is Microsoft's (MIT), and **MSA Pairformer** its authors' (a modified MIT licence; its weights are not
  redistributed: you export them, see [`msap/README.md`](msap/README.md)).
- **The other models** - Boltz-2, Chai-1, Protenix-2, IntelliFold-2, RoseTTAFold3, OpenDDE, OpenBind-0, Mol-1,
  ESMFold2 and the ESM-C and ESM2 language models, and Synthyra's ESMFold2 confidence head - keep the licence of
  their own release; check each one's repository or model card before use beyond research.

## Is it right? The gates

Every port is held to its reference, stage by stage, as its README and its development notes in `dev/` record. Each port also has a regression gate:
it folds a fixed set of cases, scores them against the deposited crystal structures in `fixtures/`, and holds each
to a recorded baseline.

```
python3 af3/gate.py       # nine of the ten AF3-lineage models (not Chai-1), ligands, nucleic acids, templates, a complex
python3 af2/gate.py
python3 ef2/gate.py
python3 bioemu2/gate.py
python3 rfd4p/gate.py     # forty RFD4-Proteina jobs from the published int8 bundle, and its refusals
bash grad/run_gates.sh    # the training graph (hours; needs the reference environments, grad/README.md)
```

- A baseline is one machine's. These were recorded on an A100, and a fold does not reproduce to the last digit on
  another GPU.
- Each gate's `served` arm folds every case again on one long-running server, the way LocalFold's worker runs it,
  and requires the identical structure.
- `--write` re-records a baseline after a deliberate change.

## How it fits with LocalFold and colabfold-metal

- **LocalFold** carries this repository as its `cuda/` submodule. Its server and Colab notebook fold through these
  binaries.
- **The JavaScript references stay in LocalFold.** LocalFold's JavaScript featuriser is the reference the native
  featurisers are held to, byte for byte, by its `npm run test:featurise`. The JavaScript exporters, the ColabFold
  parity tools and LocalFold's JavaScript RFD4-Proteina reference stay there with it, so this repository has no JavaScript.
- **[colabfold-metal](https://github.com/sokrypton/colabfold-metal)** is the same set of ports for Apple silicon.
  `cpp/` is the same files, byte for byte, in both repositories, so a change to the featuriser merges from one to
  the other.

## Credits and licence

The code is [Beerware](LICENSE). It grew inside LocalFold, so its history and its authors are LocalFold's.

The models are their authors'. The ports were checked against
[af3-any-model](https://github.com/sokrypton/alphafold3), which runs these models on one JAX code base, and against
each model's own released code. For the method, cite the original publications, starting with AlphaFold:

> Jumper J, et al. Highly accurate protein structure prediction with AlphaFold. *Nature* 596, 583–589 (2021).

The `--search` alignments come from the ColabFold MMseqs2 server (`--msa-server=<url>` names another):

> Mirdita M, et al. ColabFold: making protein folding accessible to all. *Nature Methods* 19, 679–682 (2022).
