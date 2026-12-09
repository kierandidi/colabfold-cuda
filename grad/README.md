# grad: gradients and training for the native ports

The CUDA ports in this repository are forward-only: they fold, and are fast because nothing a backward pass needs is
kept. `grad/` is a separate training graph written beside each port. It computes the same forward as the port, plus
the backward pass into every weight and every input, on float32 master weights, with memory saved by recomputing each
block's forward just before its backward. The inference ports are untouched: nothing under `af2/`, `af3/`, `ef2/`, ...
includes `grad/`.

On top of that graph sit training programs for the AlphaFold 3 lineage, each following one published training
recipe (OpenFold3, Boltz-2, Protenix, Mol-1, RoseTTAFold3), read from that project's own training code.

**This is experimental research code.** Every piece is checked against its reference (see "What is verified"), but
the training programs have only been run as short checks: 20-60 step smoke runs on one structure, and one 150-step run
on a 54-datapoint set. No model has been trained to completion with them. Some details of each recipe are not matched
(see "Limits"). A checkpoint they write is not read by the inference ports.

## What it does

**Differentiable today** (C++/CUDA headers in this folder; forward and backward into every parameter and input):

| port | what has a backward |
|---|---|
| AlphaFold 2 | the whole model: input embedder, extra-MSA and main Evoformer stacks, template embedders (monomer and multimer), structure module with side chains, every head |
| AlphaFold 3 lineage (af3, boltz2, protenix2, intellifold2, rosettafold3, opendde, openbind0, mol1, chai1) | input embedder, template embedder, MSA module, pairformer, diffusion denoiser, distogram and confidence heads; OpenDDE's structural tokens and its own confidence head |
| ESMFold2 | trunk, language-model shim, inputs embedder, atom stack, diffusion module, MSA encoder, confidence head |
| ESM-C / ESM2 | the towers, ESM-C's sequence head, a masked-LM loss |
| MSA Pairformer | the whole model, both contact heads and the LM head |
| BioEmu2 | trunk and denoiser |
| RFD4-Proteina | trunk (one cycle) and autoencoder |

Not differentiated: rf3's chirality term (a constant input to the denoiser), a template's geometry and a sampler's
coordinates.

**Training programs** (each its own binary, sharing one core):

| program | trains | recipe | stages (`--stage=`) |
|---|---|---|---|
| `train-of3` | openbind0 (default; OpenBind-0 is OpenFold3 v0.5.0), af3, boltz2 (`--family=`) | OpenFold3's | `initial` (default), `finetune1`, `finetune2`, `finetune3` |
| `train-boltz2` | boltz2, on Boltz-2's own parameters | Boltz-2's | `structure` (default), `confidence` |
| `train-protenix` | protenix2 (Protenix-v2) | Protenix's | `initial` (default), `finetune1`, `finetune2`, `finetune3` |
| `train-mol1` | mol1 | Protenix's, with Mol-1's settings | as `train-protenix` |
| `train-rf3` | rosettafold3 | RoseTTAFold3's | `structure` (default), `confidence` |
| `train-af2-smoke` | AlphaFold 2's stack | a test loop: perturbed weights trained back | - |

There is no AlphaFold 3 recipe (DeepMind never published its training), so `train-of3 --family=af3` trains AF3's
parameters by OpenFold3's recipe. chai-1 and OpenDDE cannot be trained yet: the core refuses them.

A step follows its recipe: the crop, the MSA, template and conformer draws, the trunk's cycles (the gradient through
the last), the noised diffusion samples, the rollout for the confidence head where the recipe has one, the truth's
permutation, the recipe's losses and weights, then clipping, Adam and an EMA of the weights.

## Quick start

Build from the repository root (each training program needs NCCL):

```
bash build.sh featurise
nvcc -O2 -std=c++17 -arch=sm_80 --default-stream per-thread -o grad/train-of3 grad/train_of3.cu \
  -lcublas -lcublasLt -ldl -lcurand -lnccl
```

The same line builds `train-boltz2`, `train-protenix`, `train-mol1` and `train-rf3` from their `.cu` files. Set
`-arch=` to your card (sm_80 is an A100). Adding `-DGRAD_F64` builds a float64 copy, which only the gradient checks use.

Get weights and build a training example from a deposited structure (the example builder needs a Python with gemmi,
RDKit and numpy):

```
cpp/featurise/fetch-weights --weights-dir=weights openbind0      # prints "openbind0: <bundle directory>"
cpp/featurise/fetch-weights --weights-dir=weights ccd            # the chemical component dictionary
mkdir -p ccd && cp weights/ccd/components.cif ccd/
mkdir -p work && zstd -d fixtures/rcsb/6mrr.cif.zst -o work/6mrr.cif
python3 grad/make_of3_example.py work/6mrr.cif work/6mrr --family=openbind0
```

Train (here 20 short steps at the gate's smoke settings; `--smoke` reports whether the loss halved):

```
grad/train-of3 --bundle=<bundle directory> --examples=work/6mrr/example.txt \
  --steps=20 --samples=4 --lr=1e-4 --warmup=1 --batch=1 --smoke
```

## Input

- **Weights** (`--bundle=<dir>`): a LocalFold bundle directory (a `manifest.json` and its shards, such as
  `model-openbind0-f32`, the default) or an af3-any-model weights directory as `fetch-weights` downloads it. The
  measurements here use float32 bundles; the RTX PRO 6000 runs used the int8 weights. Nothing is downloaded by the trainer.
- **Examples** (`--examples=<file>`, required): one line per datapoint,
  `input truth [resolution=X] [weight=W] [preferred=i[,j]] [perms=P] [set=S]`, drawn by weight. `input` is a
  featurised input directory, `truth` the atom coordinates. `set=` is the dataset the line belongs to: `pdb`,
  `monomer`, `rna`, `disordered`, `afdb` (distillation sets turn the confidence losses off).
- **Building examples**: `grad/make_of3_example.py <entry.cif> <out dir> --family=<family>` writes the job, the
  truth, the featurised input and `example.txt` (a line per chain and per interface, weighted as AF3's paper weighs
  them). Its options: `--a3m-dir=<dir>` (precomputed alignments, `<chain>.a3m`, and `<chain>.uniprot.a3m` for pairing
  by species), `--search` (the ColabFold MMseqs2 server), `--rcsb-templates` (templates released at least 60 days before
  the entry; not for mol1 or rosettafold3, which train without), `--distillation=monomer|rna|afdb` (a predicted model of one chain), `--set=`, `--n-clust=`, `--whole`,
  `--mirror` (rosettafold3), `--af3-filters`, `--ccd=<components.cif>`.
- **Building a set**: `grad/make_of3_dataset.py --ids=<ids or file> --out=<dir> [--val=<ids>] [--search]
  [--max-resolution=9] [--released-before=YYYY-MM-DD] [--mmseqs=<binary>] [--reuse]` fetches entries from RCSB,
  filters them as AF3 filters its PDB set, clusters the chains and writes `train.txt` (for `--examples`) and `val.txt`
  (for `--val`).
- **Per recipe**:
  - `train-boltz2` needs `--source=<map>`, Boltz-2's own parameters behind the bundle, made once by
    `grad/make_boltz2_map.py --ckpt <boltz2_conf.ckpt> --af3am <sokrypton/alphafold3 checkout> --bundle <boltz2 bundle> --out <dir>`
    (it needs a JAX environment). Checkpoints then carry Boltz-2's own parameter names.
  - `train-rf3` needs RF3's chirality centres on each example: run `grad/rf3_chirals.py <example dir>` in a Python
    with RosettaCommons' atomworks installed (and on `<example dir>/mirror` for a `--mirror` example).
  - Protenix's fine-tuning stages read covalent ligand bonds, which the example builder writes (`bonds=`).

## Options

The five training programs share these flags. An unknown flag is refused, including another recipe's.

| flag | default | what it does |
|---|---|---|
| `--bundle=<dir>` | `model-openbind0-f32` | the weights |
| `--family=<name>` | the recipe's | the AF3-lineage family the bundle is |
| `--examples=<file>` | (required) | the training lines |
| `--steps=<n>` | 30 | optimiser steps, each of `--batch` examples (the log has a `step` line an example) |
| `--batch=<n>` | the recipe's global batch over the ranks (OpenFold3 256, others 1) | examples per optimiser step |
| `--samples=<n>` | the recipe's (OpenFold3 48, Boltz-2 32, Protenix 64, Mol-1 48, RF3 48) | diffusion samples a step |
| `--sample-batch=<n>\|auto` | 8 | diffusion samples a denoiser pass; `auto` fits as many as free memory holds |
| `--crop=<n>` | the recipe's (384; the fine-tuning stages 640 or 768) | tokens a crop |
| `--max-recycles=<n>` | the recipe's | a step runs 1 + U{0..n} cycles |
| `--lr=<x>`, `--warmup=<n>` | the recipe's | peak learning rate and warmup steps |
| `--seed=<n>` | 1 | the random draws |
| `--init=bundle\|of3` | `bundle` | start from the weights, or from OpenFold3's initialisation |
| `--source=<map>` | none | step Boltz-2's own parameters (`train-boltz2`, or `train-of3 --family=boltz2`) |
| `--save=<file>`, `--save-every=<n>`, `--resume=<file>` | none | checkpoint (weights, Adam's moments, the EMA) and resume |
| `--val=<file>`, `--val-every=<n>` | none | validate the EMA weights (all-atom lDDT) |
| `--val-samples=<n>`, `--val-steps=<n>`, `--val-crop=<n>` | 5, 200, uncropped | the validation rollout |
| `--tf32` | off | GEMMs on the tensor cores in TF32 |
| `--bf16` / `--fp32` | the trunk in bf16 | the trunk's precision; `--fp32` makes everything float32 |
| `--bf16-confidence` | off | the confidence head in bf16 too (less memory) |
| `--offload-pairs` | off | keep the trunk blocks' saved pair inputs in host memory |
| `--transition-chunk=<x>` | 64 | transitions computed in chunks of this many million hidden elements |
| `--no-ckpt`, `--max-kept-saves=<n>` | recompute, keep what fits | activation recomputation of the trunk blocks |
| `--diffusion-saves=auto\|keep\|recompute` | `auto` | whether the diffusion transformer's saves are kept |
| `--no-dropout` | dropout on | train without dropout |
| `--world=<n> --rank=<r> --rendezvous=<dir> [--dp=nccl\|files]` | one process | data parallel: one process a rank, NCCL by default |
| `--smoke` | off | the gate's check: measure the loss on the first example before and after, and require it to halve |

Recipe flags:

| program | flag | what it does |
|---|---|---|
| `train-of3` | `--stage=initial\|finetune1\|finetune2\|finetune3` | OpenFold3's training stage |
| | `--bond=<w>` | the bond loss weight |
| | `--conditioning-prob=<p>`, `--confidence-emb-prob=<p>` | OpenFold3's conditioning and confidence-embedding keep probabilities (0.8) |
| `train-boltz2` | `--stage=structure\|confidence` | Boltz-2's training stage |
| | `--crop-atoms=<n>` | the atom cap of a crop (3,456) |
| | `--templates` | turn templates on (Boltz-2's own config has them off) |
| | `--pocket-prop=<p>`, `--contact-prop=<p>` | pocket and contact conditioning proportions, in [0, 1) |
| `train-protenix`, `train-mol1` | `--stage=initial\|finetune1\|finetune2\|finetune3` | Protenix's training stage |
| `train-rf3` | `--stage=structure\|confidence` | RF3's training stage |
| | `--mirror-prob=<p>`, `--atomize-prob=<p>` | the mirror-image and residue-atomisation probabilities (RF3's are 0.02 each) |

`train-af2-smoke <dump> [--steps=60] [--lr=3e-4] [--tf32]` trains a three-block AF2 stack back from perturbed weights.

Advanced options (checks and diagnostics; `k` is an example's index, and `--steps=0` stops after the check):

| flag | what it does |
|---|---|
| `--check-step=k` | the whole training step against central differences (float64 build) |
| `--check-bf16=k` | bf16 gradients against float32, held to a TF32 control |
| `--check-ckpt=k` | recomputed blocks against kept saves |
| `--check-batch=k` | batched diffusion samples against one at a time |
| `--check-chunk=k` | chunked transitions against whole ones |
| `--check-perm=k` | the truth permutation recovers a disguised entry |
| `--check-conformers=k` | conformer draws vary and keep their bonds |
| `--check-tc-bwd=k`, `--no-tc-bwd` | the Blackwell grid-attention backward against the other, and turning it off |
| `--same-draws` | every rank takes rank 0's examples and draws (checks the averaging) |
| `--mem` | memory after each phase of a step |
| `--profile` | the last step's kernels by GPU time |

## Gradients through a trained model (design)

A design or hallucination loop differentiates a trained model with respect to its inputs: the weights stay fixed. Three
switches serve it (shown on AlphaFold 2's main Evoformer stack, `af2::Stack`; `grad/test-af2-frozen` checks and times them):

| switch | what it does | measured (8 blocks, L 256, S 128, A100) |
|---|---|---|
| `allocParamFrozen` / `freezeParams(Params&)` (core.cuh) | parameters with no gradient buffer: every weight-gradient kernel skips them | backward 330 -> 241 ms in float32 (1.37x), 81.5 -> 69.6 ms in BF16 (1.17x); input gradients bitwise those of the full backward |
| `setDeterministic(true)` (core.cuh) | dQ and the attention-bias gradients summed in fixed point, cuBLASLt's algorithm not timed: every run and process gives the same bits | +6% on the float32 backward, none measurable in BF16 |
| `af2::Stack::forwardOnly` | a pass no backward follows (a stopped recycle): nothing kept for a backward | the same time; frees what a forward keeps (16.5 GiB in float32, 9.0 GiB in BF16 here) |

**Against JAX, 48 blocks** (`compare_af2_stack_jax.py` writes the input, model_1_multimer_v3's main stack and JAX's
answers in float64, float32 at 'highest' and its BF16 mode; `grad/compare-af2-stack <dump>` runs the native stack
frozen and deterministic). At L 128, S 64 on an A100, the input gradients' relative error against JAX float64:

| | d msa | d pair | forward + backward |
|---|---|---|---|
| JAX float32 (highest) | 6.3e-4 | 5.5e-4 | 702 ms |
| native float32 | 6.3e-4 | 5.4e-4 | 550 ms |
| JAX BF16 | 18.2% | 15.9% | 290 ms |
| native BF16 | 13.5% | 12.0% | 178 ms |

Through 48 blocks bf16's rounding grows into a gradient ~15% from float64 in either program, and two BF16 programs
are as far from each other (19.4% / 17.2%) as JAX's BF16 is from its own float32: a BF16-against-BF16 difference of
that size is bf16, not a defect.

**As one CUDA graph** (what an XLA FFI custom call marked command-buffer compatible gets): a whole stack forward and
backward captured on a stream of its own replays bitwise as launched. Capturing a process's first call needs
`setDeterministic(true)` (a timed GEMM plan synchronises), `ARENA.growable()` (the arena then maps memory as it grows,
which capture allows; the default chunked arena's `cudaMalloc` it does not) and `af2::Stack::prepare(S, L)` once before
capturing (the stack's buffers, its keep arena made growable, cuBLASLt's workspace); otherwise one launched call first
does all of it. Inside a caller's capture the stack's backward captures nothing of its own.

**The AF3 lineage** takes the same switches through the shared code. Its pairformer block is checked in
`test-af2-frozen`, and the whole denoiser (atom encoder, transformer, decoder, conditioning) in `test-af3denoise
--deterministic` for af3, boltz2, chai1, mol1, opendde and rosettafold3: two backwards bitwise equal, a frozen one
bitwise theirs, and the forward and backward captured as one CUDA graph and replayed twice bitwise the launched run.
BioEmu2's trunk and denoiser are checked the same way (`test-bioemu2trunk --deterministic`, `test-bioemu2den`).

`setDeterministic` covers the **parameter** gradients too, for training as well as design: every reduction into a
weight or an activation that more than one thread block adds to - bias and LayerNorm column sums, the atom-level
scatters (an atom's gradient into its token, a key's into its query, the atom pair's row and column sums, OpenDDE's
structural tokens into their parents), embedding tables, the attention-bias projections - is summed in fixed point
(`FixedSum`, and for kernels with several weight targets the capture-safe `FxScope` table, core.cuh). Measured run to
run: 0 of 5.5 M parameter-gradient values differ on the AF2 stack, 0 of 3.1 M on the AF3 pairformer block, 0 of
138-280 M on each AF3-lineage denoiser, 0 of 424 M on BioEmu2's denoiser and 0 of 86 M on its trunk. Every module's
weight-gradient kernel skips a frozen weight.

Without `setDeterministic`, the flash attention backward's float atomics make two runs differ in the last bits; through 48
blocks and a whole design call that grows to a visible difference, so compare runs with it on. To judge BF16, hold it
against float32 on the same inputs rather than against another BF16 implementation: per block, its input gradients
are 1.6-2.6e-2 from float32 (PyTorch's bf16 autocast on the same blocks: 1.9-2.7e-2), and two different BF16 programs
can each be that far from float32 in different directions. (A JAX float32 reference wants
`jax.default_matmul_precision('highest')`: its default TF32 matmuls are ~0.5% off float64.)

## Output

- A log line a step on standard output: the loss and its parts, the gradient norm and the step's time.
- With `--save=<file>`: a checkpoint of every parameter by name, with Adam's two moments and the EMA (about 5.9 GB for
  OpenBind-0). For OpenFold3's in-order monomer set its draw position is saved beside it (`<file>.order.<rank>`), and a
  resume without it is refused.
- With `--val=`: validation lDDT (mean, best, and the confidence head's top-ranked sample).
- In data-parallel runs rank 0 writes the log, the checkpoint and the validation.

## Weights and licences

The trainer reads the same weights as the inference ports, and each carries its authors' licence (see the top-level
README). Statements specific to training:

- AF3's weight terms allow modifying the parameters and forbid training on AlphaFold 3's OUTPUT, so a training set
  must hold no AF3 prediction (make_of3_dataset.py's are deposited structures).
- Protenix-v2: the weights used here are those of its first, open release. Its code is Apache 2.0.
- RF3's training code is public (RosettaCommons' Foundry and AtomWorks, BSD 3-Clause).

## What is verified

Every component has two checks: its float32 forward against the port it shadows (or the reference itself), and its
float64 backward against central differences of that same forward (`gradcheck.cuh`). Per-tensor figures are in the
development notes.

| component | checked against |
|---|---|
| AF2 Evoformer block and stacks | af3-any-model's JAX `jax.vjp` in float64 |
| AF2 whole model, embedder and heads | af3-any-model's JAX on a real input |
| AF2 structure module | the AF2 port's float32 path on real trunk outputs; as AF2 trains it (every iteration's side chain, the rotation's stopped gradient), DeepMind's own module under `jax.vjp` in float64 |
| AF2 template embedders | the AF2 port's float32 path, on real trunk outputs |
| AF2 training losses (`af2loss.h`, for the trainer in progress) | DeepMind's own loss functions under `jax.grad` in float64, on a crystal's truth |
| AF3-lineage blocks, denoiser, embedder, templates, confidence head (nine families) | the af3 port's float32 path |
| OpenDDE structural tokens and confidence head | the af3 port, on 6MRR |
| ESMFold2 atom stack, trunk glue, confidence head | the ef2 port and the vendor's own float32 tensors on 6MRR |
| ESM-C, MSA Pairformer, BioEmu2, RFD4-Proteina | each port's float32 path |
| Training trunks (openbind0, af3, boltz2, mol1, rosettafold3) | the af3 port's trunk, pass 0 and three recycled passes |
| Losses (OpenFold3, Boltz-2, Protenix, RF3) | each project's own loss functions, imported and called |
| Crops, truth permutations, symmetry corrections | Protenix's, Boltz-2's and RF3's own code under replayed draws; OpenFold3's by recovering a disguised entry |
| The whole training step | central differences in float64 (`--check-step`) |
| bf16 training | float32, against a TF32 control on the same example (`--check-bf16`) |
| A training loop | each recipe's smoke run (6MRR, and 6OIM for some stages): the loss above its floor must halve |

## Speed

One training step (forward, losses and backward) on 1AON cropped to each length, 1024 MSA rows and 48 diffusion
samples, no recycles, against OpenBind-0's own PyTorch training (OpenFold3 v0.5.0); times in seconds, peak memory
in GiB. train-of3 ran with `--tf32 --bf16 --offload-pairs --bf16-confidence --sample-batch=auto`, reading the int8
weights on the RTX PRO 6000 and the float32 bundle on the others. `grad/bench_train.sh` measures the train-of3 step on
your card.

Time per step, seconds:

| tokens | A100: OpenBind-0 | train-of3 | speed-up | GH200: OpenBind-0 | train-of3 | speed-up | RTX PRO 6000: OpenBind-0 | train-of3 | speed-up |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 6.3 | 2.02 | 3.1x | 4.3 | 1.19 | 3.6x | 3.24 | 2.09 | 1.6x |
| 384 | 12.0 | 3.24 | 3.7x | 6.2 | 1.71 | 3.6x | 6.88 | 3.33 | 2.1x |
| 512 | out of memory | 5.13 |  | 10.0 | 2.61 | 3.8x | 13.0 | 5.35 | 2.4x |
| 640 |  | 7.69 |  | 16.2 | 3.91 | 4.1x | 22.1 | 7.87 | 2.8x |
| 768 |  | 11.0 |  | out of memory | 5.54 |  | out of memory | 10.9 |  |
| 896 |  | 16.0 |  |  | 7.70 |  |  | 14.7 |  |
| 1024 |  | out of memory |  |  | 9.80 |  |  | 18.9 |  |
| 1280 |  |  |  |  | 16.8 |  |  | 30.4 |  |
| 1536 |  |  |  |  | 30.5 |  |  | 47.1 |  |
| 1792 |  |  |  |  | out of memory |  |  | out of memory |  |

Peak memory, GiB (blank where the step ran out of memory):

| tokens | A100: OpenBind-0 | train-of3 | GH200: OpenBind-0 | train-of3 | RTX PRO 6000: OpenBind-0 | train-of3 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 14.1 | 15.5 | 14.1 | 15.2 | 14.3 | 22.6 |
| 384 | 29 | 18.3 | 27.3 | 19.5 | 27.1 | 32.1 |
| 512 |  | 21.5 | 45.7 | 24.2 | 46.5 | 42.0 |
| 640 |  | 26.9 | 70.1 | 28.7 | 66.7 | 45.9 |
| 768 |  | 32.8 |  | 32.9 |  | 47.6 |
| 896 |  | 38.9 |  | 40.0 |  | 62.0 |
| 1024 |  |  |  | 49.2 |  | 72.8 |
| 1280 |  |  |  | 69.6 |  | 82.5 |
| 1536 |  |  |  | 93.2 |  | 92.2 |

One block's backward at training crop sizes on an A100, in ms, against PyTorch 2.7:

| block | float32 | TF32 | **bf16** (`--bf16`) | PyTorch eager, bf16 autocast | PyTorch `torch.compile`, pure bf16 |
|---|---:|---:|---:|---:|---:|
| AF2, L 256, S 128 | 38.1 | 17.6 | **7.22** | 32.6 (4.5x) | 12.7 (1.76x) |
| AF2, L 384, S 128 | | | **14.78** | | 26.3 (1.78x) |
| AF3 pairformer, n 384 | 46.3 | 26.1 | **10.9** | 48.0 (4.4x) | 19.6 (1.80x) |
| AF3 pairformer, n 768 | | | **51.6** | | 128.9 (2.50x) |

AF2's 48-block stack at L 256, forward then backward, in ms:

| | forward | backward | step |
|---|---:|---:|---:|
| every block replayed before its backward | 317 | 676 | 993 ms |
| ...each block's replay and backward one CUDA graph (`graphs`, on a capturable stream) | 318 | 657 | 975 ms |
| ...and **keep tiers** (17 of 48 blocks kept, their backward with no replay) | 318 | 549 | 867 ms |
| ...out-of-place residual links, bf16 LayerNorm-input saves, the trimul's smaller save (20 kept) | 306 | 510 | 816 ms |
| ...and the **graded keep** (19 whole blocks kept, the other 28 keep their attentions' outputs) | 306 | 495 | 801 ms |
| ...the triangle multiplication's projection fused with its prep; the LayerNorms read their transposes | 289 | 485 | **774 ms** |
| ...and the opt-in **bf16 residual states** (`Block::bf16Res`) | 280 | 479 | 759 ms |

## Limits

- **Experimental**: short checks only, as said at the top. There is no converter from a checkpoint back to an
  inference bundle.
- **Not trainable yet**: chai-1 and OpenDDE (the core refuses them); Mol-1's constraint embedder.
- **Recipe details not matched**: OpenFold3's validation ranking (mean pLDDT is used here); Boltz-2's confidence-stage
  data settings (the checkpoint does not record them); Protenix's coupled weight decay of 1e-8, and its learning-rate
  schedule's first decay (this trainer's comes one step later); on several GPUs Boltz-2 clips the gradient after averaging, this trainer before it.
- **Data not built here**: OpenFold3's disordered set (`set=disordered` trains what it is given); RNA alignments
  (nhmmer's, supplied precomputed); Boltz-2's taxonomy-based MSA pairing.
- **Open checks**: Mol-1's float64 whole-step check (one tensor is off and unexplained; it is not in the gate), and
  a mirror image's float64 whole step for RF3 (too large for 40 GB in float64).
- **Multi-GPU**: the NCCL transport has run only at one rank; two ranks were tested through the file transport on one
  GPU.
- **Boltz-2's bundle** predates the converter's DNA `N` tensors, so a DNA `N` uses the wrong row.
- `--offload-pairs` needs the blocks recomputed: not with `--no-ckpt` or `--check-ckpt`.
- `--pocket-prop` and `--contact-prop` refuse 1 (Boltz-2's sampler would never stop).
- `train-boltz2` needs `--family=boltz2` and `--source=`; `train-rf3` needs `--family=rosettafold3` and `chirals=` on
  every example.

## Checking it

```
bash grad/run_gates.sh [--sm=80] [--jobs=16]      # from the repository root; hours
```

It builds every test and training program (`--jobs` builds at a time), then runs each component's two checks, each
recipe's losses against its reference, the whole-step and bf16 checks, and a smoke run per recipe on 6MRR; it ends
with `ALL GATES PASS` or `SOME GATE FAILED`. It needs the weight bundles under the repository root, AF2 data prepared
by the development scripts, and several Python environments for the references (JAX, PyTorch with OpenFold3, Boltz,
Protenix, RF3); a missing bundle or environment is reported, not skipped silently.

The gate is the developers' and expects their layout under `$HOME`:

| path | what |
|---|---|
| `~/venv` | PyTorch, numpy, gemmi, RDKit (the example builder and the OpenFold3 references) |
| `~/.venv-lfjax` | JAX with af3-any-model installed (the AF2 and AF3-lineage references) |
| `~/venv_ef2`, `~/venv_boltz`, `~/venv_protenix`, `~/venv_rf3` | PyTorch with `esm`, Boltz 2.2.1, Protenix and RF3's Foundry installed |
| `~/beta/of3-src`, `~/beta/protenix-src`, `~/beta/boltz-cp`, `~/beta/af3am-src` | source checkouts of OpenFold3, Protenix, Boltz and af3-any-model |
| `~/.boltz/boltz2_conf.ckpt` | Boltz-2's checkpoint |

To run it elsewhere, create these (symbolic links work) or edit the paths at the top of `grad/run_gates.sh`.

ESMFold2's tests read `model-esmfold2-f32/` (`grad/test-ef2`, the MSA-encoder arms) and `ef2/weights` with
`ef2/data-6mrr` (the atom stack, trunk and diffusion arms): the float32 bundle comes from LocalFold's export
(`node cuda/ef2/export_weights.mjs` in a LocalFold checkout writes `ef2/weights`; its `model-esmfold2-f32/` can be
linked in), and `ef2/data-6mrr` is the vendor's 6MRR tensors from the same checkout. Both are git-ignored here.

## Credits

The training recipes are reimplemented from the public training code of OpenFold3 (aqlaboratory/openfold-3), Boltz-2
(jwohlwend/boltz), Protenix (bytedance/Protenix), Mol-1 (a Protenix fork) and RoseTTAFold3 (RosettaCommons' Foundry
and AtomWorks). Several stack-level techniques are bindcraft2's (sokrypton/bindcraft2).

Development notes: [dev/grad.md](../dev/grad.md).
