# grad: development notes

This file holds the development notes of `grad/`, the training side (the backward pass of every port and the training programs); the user guide is [grad/README.md](../grad/README.md).

## Moved from the README (2026-11-30)

The whole former README follows verbatim, in its original order; its own headings name the README section each block came from (the untitled first part is its introduction, then "Status" up to "The reference-free gate"). Its speed tables also remain in the README.

# grad: backpropagation for the native ports, for training

Every CUDA port in this tree is forward-only, and fast because of that: fused kernels, int5 weights folded at load,
LayerNorm scales folded into the next GEMM, inputs of a Linear dropped the moment its GEMM retires. Training needs
the opposite of each of those choices, so the training graph is written **beside** each port, not inside it:

- **The inference forward is untouched.** Nothing under `af2`, `af3`, `ef2`, ... includes
  `grad`. A fold compiles and runs exactly as before; every `cuda/*/gate.py` baseline still holds because no
  byte of what it builds changed.
- **Weight gradients as well as input gradients.** bindcraft2's native AF2 (sokrypton/bindcraft2, `native/`) has
  the forward and backward for design, where the weights are frozen: every backward GEMM there is `dX = dY W^T`
  alone, and nothing a `dW` would need is kept. Training needs `dW = X^T dY` too, so the saves are different.
- **Float32 master weights**, read from the original checkpoints (AF2's `params_*.npz`), never the int5 bundles.
- **Memory by rematerialisation**: a stack keeps each block's input and replays one block's forward, with its saves,
  immediately before that block's backward (AF2's `use_remat`). Inside a block every module's backward runs in an
  arena `Scratch` scope, so only the saves and the running gradients outlive it.

## Status

Every port's main network has a training forward and backward. Two gates each (`run_gates.sh` runs all of them):
the float32 forward held to the PORT's own float32 path on its real weights, and the float64 build's backward held
to central differences of that same forward (`gradcheck.cuh`, below) - so the training graph computes what the
port computes, and its gradient is the gradient of that.

Every setting is a flag - no test reads an environment variable, and an unknown flag is refused (`cli.h`):
`run_gates.sh [--sm=80] [--jobs=16]`; on the gradient checks `--verbose` (every tensor's line) and `--rel=<x>` (the
relative step); `test-af2model --extra-rows=<n>`; `test-af2-block <dump> --gc-rel=<x> --show=<param>`;
`test-af3denoise --falsify --stages --sens --kink --save=<file> --against=<file>`; `test-bioemu2den --layers --sens
--save=<file> --against=<file>`; `test-af2sm --sens`; `test-bioemu2 --bundle=<dir>` (default ~/ported/bioemu2).

| port | what trains | forward vs the port | backward |
|---|---|---|---|
| **AF2** (`af2.cuh`) | Evoformer block, main and extra-MSA stacks, OPM first/last; the rematerialised 48-block stack | JAX `jax.vjp` in float64 (`oracle_af2_block.py`) | <= 3.3e-5, and 0.00-0.03 of the JAX bar |
| **AF2 structure module** (`af2sm.cuh`) | the eight shared-weight fold iterations (IPA with its point and pair terms, the transition, the quaternion backbone update, the dropout) and every iteration's side chain (angles -> the eight group frames -> atom14/atom37 on the last); cotangents on the whole trajectory, the last act, every iteration's angles in both forms, both atom layouts and the last group frames; `stopRotGradient` for AlphaFold 2's own training (off: af3-any-model's folding.py, which the port follows, keeps the rotation's gradient) | `structureModule()` on model_1_ptm and the trunk's real single and pair (data-test59's oracle): act 3.5e-7, rigid 1.8e-7, atom14 1.2e-7 - the port's own sensitivity to a 1e-7 nudge is 3.4e-7; **as AF2 trains it, DeepMind's folding.py generate_affines under `jax.vjp` in float64** (`af2sm_oracle.py`, 2026-11-30): every output <= 3.2e-7, d single 8.6e-7, d pair 5.8e-7, every parameter <= 1.4e-6 (the key's and the pair bias's biases, zero in exact arithmetic, 2.4e-6 of their weights'); with the stop off d single reads 0.71 against it | 51 tensors <= 3.5e-7, and with the dropout 7.7e-7 |
| **AF2's whole model** (`test_af2model.cu`: af2io + af2 + af2sm) | one pass end to end: the embedder, the extra-MSA stack, the main stack, the single, the structure module, every head - the composition a loss trains through | **af3-any-model's JAX** (data-test59, pass 0, 4 + 48 blocks, 512 + 1,024 rows): the pairs <= 4.3e-7, the msa 1.7e-6, trajectory 4.0e-7, atom14 3.5e-7, every head's logits <= 8.7e-7; a step 593 ms forward, 2,037 ms backward | 255 tensors <= 9.0e-5 through the whole composition (each stack a block), 1,024 extra rows |
| **AF2 embedder and heads** (`af2io.cuh`) | the input embedder (msa_feat and target projections, left/right singles, the recycled position's distogram, the recycled pair and first-row norms, both relative encodings, the extra MSA) and every head (single, pLDDT, PAE, distogram, masked MSA, experimentally resolved) | **af3-any-model's JAX itself** (af2/oracle.py's dump): embedded msa 1.5e-9, pair 2.9e-8; the heads on JAX's own representations 0 (PAE, distogram: the same bits) to 2.8e-7 | 37 tensors <= 1.1e-6, both relative encodings |
| **AF2's template embedders** (`af2tmpl.cuh`) | the multimer's (nine pair-input projections and the query's, the pair stack in its order, the ReLU mean, the projection) and the monomer's (embedding2d, the stack with both attentions first, the pointwise attention over templates); the template torsion rows into the MSA | `templateEmbedding` on 1BRS with a template: 1.2e-7; `templateEmbeddingMonomer` on 5CAJ: 2.3e-7; `templateRows` 0 | 129 and 114 tensors <= 4.1e-5, two templates (the second moved 0.7 A) |
| **AF3 lineage**, nine families (`af3.cuh`, `af3diff.cuh`) | pairformer block (sequential, chai-1's parallel, Mol-1's PairMixer), MSA block (AF3, update-first, chai-1 grouped), the 24-block diffusion transformer (AdaLN, chai-1's raw AdaLN, Boltz-2's up-gate, rf3's q/k norm and noResidual) | `pairformerBlockAt`, `msaBlock`, `diffusionTransformer` <float>: 2e-7..3.3e-5 on af3, boltz2, protenix2, intellifold2, rosettafold3, opendde, openbind0, mol1, chai1 | <= 8.5e-6 under every dialect switch |
| **AF3 lineage: the whole denoiser** (`af3denoise.cuh`) | D(x, sigma) from the trunk's single and pair and target_feat: the diffusion conditioning (relpos, Fourier noise, the split/relpe pair forms), the atom encoder (reference embedding, atom pair and its MLP, the atom stack, aggregation), the transformer, the decoder, EDM's skip/out - into every parameter, the trunk's outputs and x | `denoise()`: af3 8.9e-6, protenix2 1.5e-6, intellifold2 1.7e-6, mol1 1.6e-6, rf3 9.9e-8 (its chirality term as the port computes it, a constant here), chai1 4.2e-6 (its structure-pair conditioning, raw AdaLN, decoder conditioning), opendde 4.9e-7 (on its 130 structural tokens), openbind0 2.0e-4, boltz2 4.1e-4 - the last two the transformer's float32 arithmetic (below) | every tensor of 688 <= 1.1e-5 (af3), at h = 1e-8; chai1 433 <= 6.3e-5; opendde 699 <= 1.2e-5 at h = 1e-7 |
| **AF3 lineage: the input embedder and distogram** (`af3embed.cuh`) | target_feat (its atom encoder and the concatenation; boltz2's atom-only sum of six token tables; chai-1's token embedding with its ESM2 rows, both projections and its encoder - LayerNormed conditioning, the 14-feature biased atom pair, the two-layer MLP, the reference-space mask), z_init (the left/right outer sum, the recycled pair, the relative encoding, the bond terms; chai-1's own relative encoding, chain-entity and declared-bond terms, its first pass recycling z_init and s_init through themselves), s_init and the recycled single, the MSA embedding (chai-1's 41 columns), the distogram head (chai-1's MLP form) | `buildTargetFeat()` and `embed<float>()`'s z_init seam, single and msa on pass 0: <= 3.1e-7 on af3, protenix2, intellifold2, rosettafold3, opendde, openbind0, mol1, boltz2 (7.3e-8), chai1 (1.6e-7, its target_feat with ESM2 3B) | 109 tensors <= 2.4e-5 (af3), boltz2 121, chai1 99 <= 8.8e-5 at h = 1e-8 |
| **OpenDDE's structural tokens** (`opendde.cuh`) | the expander (s_inputs and the single gathered from each subtoken's residue with their role embeddings, the split MLP, each structural pair through one of 49 role-pair matrices plus five feature tables, the attention bias), the refiner (four pairformer blocks, the bias on every single-attention head), OpenDDE's own confidence head (the clamped single's norm, s1/s2, the distance bins and raw distance, its blocks, PDE LN(z + z^T), PAE, the slot-major pLDDT) | `expandStructural` + `ddeConfidence` on 6MRR's 130 subtokens: s_inputs and bias exact, the refined pair 2.0e-6, single 4.9e-6, PAE/PDE/pLDDT <= 1.1e-6 | 137 tensors <= 6.6e-6 (one block each), the trunk's outputs included |
| **AF3 lineage: the template embedder** (`af3tmpl.cuh`) | the query's LayerNorm and projection, each slot's features (the nine projections with the distogram and geometry, or the fused feature columns; chai-1's bias), the pair-only stack with grid attention (chai-1's parallel), boltz2's outer residual, the output norm (chai-1's per-template coverage), the weighted sum, its ReLU and projection | the template term against `embed()`'s z_init_generic -> z_after_template on 6MRR with its own crystal in two slots: 1.4e-7..2.5e-7 on af3, boltz2, protenix2, intellifold2, rosettafold3, opendde, openbind0, mol1; chai-1 3.3e-7 against `templateEmbedding` alone (its target_feat reads ESM2 3B) | 80-88 tensors <= 9.6e-6 (af3, boltz2, chai1, rosettafold3, protenix2) |
| **AF3 lineage: the confidence head** (`af3conf.cuh`) | target_feat's projections and the pseudo-beta distogram into the pair, its four pairformer blocks, the PDE (AF3's symmetrised-after, protenix2's LN(z + z^T)), PAE and per-atom pLDDT logits; boltz2's re-embedded pair and single (its norms, the relative encoding, the s_inputs projections and their outer product, the 64-bin distance and bond terms) and split intra/inter-chain heads; rf3's parameter-free global norms (target_feat's over 449 columns, its two absent columns through the statistics) and CA distogram; chai-1's 16-bin unmasked distances, its transposed output twins (W + W_T, both trained) and ATOM37 pLDDT | `confidenceHead()`'s expectations: PAE/PDE <= 4.5e-6 on af3, protenix2, intellifold2, openbind0, mol1, boltz2 (4.8e-7), rf3 (1.6e-7), chai1 (1.5e-6); pLDDT held to 4x the port's own sensitivity (below) | 219 tensors <= 5.5e-6 (af3), boltz2 433 <= 4.1e-6, rf3 237 <= 1.9e-5, chai1 227 <= 5.5e-6 |
| **ESMFold2** (`af3.cuh`, `msap.cuh`) | pair trunk blocks of the trunk, coda, LM and MSA encoders | `trunkBlock`: 1.9e-7..3.8e-7 | the pairformer's |
| **ESMFold2's atom stack** (`ef2atom.cuh`) | c0 and the sliding-window adaLN-Zero blocks (q/k rms-normed per head and rotated by the 3D RoPE table, the window by valid rank, the live gate, the gated SwiGLU) the inputs embedder and the diffusion module's encoder and decoder share | `prepareAtoms` + `swaBlock` in their float32 arm: <= 9.0e-8; **the vendor's own float32-attention dump**: <= 1.3e-7 | 21 tensors <= 5.5e-7 |
| **ESMFold2's diffusion module** (`ef2diff.cuh`) | one denoiser call: the conditioning pair (its relative encoding, the two transitions) and every token block's bias, the noise-conditioned single, the atom encoder and decoder (the SWA stacks), the 12 adaLN token blocks with pair-biased gated attention and gated SwiGLU, the pooling and broadcast, EDM's combine | `makeDenoiser` + `denoise` in their float32 arm: 1.1e-6 | 349 tensors <= 2.6e-5 |
| **ESMFold2's trunk glue** (`ef2trunk.cuh`) | the language-model shim (the softmax mix of all 37 hidden states - their cotangents go back into the tower through `towerBackward`'s `dstate` - the projection, the zero row of a token the tower never saw, the pair MLP over `[a*b \| a-b]`, rebuilt a block of rows at a time in the backward rather than kept), the inputs embedder (c0, the windowed atom stack, toToken, the masked pool, the tail), z_init (the outer sum, the relative one-hot, the bonds, lm_z), both recycles (the experimental tier's `Linear(LN(z)) + z_init`; the parcae recycle's lmEncoder over the dropped-out pair, the per-channel decay, the readout and the coda - with the port's own dropout draw, so a seed drops what it drops), the full ESMFold2's MSA encoder (the embedding and s_inputs' projection, the count-clamped outer product, the unmasked pair-weighted averaging, the transition, the pair block), the distogram | **the vendor's own tensors** on 6MRR (its float32-attention dump): lm_z 1.8e-7, s_inputs 1.0e-7, z_init 5.7e-8, all four passes in <= 1.2e-7 and out <= 9.5e-7, the distogram 5.2e-7; `foldingTrunk` 7.4e-7. The parcae recycle against `foldingTrunk` (deterministic, its parameter): ESMFold2 4.1e-5, ESMFold2-Fast 1.2e-4 - the port moves 4.1e-5 and 5.5e-5 by itself for a 1e-7 nudge of these random inputs, and the bar is 4x that. The MSA encoder against `msaEncode` on a real 59-residue alignment's first 1,024 rows: 1.9e-7 | 67 tensors <= 1.3e-5 (experimental), 114 <= 1.9e-5 (parcae, dropout on), the inputs embedder's 22 <= 3.0e-6, the MSA encoder's 140 <= 8.3e-6 (a column mask on) |
| **ESMFold2's confidence head** (`ef2conf.cuh`) | Synthyra's head: the four s_inputs projections and their outer product, the normalised trunk pair with z_init's relative and bond tables (shared parameters, both gradients), the distance embedding, four pair-only blocks around a residual, the row-attention pooling, the per-slot pLDDT tables, the PAE | **the vendor's own tensors** on 6MRR: per-atom pLDDT 7.2e-8, PAE logits 4.6e-7; `confidenceHead` 9.4e-8 | 102 tensors <= 4.5e-6 |
| **ESM-C / ESM2** (`plm.cuh`) | the towers, ESM-C's sequence head, a masked-LM cross entropy | `esmcTower`, 36 layers: 5.8e-7 | <= 5.3e-7 |
| **MSA Pairformer** (`msap.cuh`) | its layer: PWA, transition, query-biased OPM (differential sequence weights), pair block | the port's float32 path: <= 4.2e-7 | 2.6e-6 |
| **MSA Pairformer's whole model** (`msapmodel.cuh`) | the MSA embedding, the initial pair (relative position over the break-shifted index, the bond), the layers, both contact heads (Cb, ConFind) at their layers and the LM head on the query row | `msaEmbedK`, `pairInitK`, `contacts()`, `lmHead()`: 0 to 1.5e-7 (the layers: the row above) | 115 tensors <= 2.8e-6 |
| **BioEmu2** (`bioemu2.cuh`) | MSA layer and PairMixer layer (Boltz modules, stacked (out, in) weights) | `pairWeightedAveraging`/`transition`/`outerProductMean`/`trimul`: <= 2.1e-6 | <= 2.1e-6 |
| **BioEmu2's denoiser** (`bioemu2den.cuh` on `tape.cuh`) | the static context (the pairwise conditioner's pair and relative encoding, the atom features, the windowed atom pair's geometry, token term and MLP tail, every layer's window and token biases, the single conditioner's static half, a's trunk half) and one D(x, sigma): the single conditioning, 16 dual-stream layers (windowed and full conditioned attention, the coupling mixers), the readout | `staticContext` + `denoise()` float32: the context <= 1.1e-7, D 5.7e-5 at sigma 5 and 5.3e-6 at 40; d/dx against the port's own vjp tape (jax.grad's) at float32's floor (below) | 709 tensors <= 7.6e-5, the context's weights and the trunk's three inputs included |
| **BioEmu2's trunk** (`bioemu2trunk.cuh`) | the input embedder (the per-atom features, the windowed pair and its tail, three windowed conditioned layers - on the tape - the mean over each token's atoms, the tail columns), s_init and z_init (the method rows, the bonds, the contact conditioning's class vectors and its threshold encoder through its Fourier features, the relative encoding), the recycle, the MSA embedding, the MSA and PairMixer layers, the distogram | `inputEmbedder` + `trunkInit` + two `trunkPass` + `distogram`, float32, on 6MRR: s_inputs 1.0e-7, z_init 6.5e-8, the pair 2.4e-7, the distogram 1.2e-6 | 161 tensors <= 5.0e-5 (one MSA layer, two PairMixer layers, contact classes on some pairs) |
| **RFD4-Proteina** (`rfd4p.cuh`) | token layer (RMS AdaLN, pair-biased attention, SwiGLU, output scales) and pair update | `tokenLayer`/`pairReprUpdate` <float>: 5e-8 / 1.6e-7 | 1.9e-6 |
| **RFD4-Proteina's whole trunk** (`rfd4trunk.cuh`) | one cycle: the conditioning and its two SwiGLU transitions, s_init, z_init (the pair factory's RMS-normed projection adaLN-conditioned on the pair condition), the 14 token layers and 7 pair updates, the CA, local-latent, sequence and insertion heads | `forward()` FP32, one recycle, on a real 54-token input: every stage and head <= 4.4e-7 | 93 tensors <= 1.9e-6 |
| **RFD4-Proteina's autoencoder** (`rfd4ae.cuh`) | the layer both halves share (LayerNorm throughout, no pair bias, the zero conditioning's one-row gammas, betas and gates - whose weights train through that row), the decoder's features (two embedding tables) and three heads, the encoder's per-atom features (three tables) and mean / log-scale head | `decode()`: every layer <= 1.5e-5 (the port's own floor for this near-uniform softmax), heads <= 8.5e-6; `encode()`: <= 4.7e-7 | 69 + 35 tensors <= 4.2e-6 |

Found by the whole-model gate: the global column attention's backward kept H S reals in shared memory, past a launch's
48 KB at AF2's 5,120 extra rows in float32 (1,000 in float64) - the launch failed unchecked and the extra stack's
gradients were whatever the buffers held, while every single-block gate (small S) passed. ESMFold2's confidence pooling
had the same shape at 6,144 tokens; both are global buffers now.

Every CUDA model's forward now has a backward here; what is not is said in each header (e.g. rf3's chirality term is a
constant input to the denoiser, a template's geometry and a sampler's coordinates take no gradient).

Also: AdamW (`adam.cuh`); `train-af2-smoke` - real weights perturbed 10% and trained back, loss 918 -> 14.7 in 60
steps. 🔴 **Training is one core and a recipe per method, each its own binary** (2026-11-11): `train_core.cuh` holds
what every method shares - the network composed from the bundle, the example's preparation, the step, the sample
batching and memory planning, the optimiser, the checkpoints, data parallelism, validation - as a template over a
recipe, which decides only what is the method's: its crop settings, the rollout's sampler and steps, the truth each loss
reads, the losses and their weights, which parameters train, its learning rate, its smoke gate's question.
`train-of3` is OpenFold3's recipe (`recipe_of3.h`), `train-boltz2` Boltz-2's (`recipe_boltz2.h`, below),
`train-protenix` Protenix's (`recipe_protenix.h`, below: OpenFold3's recipe with Protenix's differences overridden); each
takes only its own flags (`--bond` the first, `--stage` the second) and refuses another's by name. There is no AlphaFold 3
recipe - DeepMind never published its training - so AF3's parameters train by OpenFold3's. The split moved no number:
the smoke runs read as they did, 6MRR af3 0.3598 -> 0.1206, boltz2 0.330 -> 0.075 and 1.350 -> 1.135 (0.073 and 1.166
since Boltz-2's own crop, whose draws move the random stream).

🔴 **THE TRAINING AUDIT (2026-11-11): THREE INDEPENDENT REVIEWS, ONE A RECIPE, AGAINST EACH REFERENCE'S OWN CODE - AND
WHAT THEY FOUND, FIXED.** The losses, the symmetry corrections and the crops held; what fed them did not. In the core
(every recipe): dropout masks were a step's, so every recycle reused them (each reference draws a mask a call) - fresh
now, the last cycle's kept for the backward's recomputation; every recipe trained on OpenFold3's 1024 MSA rows a cycle
at FULL depth, where all three draw the depth (now each recipe's MSA draw, below); an unresolved atom entered the
diffusion as origin-plus-noise, which none of the three does; the template draw was OpenFold3's for all three and wrong
for OpenFold3 too (l capped at the four stored slots: `af3-featurise --template-slots=20` and twenty RCSB hits a chain
now); a tensor no example of a step touched still took an optimiser step. Each recipe now, against its reference -
- **`train-of3` (OpenFold3)**: `initial_training.yml`'s `use_conditioning_prob` 0.8 (the diffusion conditioning on zero
  trunk outputs a step in five, the atom encoder still reading the trunk single) and `use_confidence_emb_prob` 0.8 (the
  trunk pair into the confidence head zeroed) - both absent before; `subsample_main` (each chain's main MSA cut to
  k ~ U{1..N} rows a step, the paired block kept) before the per-cycle 1024; an unresolved atom's noisy input 0
  (`xl_noisy * atom_mask`); templates min(U{0..l}, 4) at random over up to twenty hits, none for a chain under five
  tokens in the crop; the dataset mixture (weighted-pdb 0.5, monomer distillation 0.5, disordered 0.02, RNA 0.05) where
  lines were drawn flat; the global batch 256 (`--batch` defaults to 256 over the ranks; the gate runs say `--batch=1`);
  and `--stage=initial|finetune1|finetune2|finetune3` from its training YAMLs (crops 640 / 768, 32 samples, bond 4 and
  smooth LDDT 0, the disordered set whole; finetune3 the confidence heads alone).
- **`train-boltz2` (Boltz-2)**: its dropout MASK SHAPE (`get_dropout_mask`: one draw a whole row i - or column j, or MSA
  row - every position and channel alike), where every stack had OpenFold's (j, channel) masks (`test-droplines`); its MSA
  (a step's depth randint(1, 8193), the query alone 5% of the time, the query first and a random subset, the same rows
  every recycle, the profile recomputed over them, `msa_paired` the featuriser's, cell by cell - it had been the
  shuffled row 0); its optimiser rules (a tensor with no gradient not stepped or decayed, as torch's AdamW skips a
  grad-None parameter - its confidence head had decayed ~7% over 50k structure-stage steps; the step's mean gradient
  clipped once; the EMA's warm start); an unresolved atom centred on the resolved atoms, then on every real one, and
  noised; no templates (`structurev2.yaml` `use_templates: false`; `--templates` for its 0.6 / U{1..min(4, l)} draw);
  RCSB 0.55 / AFDB 0.45 (`set=afdb`); the method feature from the entry (`method=`, AFDB for the distillation set -
  it read X-ray for everything); validation with its training sampler; and its **pocket / contact conditioning**
  (`boltz2contact.h/.cuh`, below).
- **`train-protenix` (Protenix-v2)**: its own truth permutation (`protenixperm.h`, below); its MSA draw (every cycle
  k ~ U{1..N} of a random permutation, to 16384); its weights (a datapoint's over its copies, nothing with an ion:
  `copies=` and `ion=` from `make_of3_example.py`); one cached conformer a component, no pool; templates the hits
  shuffled, the first four; the step's mean gradient clipped once; validation at 10 cycles. 🔴 **Its configuration is
  a CHOICE between two Protenix publishes**: the model's shape from protenix-v2's own config (N_cycle 10, 64 samples)
  and the optimisation from its published training command, `train_demo.sh` (lr 1e-3, 2,000 warmup, EMA 0.999, crop 384) -
  `train.py --model_name protenix-v2` with nothing else gives lr 1.8e-3, warmup 10, no EMA and crop 256, which read as
  unset defaults rather than a recipe.
- **`train-mol1` (Mol-1)** (`recipe_mol1.h`): Mol-1 is a fork of Protenix - its files say so (revision bd54a05), its
  `mol/model/loss.py` is Protenix's to the line and its `mol/runner/train.py` Protenix's trainer renamed - so its recipe
  is `recipe_protenix.h`'s (the losses, crop, truth permutation, MSA draw and `--stage=` too) with what Mol-1 sets:
  48 diffusion samples, N_cycle 4 (`finetune_demo.sh`; 1 + U{0..3} cycles, 4 in validation - the model's own 20 is
  inference's), no templates and no RNA alignments (the demo's). **Its trunk is composed by the core now** (it refused
  before): the eight PairMixer blocks at the pair's 448 channels (pairformer blocks without the triangle attention),
  then the pairformer at 320 between the two bias-free adapters `trunkPairIn`/`trunkPairOut`, each overwriting rather
  than adding, their inputs kept for their backward; one block list, each block at its own width. Against cuda/af3's
  `runTrunk` on 6MRR: pair 1.0e-6, single 2.2e-7, one pass and three. Smoke 1.251 -> 0.882; the bf16 trunk 5.0x its
  TF32 control (it needed the LayerNorm backward's register kernel at 320 and 448 channels - 10 and 14 x 32 - which
  no width before had used: bf16 refused it, now 5, 7, 10 and 14 x 32 are instantiated). **Open: the float64 whole
  step** - 17 of 18 sampled tensors hold to 1e-7 (PairMixer and narrow-pairformer blocks among them), and one entry,
  a narrow pairformer block's triangle gate at 8.7e-8 (the step's largest ~1e-3), reads 0.43% off after Richardson's
  extrapolation and 1.1% after a second level, which moves it away - so not the difference's truncation, and not
  explained; the blocks' own gradient checks (`test-af3`) and the composition stand, and this check is not in the gate
  until it is. Not here: Mol-1's constraint embedder (its `constraint` branch, deferred).
- **`train-rf3` (RoseTTAFold3)** (`recipe_rf3.h`, `rf3loss.h`): RF3's training code is public (RosettaCommons' Foundry
  and AtomWorks, BSD 3-Clause; installed in `~/venv_rf3` as the oracle). Its recipe is OpenFold3's where RF3's is the
  same - Adam (0.9, 0.95) at 1.8e-3 after 1000 steps, no weight decay, clip 10, EMA 0.999, 48 samples, crop 384, 1-4
  cycles, OpenFold's dropout - and its own where not: **its structure stage** (RF3Trainer) has NO truth permutation and
  no rollout (training_step goes straight from the forward to the loss) and NO bond loss; smooth LDDT's pairs are RF3's
  (a token's own out, the LOWER token's type for the cutoff - its pairs unordered, the lower index's - and |d - d^ +
  1e-6|; the device kernels take it as a flag, `of3dev::lddtPair`, both ways round so the ratio is the unordered one);
  the distogram is 65 classes, the boundaries linspace(2, 22, 64) a distance exceeds; an unresolved atom is noised
  from its token's representative atom, a token with none resolved from its chain's nearest resolved token's
  (`rf3::noiseStart`, the core's noise mode 3); every cycle draws its own uniform 1024 MSA rows, the query first; no
  conditioning dropped, no templates (its template embedder takes a noisy ground-truth distogram that its training
  configs never enable); the mixture pdb 0.5 / AF2 monomer distillation 0.46 / nucleic-acid complexes 0.02
  (`set=nacomplex`) / disorder 0.02; a crop centred on a preferred interface wholly spatial, on a preferred chain 1/3
  contiguous 2/3 spatial, a distillation line's 0.25 / 0.75. `rf3_loss_reference.py` calls RF3's own `DiffusionLoss`
  and `distogram_loss` and atomworks' own placement functions on the kitchen sink featurised for rosettafold3: smooth
  LDDT 8.6e-11, the whole diffusion loss 6.2e-8 and its gradient 1.2e-7 (RF3's alignment arithmetic), the distogram
  1.2e-14, the noise start exact over 134 unresolved atoms (whole tokens, a ligand atom and a chain among them); the
  device's smooth LDDT under RF3's rule 1e-14 against the host's, the batched float form 5e-9. On 6MRR: the trunk
  against cuda/af3's `runTrunk` 3.7e-7 (it needed an input's `chiral.` keys cleared between examples as `batch.` is),
  the whole step against central differences 23 tensors worst 7.4e-4, bf16 2.8x its TF32 control, the smoke 1.246 ->
  0.880 in 60 steps (20 do not halve it on the int5 bundle). The paired flag is the featuriser's, cell by cell
  (RF3's `residue_is_paired`).
  **Its confidence stage** (`--stage=confidence`, RF3TrainerWithConfidence): every tensor but the confidence head frozen
  (237 of 4152 train); the trunk and a 20-step rollout of D samples (`--samples`, 48) without gradient, the head on each
  - the core's multi-sample confidence path (`rolloutSamples`), each sample its own rollout and draws, the truth reset
  and resolved on it, the head's forward, its losses at 1/D of the weight, its backward - and on each RF3's own truth
  symmetry resolution (`rf3sym.h`: SubunitSymmetryResolution, then ResidueSymmetryResolution, ported with their quirks)
  and its own losses (`rf3loss.h`, weight 1 each): pLDDT per atom over other tokens' atoms within 15 A for every type,
  hard thresholds, in float32 as RF3 runs it (its lDDT is a fraction of quarter-counts that lands on its bins' edges,
  so the float rounding and torch's float32 `linspace` edges - reproduced exactly - decide the bin); PDE on the
  representative atoms; PAE over RF2's frames (`rigid_from_3_points`, the ideal-angle turn included; (N, CA, C),
  (O4', C1', C2'), an atomised token's from RF2AA's rule); experimentally resolved. **An atomised token's frame** is
  RF2AA's choice among the 3-atom bond paths through it by element priority, whose ties fall to Python's set order -
  ported with that order (`rf3::atomFrames`: CPython 3.12's tuple hash and set table reproduced; insertion order instead
  changes 64 of 400 frames on an all-atomised 6OIM) and computed on each crop, as RF3 takes them after its crop; held to
  atomworks' own `get_rf2aa_atom_frames` (`rf3_frames.py`, the oracle) on the kitchen sink (296 frames) and on 6OIM
  trimmed with every residue atomised (399): exact. A molecule is a chain and
  an entity's instances must have the same atoms (keyed by entity and atom count), as RF3's atom arrays assume. **Two
  lookups had read the model's view where they wanted the job's**: rf3's featuriser renames an atomised atom to its
  element (C25 to C, its `atomizedElementNames`) and moves an atomised residue bonded to a ligand into the ligand's
  chain id (6OIM's Cys12, chain A, into the inhibitor's chain), so a truth, bonds, perms or conformer file - keyed by the
  job's chain and the atom's own name - missed those atoms: 6OIM trimmed resolved 273 of 279 truth atoms (the atomised
  cysteine's six silently unresolved) and its covalent bond refused. The trainer matches by `idNames` (the input's
  display names) and `keyAsym` (`chainOfResidue[residueOfToken]` for a polymer token) now - 279 of 279 - while the model
  keeps its own names and chains; the same for every other family's inputs, checked. Held
  to RF3's own code on the kitchen sink: `ConfidenceLoss` pLDDT 1.5e-9, PDE 1.1e-11, PAE 1.2e-11, resolved 1.4e-9 and
  their gradients; the two symmetry modules EXACT on a prediction with two pairs of ion copies and three residues'
  symmetric atoms swapped (the same automorphism groups to both). The stage's smoke judges the training losses (its
  targets are its own rollouts at 1-4 cycles where the fixed measurement runs 4, so the measured loss rises as the head
  learns the training mix: 6.13 -> 9.91 measured while the training steps fell): 12.32 -> 10.03 over 20 steps on 6MRR,
  the held tensors byte for byte; the whole step against central differences 26 tensors worst 1.3e-7. **Its draws**, RF3's training route (`rf3/data/pipelines.py`):
  a line's **mirror image** 2% of the time (RandomlyMirrorInputs; never an entry with a nucleic acid, nor the
  nucleic-acid complex set) - built once by `make_of3_example.py --mirror` (`mirror/`: the truth through z; each amino
  acid its D form from the CCD, glycine itself; any other residue or ligand of 3 atoms or more its mirror image, its CCD
  entry with z negated and R/S swapped under `MIR0`, `MIR1`, ... - RF3's renamed `L:0`; its conformers through z under
  the mirror's codes) and drawn by `mirror=`, the drawn line's datapoint (preferred chain or interface, weight) kept;
  then each standard residue **atomised** at 2% (RandomAtomizeResidues, before the crop) - the entry re-featurised by
  the featuriser itself, `af3-featurise --atomize=position@chain,...` (rf3's atomisation of a standard residue, as it
  atomises one bonded to a ligand, in its own chain), from the arguments that made it (`featuriser=`, checked by the
  builder to make the input again; a search's alignment saved by the featuriser, `search.paired/unpaired/profile.a3m`,
  and read back with `--searched=` - 1BRS's six-chain search made again exactly), loaded on a thread of its own (M is
  thread-local); ~0.2 s a draw on 6OIM. A crop past **5000 atoms** keeps the tokens nearest its centre while their atoms
  fit (`rf3::capAtoms`, `max_atoms_in_crop`; a spatial crop's centre atom, else the mean of the kept tokens' centres) -
  held to atomworks' `resize_crop_info_if_too_many_atoms` on three crops of the kitchen sink, the same tokens; an
  unresolved centre's NaN distance numpy's argsort orders as its own unstable sort does (by size and platform), here last
  in crop order, so a contiguous crop with one unresolved centre keeps its tokens in crop order. **The truth's masks**
  (`prepare`, as an example loads): monomer distillation's atoms of pLDDT below 70 unresolved (SetOccToZeroOnBfactor -
  the builder keeps a predicted model's B-factor column now, and Boltz-2's recipe zeroes every predicted set's, as it did
  AFDB's), and a polymer residue with an unresolved frame atom (N, CA, C; C1', C3', C4') unresolved whole
  (MaskPolymerResiduesWithUnresolvedFrameAtoms) - an entry RF3 would strip of every chain left out, one it would strip
  of some refused. **The denoiser's chirality term**, per sample from the positions it scales: RF3's closed form
  (`calc_ddihedralmse_dxyz` with its eps placements and transposes, `rf3chiral.cuh`; RF3's own function 1.1e-15 on the
  kitchen sink's 45 centres; not differentiated, RF3 detaching it - the denoiser's float64 gradcheck holds it at the
  unperturbed positions for that reason, 827 tensors worst 9.8e-5) over **RF3's centres**: atomworks' RDKit centres
  per component (GetRDKitChiralCenters + AddAF3ChiralFeatures, 3 or 12 plane pairs signed by a generated conformer;
  `rf3_chirals.py`, `chirals=`), mapped by atom name onto each draw's residues however they are tokenised, kept where a
  crop keeps their four atoms. The featuriser's centres (af3-any-model's: an unatomised standard residue's Calpha, Ile and
  Thr's Cbeta) are a subset - checked on every load - and lose a ligand's (6OIM's inhibitor) and every atomised
  residue's, which atomisation and a mirror image make most of; a renamed mirror image
  (`MIR0`) has its source's, negated, as in RF3. Every resolved centre's sign agrees with its truth's dihedral: 6OIM 99 of 99, its
  mirror 99 of 99, 6MRR and its mirror 213 of 213. (The inference port's term - cuda/af3's `chiralGradK`, a
  forward difference - is 6.5e-3 from RF3's closed form on 6MRR's 213 centres; its denoiser output 9.5e-5 from the
  trainer's.) **The PAE** is RF3's formula in double: RF3's own run in float64 1e-15 from it; its float32 run (a frame's
  BLAS products) moves a pair's error across a bin edge now and then - 6.5e-6 of the loss on the all-atomised 6OIM, 1e-11
  on the kitchen sink - which the gate reports beside it. And **the trunk's kept pairformer saves** (how many blocks'
  saves a step keeps past the forward, learned from the last step's spare memory) start again from none on a step larger
  than the one that set them: a count taken at 91 tokens kept at a mirror image's 387 ran the A100 out of memory, and a
  dataset of mixed sizes could too. Measured: 6MRR's smoke 1.25 -> 0.874 over 60 steps, its whole step 23 tensors worst
  2.2e-6, bf16 3.4x its TF32 control; eight steps drawing the mirror image at 0.5 and atomising at 0.2 (re-featurised
  each draw); 6OIM's confidence smoke 11.78 -> 10.36, its whole step 26 tensors worst 2.4e-8. Not gated: a mirror
  image's float64 whole step (every residue but a glycine atomised, ~500 tokens, past 40 GB in float64).
- **the whole step, against central differences** (`--check-step=k`, a float64 build, all three in the gate): example k's
  training step as the trainer composes it - the recipe's draws, conditioning drops, MSA rows, its own heads (Boltz-2's
  B-factor head, its contact conditioning through the source map) - the structure losses against every tensor but the
  confidence head's and the confidence losses against the head's, as the references differentiate them: one cycle, the
  rollout frozen, the MSE left out (its alignment is a stop-gradient), the host's float64 smooth LDDT. ~25 trainable
  tensors a run, each's largest-gradient entry: openbind0 9.5e-4 worst (conditioning dropped) and 6.3e-4 (kept), boltz2
  5.7e-4 (structure, conditioning drawn) and 2.2e-7 (confidence), protenix2 1.1e-5. 🔴 **Two things a difference can
  get wrong, both met here.** Smooth LDDT scores a pair through |d - d_true|, a corner: with thousands of pairs one sits
  close enough for a step to cross it, and the difference creeps toward the right gradient as h^0.5 (Boltz-2's token
  transformer layer 18 read 0.7% off a right gradient) - so a step is halved until no pair within 30 A changes side
  between its two runs. And a weight multiplying a large input curves at the step (the B-factor head on Boltz-2's
  unnormalised trunk single read 0.5% off) - so an entry still off is retried with Richardson's extrapolation. Boltz-2's
  `--pocket-prop` / `--contact-prop` refuse 1: its sampler draws another constraint while random() < the proportion.
- **precision: the trunk in bf16 by default for all three** (the references train bf16-mixed; `--fp32` for float32
  throughout, the confidence head float32 unless `--bf16-confidence`) - once the bf16 gap turned out to be the check.
  `--check-bf16` read 0.036 on 6MRR and 0.2-0.8 on 1BRS against a 0.05 bar, and none of it was a kernel. 🔴 **Three
  things, each measured.** (1) The truth's permutation against the mini-rollout is a discrete choice (each symmetric
  side chain's labelling) that 8-bit noise tips on a 597-token entry - a different target, not bf16's error - so the
  check freezes the rollout at the float run's. (2) Rounding to bf16 is not Lipschitz: a float wobble of d flips ~d/u
  of the roundings by a whole bf16 unit, so the float atomics' last-bit noise (the flash backward's dq, the LayerNorm
  and bias reductions) grows as sqrt(d u) through every module - 1.4e-8 into one triangle multiplication, 7e-5 out,
  6.9e-4 out of the next - and two bf16 runs land 0.05-0.1 apart; OpenFold3's PyTorch, mostly deterministic kernels,
  5e-5. Each run is as far from float32 as the other. (3) How far a rounding moves these gradients is the EXAMPLE's:
  every GEMM in TF32 (10 bits), against float32, reads a median 6.4e-3 per tensor on 6MRR and 6.6e-2 on 1BRS - ten
  times - and bf16 6.4e-2 and 0.70, each ~10x its TF32 (three fewer bits: 8x). Module by module on 1BRS, every one
  alone in bf16 is that size, the triangle multiplications and the pair transition 0.43, the single transition 0.41;
  bisected further and found to be no kernel: not the dropout masks, not the pair's bf16 running gradient, not
  cuBLASLt's algorithm or split-K, not the flash attention. So the check holds bf16 to a TF32 control on its own
  example (within 16x its median per tensor, over the tensors with a gradient - two float runs within 5% - since some
  are exactly zero in exact arithmetic and hold rounding alone). OpenFold3's own autocast, on its test batch and the
  of3-p2-155k checkpoint (`of3_bf16_reference.py`): a median 0.19 per tensor at 68 and 384 tokens, and 0.31 over every
  gradient as one vector - 99.8% of it its distogram head, the number the old bar read.
- **the data pipelines** (`make_of3_example.py`, `test_data_pipeline.py` in the gate) - read from each reference's
  own code: OpenFold3's three distillation sets, Boltz-2's AFDB set, Protenix's MSA assembly. **Distillation**:
  `--distillation=monomer|rna|afdb` builds a PREDICTED model of one chain (an mmCIF, or a PDB file - OpenFold3's monomer
  set is relaxed PDB files - its residues its sequence) as one whole line of that set: no resolution, so the confidence
  losses are off as all three turn them off; every atom resolved; the truth's B-factor column the model's own - its
  pLDDT, which none of the three reads (OpenFold3 and Protenix ignore it; Boltz-2's `filter_by_plddt` is 0, and
  `train-boltz2` zeroes a predicted set's) and RF3 masks by (below 70 unresolved, its monomer distillation); a complex
  refuses. None of the three filters these sets by pLDDT, length or cluster in its code - whatever made the
  lists is upstream of the repositories - so neither does this. **Boltz-2's AFDB B-factor**: its featuriser zeroes it
  (`override_bfactor`), masking the B-factor loss; `train-boltz2` read an AFDB line's B-factor column (its pLDDT) as a
  target, and zeroes it now - the same 6MRR line 2.51 as `set=pdb`, 0 as `set=afdb`. **OpenFold3's
  `sample_in_order`** (`ProteinMonomerConfig`): the monomer set still drawn by the mixture, its lines then taken in the
  file's order, wrapping, rank r the k-th draw's line k x world + r (the recipe's `inOrder`); its position kept beside
  the checkpoint (`<save>.order.<rank>`) as OpenFold3 checkpoints its offset, and a resume without it refuses. RNA
  monomers stay random, as there. **Pairing**: `--a3m-dir`'s `<label>.uniprot.a3m` beside a chain's `<label>.a3m` is its
  UniProt hits, which go into the job's `pairedMsa`, so the featuriser pairs them across chains by the species in their
  headers (AF3's `create_paired_features`: 600 rows a species, 8192 rows - OpenFold3's 600 and 8191, Protenix's 600 and
  8192) and strikes paired rows from the unpaired; 1BRS with one species shared by both proteins and one by each
  protein's copies: 5 paired rows, 1 without the UniProt files. Boltz-2 pairs by a UniRef100 taxonomy database not in
  its repository, so it is not separately matched. **RNA alignments**: `--a3m-dir`'s `<label>.a3m` for an RNA chain
  now reaches the job's `unpairedMsa` (it was protein only); OpenFold3's and Protenix's are nhmmer's over Rfam,
  RNAcentral and nt, unpaired - precomputed, as theirs are; nothing here runs that search. Not built: **OpenFold3's
  disordered set**, which grafts AF2 predictions onto PDB entries through OpenStructure alignments neither repository
  makes (`set=disordered` trains what is handed it). AFDB's file server answered 403 here, so no AFDB model was
  fetched; the AFDB mode was checked on a deposited one-chain mmCIF.
- **NOT matched, still**: OpenFold3's validation ranking (0.2 pTM + 0.8 ipTM, a disorder term and a clash penalty; here
  mean pLDDT); Boltz-2's confidence-stage data settings (the checkpoint does not record them: no conditioning, no templates
  there) and its featuriser's quirk of leaving the last reference space un-augmented (`range(max(ref_space_uid))`);
  Protenix's coupled `weight_decay` 1e-8 and its scheduler's first decay a step earlier; Boltz-2's sampler raising on a
  chain with no resolved atom serves another example there and trains this one unconditioned here. Smoke runs after
  it all: openbind0 0.481 -> 0.206, af3 0.362 -> 0.114, boltz2 0.439 -> 0.071 (structure) and 1.350 -> 1.127
  (confidence), protenix2 0.422 -> 0.142. Protenix's fine-tuning stages (below): finetune1 0.726 -> 0.181, finetune2
  0.727 -> 0.230 (60 steps), finetune3 the confidence loss 0.0011 -> 0.0009, every other tensor held.
`train-of3` - **OpenFold3's training, in CUDA** (OpenBind-0 is OpenFold3 v0.5.0, so the recipe is its own, read from
aqlaboratory/openfold-3 at `~/beta/of3-src`): the family's whole training network composed from its bundle (target_feat,
the trunk embedder, the template term - which weighs even with no template, its padded slots' restype zero being a
one-hot one - the MSA stack, the pairformer, the distogram, the denoiser, the confidence head) and trained as
`projects/of3_all_atom` trains it:

- **data** - `grad/make_of3_example.py <entry.cif> <dir>` turns a deposited structure into an example: the AF3 job of its
  chains (each polymer its entity's FULL sequence, modified residues as modifications, every other chain a ligand of its
  components; polymers first, the order the featuriser gives asymId), the truth keyed by chain, residue and atom name,
  the resolution, the RDKit permutations, and the featurised input - and OpenFold3's datapoints: a line a chain and a
  line an interface (chains with heavy atoms within 5 A), each weighted as AF3 SI 2.5.1's Algorithm 1 weighs it,
  (w_chain 0.5 or w_interface 1) / N_clust x (3 n_prot + 3 n_nuc + 1 n_ligand), and naming it `preferred` for the crop.
  `--examples=<file>` lists them (`input truth [resolution=X] [weight=W] [preferred=i[,j]] [perms=P] [set=S]`), drawn by
  weight; lines naming one input share one load. For rosettafold3 the builder adds `featuriser=` (the featuriser's
  arguments, which train-rf3 re-runs to atomise residues at random), `--mirror` adds `mirror=` (the mirror image, RF3's
  RandomlyMirrorInputs), and `grad/rf3_chirals.py` (in `~/venv_rf3`) adds `chirals=` (RF3's chirality centres) to the
  entry's lines and its mirror image's. `set=` is OpenFold3's dataset (`dataset_configs.py`): `pdb` (the
  weighted PDB set), `monomer`/`rna` (the distillation sets: no confidence losses, no chain crop, crops 0.25 contiguous
  0.75 spatial) and `disordered` (no confidence losses, the mse and smooth LDDT over protein tokens alone, the
  alignment still over every resolved atom).
- **cropping** - first OpenFold3's chain crop (AF3 SI 2.5.4: past 20 polymer chains, the 20 nearest a random preferred
  centre, the preferred chains and every ligand within 5 A of a kept chain - the truth becomes that subset, as there),
  then to `--crop` tokens (384) by the three strategies (contiguous 0.2, spatial 0.4, spatial-interface 0.4; whole when
  it fits), over the resolved token centre atoms, the preferred chain or interface honoured. GroEL-GroES (1AON: 8,533
  tokens, 35 chains, 98 datapoints) trains at ~8.6 s a 384-token step with 4 samples, 0.7 s of it the host's crops. The crop
  cuts the host arrays and REBUILDS the atom windows with the featuriser's own `atomGathers` - held, on every example
  at load, to the windows the featuriser wrote.
- **the set** - `grad/make_of3_dataset.py --ids=... --val=... --out=<dir> --search` builds a training set from PDB
  entries as AF3 SI 2.5 does: fetched from RCSB, resolution at most 9 A and released before `--released-before`
  (AF3's 2021-09-30), AF3's structure filters (crystallisation aids, polymer chains of under 4 resolved residues,
  all-unknown chains, clashing chains), the featuriser's MMseqs2 alignments, and templates from RCSB's sequence search
  released at least 60 days before the entry and never the entry itself (SI 2.4: the featuriser's own template pick has
  no date, so it would hand an entry its own structure). Chains are clustered (proteins at 40% identity - an affine-gap
  alignment at 80% coverage, as MMseqs2 would; peptides and nucleic chains at 100%; ligands by their components) and
  every datapoint's weight divided by its cluster's size, N_clust. `--mmseqs=<binary>` clusters the proteins with
  OpenFold3's own command (`clustering.py`: `easy-cluster --min-seq-id 0.4 -c 0.8 --cov-mode 0 -s 8 --max-seqs 1000
  --cluster-mode 0`); on the set below it gives the same 16 clusters and the same 54 weights as the aligner. 9 entries -> 54 datapoints in 16 clusters (the six
  haemoglobin chains one), 7BNY left out by its date, four entries with templates.
- **conformers** - a fresh conformer every draw, as OpenFold3 embeds one per featurisation: the example builder runs
  RDKit's ETKDGv3 (hydrogens on, random seeds, then off) 8 times on each component's CCD graph and the trainer draws
  one per component instance (`--check-conformers`: on 1STP 593 of 1,181 atoms placed differently, every bonded pair
  within 0.02 A rms); then each reference space centred, randomly rotated and moved (`centre_random_augmentation`).
- **templates** - drawn per chain each step as OpenFold3's training draws them (`sample_templates`, AF3 SI 2.4: k =
  min(U{0..l}, n) of a chain's l templates, at random, where inference takes the top k), over the slots the input
  carries: each new slot assembled a chain at a time from the slot that chain drew, its cross-chain pairs masked, the
  rest padding (the gap restype), the all-padding slots folded into one pass. A self-templated 6MRR draws 0, 1 or 2.
- **dropout** - OpenFold3 trains with it and the AF3 blocks had none: `pair_dropout` 0.25 on the triangle
  multiplications' and the starting attention's updates rowwise and the ending attention's columnwise (the transposed
  pair's rowwise, as there), in every pairformer-style stack - trunk, MSA module, template, confidence head - and
  `msa_dropout` 0.15 rowwise on the MSA's pair-weighted averaging. The masks are af2.cuh's counter hash of (seed,
  module, position), so a recomputed block and the backward regenerate them; `test-af3-f64` gradchecks both blocks with
  it on (1.1e-6, 3.9e-7) and `--check-ckpt` holds the recomputation to the kept saves with it on. Off for measurements
  and validation, as OpenFold3's eval mode; `--no-dropout` turns it off for training.
- **the trunk** - 1 + U{0..3} cycles (drawn from a generator every rank shares, `synced_generator`), the gradient
  through the last; each chain's main MSA cut to k ~ U{1..N} rows a step (`subsample_main`), then each cycle's 1024
  rows, the valid ones (shuffled only where there are more) then invalid ones (`_subsample_all_msa`) - the recipe's MSA
  draw, each recipe its own (above). Every MSA and pairformer block's saves are dropped as it
  finishes and recomputed before its backward (OpenFold3's `blocks_per_ckpt` 1): `--check-ckpt` holds every gradient so
  computed to the one with the saves kept - 2.6e-5, against 2.3e-5 between two identical runs (the backward's atomics).
- **losses** - `of3loss.h`, OpenFold3's nine (mse with the per-type weights and Algorithm 28's weighted alignment, bond,
  smooth LDDT, the diffusion weighting; distogram; pLDDT, PDE, PAE, experimentally resolved) with their gradients, held
  by `test-of3loss` + `of3_loss_reference.py` - **OpenFold3's own loss functions**, imported from a checkout and
  called, the case laid out in OpenFold3's flat atom order (its canonical atoms a token, a dropped leaving atom a masked
  padding atom) - to **1.4e-14** on every value and gradient, on the kitchen sink, where every branch is reached
  (`of3_loss_oracle.py`, a line-by-line transcription, is the check that needs no checkout). 🔴 It found one thing the
  transcription had copied wrongly: OpenFold3 sums five of its counts in float32, where the eps vanishes against the
  count - the bond loss over the kitchen sink's one bonded pair read 1.0e-8 off until the C++ did the same. The confidence head gained its
  experimentally-resolved output (LayerNorm and a [Cs, dense x 2] projection; `test-af3conf-f64` gradchecks it).
- **the rollout** - AF3's sampler, 20 steps, one sample, no gradient; the confidence head on it with every input
  detached, its losses 1e-4 each and zero (its head out of the step) outside 0.1-4.0 A.
- **the truth's permutation** - `of3perm.h`, OpenFold3's `permutation_alignment.py` (AF3 SI 4.2) on the rollout, before
  every loss: the least ambiguous molecule as anchor, a candidate alignment a predicted copy of its entity, greedy
  centroid matching of every predicted molecule to an unused truth copy, then each component's naming chosen among its
  RDKit automorphisms (`GetSubstructMatches(mol, mol, uniquify=False, useChirality=False)` on the CCD graph, written by
  the example builder as `perms.txt`: Val, Leu, Phe, Tyr and a sulfate swap; Asp, Glu and Arg do not, their CCD bond
  orders telling the oxygens apart). The prediction is the crop, the truth the part of the entry symmetry-related to it,
  and the anchor chosen by that truth's resolved centres, as OpenFold3 chooses it. `--check-perm` disguises
  an entry - every repeated molecule's copies relabelled, every symmetric component renamed, moved and perturbed 0.1 A -
  and it must come back: 1BRS (three barnase/barstar pairs) 21.7 A as labelled, **0.175 A** permuted; 7BNY (four
  chains, nine sulfates) 37.3 A to 0.174.
- **diffusion** - `--samples` (48) noised copies of the truth, centred over its resolved atoms, rotated and moved (an
  unresolved atom's noisy input zero, `xl_noisy * atom_mask`; the other recipes' their own, above),
  sigma = 16 exp(-1.2 + 1.5 N(0, 1)), batched as OpenFold3 batches them: `--sample-batch` (8) samples a denoiser pass -
  `--sample-batch=auto` as many as the device's free memory holds (the first pass 4, its peak a sample measured, the
  mapping it grew given back after the last, so the room is the diffusion's alone: 4 -> 28 a pass at 512 tokens on the
  A100, 9.3 -> 7.0 s a step with this round's other changes)
  (`denoiseBatchForward`/`Backward`: one pair conditioning - its gradient summed over the samples and backed once -
  each sample's own noise level in its single conditioning, its atom encoder and decoder, and ONE transformer pass over
  the samples' tokens, the attention batched with the pair logits shared). `--check-batch` holds it to the samples one
  at a time: **1.4e-14** in float64 (`train-of3-f64`), the same function; 2e-5 in float32, the batched sums' order. At
  384 tokens the 48 samples go 3.52 s -> 1.82 s (8 a pass), 1.68 s (16).
- **the update** - `of3train.cuh`: each example's gradient clipped to norm 10 and accumulated (`grad_manager.py`), each
  parameter averaged over the examples it took part in, Adam (0.9, 0.95, eps 1e-8, no decay) after `--batch` examples
  with `AlphaFoldLRScheduler` (1.8e-3, a 1000-step warmup from 0, x0.95 every 50k past 50k), the EMA (0.999);
  `--save`/`--save-every`/`--resume` checkpoint all of it by parameter name.

Before training it holds its trunk to af3's runTrunk on the first example, pass 0 and three recycled passes (1STP
with its biotin: pair 6.5e-7 / 1.3e-6; 6MRR 3.5e-7 / 3.4e-7). The gate's smoke test (`--smoke`: before and after, on the
first example whole with every draw seeded) asks the loss above its floor - smooth LDDT cannot reach zero, a perfect
pair's eps being 0.804 - to halve: 6MRR, 20 steps at 1e-4, **0.491 -> 0.206** (mse 0.555 -> 0.095, distogram 1.70 ->
0.75, pLDDT CE 2.56 -> 0.82), ~1 s a step at 68 tokens and 4 samples. 🔴 **THE CONFIDENCE TARGETS ARE THE ONES THE HEAD
WAS TRAINED ON, CHECKED RATHER THAN ASSUMED**: before any step the pretrained head's expectations read pLDDT 0.854
against a measured 0.837, PAE 3.18 against 2.92 A, PDE 0.71 against 0.51 A. `--init=of3` starts from OpenFold3's initialisation
instead of the bundle (`linear_init_config.py` and `Linear`'s schemes: LeCun and He fan-in truncated normals, gating
and final zeros, a gating bias 1 and an adaptive-zero gate's -2, LayerNorms 1 and 0 - each weight's kind from the module
its name is, its fan-in recorded where the module builds the linear). The heads' final projections being zero, every
cross entropy starts at log(bins) exactly - distogram, PAE and PDE 4.1589, pLDDT 3.912, resolved 0.693, as read - and
from there 6MRR's mse goes 33.3 -> 12.8 in 40 steps. The Fourier noise embedding is a BUFFER in OpenFold3 (N(0, 1), U(0,
1), never trained): it is frozen here, under either start. - **precision** - `--tf32` puts the GEMMs on the tensor cores (the losses agree to three digits),
  and the trunk's 4 MSA blocks and 48 pairformer blocks run on their bf16 kernels by default (`--bf16`; `--fp32` turns it off) - OpenFold3 trains under
  bf16 autocast over both - the pair, MSA and single between blocks staying float32. `--check-bf16` holds every gradient
  so computed to float32's, and to a TF32 control on the same example (above, "precision"); the composition check always runs in float32. `--bf16-confidence` puts the confidence head's four
  blocks on them too, which OpenFold3 does not (it turns autocast off around the head in training): 2.3 GB less at 640
  tokens, the losses unchanged to four digits. A 384-token, 48-sample step on 7BNY: 13.8 s float32, 8.2 s `--tf32`,
  6.9 s `--tf32 --bf16`, ~5.1 s with the samples batched.
- **memory** - `--mem` prints, after each phase of a step, the arena's high-water mark over the phase, what the arena
  and the stream pool hold, and the device's use. What a 40 GB A100 holds, in order of what each change bought (1AON's
  8,533 tokens cropped, 1024 MSA rows, 48 samples, `--tf32 --bf16`):
  - **the arena is one growable range** (`Arena::growable`, core.cuh: CUDA's virtual memory, physical pages mapped onto
    its end as the high-water mark rises). 256 MB chunks fragmented - a request larger than a chunk's tail skips it -
    so it held 13 GB for a 9.1 GB peak; now it holds its peak. 384 tokens: 31.9 -> 26.3 GiB.
  - **the MSA blocks in bf16** (above): 1.9 GB at 384 tokens; one MSA block's float32 saves were 5.6 GB.
  - **`--offload-pairs`**: the 53 block inputs the backward recomputes from - n^2 x 128 floats each, 16 GB at 768
    tokens - in pinned host memory, copied out on a second stream while the next block runs and back one block
    ahead of the backward; three on the device in a ring. Identical losses, the same step time (the first step pins
    the host buffer). 384 tokens: 26.3 -> 22.8 GiB.
  - **the transitions in row chunks** (`--transition-chunk=64`, millions of hidden elements a chunk; OpenFold3's
    `transition_ckpt_chunk_size`): the pair transition's hidden layer is 8 pairs wide; chunked, nothing is saved but
    its input and the backward recomputes each chunk's. `--check-chunk` holds every gradient to the whole form's:
    2.1e-14 in float64. 640 tokens: 37.5 -> 34.9 GiB, and faster (16.7 -> 13.6 s).
  - **one allocation a kind**: the parameters and gradients from a growable range, Adam's moments, the accumulator and
    the EMA four slabs (the data-parallel sum reads the accumulator in place, without the flat copy it had), and the
    bundle's device copy given back once read: 14.5 -> 9.8 GB before the first step.
  - `--sample-batch=4` instead of 8: 3 GB less at 640 tokens for 0.6 s a step.

  The longest crop that trains, 48 samples, OpenFold3's PyTorch (`bench_of3_torch.py`, bf16-mixed) beside it (each
  row measured as its changes landed: the A100's 384 and 512 before the chunked transitions and the slabs):

  | | 384 | 512 | 640 | 768 | 896 | 1024 |
  |---|---|---|---|---|---|---|
  | A100 40 GB, before | 5.7 s, 31.9 GiB | out of memory | | | | |
  | A100 40 GB, now (`--offload-pairs --bf16-confidence --sample-batch=4`) | 6.0 s, 22.8 GiB | 9.0 s | 13.3 s, 32.6 GiB | 23.3 s, 32.2 GiB | 30.3 s, 38.3 GiB | |
  | A100, OpenFold3 PyTorch | 12.0 s, ~29 GiB | out of memory | | | | |
  | GH200 96 GB, before | 3.1 s, 31.7 GB | 4.6 s | 7.0 s | 9.9 s, 76.4 GB | | out of memory |
  | GH200 96 GB, `--offload-pairs` | | | | 9.5 s, 47.3 GB | | 16.7 s, 72.4 GB |
  | GH200, OpenFold3 PyTorch | 6.2 s, 27.3 GiB | 10.0 s, 45.7 GiB | 16.2 s, 70.1 GiB | out of memory | | |

  **Test:** one training step after a warm-up (forward, loss and backward) on 1AON cropped to each length, 1024 MSA rows,
  48 diffusion samples, no recycles. OpenBind-0's own PyTorch training (OpenFold3 v0.5.0, the OpenBind release;
  `bench_of3_torch.py --precision=bf16`, its model and loss on its test batch, its allocator's peak, which leaves out
  the CUDA context) against train-of3 (`--tf32 --bf16 --offload-pairs --bf16-confidence --sample-batch=auto`, the
  device's peak as the driver reports it, context included - and `auto` sizes the diffusion batches to the free
  memory, so a larger card's peak is what it was given, not what it needs). train-of3 at 8e2d6c2b on the A100 and the
  GH200, at 18e0a18e (two rounds earlier) on the RTX PRO 6000 Blackwell (Colab's G4):

  | tokens | A100 OpenBind-0 (s) | A100 train-of3 (s) | A100 speedup | GH200 OpenBind-0 (s) | GH200 train-of3 (s) | GH200 speedup | RTX PRO 6000 OpenBind-0 (s) | RTX PRO 6000 train-of3 (s) | RTX PRO 6000 speedup | A100 OpenBind-0 (GiB) | A100 train-of3 (GiB) | GH200 OpenBind-0 (GiB) | GH200 train-of3 (GiB) | RTX PRO 6000 OpenBind-0 (GiB) | RTX PRO 6000 train-of3 (GiB) |
  |---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | 256 | 6.3 | 2.02 | 3.1x | 4.3 | 1.19 | 3.6x | 3.24 | 2.09 | 1.6x | 14.1 | 15.5 | 14.1 | 15.2 | 14.3 | 22.6 |
  | 384 | 12.0 | 3.24 | 3.7x | 6.2 | 1.71 | 3.6x | 6.88 | 3.33 | 2.1x | 29 | 18.3 | 27.3 | 19.5 | 27.1 | 32.1 |
  | 512 | out of memory | 5.13 | | 10.0 | 2.61 | 3.8x | 13.0 | 5.35 | 2.4x | | 21.5 | 45.7 | 24.2 | 46.5 | 42.0 |
  | 640 | | 7.69 | | 16.2 | 3.91 | 4.1x | 22.1 | 7.87 | 2.8x | | 26.9 | 70.1 | 28.7 | 66.7 | 45.9 |
  | 768 | | 11.0 | | out of memory | 5.54 | | out of memory | 10.9 | | | 32.8 | | 32.9 | | 47.6 |
  | 896 | | 16.0 | | | 7.70 | | | 14.7 | | | 38.9 | | 40.0 | | 62.0 |
  | 1024 | | out of memory | | | 9.80 | | | 18.9 | | | | | 49.2 | | 72.8 |
  | 1280 | | | | | 16.8 | | | 30.4 | | | | | 69.6 | | 82.5 |
  | 1536 | | | | | 30.5 | | | 47.1 | | | | | 93.2 | | 92.2 |
  | 1792 | | | | | out of memory | | | out of memory | | | | | | | |

  train-of3 trains 896-token crops on the A100 against PyTorch's 384, and 1536 against 640 on both 96 GB cards. (The
  Blackwell card's train-of3 reads the int8 blob, the others the float32 bundle.) The A100 at 512 tokens across this
  file's speed rounds: 9.29 s, 6.60 s, then 5.13 s - the pairformer's kernels (the grid attention's forward, dropout
  tables, the residual links fused, SwiGLU vectorised), the smooth LDDT and confidence weight-gradient kernels spread
  over the device, the atom stacks' shared half once a diffusion batch, and the device's idle time (the confidence
  losses on a host thread beside the diffusion samples, no allocation churn).

  And inference, beside it: OpenFold3's PyTorch (`bench_of3_infer_torch.py`: eval, bf16 autocast, its Triton triangle
  kernels) against af3's `cf-af3 --model=openbind0 --fast`, both at OpenFold3's inference settings - 1 + 3
  cycles, 5 samples x 200 diffusion steps, the confidence heads - on one random chain with a 1024-row alignment; a warm
  run each, the device's peak from the driver for both (weights and context included):

  | tokens | OpenFold3 PyTorch | cf-af3 | speedup |
  |---|---|---|---|
  | 256 | 13.4 s, 5.1 GiB | 0.60 s, 5.7 GiB | 22x |
  | 384 | 14.6 s, 8.7 GiB | 1.01 s, 7.1 GiB | 14x |
  | 512 | 16.9 s, 13.7 GiB | 1.62 s, 8.7 GiB | 10x |
  | 768 | 32.1 s, 12.0 GiB | 3.25 s, 7.4 GiB | 9.9x |
  | 1024 | 54.3 s, 19.5 GiB | 5.65 s, 8.9 GiB | 9.6x |
  | 1536 | 120.8 s, 41.2 GiB | 13.6 s, 15.9 GiB | 8.8x |
  | 2048 | 219.6 s, 71.1 GiB | 27.3 s, 24.5 GiB | 8.1x |
  | 3072 | out of memory | 75.5 s, 50.5 GiB | |
  | 4096 | | 160.4 s, 46.9 GiB | |
  | 5120 | | 295.3 s, 41.2 GiB | |

  (The port's peak falls past 3072: its big-input path takes over, the pair parked and its stages a block at a time.)

  Across cards (2026-11-06, after aaa722a1 gave every phase's scratch back at every size), cf-af3 at the same
  settings - each card's driver-sampled peak, which on a large card includes what the port takes because it is free;
  the A100 column is what 40 GB is enough for:

  | tokens | GH200 96 GB | RTX PRO 6000 Blackwell 96 GB (Colab G4) | A100 40 GB |
  |---|---|---|---|
  | 256 | 0.61 s, 4.4 GiB | 0.90 s, 4.4 GiB | 1.41 s, 4.7 GiB |
  | 384 | 1.02 s, 5.2 GiB | 1.33 s, 5.1 GiB | 2.21 s, 5.4 GiB |
  | 512 | 1.63 s, 5.8 GiB | 1.98 s, 5.8 GiB | 3.17 s, 6.0 GiB |
  | 768 | 3.24 s, 7.2 GiB | 3.58 s, 7.3 GiB | 6.03 s, 7.7 GiB |
  | 1024 | 5.68 s, 8.7 GiB | 6.00 s, 8.9 GiB | 10.2 s, 9.2 GiB |
  | 1536 | 13.7 s, 15.9 GiB | 12.8 s, 16.0 GiB | 23.0 s |
  | 2048 | 27.3 s, 24.5 GiB | 23.2 s, 24.5 GiB | 43.4 s, 17.7 GiB |
  | 3072 | 75.6 s, 48.2 GiB | 58.4 s, 48.3 GiB | 167 s, 27.9 GiB |
  | 4096 | 161 s, 47.0 GiB | 116 s, 46.9 GiB | 245 s, 33.8 GiB |
  | 5120 | 295 s, 41.0 GiB | 206 s, 56.3 GiB | 462 s, 38.1 GiB |
  | 6144 | 486 s, 58.3 GiB | 330 s, 60.0 GiB | 764 s, 39.3 GiB |
  | 7168 | 750 s, 76.7 GiB | | out of memory (13.2 GB short in the trunk; foldFits had admitted it) |
  | 8192 | 1108 s, 90.1 GiB | | |

  The Blackwell card is behind the GH200 below ~1100 tokens (its diffusion: 10-45%) and ahead from 1536 (its trunk:
  7% at 1536, 15% at 2048, 25-30% from 3072);
  an H100 80 GB ran within 1% of the GH200 to 2048. train-of3's step on each (`--tf32 --bf16 --offload-pairs
  --bf16-confidence --sample-batch=4`, 48 samples, the int8 blob on the Blackwell card, the float32 bundle on the others):

  | tokens | GH200 | RTX PRO 6000 Blackwell | A100 40 GB |
  |---|---|---|---|
  | 256 | 2.0 s | 2.5 s | 3.9 s |
  | 384 | 3.1 s | 4.1 s | 6.1 s |
  | 512 | 4.6 s | 6.5 s | 9.2 s |
  | 640 | 6.9 s | 9.3 s | 13.4 s |
  | 768 | 9.7 s | 12.9 s | 18.6 s |
  | 896 | 12.9 s | 17.4 s | 24.9 s, 38.3 GiB |
  | 1024 | 16.7 s | 22.5 s | out of memory |
  | 1280 | 27.1 s | 35.9 s | |
  | 1536 | 43.4 s, 91.8 GiB | 52.9 s, 92.2 GiB | |
  | 1792 | out of memory | out of memory | |

  What is left at 640 tokens on the A100 (28.9 GB): 9.8 GB the parameters, Adam and the EMA; 2.3 GB the step's
  activations; 0.9 GB the stream pool; the arena's 14.3 GB - the MSA block's backward, the confidence head, a
  diffusion chunk, and 3.6 GB the embedder keeps for the whole step.
- **data parallel** - `--world=N --rank=r --rendezvous=<dir> [--dp=nccl|files]` (`of3dist.cuh`): each rank clips and
  accumulates its own examples, then every rank's accumulators and participation counts are summed before the one Adam
  step (`_sync_and_average_grads`), so the weights stay one set without being exchanged. NCCL for a GPU a rank; a file
  transport (through a tmpfs) for ranks sharing a GPU, which is how it is tested here on one A100: two ranks stay in
  sync (checksums equal to the last digit), and two ranks on the same draws (`--same-draws`) land 1.2e-7 from one
  process's step - the backward's atomics. Rank 0 writes the log, the checkpoint and the validation. 🔴 The NCCL
  transport has run only at one rank here (its id exchange, init and both all-reduces): this box has one GPU, and NCCL
  refuses two ranks on one device.
- **end to end** - the recipe as it stood before the audit above, at OpenFold3's own settings (lr 1.8e-3 and its 1000-step warmup, 48 samples, 384-token
  crops, `--tf32 --bf16`) on the set above, from the bundle: 150 steps over the 54 datapoints, the EMA validated and
  checkpointed every 50 - 6MRR and 1CRN at lDDT 0.8862, 0.8869, 0.8874 (the EMA moving as slowly as a 0.999 decay
  under a warmup at 2.7e-4 should) - and resumed from the step-150 checkpoint at step 150, the schedule continuing
  (lr 2.70e-4 -> 2.86e-4 by step 160). A checkpoint is 5.9 GB (weights, two moments, the EMA): put it on a volume
  with room, such as a tmpfs.
- **validation** - `--val=<file>` (`--val-every`): OpenFold3's validation on the EMA weights, 1 + 3 cycles, a full
  rollout of 5 x 200 steps, each sample's truth permuted, all-atom lDDT (mean, best, the confidence head's top-ranked).
  The pretrained bundle reads 0.831 on 6MRR and 0.846 on 5K9P from their sequences alone.

**The other AF3-lineage families through train-of3** (`--family=`): OpenFold3's recipe on another family's network -
and Boltz-2's own through `train-boltz2`. The composition check (the trunk against af3's runTrunk, pass 0 and three recycled passes) and the smoke
gate (6MRR, 20 steps: the loss above its floor must halve):

| family | trunk against the port (pair, single) | loss above its floor, 20 steps |
|---|---|---|
| openbind0 | (above) | (above) |
| af3 (`model-af3-full-f32`) | 3.2e-7, 1.3e-7 | 0.360 -> 0.121 |
| protenix2 (`model-protenix2-f32`) | - | 0.424 -> 0.137 (`train-protenix`, Protenix's recipe) |
| boltz2 (`model-boltz2-f32`, `--source`) | 4.0e-7, 6.7e-7 | 0.330 -> 0.073 (`train-boltz2`, its structure stage; `train-of3`'s OpenFold3 losses read 0.331 -> 0.092); `train-boltz2 --stage=confidence` 1.350 -> 1.166, the held tensors unchanged |

- **AlphaFold 3** - its bundle is af3.bin's own parameters (no tensor tied, nothing derived but the Fourier embedding's
  constants and five zero tensors the input embedder's encoder never reads), so its tensors are the parameters as they
  are. 🔴 Its pretrained confidence head starts far from the targets (PDE cross entropy 11.4 on 6MRR, OpenBind-0's
  0.92): it expects a mean PDE of 1.07 A where the rollout's is 0.40 (OpenBind-0: 0.70 against 0.58), and puts almost
  nothing below 0.5 A. **That is AlphaFold 3's head, not these targets**: the bins are its own (64 on [0, 32],
  `confidence_head.py`), and on its own inference output (cf-af3, 6MRR, 200 steps) it predicts PAE 3.20 A
  where the error is 1.85, never below 0.765 A even on the diagonal - and DeepMind's server floors at 0.80 too
  (fixtures/fold_2026_09_01_10_17.zip, diagonal 0.80). OpenFold3's head was trained to finer errors. At 1e-4 a
  term the head barely moves the rest, and training it on these targets recalibrates it.
  AF3's weight terms allow modifying the parameters and forbid training on AlphaFold 3's OUTPUT, so a training set
  must hold no AF3 prediction (make_of3_dataset.py's are deposited structures).
- 🔴 **Protenix** - `train-protenix` trains protenix2 (Protenix-v2, 464.7 M parameters) by bytedance/Protenix's own
  recipe (runner/train.py, protenix.py's `main_train_loop`, configs_base.py, train_demo.sh; a checkout at
  `~/beta/protenix-src`). 🔴 **Its base losses ARE OpenFold3's** - shown, not assumed: `protenix_loss_reference.py`
  imports Protenix's own loss classes and calls them on test-of3loss's case (the kitchen sink featurised for
  protenix2), each loss's atoms chosen by Protenix's own `AddAtomArrayAnnot` on a biotite AtomArray built from it, and
  `of3loss.h` agrees: distogram and PDE 1.1e-11 (Protenix's eps 1e-6 against 1e-8), pLDDT and resolved 1e-16, smooth
  LDDT 7.8e-11, the mse 1.8e-8 and the whole diffusion gradient 3.5e-7 (Protenix aligns in float32). Its bins look
  different (it counts boundaries 2.3125-21.6875 where OpenFold3 takes the nearest centre over 2-22) and are the same
  partition. Watched failing with OpenFold3's distogram edges put on Protenix's side (gradient 0.64) and pLDDT's
  nucleotide radius at 15 A (1.22). What is Protenix's own, in `recipe_protenix.h`: PAE and the bond term weighed ZERO
  in its base training (`alpha_pae` 0, `alpha_bond` 0 - its fine-tuning stages, below, turn them on); the confidence terms
  on any example with a resolution of 0.1-4.0 A, whatever its set (no distillation or disordered-set rules); 1 + U{0..9}
  cycles (N_cycle 10, drawn U{1..N_cycle}); the confidence head's pairformer undropped (`pairformer_dropout` 0, where
  OpenFold3's is 0.25 - the core asks its recipe now); 64 diffusion samples (protenix-v2's `diffusion_batch_size`); max
  lr 1e-3 after 2,000 warmup steps (train_demo.sh: a choice, the audit above says which); and **its crop** (`protenixcrop.h`, `CropData`): around the
  sampled chain or interface (`preferred=`, else every chain), contiguous / spatial / spatial-interface 0.2 / 0.4 / 0.4
  with the options its training dataset passes - ligands and non-standard residues kept whole, the last fragment
  dropped rather than cut, metal ions out of a contiguous crop - the spatial distances in float32 with 1e-3 x the token
  index added to break ties, and no chain crop. Held by `test-protenixcrop` + `protenix_crop_oracle.py` to Protenix's
  own `CropData` (its random.choices, torch.randint and torch.randperm wrapped and replayed): **600 of 600 the same
  tokens** on the kitchen sink packed in a sphere (137 contiguous, 238 spatial, 225 interface; five metal ions),
  watched failing without the tie-break noise (569) and with metals kept (1 of 137 contiguous). **And its truth
  permutation** (`protenixperm.h`): Protenix's chain permutation against the mini-rollout (an anchor - polymer, fewest
  truth copies, longest, then random - each truth copy aligned onto it, the rest matched greedily by centroid, the
  candidate of lowest mean per-molecule RMSD kept only if it beats the unpermuted, a spatial crop's truth dropping what
  it does not hold), then its atom permutation; `test-protenixperm` + `protenix_perm_oracle.py` call Protenix's own
  `chain_permutation.run` and `atom_permutation.run`: 16 of 16 cases exact, watched failing with the revert rule off.
  A molecule is a chain here (Protenix joins covalently bonded chains into one).
  **Its fine-tuning stages** (`--stage=finetune1|finetune2|finetune3`, the table in Protenix's
  `docs/training_inference_instructions.md` with `configs_base.py`'s weights): finetune1 / finetune2 crop 640 / 768 with
  32 diffusion samples, smooth LDDT off and **its own bond loss** on at alpha_diffusion x alpha_bond = 4; finetune3 is
  `train_confidence_only` - crop 768, the confidence head alone trained (222 of 3770 tensors; the head detaches its
  inputs, `stop_gradient`), the trunk in eval (`trunkEval`: its dropout off), no diffusion or distogram loss, and **its
  own PAE** on (alpha_pae 1). The table gives nothing else, so the learning rate, warmup and cycles stay the base's.
  Both losses are Protenix's, not OpenFold3's (`pxloss.h`): the bond loss is over the structure's covalent
  ligand-polymer ATOM bonds (OpenFold3's / AF3's eq. 5 takes every atom pair of a bonded token pair), a sample's mean
  squared length error weighted by its noise level, the samples meaned (`BondLoss.sparse_forward`); the PAE takes each
  token's frame FIXED by the input - (N, CA, C), (C1', C3', C4') where OpenFold3 orders C3', C1', C4', and an atomised
  token's atom with its two nearest in its reference space's conformer (OpenFold3 chooses those per structure), none
  under three atoms, a masked one or within 25 degrees of a line (`get_token_frame`) - and bins the squared error against
  squared boundaries. `protenix_loss_reference.py` holds both to Protenix's own classes on the kitchen sink (its
  heme's covalent bond; the frames built by Protenix's own tokenizer and `get_token_frame` from the case's conformer):
  the bond loss 1.7e-14 and its gradient 8.2e-15, the PAE 1.1e-14 and its gradient 1.2e-16, 325 of 330 tokens framed on
  both sides (OpenFold3's PAE reads 5.985 against 5.996 on the same case). **The bonds come from the example
  builder**, which never carried one: `make_of3_example.py` reads `_struct_conn`'s covalent bonds (covale*, disulf,
  modres - Protenix's; no metalc) between atoms the truth keeps, drops the asymmetric inter-chain ones (AF3 SI 5.1,
  Protenix's `remove_asymmetric_polymer_ligand_bonds`), writes those with a ligand side into the job's
  `bondedAtomPairs` - so the input's `token_bonds` carry a covalent ligand for EVERY recipe now, where the training
  inputs had none - and a non-ion ligand's bond to a polymer into `bonds.txt` (`bonds=` on the example line, resolved
  to atom slots and carried through the crop). 6OIM (KRAS G12C, sotorasib on Cys12): the one bond, its Mg's metalc
  links left out; 8XPY: 29 bonds, 21 into the job (glycans), one Asn-NAG into the loss; 6LU7's inhibitor is a polymer
  entity, so its four are polymer-polymer and in neither. The asymmetric filter is not yet exercised by a case. Whole
  step against central differences in float64 on 6OIM trimmed to residues 1-45 and the inhibitor (86 tokens;
  `grad/fixtures/6oim-trim.cif.zst`, gemmi's own write of the cut): finetune1 23 tensors worst 3.0e-7, finetune3 15
  tensors worst 1.2e-7. One bond's gradient, weighted (sigma^2 + 16^2) / (16 sigma)^2, spikes to |grad| 46-203 against
  the clip of 10 at a small noise level - Protenix's own behaviour - so the bond stages' smokes take 60 steps (0.726 ->
  0.181 and 0.727 -> 0.230; the bond's error 0.50 -> 0.03); 20 do not halve it.
  Still AF3's: the sampler (the bundle's,
  as Protenix's inference). Not emulated: Adam's coupled
  `weight_decay` 1e-8, and the scheduler's first decay one step later than Protenix's. The weights used are those of
  Protenix-v2's first, open release; the code is Apache 2.0.
- 🔴 **Boltz-2's pocket / contact conditioning** (`boltz2contact.h` the sampler, `boltz2contact.cuh` the module): in
  the structure stage a step's example draws Boltz-2's conditioning (featurizerv2_train.py `process_token_features`:
  pocket 0.15, contact 0.15, cutoffs 4-20, geometric p 0.3), and z_init takes ContactConditioning's term - its class
  encodings and the Fourier-encoded threshold through `encoder` - on the map's own tensors, added less the port's uniform
  `encoding_unspecified` so that tensor's gradient is its own pairs' alone. `test-boltz2contact` +
  `boltz2_contact_oracle.py`: the sampler 1000 of 1000 the same classes and thresholds as Boltz's under replayed draws
  (and 1000 on 1BRS), the module 1e-7 against Boltz's own on the checkpoint in float32, its float64 gradcheck 1.9e-6;
  each watched failing. The add-and-subtract into z_init is by construction, not checked by a gradient of its own.
  The confidence head's own `confidence_module.contact_conditioning` (confidencev2.py adds it to the re-embedded pair,
  from the same features) takes the drawn conditioning too, the same way on the map's tensors. Boltz-2's structure stage
  never runs the head (`confidence_prediction: false`), and no Boltz-2 confidence config is published, so that stage's
  proportions are trainingv2.py's DataConfig default, 0 - every pair UNSPECIFIED, which the port's `encoding_unspecified`
  already was - unless `--pocket-prop` / `--contact-prop` are given. Whole step against central differences in float64,
  the confidence stage conditioned (0.9 each): 27 tensors, worst 2.0e-7, the head's encoder, bias and unselected among them.
- **Boltz-2** - composed here too: its target_feat (the encoder's columns plus six token tables, `targetFeatAtomOnly`)
  and its fused template features (each slot's sparse feature rows, cropped with the rest; training's template draw
  keeps k = U{0..l} of the real slots whole, the rest weighing zero - a fused row carries both residues' restypes
  together, so OpenFold3's chain-at-a-time assembly does not apply; Boltz-2's own draw is `trainingv2.py`'s, the audit above).
  **`--source=<map>` steps Boltz-2's own parameters**, not the bundle's: the bundle is af3-any-model's converter's
  work, which copies one tensor into several (the relative encoding into the diffusion conditioning's, the atom
  transformers' one adaLN into a query and a key copy), negates and halves, permutes the MSA columns, writes zeros for
  a feature Boltz-2 lacks and folds LayerNorm scales into projections (the weight walk folds the token transformer's
  too). `make_boltz2_map.py` runs the converter on stand-in state dicts and recovers it element by element - 507.5 M
  copies, 384 products, 352 constants, checked against two random runs exactly, and the converter on the real
  checkpoint first held to every bundle tensor - and `boltz2source.cuh` composes that with the weight walk into 2D
  runs: the 5,035 Boltz-2 tensors (33 tied pairs - `output_projection.0` is `output_projection_linear` - one each; the
  buffer out) rebuilt into the port's tensors after every step, the port's gradients scattered back (a product's to
  both factors), every source set at load either through the copies or from the map's carried values, and the port
  rebuilt from them to the bit before training starts. Checkpoints are by Boltz-2's names. The Fourier embeddings Boltz-2
  holds (`requires_grad` off: the noise embedding and both contact encodings) are frozen. Read only for their values:
  the contact conditioning and the cyclic row (no constraint, no cyclic chain here), and the restype rows 0 (padding)
  and 32 (DN) - 🔴 this bundle predates the converter's `boltz2_dn_*` tensors, so a DNA `N` folds with the wrong row.
  **And `train-boltz2` trains it on Boltz-2's own losses** (`boltz2loss.h`, in `recipe_boltz2.h`), held by
  `test-boltz2loss` + `boltz2_loss_oracle.py` to **boltz 2.2.1's own loss functions**, imported and called
  (`AtomDiffusion.compute_loss`, `distogram_loss`, `confidence_loss` at token level with `alpha_pae` 1,
  `bfactor_loss_fn`) on the kitchen sink featurised for boltz2: pLDDT, PDE and PAE to 1e-9..1e-12, the distogram,
  resolved and B-factor terms to ~5e-8, the diffusion terms to 1.3e-7 (Boltz's alignment takes its SVD in float32);
  the selections (each token's distogram and centre atom, its frame) compared one by one, and watched failing with
  OpenFold3's nucleotide frame put back (18 tokens) and with OpenFold3's count-normalised mse (6.14 against 0.98).
  Where they are not OpenFold3's: the mse a WEIGHTED mean (/ 3 sum w), no bond term; the distogram 63 edges
  linspace(2, 22) with the diagonal out; the confidence per token - pLDDT, PDE, resolved and B-factor on the DISTOGRAM
  atom (CB), pLDDT against the CENTRE atoms (CA, C1') of resolved polymer tokens, PAE to each token's frame centre in
  Boltz's frames ((N, CA, C); a nucleotide's (C1', C3', C4') centred on C3'; none for UNK or a modified amino acid,
  whose atoms are its first; a ligand atom's nearest two same-chain atoms), resolved with class 0 the RESOLVED one;
  the pLDDT target in float32, as Boltz has it, since an lDDT on a bin edge drops a bin there. 🔴 **An unresolved
  ligand atom's frame is undefined in Boltz-2 itself**: its distance row is all +inf, so its "nearest" atoms are an
  argsort's choice among equals; here it has none and is its own centre (the case keeps ligand atoms resolved, so
  the oracle compares only what Boltz defines). 🔴 **With them, one of Boltz-2's TWO training stages, `train-boltz2 --stage`** -
  read off its training code, which is public after all: the `v2` branch of jwohlwend/boltz (`scripts/train/configs/
  structurev2.yaml`, `src/boltz/data/module/trainingv2.py`, `data/crop/boltz.py`; the `cp` branch, "Fold-CP" context
  parallelism, merges it and fixes its bugs - below). `structure`, the default (`structurev2.yaml`): diffusion 4,
  distogram 0.03, B-factor 0.001, 32 samples, max lr 5e-4, and **no rollout and no confidence head at all** -
  `Boltz2.forward` samples in training only where `confidence_prediction` is on, and that config has it off.
  `confidence` (the released checkpoint's own `training_args`: `structure_prediction_training` false): every parameter
  but `confidence_module`'s held - out of the optimiser, so never moved, decayed or clipped (4,583 of 5,035 tensors;
  `out_token_feat_update`, the other name it keeps, is Boltz-1's and absent from Boltz-2) - the trunk run without a
  gradient, no diffusion samples, distogram or B-factor; confidence 0.3 on every example (no resolution window), max lr
  1e-3, the rollout at 20, 50 or 200 steps. 🔴 **THIS TRAINER MIXED THE TWO UNTIL 2026-11-11** - the structure losses at
  the confidence stage's lr, rollout and weight, which is neither stage: the checkpoint's `training_args` were read as
  "the recipe" when they are the last stage's. Smoke on 6MRR, 20 steps: the structure stage 0.330 -> 0.075 above the
  floor; the confidence stage's loss 1.350 -> 1.135 with every held tensor byte-identical (its gate: a pretrained
  head's cross-entropy has a floor nobody knows, so a fall of a tenth and the held bytes, the latter watched failing
  with the hold removed). Both stages: AdamW's decoupled weight decay 0.003 by Boltz-2's own names (a tensor no example
  of the step touched neither decayed nor stepped, as torch skips a grad-None parameter), less its
  exclusions (`norm`, `rel_pos`, `.s_init`, `.z_init_`, `token_bonds`, `embed_atom_features`,
  `dist_bin_pairwise_embed`: 3,518 of 5,035 tensors decay); and the B-factor head trained - a Linear on the trunk's
  single the port has no tensor for, so its forward and gradients are the trainer's own, on the map's carried values,
  its cotangent into the trunk. The truth file carries each atom's B-factor (make_of3_example.py writes a sixth column;
  one without it masks the loss out). 🔴 **The truth's permutation reaches the confidence losses alone**, as Boltz-2's
  symmetry correction does (`get_true_coordinates`, for `confidence_loss`): it noises, scores and bins the diffusion
  and distogram against the truth as featurised (`AtomDiffusion.forward` takes `feats["coords"]`; the distogram target
  is binned in the featuriser), where OpenFold3 permutes before every loss - and this trainer did so for Boltz-2 too
  until 2026-11-11. **And the confidence truth is chosen as Boltz-2 chooses it** (`boltz2sym.h`, its
  `minimum_lddt_symmetry_coords`): the chain swaps (`get_chain_symmetries`: a product over the crop's chains of the
  same-entity, same-size chains, the first 1000, the permutations, 100 at most) by lDDT against the sample, then
  greedily each residue's and molecule's atom swaps - a standard residue by Boltz-2's own table alone (ASP, GLU, PHE,
  TYR, a nucleotide's OP1/OP2; not ARG or the others perms.txt also lists), a ligand or modified residue by its
  perms.txt alternatives. Held by `test-boltz2sym` + `boltz2_sym_oracle.py` to boltz's own `get_chain_symmetries` and
  `minimum_lddt_symmetry_coords` (the residue swaps from its `const.ref_symmetries`) on `fixtures/boltz2sym` - a
  homodimer, a DNA strand and two glycerols, the prediction's chains, glycerols and symmetric atoms swapped - whole and
  with one chain cropped away: the same atoms chosen, 298 of 418 and 156 of 276 taking another's truth, 9.3e-7 (boltz's
  float32 coordinates); watched failing with the atom swaps off (13 A). Boltz-2 reads its ligand alternatives from its
  CCD pickles, which the oracle does not (the same alternatives go to both sides). **And the rollout is Boltz-2's
  sampler** (`AtomDiffusion.sample`), where it was AlphaFold 3's: its N levels then a 0 (`sample_schedule`), the noisy
  copy rigid-aligned onto each answer before the step (`alignment_reverse_diff`; `rigidAlignK`, the inference port's
  kernel, now over float64 positions too), and in training the checkpoint's `diffusion_process_args` - sigma_min 4e-4,
  noise_scale 1.0, a step_scale drawn a rollout from `step_scale_random` (1.0-1.5); validation samples as Boltz-2
  predicts (the bundle's 1e-4, 1.003, 1.5). The inference port is byte-identical through the kernel's change (6MRR,
  boltz2); validation on 6MRR at step 0 reads lDDT 0.914 with Boltz-2's sampler and 0.915 with AF3's. Not emulated:
  Boltz centres over its padded atoms too (up to 31 a window's padding). 🔴 **And the crop is Boltz-2's**
  (`boltz2crop.h`, `cp`'s `BoltzCropper`; 2026-11-11): a query token - from the example's `preferred=` chain or
  interface, as Boltz's sampler hands one over, else a random interface (chain pairs with resolved atoms within 5 A,
  `compute_interfaces`) or chain - then every resolved token by its distance from it, each bringing its chain's
  residues within a neighbourhood drawn from 0, 2, ..., 40 (0 the residue alone, all of a ligand's atoms; 40 a
  contiguous run), until the next would pass `--crop` tokens (384, `max_tokens`) or `--crop-atoms` (3,456,
  `max_atoms`). No chain crop - Boltz has none - and it crops every entry whatever its size, so a token whose centre
  is unresolved and that no neighbourhood reaches is dropped, as there. Held by `test-boltz2crop` +
  `boltz2_crop_oracle.py` to `cp`'s own `BoltzCropper.crop` (a checkout at `~/beta/boltz-cp`: pip's boltz has no
  training crop), which crops the kitchen sink - synthetic chains packed in a sphere, 19 interfaces, 8% of its tokens
  unresolved - 400 times under numpy draws it records and the C++ replays: **400 of 400 the same tokens** (133 of a
  sampled chain, 133 of a sampled interface, 134 drawn), and the 19 interfaces Boltz's `compute_interfaces` finds.
  Watched failing with the stop made a skip (79 of 400) and the interface cutoff at 10 A (148). On 1BRS (597 tokens,
  six chains) it crops 360-384 tokens, the atom cap binding below 384. The DNA double-helix option is off in Boltz-2's
  configs and not ported. Still not Boltz-2's: its data (RCSB 0.55 at resolution <= 9 A and AFDB distillation 0.45
  with its B-factors overridden; pocket and contact conditioning 0.15 each, single-sequence 0.05, templates off). Its
  gradient clipping is Lightning's `gradient_clip_val` 10 on a batch of one with no accumulation - the
  trainer's per-example clip on one GPU; on several, Lightning clips after the average and this trainer before it.
  🔴 **AND THE `v2` BRANCH IS BUGGY, AS REPORTED; `cp` FIXES WHAT FOLLOWS.** The cropper's neighbourhood loop
  (`while new_tokens.size < neighborhood_size`) never ends when fewer tokens are left; the paired MSA's residue
  types are written into the cached MSA in place; the taxonomy set is built of `(chain, sequence)` pairs and tested
  for `(chain, row)`, so paired rows are never struck from the unpaired ones and appear twice - 🔴 **the same line is
  in pip boltz 2.2.1's INFERENCE featuriser** (`featurizerv2.py:324`), so Boltz-2 folds with those rows duplicated; a
  failing example retries `__getitem__(idx)` on the same index, recursing for ever, and a failing MSA returns example
  0; every item draws from a fresh unseeded RNG; `grad_norm` is logged before the backward (the last step's); the
  sample chunking and the PAE's resolved mask are wrong past one structure a batch. None reaches the loss functions
  this trainer is held to: `v2`'s loss files are pip 2.2.1's byte for byte, and `cp` changes them only past one
  sample or one structure a batch. Its dropout is the trainer's already: pair 0.25 in the trunk, the template stack and the
  confidence pairformer, MSA 0.15 and its pair 0.25 (the checkpoint's `msa_args`, `pairformer_args`,
  `confidence_model_args`; the template module's default). `--source`'s set-up is 2.7 s: it read
  each port tensor's slice of the bundle through a table of the map expanded element by element, and kept the last
  eight - while a stacked tensor (64 pairformer blocks in one) is read a block at a time by dozens of port tensors in
  turn, so it rebuilt nearly every one (772.7 s). The runs are read straight from the map now, a port tensor a thread,
  the same runs in the same order (a fingerprint of them, printed beside the count, is the same either way). 🔴 **AND
  ITS VALIDATION SCORED THE LIVE WEIGHTS UNTIL 2026-11-11**: the optimiser swaps in the EMA by swapping each
  parameter's pointer, and `gather()` rebuilt the port from the live slab regardless - so after 3 steps at lr 1e-3 the
  "EMA" read lDDT 0.6928 (pLDDT 81.7), the live weights', where it reads 0.9257 against the pretrained 0.9205 now. It
  gathers from wherever the sources point. The bundle path was never affected (af3: 0.8682 pretrained, 0.8705 after
  the same 3 steps, 0.8699 with `--bf16 --tf32`).



🔴 **THE DENOISER'S 4e-4 IS THE PORT'S ROUNDING, AND IT WAS SHOWN RATHER THAN ASSUMED.** boltz2 reads 4.1e-4 against
`denoise()` and openbind0 2.0e-4, where every seam up to the encoder's skip is 1e-6 or under. Three measurements put it
in the transformer's float32 and not in a convention: this denoiser in **float64** is as far from the port as in
float32 (4.0e-4, 1.9e-4); its float32 is only 8.5e-5 / 4.4e-5 from its own float64; and `test-af3diff` - the
transformer alone, on random inputs at 68 tokens - reads 7.4e-5 (af3) and 1.45e-4 (openbind0) against the port.
Its bar is 1e-3, and `test-af3denoise --falsify` (pre-trunk queries and the padded-key mask flipped) reads **0.74 and 0.88**.
`--stages` prints every seam; `--sens` the port against itself with its inputs moved 1e-7.

🔴 **THE STRUCTURE MODULE ON RANDOM INPUTS IS CHAOTIC, SO ITS GATE READS THE TRUNK'S REAL ONES.** With unit-variance
random single and pair it read 9.3e-4 against the port - and the port moves 1.2e-3 against ITSELF when those inputs are
moved 1e-7: eight iterations of sharp IPA softmaxes amplify a last place by 1e4. On the evoformer's real outputs the
same comparison is 3.5e-7, the port's own sensitivity 3.4e-7.

🔴 **AND THE CONFIDENCE HEAD'S pLDDT IS HELD TO THE PORT'S OWN CONDITIONING, MEASURED EACH RUN.** PAE and PDE agree to
4.5e-6, while intellifold2's pLDDT read 6.6e-4 and openbind0's 3.6e-4 - and the single after the blocks already 3.4e-4,
the pair 3e-6. The single track reads the pair through the single attention's bias: moving the port's PAIR by 1e-7 moves
its own pLDDT logits 2.0e-4 (intellifold2) and 3.9e-3 (openbind0), where moving its single moves them 2.3e-5. So the
gate takes the port against itself with both inputs moved 1e-7 and holds pLDDT to max(1e-4, 4x that).

🔴 **A LAUNCH BOUND BY `blocks(n)` IS A 256-THREAD BOUND.** `blocks(n, t = 256)` - five kernels here launched 128
threads a block over `blocks(n)` blocks, so the second half of their work never ran: ESMFold2's q/k preparation (the atom
stack read 0.12 against the port at its first block) and the AF2 structure module's rigid update and identity, which no
gate saw because both its inputs were under 128 residues. The structure module's gate takes 1BRS (199) now.

`tape.cuh` is a reverse-mode tape over `real` whose weights are Params (bioemu2/src/vjp.cuh's tape, op for op,
with the weights' gradients): BioEmu2's denoiser is written on it, the static context included, because a graph of
~2,000 ops with a handful of custom ones ported more faithfully op by op than as hand-written backwards.

🔴 **BioEmu2's d/dx IS FLOAT32-LIMITED, AND THE PORT'S TWO FLOAT32 PATHS AGREEING DOES NOT SAY OTHERWISE.** At sigma 5 on
random noise the network's part of d/dx read 2.1e-2 against the port's vjp tape, where the port against itself (x moved
1e-7) reads 3.1e-4 - so it looked like a defect. It is not: both sides cut to the same depth agree to 1.3e-7 with no
layers, the context agrees to 1e-7, the float64 gradcheck holds every tensor, and this denoiser's float32 is 1.0e-2 from
its own float64 - as far as the port's float32 is. The port's vjp and denoise() agree to 8e-6 because they make the
same cuBLAS calls in the same order. A nudge of the INPUT measures conditioning; it does not measure rounding.

## The reference-free gate (`gradcheck.cuh`)

The whole library is written on `real`, float or (`-DGRAD_F64`) double. In double, each tensor's analytic gradient
dotted with a random direction is held to a Richardson-extrapolated central difference of the same forward, the
outputs differenced elementwise (never two large losses subtracted), at h = 1e-7 x the tensor's RMS: a correct
gradient reads ~1e-6, and deleting one term of the LayerNorm backward reads 1.5 (74 tensors fail). Up to three
directions a tensor, because a ReLU input within h of its kink spoils one direction and a wrong gradient all of them.
When all three fail, three more are tried with the direction scaled elementwise by |w| / rms(w): a weight with
near-dead columns (protenix2's `projectAtomFeaturesForAggr` has 130 output channels whose largest entry is 3e-3 of the
tensor's rms) holds ReLU inputs that a step sized to the tensor crosses in EVERY random direction - 14% of that
projection's outputs sit within 1e-6 rms of zero - and stepped in proportion to itself each entry stays on its side.
🔴 A loss over padded positions is not defined: a query masked in every key has logits q.k - 1e9, and even float64
rounds q.k there to 1e-7, so every gate's cotangent is zero on padding - as a loss over real residues is.

## The gate

`oracle_af2_block.py` runs af3-any-model's JAX `EvoformerIteration` in **float64** on random inputs with a padded
tail and a partly masked MSA row, the block's parameters sliced out of the real checkpoint, and takes `jax.vjp` of
`sum(msa_out * ct_msa) + sum(pair_out * ct_pair)` to both inputs and to all 85 parameter tensors. It runs the same
vjp in **float32** too and records, per tensor, how far the reference's own float32 lands from its float64.

`test-af2-block` holds every tensor to `max(1e-4, 3 x JAX float32's error)`: a gradient ill-conditioned in JAX is
ill-conditioned here, and one that is analytically zero (the row attention's `feat_2d_norm/offset` - that norm feeds
only the pair bias, and a softmax gradient sums to zero over the keys) has only rounding on either side. Every
parameter gradient starts as NaN, so one the backward never writes fails.

```
~/.venv-lfjax/bin/python grad/oracle_af2_block.py --out grad/data/af2-block --seed 1
~/.venv-lfjax/bin/python grad/oracle_af2_block.py --extra --out grad/data/af2-extra-block
~/.venv-lfjax/bin/python grad/oracle_af2_block.py --opm-last --out grad/data/af2-block-opmlast
~/.venv-lfjax/bin/python grad/oracle_af2_block.py --pad 0 --L 48 --S 7 --block 20 --out grad/data/af2-block-nopad
~/.venv-lfjax/bin/python grad/oracle_af2_block.py --L 48 --S 7 --block 20 --out grad/data/af2-block-b20
nvcc -O2 -std=c++17 -arch=sm_80 -o grad/test-af2-block grad/test_af2_block.cu -lcublas
for d in grad/data/*/; do grad/test-af2-block $d | tail -1; done
```

`--nblocks 3 --block 10 --seed 3 --out grad/data/af2-stack3` dumps a three-block stack, which the same
binary runs through `af2::Stack` - inputs kept, every block replayed before its backward.

All five single-block dumps pass, the worst tensor at 0.26-0.45 of its bar (2026-11-03, A100). The forward agrees with float64 at
1e-7 to 3e-6, inside JAX float32's own error on every case.

🔴 **A FAILING SEED CAN BE A ReLU TIE, NOT A DEFECT.** Two seeds failed first, both the same way: ONE element of
the pair transition's hidden layer within float32 rounding of zero, so its ReLU gate went the other way from
float64 - one channel of `transition1/bias` off by 0.75 (or 2.3) with every other channel within 1e-6, and every
tensor upstream inheriting it. A block has ~900k ReLU inputs, so a tie is a few-percent event, and JAX's float32
happened to land on float64's side. `test-af2-block <dump> --show=<param>` prints a tensor's worst elements; a single outlier
channel is the signature. The gate's seeds are chosen tie-free.

🔴 **AND A FULLY MASKED SOFTMAX ROW HAS NO DEFINED GRADIENT.** A padded residue's query row is masked in every key,
so its logits are `q.k - 1e9`: float64 keeps `q.k`, float32 keeps nothing. The oracle zeroes the cotangent of every
padded output, which is what a loss over real residues does; with it nonzero the comparison was 5e8 on one tensor
and 1e-3 everywhere, measuring nothing.

## Cost

One block trained at the training crops, A100, random weights; the PyTorch bars are the same blocks in PyTorch
2.7 (`bench_torch_af2_block.py`, `bench_torch_af3_block.py`), backward in ms:

| block | float32 | TF32 | **bf16** (`--bf16`) | PyTorch eager, bf16 autocast | PyTorch `torch.compile`, pure bf16 |
|---|---:|---:|---:|---:|---:|
| AF2, L 256, S 128 | 38.1 | 17.6 | **7.22** | 32.6 (4.5x) | 12.7 (1.76x) |
| AF2, L 384, S 128 | | | **14.78** | | 26.3 (1.78x) |
| AF3 pairformer, n 384 | 46.3 | 26.1 | **10.9** | 48.0 (4.4x) | 19.6 (1.80x) |
| AF3 pairformer, n 768 | | | **51.6** | | 128.9 (2.50x) |

(AF3's float32 and TF32 columns are from before the bf16 work; eager PyTorch is 59.6 / 35.7 there on AF2 and
81.2 / 51.3 on AF3.) A stack's AF2 backward keeps its running gradients bf16 from block to block, so the bf16 column
is `blockBackwardRun`'s; `blockBackward`, converting a float cotangent in and float gradients out, is 0.1-0.2 ms
more. The AF2 forward in bf16 is 6.0 ms against compile's 7.2 (12.8 against 16.4 at L 384, before the fused projection); one block's activations are 1.6 GiB at L 256 (compile: 1.9) and 12 GiB for AF3 at n 768 (compile: 16.6).

**A whole stack trained** (`bench-af2-block --bf16 --stack --graph`: AF2's 48 blocks at L 256, rematerialised,
forward then backward; bindcraft2's stack-level tricks, `af2::Stack`):

| | forward | backward | step |
|---|---:|---:|---:|
| every block replayed before its backward | 317 | 676 | 993 ms |
| ...each block's replay and backward one CUDA graph (`graphs`, on a capturable stream) | 318 | 657 | 975 ms |
| ...and **keep tiers** (17 of 48 blocks kept, their backward with no replay) | 318 | 549 | 867 ms |
| ...out-of-place residual links, bf16 LayerNorm-input saves, the trimul's smaller save (20 kept) | 306 | 510 | 816 ms |
| ...and the **graded keep** (19 whole blocks kept, the other 28 keep their attentions' outputs) | 306 | 495 | 801 ms |
| ...the triangle multiplication's projection fused with its prep; the LayerNorms read their transposes | 289 | 485 | **774 ms** |
| ...and the opt-in **bf16 residual states** (`Block::bf16Res`) | 280 | 479 | 759 ms |

- **Keep tiers**: the forward keeps the last blocks' whole saves - the first the backward reaches - in the stack's own
  arena, as many as the free memory holds past one block's working set (measured on block 0; `keepBytes` sets it).
  Exact: a kept block's backward reads what its replay would have recomputed. 1.7 GiB of saves a block at L 256,
  after the forward-only float LayerNorm outputs moved to the stream-ordered pool (15 blocks kept to 17).
- **Graphs**: each block's backward captured and the exec updated in place from block to block (same kernels, other
  pointers), the first kept and first replayed block uncaptured so one-time work happens outside a capture: 2.6%.
  An exec is updated only from a block of its own kind (kept, graded, replayed): a graded block's replay is the plain
  replay less its flash forwards, and cudaGraphExecUpdate from one to the other SUCCEEDED and computed the wrong
  gradient (1.4e-1 in `test-bf16`) rather than refuse.
- **The graded keep** (bindcraft2's per-tensor tiers, `gradedKeep`): the replayed blocks keep their four attentions'
  bf16 output and lse (~70 MB a block at L 256) and their replay skips the flash forwards - ~0.8 ms for 70 MB, three
  times what a whole kept block buys a GB, so it is priced first and the whole blocks take what is left: 815 -> 801 ms.
- **Fewer bytes in the forward** (bindcraft2's `BLK_ONEPF`, its bf16 save-set, `projGateK`'s save): every residual link
  `y = a + b` out of place (a copy then an add was five passes for three) and no copy of the block's input: the
  forward 6.63 -> 6.22 ms. Every LayerNorm on a residual state saves x - mean in bf16 (centred, so the rounding is
  relative to the row's spread) in the pass that reads x, and the float states are temporaries: 17 -> 19 kept blocks.
  The triangle multiplication keeps its two sigmoids and ab = pj g (dgate_pre = dab ab (1 - g), no division) rather
  than the 640-wide pre-activation, and its centre only through its LayerNorm: 20 kept. Not taken: bindcraft2's
  uint8 sigmoids - with weight gradients a small gate's rounding reaches dW of the projection.
- **The triangle multiplication's projection fused with its prep** (bindcraft2's `projGateK`; `triProjK`): xn W on
  mma.sync, its epilogue writing ab channel-major (staged through shared memory) and the two sigmoids from the
  accumulators, so the 640-wide pre-activation never reaches memory - bit-identical to cuBLASLt + the two prep passes,
  377 -> 252 us at L 256 (a 128-row tile, halving the weight's re-reads, was slower: 287). And the column and
  ending-node LayerNorms read their rows transposed (`lnForward`'s `inner`) instead of a transposed copy being made for
  them: the AF2 forward 6.35 -> 6.02 ms, AF3's pairformer 8.5 -> 7.9.
- **The bf16 residual states** (`Block::bf16Res`, off by default): inside a block the states between the links in bf16
  (each added in float and rounded once; the block's input and output stay float), as a pure-bf16 PyTorch block
  holds them. The forward 6.36 -> 6.11 ms; against float32 the outputs move (pair out 1.3e-4 -> 2.9e-3) and the
  gradients hardly (every parameter 4.9e-3 -> 4.4e-3) - `test-bf16` holds it to twice the bars.
- **The bf16 carry** (`bf16Carry`, off by default): the blocks' inputs kept in bf16 and every block reading its input
  widened from that copy - the residual stream rounded to bf16 between blocks, held to float32 at the blocks' bars in
  `test-bf16`. It frees 1.4 of the 3.1 GiB of saved inputs at L 256 and costs 1% (the conversions); it is for the
  lengths where those inputs, quadratic in L, are what limits.
- Already so here: one arena serves the extra-MSA and the main stack (bindcraft2 shares its scratch between them).
  Not taken: bindcraft2's fused residual + gate + narrow (it belongs to a bf16 chain inside the block, not at its
  boundary) and one call for a whole design step (a design loop's, not a kernel's).

**What BF16 mode is.** `--bf16` / `setBf16(true)`: parameters and their gradients float; the big modules - AF2's
attention, transitions, triangle multiplications and OPM, AF3's grid attention, gated transitions and triangle
multiplications - keep their saved activations in bf16 and run every GEMM on bf16 operands with float
accumulation (`linearFwdBf`, `mmATBf`; a bias and a ReLU in the cuBLASLt epilogue); the pair's (and AF2's MSA's)
running gradient is bf16 (bindcraft2's dp), every module reading it in place and adding into it. `test-bf16` holds
whole blocks to float32 by relative rms at PyTorch autocast's own error on the same blocks.

**Where the time went**, in the order it paid (each commit message has its numbers):
- the flash attention in bf16 with FlashAttention-2's structure (`flash.cuh`: cp.async double buffering, m16n8k16
  from registers, ldmatrix.trans, ex2 softmax, q/k/v read in place from the packed projection);
- bf16 storage for the large activations, then bindcraft2's fusions: packed projection GEMMs (the triangle
  multiplication's proj | gate | output gate, AF3's Q | K | V | G), the gates' backward forming the softmax row
  term, the bias gradients summed in the kernels that write the gradients they sum, in-place gradient
  accumulation, bf16 running gradients;
- keeping what the backward used to recompute (the OPM's pair-layout product, AF3's swish product, the triangle
  multiplication's pre-gate output, the gated attention output);
- every bf16 GEMM through cuBLASLt with its algorithm TIMED (`gemmEx`: the first call of a shape runs the 16
  best-ranked candidates and keeps the fastest - cuBLAS's own pick for a bf16 output was often a one-stage s1688
  kernel, 186 us against 95 on the OPM's), which also retired the hand split of the weight gradients: 9.6 -> 8.9 ms;
- the pair bias projections' backward inside the LayerNorm backward that precedes them (`lnBackwardPairBias`:
  dy += dnb W^T and dW from the normalised input it recomputes - no transpose, no rank-H float GEMM, no saved output
  re-read), the running gradients bf16 between blocks, the OPM's four elementwise passes in one, the flash
  backward with chain ids and fixed-point sums compiled out where unused (5%), the attentions' input gradient bf16
  where only a LayerNorm reads it, and the elementwise passes eight bf16 a thread (the gate's bias summed in the
  kernel that writes it): 8.9 -> 8.22 ms;
- the attention backward's atomics priced by the 32-byte sector, not the lane (L2 charges an atomic a sector it
  touches: dQ's fragment pairs put four lanes in each of eight sectors, and trading one value between rows g and
  g ^ 1 puts eight in each of four - 0.68 -> 0.59 ms at the triangle shape alone); the bias gradients added straight
  from the registers that hold dS, unconditionally (a masked element's dS is exactly 0), in place of a pass reading dS
  back out of shared memory; the bias tile read by ldmatrix.trans, dS stored transposed with 32-bit stores into its
  own swizzled tile (read back for dQ by ldmatrix.trans), the clip as two per-key bounds, a query's four terms one
  128-bit load: the attention backward 0.83 -> 0.58 ms at the triangle shape, 17.6 -> 11.6 at AF3's n 768;
  8.22 -> 7.50 ms;
- dQ narrowed into the projections' bf16 copy by the last of a (b, h)'s key blocks to finish, while it is in L2 (a
  separate pass re-read the whole float dQ): 7.50 -> 7.46 ms, AF3 n 768 52.2 -> 51.6. (Counted per query tile, the
  fences after every tile's atomics cost more than the pass: 7.57.) The bias atomics past Q or K are predicated off,
  not pointed at one address: redirected, they serialised there whenever a length is not a multiple of 64 - the
  triangle shape at L 300 took 12.3 ms for 1.0 (`bench-flash`'s tri300; found porting this kernel to bindcraft2);
- the outer product mean's backward projection written straight in the [(i c), (j e)] layout its two GEMMs read
  (`opmDop`: a 64 x 64 mma.sync tile over K = 128 whole, its epilogue placing each column) where cuBLAS wrote
  [(i j), (c e)] and a 134 MB pass turned it round - 391 -> 210 us, bit-identical, and that buffer gone: 7.46 ->
  7.30 ms, 15.17 -> 14.78 at L 384.

**Measured and not taken**: a CUDA graph of the whole backward (2.4%: 11.40 against 11.68 ms on AF2, bindcraft2's
3%); a 32-row query tile for the attention backward (slower capped at 4 CTAs an SM and uncapped); unrolling its two
query halves; keeping a bf16 copy of each LayerNorm's input (as much forward as backward); cuBLASLt's BGRADA bias
gradient (a separate 104 us kernel of its own, even on the timed unsplit GEMM); cuBLASLt's RELU_AUX / DRELU epilogues
for the transitions' mask (both GEMMs slower: the forward 6.6 -> 7.5 ms, the backward 8.7 -> 9.3); the triangle
multiplication's gate backward over 64-row tiles or several 32-row tiles a block (152 -> 158-220 us); bindcraft2's OPM
reassociation (it pays where the alignment is shallower than O = 32); the attention backward's bias gradient summed
over two batch rows a CTA before its atomics (at a fixed register budget a CTA's keys and batch rows trade one for one
between dQ's atomics and the bias's, and two rows' Q and dO tiles do not fit three CTAs' shared memory), and its
Q and dO B fragments by ldmatrix.x4 (no change); the triangle-end and column attentions' transpose back folded into
their LayerNorm backward, each row written to its transposed place (7.46 -> 7.57: the scattered rows lose the tiled
transpose's locality); the pair-bias LayerNorm backward's register cap and grid (no change). `bench-flash --bf16-in` measured nothing of the bias atomics until
its packed q, k, v were random: zero v made every dS 0. `Sdpa::deterministic` sums the attention's bias gradients in fixed point (bitwise
reproducible; 5% of AF3's backward); AF2 training dropout is `Block::dropout`, its masks regenerated, never stored.

**What is left**: the flash backward is 1.5 of AF2's 7.3 ms at L 256 - latency-bound at 12 warps an SM, about twice
the forward without its atomics, and its bias gradient's atomics a quarter of it (the pair bias is shared by every
batch row, so they grow with it; one sector-op an eight elements, the least an f32 atomic does on an A100); the rest
is GEMMs and memory-bound passes around the float residual stream and the LayerNorms, which run near the bytes they
move.
