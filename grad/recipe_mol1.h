// Mol-1's training recipe (molence/Mol-1: mol/runner/train.py, mol/config/base.py, finetune_demo.sh), for
// train_core.cuh - grad/train-mol1, mol1's parameters. Mol-1 is a fork of Protenix (its files say so, "Based on
// Protenix", revision bd54a05): its trainer, its losses (mol/model/loss.py is Protenix's to the line), its crop, truth
// permutation, MSA draw and fine-tuning stages are Protenix's, so this is recipe_protenix.h (--stage= too) with what
// Mol-1 sets itself:
//   the model     its trunk: eight PairMixer blocks at the pair's 448 channels, then the pairformer at 320 between two
//                 bias-free adapters (the core composes it: train_core.cuh's nMix)
//   the update    48 diffusion samples (base.py's diffusion_batch_size, finetune_demo.sh's), N_cycle 4 (the demo's
//                 --model.N_cycle: 1 + U{0..3} cycles, 4 in validation; the model's own default, 20, is inference's)
//   the data      no templates (--data.template.enable_prot_template false) and no RNA alignments (the demo's; the
//                 example builder makes none unless given)
// Not here: Mol-1's constraint embedder (its `constraint` branch; deferred).
#pragma once
#include "recipe_protenix.h"

struct Mol1Recipe : ProtenixRecipe {
  static constexpr const char* prog = "train-mol1";
  static constexpr const char* defaultFamily = "mol1";
  Mol1Recipe() { wants = "mol1"; who = prog; samples = 48; maxRecycles = 3; valCycles = 4; }
  std::vector<int> templateDraw(int, int, std::mt19937_64&) const { return {}; }
  static constexpr bool paddingOnly = true;
};
