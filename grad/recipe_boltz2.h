// Boltz-2's training recipe, for train_core.cuh - grad/train-boltz2: Boltz-2's own parameters (--source, boltz2source.cuh)
// on Boltz-2's own losses, in one of its two stages. Read off its training code - the v2 branch of jwohlwend/boltz
// (scripts/train/configs/structurev2.yaml, src/boltz/model/models/boltz2.py; the cp branch merges it and fixes its bugs)
// - and the released checkpoint's hyper-parameters:
//   --stage=structure    structurev2.yaml: every parameter but the confidence head's; diffusion 4 (w(sigma) mse +
//   (the default)        smooth LDDT), distogram 0.03, its B-factor head 0.001; 32 samples, max lr 5e-4; no rollout and
//                        no confidence head (Boltz2.forward samples in training only with confidence_prediction on)
//   --stage=confidence   the checkpoint's training_args (structure_prediction_training false): the confidence head
//                        alone - every other tensor out of the optimiser, never moved, decayed or clipped - the trunk
//                        run without a gradient; confidence 0.3 (the four token-level terms) on every example, max lr
//                        1e-3; the rollout Boltz-2's sampler (AtomDiffusion.sample) at 20, 50 or 200 steps and a
//                        step scale drawn from step_scale_random, its truth chosen by Boltz-2's own symmetry
//                        correction (boltz2sym.h)
// The losses are boltz2loss.h, held to boltz 2.2.1's own functions by boltz2_loss_oracle.py; both stages AdamW's 0.003
// weight decay by Boltz-2's names. The crop is Boltz-2's (boltz2crop.h, BoltzCropper: no chain crop, a neighbourhood of
// 0-40, at most --crop tokens - 384, its max_tokens - and --crop-atoms atoms, 3,456); the data mix is not ported.
#pragma once
#include "boltz2loss.h"
#include "boltz2sym.h"
#include "boltz2crop.h"
#include "boltz2contact.h"
#include "boltz2contact.cuh"

__global__ void contactSubK(g::real* z, const g::real* sub, size_t m) { size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (t < m) z[t] -= sub[t]; }
__global__ void contactDiffAddK(g::real* g, const g::real* a, const g::real* b, size_t m) { size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (t < m) g[t] += a[t] - b[t]; }

struct Boltz2Recipe {
  static constexpr const char* prog = "train-boltz2";
  static constexpr const char* defaultFamily = "boltz2";
  int samples = 32, maxRecycles = 3, crop = 384, batch = 1; long warmup = 1000; double maxLr = 5e-4;   // (recycling_steps, lr_warmup_no_steps, max_tokens, batch_size)
  double confidenceDropout = 0.25;   // (confidence_model_args' pairformer dropout)
  bool dropoutLines = true;          // (layers/dropout.py get_dropout_mask: one draw a row, z[:, :, 0:1, 0:1])
  // (torch's AdamW skipping a grad-None parameter; Lightning's clip of the step's mean gradient; ema.py's warm_start;
  // the recycle count from RandomState(global_step))
  bool skipIdle = true, clipAfterMean = true, emaWarm = true, cyclesPerStep = true;
  double conditioningProb = 1, confidenceEmbProb = 1;   // (no conditioning dropped)
  bool bf16Trunk = true, bf16Confidence = false;   // (the trunk bf16, as recipe_of3.h says why)
  bool conformerPool = true;   // (featurizerv2_train.py: a random conformer of the molecule's a residue)
  bool trunkEval = false;
  bool rf3Lddt = false;        // (smooth LDDT's pairs as RF3 takes them: of3dev::lddtPair)
  int noisedUnresolved = 2;   // (centred on the resolved atoms, then on every real one, all noised)
  std::string stage = "structure";
  bool structure = true, confidence = false;
  static constexpr double distWeight = 3e-2, bfWeight = 1e-3;
  double confWeight = 1e-4;
  b2::DiffusionWeights W{};
  void checkWithoutMse() { W.mse = 0; }   // (--check-step: recipe_of3.h says why)
  static constexpr double stepScales[6] = {1.0, 1.1, 1.2, 1.3, 1.4, 1.5};   // (step_scale_random)
  // the optimiser's parameters, for the B-factor head and the confidence stage's check
  const OptimizerSetup* os = nullptr;
  int bfW = -1, bfB = -1, bfBins = 0;
  std::vector<double> bfGradW, bfGradB;   // (the B-factor head's gradients this example, added after the scatter)

  int cropAtoms = 3456;   // (structurev2.yaml's max_atoms)
  b2contact::Options condOpt;
  bool pocketSet = false, contactSet = false;
  bool arg(const char* a) {
    if (!strncmp(a, "--stage=", 8)) { stage = a + 8; return true; }
    if (!strncmp(a, "--crop-atoms=", 13)) { cropAtoms = atoi(a + 13); return true; }
    if (!strcmp(a, "--templates")) { useTemplates = true; return true; }
    // (structurev2.yaml's binder_pocket_conditioned_prop and contact_conditioned_prop, 0.15 each)
    // (each a "while random() < prop" loop, Boltz's own: at 1 or more it never ends)
    // (the confidence stage's are 0 - no Boltz-2 confidence config is published, and trainingv2.py's DataConfig
    // defaults both to 0.0 - unless given)
    if (!strncmp(a, "--pocket-prop=", 14)) { condOpt.pocketProp = prop(a, a + 14); pocketSet = true; return true; }
    if (!strncmp(a, "--contact-prop=", 15)) { condOpt.contactProp = prop(a, a + 15); contactSet = true; return true; }
    return false;
  }
  static double prop(const char* a, const char* v) {
    const double p = atof(v);
    if (!(p >= 0 && p < 1)) { fprintf(stderr, "%s: %s: a conditioning proportion is in [0, 1) - Boltz draws another constraint while random() < it, so 1 never stops\n", prog, a); exit(1); }
    return p;
  }
  bool configure(const std::string& family, bool hasSource) {
    if (family != "boltz2" || !hasSource) {
      fprintf(stderr, "%s: Boltz-2's recipe trains Boltz-2's own parameters: it needs --family=boltz2 and --source=<map>\n", prog); return false;
    }
    if (stage != "structure" && stage != "confidence") { fprintf(stderr, "%s: --stage=%s: structure or confidence\n", prog, stage.c_str()); return false; }
    structure = stage == "structure"; confidence = !structure;
    if (confidence) { maxLr = 1e-3; confWeight = 0.3; if (!pocketSet) condOpt.pocketProp = 0; if (!contactSet) condOpt.contactProp = 0; }
    return true;
  }
  // AtomDiffusion.sample: N levels then a 0 (tail), the noisy copy rigid-aligned onto each answer before the step
  // (realign); in training the checkpoint's diffusion_process_args (sigma_min 4e-4, noise_scale 1.0), in validation
  // as Boltz-2 predicts (the bundle's constants)
  bool samplers(Sampler& trainS, Sampler& valS) {
    const std::string S = "trunk.dialect.sampler.";
    if (!(M.has(S + "scheduleTail") && (int)M.meta(S + "scheduleTail") == 1 && M.flag("trunk.dialect.realignSampler"))) {
      fprintf(stderr, "%s: wants boltz2's sampler (scheduleTail 1, realignSampler) in the bundle's dialect\n", prog); return false;
    }
    valS.tail = valS.realign = true;
    trainS = valS; trainS.sMin = 4e-4; trainS.noiseScale = 1.0;
    trainS.drawScales = stepScales; trainS.nDraw = 6;
    // (validation_step samples with the module's own diffusion_process_args, not predict's: sigma_min 4e-4, noise
    // scale 1.0; the structure stage's step_scale 1.0 (structurev2.yaml), the confidence stage's the bundle's)
    valS.sMin = 4e-4; valS.noiseScale = 1.0; if (structure) valS.stepScale = 1.0;
    return true;
  }
  // AdamW (weight_decay 0.003, weight_decay_exclude: no decay on a parameter whose name has "norm", "rel_pos",
  // ".s_init", ".z_init_", "token_bonds", "embed_atom_features" or "dist_bin_pairwise_embed"); its B-factor head -
  // bfactor_module, a Linear on the trunk's single the port does not have: the map carries it; and the confidence
  // stage's hold (boltz2.py's __init__ and configure_optimizers: requires_grad off, out of the optimiser)
  bool optimizer(const OptimizerSetup& o) {
    os = &o;
    std::vector<g::real> wd(o.ps.all.size(), 0);
    int decayed = 0;
    for (size_t i = 0; i < o.ps.all.size(); ++i) {
      const std::string& nm = o.ps.all[i]->name;
      bool exclude = false;
      for (const char* k : {"norm", "rel_pos", ".s_init", ".z_init_", "token_bonds", "embed_atom_features", "dist_bin_pairwise_embed"})
        exclude = exclude || nm.find(k) != std::string::npos;
      if (!exclude) { wd[i] = (g::real)3e-3; ++decayed; }
    }
    o.opt.setDecay(wd);
    bfW = o.bm.index("bfactor_module.bfactor.weight"); bfB = o.bm.index("bfactor_module.bfactor.bias");
    if (bfW < 0 || bfB < 0 || o.bm.params[bfW].n != o.bm.params[bfB].n * (size_t)o.Cs) {
      fprintf(stderr, "%s: --source carries no bfactor_module.bfactor ([bins, %d] and [bins])\n", prog, o.Cs); return false;
    }
    bfBins = (int)o.bm.params[bfB].n;
    // the contact conditioning's tensors, by Boltz's names, the module reading the map's weights (gradients its own)
    {
      int k = 0;
      g::forEachParam(cc, "contact_conditioning.", [&](const std::string& name, g::Param& p, size_t len, bool) {
        const int i = o.bm.index(name);
        if (i < 0 || o.bm.params[i].n != len) { fprintf(stderr, "%s: --source carries no %s [%zu]\n", prog, name.c_str(), len); exit(1); }
        p.name = name; p.n = len; p.w = o.bm.params[i].w; p.g = dzeros(len); ccIdx[k++] = i;
      });
      cc0 = cc;
      for (g::Param* p : {&cc0.unspecified, &cc0.unselected, &cc0.W, &cc0.b}) p->g = dzeros(p->n);
      // ...and the confidence head's own (confidencev2.py: z_norm(z) + rel_pos + token_bonds + token_bonds_type +
      // contact_conditioning(feats), the same features the trunk's reads)
      k = 0;
      g::forEachParam(ccC, "confidence_module.contact_conditioning.", [&](const std::string& name, g::Param& p, size_t len, bool) {
        const int i = o.bm.index(name);
        if (i < 0 || o.bm.params[i].n != len) { fprintf(stderr, "%s: --source carries no %s [%zu]\n", prog, name.c_str(), len); exit(1); }
        p.name = name; p.n = len; p.w = o.bm.params[i].w; p.g = dzeros(len); ccCIdx[k++] = i;
      });
      ccC0 = ccC;
      for (g::Param* p : {&ccC0.unspecified, &ccC0.unselected, &ccC0.W, &ccC0.b}) p->g = dzeros(p->n);
    }
    if (!o.hasResolved) { fprintf(stderr, "%s: Boltz-2's confidence loss reads the resolved head, which this bundle lacks\n", prog); return false; }
    printf("Boltz-2's losses (boltz2loss.h): weight decay 0.003 on %d of %zu tensors, the B-factor head %d bins\n", decayed, o.ps.all.size(), bfBins);
    if (confidence) {
      int held = 0;
      for (size_t i = 0; i < o.ps.all.size(); ++i) if (!o.confSource[i]) { o.opt.frozen[i] = 1; ++held; }
      printf("Boltz-2's confidence stage: %d of %zu tensors held, the confidence head's %zu trained\n", held, o.ps.all.size(), o.ps.all.size() - held);
    }
    return true;
  }
  // (the structure stage samples no rollout; the confidence stage trains no structure - no diffusion samples, distogram,
  // B-factor or trunk backward)
  bool rollOut() const { return confidence; }
  int rolloutSamples(int) const { return 1; }
  // the data mix (structurev2.yaml): RCSB 0.55, AFDB distillation 0.45 (set=afdb); a line by its own (AF3-style)
  // weight, as the ClusterSampler gives one
  double setWeight(const std::string& set) const { return set == "pdb" ? 0.55 : set == "afdb" ? 0.45 : 0; }
  bool inOrder(const std::string&) const { return false; }
  double lineWeight(const Example& e) const { return e.weight; }
  // the method feature (featurizerv2_train.py, const.method_types_ids): AFDB for the distillation set
  // (override_method), else the entry's method, "other" (4) for one it lacks or the table does not name
  int methodId(const Example& e) const {
    if (e.set == "afdb") return 5;
    static const std::map<std::string, int> ids = {{"md", 0}, {"x-ray_diffraction", 1}, {"electron_microscopy", 2},
      {"solution_nmr", 3}, {"solid-state_nmr", 4}, {"neutron_diffraction", 4}, {"electron_crystallography", 4},
      {"fiber_diffraction", 4}, {"powder_diffraction", 4}, {"infrared_spectroscopy", 4}, {"fluorescence_transfer", 4},
      {"epr", 4}, {"theoretical_model", 4}, {"solution_scattering", 4}, {"other", 4}};
    auto it = ids.find(e.method);
    return it == ids.end() ? 4 : it->second;
  }
  bool structureLosses() const { return structure; }

  // the MSA (featurizerv2_train.py process_msa_features / construct_paired_msa, structurev2.yaml max_seqs 8192,
  // single_sequence_prop 0.05, msa_sampling): the step's depth ~ randint(1, 8192 + 1) - or, one time in twenty, the
  // query alone - its rows the query and a random subset of the rest (random_subset), the same rows every recycle (no
  // MSA subsampling in the module), the profile their mean one-hot (the deletion mean theirs, zero: boltz2 keeps none);
  // the paired feature (msa_paired) the featuriser's, cell by cell
  int valCycles = 4;   // (validation_args recycling_steps 3)
  int msaRows(const Example& e) const { return std::min(8193, e.P); }
  void msaStep(Example& e, std::mt19937_64& gen) const {
    std::uniform_real_distribution<double> U(0, 1);
    const int depth = U(gen) > 0.05 ? std::uniform_int_distribution<int>(1, 8193)(gen) : 1;
    std::vector<int> rows;
    if (e.P > depth) {
      std::vector<int> rest(e.P - 1); for (int i = 0; i < e.P - 1; ++i) rest[i] = i + 1;
      for (int i = 0; i < depth - 1; ++i) std::swap(rest[i], rest[std::uniform_int_distribution<int>(i, (int)rest.size() - 1)(gen)]);
      rows.push_back(0); rows.insert(rows.end(), rest.begin(), rest.begin() + (depth - 1));
    } else for (int r = 0; r < e.P; ++r) rows.push_back(r);
    keepMsaRows(e, rows);
    const int n = e.n, W = e.profW;
    std::fill(e.profile.begin(), e.profile.end(), 0.f); std::fill(e.delMean.begin(), e.delMean.end(), 0.f);
    for (int r = 0; r < e.P; ++r)
      for (int t = 0; t < n; ++t) {
        const int code = e.msaCode[(size_t)r * n + t];
        if (code >= 0 && code < W) e.profile[(size_t)t * W + code] = (float)((double)e.profile[(size_t)t * W + code] + 1.0 / e.P);
        e.delMean[t] = (float)((double)e.delMean[t] + e.msaDel[(size_t)r * n + t] / e.P);
      }
  }
  std::vector<int> cycleRows(const Example& e, std::mt19937_64&, int S) const {
    std::vector<int> r(std::min(S, e.P)); for (size_t i = 0; i < r.size(); ++i) r[i] = (int)i; return r;
  }

  // the templates (trainingv2.py load_templates): structurev2.yaml trains with none (use_templates false); --templates
  // turns Boltz-2's draw on - a chain none with probability 0.6, else randint(1, min(4, l) + 1) of its l, a random
  // permutation's first
  bool useTemplates = false;
  std::vector<int> templateDraw(int l, int, std::mt19937_64& gen) const {
    const int m = std::min(4, l);
    if (!useTemplates || m == 0 || std::uniform_real_distribution<double>(0, 1)(gen) < 0.6) return {};
    const int k = std::uniform_int_distribution<int>(1, m)(gen);
    std::vector<int> p(l); for (int i = 0; i < l; ++i) p[i] = i;
    std::shuffle(p.begin(), p.end(), gen); p.resize(k); return p;
  }

  // BoltzCropper (boltz2crop.h): the sampler's chain or interface where the example names one (preferred=), else a
  // random interface or chain of the entry - every time, as Boltz crops whatever an entry's size
  bool chainCrop(const Example&) const { return false; }
  std::vector<int> cropTokens(const Example& base, const of3::Layout& L, int budget, std::mt19937_64& gen, std::string& strategy) const {
    const b2::Layout B = b2::makeLayout(L, base.names.data(), base.aatype.data(), base.isMod.data());
    const b2crop::Entry E = b2crop::entry(base.n, base.dense, base.asym.data(), base.ri.data(), B.center, L.exists, base.xt, base.gm);
    auto draw = [&](int k) { return std::uniform_int_distribution<int>(0, k - 1)(gen); };
    const int chain = base.preferred.size() == 1 ? base.preferred[0] : -1;
    const std::pair<int, int> iface = base.preferred.size() == 2 ? std::make_pair(std::min(base.preferred[0], base.preferred[1]), std::max(base.preferred[0], base.preferred[1]))
                                                                 : std::make_pair(-1, -1);
    std::vector<int> keep;
    try { keep = b2crop::crop(E, budget, cropAtoms, draw, chain, iface); }
    catch (const std::exception& x) { fprintf(stderr, "%s: %s: BoltzCropper: %s\n", prog, base.input.c_str(), x.what()); exit(1); }
    if (keep.empty()) { fprintf(stderr, "%s: %s: BoltzCropper kept no token\n", prog, base.input.c_str()); exit(1); }
    strategy = "BoltzCropper";
    return keep;
  }
  // (the confidence head on every example of its stage - no resolution window; the confidence truth its own)
  struct Ex { bool confOn = false; b2::Layout B; std::vector<double> xtC, gmC; std::shared_ptr<b2contact::Conditioning> cond; };
  Ex begin(const Example&, const Example& e, const of3::Layout& Lay, std::mt19937_64& gen, bool draw) const {
    Ex x; x.confOn = confidence; x.B = b2::makeLayout(Lay, e.names.data(), e.aatype.data(), e.isMod.data());
    // the pocket / contact conditioning (featurizerv2_train.py process_token_features, boltz2contact.h: pocket 0.15,
    // contact 0.15, cutoffs 4-20, geometric p 0.3) - in training, the structure stage's (structurev2.yaml); where
    // Boltz's sampler raises (a chain with no resolved atom) its dataset serves another example, here this one
    // unconditioned (counted); the confidence stage draws only when asked (its proportions 0 by default), the drawn
    // conditioning into the trunk and the head both
    if (draw && (condOpt.pocketProp > 0 || condOpt.contactProp > 0)) {
      std::vector<int> chain(e.n), mol(e.n); std::map<int, int> at;
      for (int t = 0; t < e.n; ++t) {
        if (!at.count(e.asym[t])) { const int k = (int)at.size(); at[e.asym[t]] = k; }
        chain[t] = at[e.asym[t]]; mol[t] = Lay.ligand[t] ? 3 : Lay.dna[t] ? 1 : Lay.rna[t] ? 2 : 0;
      }
      const auto T = b2contact::tokens(e.n, e.dense, chain.data(), e.ri.data(), mol.data(), x.B.center, Lay.exists, e.xt, e.gm);
      try {
        auto c = std::make_shared<b2contact::Conditioning>(b2contact::sample(T, condOpt, b2contact::engineRng(gen)));
        if (c->conditioned()) { x.cond = c; ++conditioned; }
      } catch (const std::exception&) { ++raised; }
    }
    return x;
  }
  // (the conditioning as z_init's last term, Boltz's ContactConditioning on the map's own tensors: where the port
  // already adds encoding_unspecified to every pair, the module's output less that - so the shared tensor's gradient
  // is its own pairs' alone; the module's gradients kept apart and added after the scatter)
  mutable long conditioned = 0, raised = 0;
  mutable g::ContactConditioning cc, cc0;      // (cc0: the all-unspecified input's, the port's own add, subtracted)
  mutable g::ContactConditioning ccC, ccC0;    // (the confidence head's, confidence_module.contact_conditioning)
  int ccIdx[6] = {-1, -1, -1, -1, -1, -1}, ccCIdx[6] = {-1, -1, -1, -1, -1, -1};
  mutable bool ccStepped = false, ccCStepped = false;
  // (the two inputs on the device, reused - their buffers grow and are kept - and d.recipeData marking a conditioned example)
  mutable g::ContactInput cin, cin0;
  void upload(Ex& x, Dev& d) const {
    if (!x.cond) return;
    cin.upload(*x.cond);
    b2contact::Conditioning none = *x.cond; std::fill(none.cls.begin(), none.cls.end(), (int)b2contact::UNSPECIFIED);
    cin0.upload(none);
    d.recipeData = std::make_shared<int>(1);
  }
  void pairInit(Dev& d, g::real* z, int n) const {
    if (!d.recipeData) return;
    g::Scratch sc;
    const size_t m = (size_t)n * n * cc.C;
    g::real* sub = g::ARENA.zeros(m);
    g::contactForward(cc, cin, z);
    g::contactForward(cc, cin0, sub);
    contactSubK<<<g::blocks(m), 256, 0, STREAM>>>(z, sub, m);
  }
  void pairInitBackward(Dev& d, const g::real* dz) const {
    if (!d.recipeData) return;
    g::contactBackward(cc, cin, dz); g::contactBackward(cc0, cin0, dz);
    ccStepped = true;
  }
  // (the confidence head's: its re-embedding adds encoding_unspecified to every pair, so again the difference)
  void confPairInit(Dev& d, g::real* z, int n) const {
    if (!d.recipeData) return;
    g::Scratch sc;
    const size_t m = (size_t)n * n * ccC.C;
    g::real* sub = g::ARENA.zeros(m);
    g::contactForward(ccC, cin, z);
    g::contactForward(ccC, cin0, sub);
    contactSubK<<<g::blocks(m), 256, 0, STREAM>>>(z, sub, m);
  }
  void confPairInitBackward(Dev& d, const g::real* dz) const {
    if (!d.recipeData) return;
    g::contactBackward(ccC, cin, dz); g::contactBackward(ccC0, cin0, dz);
    ccCStepped = true;
  }
  // the B-factor head on the trunk's single (bfactor_module, a Linear; its input not detached), on the host in float64 -
  // the trunk's cotangent returned for the backward, the head's own gradients kept for after the scatter
  g::real* trunkSingleHead(Ex& x, const Example& e, Dev& d, const g::real* single, int Cs, bool train, Losses& L) {
    if (!structure) return nullptr;
    const int n = e.n;
    const auto sH = g::host(single, (size_t)n * Cs);
    const auto wH = g::host(os->bm.params[bfW].w, os->bm.params[bfW].n), bH = g::host(os->bm.params[bfB].w, bfBins);
    std::vector<double> lg((size_t)n * bfBins), gl(lg.size(), 0);
    for (int t = 0; t < n; ++t)
      for (int k = 0; k < bfBins; ++k) {
        double v = bH[k];
        for (int q = 0; q < Cs; ++q) v += (double)sH[(size_t)t * Cs + q] * wH[(size_t)k * Cs + q];
        lg[(size_t)t * bfBins + k] = v;
      }
    // (the AFDB set's B-factors zeroed - featurizerv2_train.py's override_bfactor, bfactor * 0.0 - so its loss masks
    // every token: an AFDB model's B-factor column is its pLDDT, not a B-factor; and so every predicted set's, whose
    // column make_of3_example.py keeps for RF3's pLDDT mask)
    const bool predicted = e.set != "pdb";
    const std::vector<double> none(predicted ? e.bf.size() : 0, 0.0);
    L.bfactor = b2::bfactorLoss(x.B, predicted ? none : e.bf, lg.data(), bfBins, bfWeight, gl.data());
    if (!train) return nullptr;
    bfGradW.assign(wH.size(), 0); bfGradB.assign(bfBins, 0);
    std::vector<double> ds((size_t)n * Cs, 0);
    for (int t = 0; t < n; ++t)
      for (int k = 0; k < bfBins; ++k) {
        const double gk = gl[(size_t)t * bfBins + k];
        if (gk == 0) continue;
        bfGradB[k] += gk;
        for (int q = 0; q < Cs; ++q) {
          ds[(size_t)t * Cs + q] += gk * wH[(size_t)k * Cs + q];
          bfGradW[(size_t)k * Cs + q] += gk * sH[(size_t)t * Cs + q];
        }
      }
    std::vector<g::real> dr(ds.begin(), ds.end());
    g::real* bfDs = d.zeros(dr.size());
    GK(cudaMemcpyAsync(bfDs, dr.data(), dr.size() * sizeof(g::real), cudaMemcpyHostToDevice, STREAM));
    GK(cudaStreamSynchronize(STREAM));
    return bfDs;
  }
  // (sampling_steps_random: 20, 50 or 200 steps drawn a rollout, the step scale drawn too - fixed: 20 steps at the
  // bundle's 1.5)
  int rolloutSteps(bool fixed, std::mt19937_64& gen, Sampler& sp) const {
    static const int steps[3] = {20, 50, 200};
    if (fixed) return 20;
    sp.stepScale = 0;
    return steps[gen() % 3];
  }
  // (get_true_coordinates: the symmetry correction is the confidence truth's alone - chain and atom swaps by lDDT
  // against the sample, minimum_lddt_symmetry_coords; the diffusion and distogram read the truth as featurised)
  void confidenceTruth(Ex& x, const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp, Example& e,
                       std::mt19937_64& gen) const {
    std::vector<std::string> standard(e.n);
    for (int t = 0; t < e.n; ++t) standard[t] = b2::standardName(e.aatype[t], e.isDna[t] > 0, e.isLigand[t] > 0, e.isMod[t] > 0);
    b2::symmetryTruth(P, keep, xp, standard, gen, x.xtC, x.gmC);
  }
  double distogramLoss(const Ex& x, const Example& e, const of3::Layout&, const g::real* lg, int bins, double* gd) const {
    return b2::distogramLoss(x.B, e.xt, e.gm, lg, bins, distWeight, gd);
  }
  // (token level: each token's logits at its slot 0 of the bundle's tiled heads)
  void confidenceLosses(const Ex& x, const Example&, const of3::Layout&, const g::af3::ConfidenceHead& ch,
                        const std::vector<double>& xp, const g::real* const lg[4], double w, std::vector<double>* const gr[4], Losses& L) const {
    L.plddt = b2::plddtLoss(x.B, xp, x.xtC, x.gmC, lg[0], ch.PB, (size_t)ch.dense * ch.PB, w, gr[0]->data());
    L.pde = b2::pdeLoss(x.B, xp, x.xtC, x.gmC, lg[1], ch.NB, w, gr[1]->data());
    L.pae = b2::paeLoss(x.B, xp, x.xtC, x.gmC, lg[2], ch.NB, w, gr[2]->data());
    L.resolved = b2::resolvedLoss(x.B, x.gmC, lg[3], (size_t)ch.dense * 2, w, gr[3]->data());
  }
  std::vector<double> lddtMask(const Ex&, const Example& e) const { return e.gm; }
  // (diffusion_loss_weight 4 on each sample's w(sigma) mse + smooth LDDT)
  void diffusionLoss(const Ex& x, const Example& e, const of3::Layout&, const std::vector<double>& xp, double sigma,
                     std::vector<double>& dx, int nSamples, const std::function<double(double, std::vector<double>*)>& smooth,
                     Losses& L) const {
    auto D = b2::diffusionLoss(x.B, xp, e.xt, e.gm, sigma, W, &dx, 4.0 / nSamples, smooth);
    L.mse += D.mse / nSamples; L.lddt += D.lddt / nSamples; L.diffusion += 4 * D.total / nSamples;
  }
  double total(const Losses& L, bool confOn) const {
    return L.diffusion + distWeight * L.distogram + (confOn ? confWeight * (L.plddt + L.pde + L.pae + L.resolved) : 0) + bfWeight * L.bfactor;
  }
  // the B-factor head's own gradients, which no port tensor carries
  void afterScatter() {
    // (the conditioning's gradients: the module's less the all-unspecified input's, into the map's tensors - the trunk's
    // and the confidence head's)
    const auto drain = [&](g::ContactConditioning& a, g::ContactConditioning& b, const int* idx, bool& stepped) {
      if (!stepped) return;
      g::Param* mine[4] = {&a.unspecified, &a.unselected, &a.W, &a.b};
      g::Param* port[4] = {&b.unspecified, &b.unselected, &b.W, &b.b};
      for (int k = 0; k < 4; ++k) {
        contactDiffAddK<<<g::blocks(mine[k]->n), 256, 0, STREAM>>>(os->bm.params[idx[k]].g, mine[k]->g, port[k]->g, mine[k]->n);
        GK(cudaMemsetAsync(mine[k]->g, 0, mine[k]->n * sizeof(g::real), STREAM));
        GK(cudaMemsetAsync(port[k]->g, 0, port[k]->n * sizeof(g::real), STREAM));
      }
      stepped = false;
    };
    drain(cc, cc0, ccIdx, ccStepped);
    drain(ccC, ccC0, ccCIdx, ccCStepped);
    if (bfGradW.empty()) return;
    const std::pair<int, std::vector<double>*> heads[2] = {{bfW, &bfGradW}, {bfB, &bfGradB}};
    for (const auto& [i, h] : heads) {
      std::vector<g::real> r(h->begin(), h->end());
      g::real* tmp = g::ARENA.get(r.size());
      GK(cudaMemcpyAsync(tmp, r.data(), r.size() * sizeof(g::real), cudaMemcpyHostToDevice, STREAM));
      g::add(os->bm.params[i].g, tmp, r.size());
      GK(cudaStreamSynchronize(STREAM));
    }
    bfGradW.clear(); bfGradB.clear();
  }
  std::string logExtra(const Losses& L) const {
    return ", B-factor " + std::to_string(L.bfactor).substr(0, 6) + (conditioned + raised ? ", conditioned " + std::to_string(conditioned) + " (" + std::to_string(raised) + " unconditioned where Boltz raises)" : "");
  }
  // --smoke. The structure stage: the loss above its floor, the B-factor term out of it - the gate asks whether the
  // structure terms train - must halve. The confidence stage: a pretrained head's cross-entropy sits near a floor no
  // one knows, so the bar is a fall of a tenth - and every tensor outside the head (by name, not by the optimiser's
  // hold, which is what is checked) the bytes it started with
  double smokeAbove(const Losses& L, double lddtFloor) const { return confidence ? L.total : L.total - 4 * lddtFloor - bfWeight * L.bfactor; }
  uint64_t heldBefore = 0;
  uint64_t heldDigest() const {
    uint64_t h = 1469598103934665603ull; std::vector<g::real> w;
    for (size_t i = 0; i < os->ps.all.size(); ++i) {
      if (os->confSource[i]) continue;
      w.resize(os->ps.all[i]->n);
      GK(cudaMemcpy(w.data(), os->ps.all[i]->w, w.size() * sizeof(g::real), cudaMemcpyDeviceToHost));
      const unsigned char* b = (const unsigned char*)w.data();
      for (size_t k = 0; k < w.size() * sizeof(g::real); ++k) h = (h ^ b[k]) * 1099511628211ull;
    }
    return h;
  }
  void smokeStart() { if (confidence) heldBefore = heldDigest(); }
  bool smokeOnTraining() const { return false; }
  // (a recipe's draw-time input: the mirror image's probability (an example's mirror=), the residues it atomises at
  // random (re-featurised, featuriser=); and prepare, its view of an example as it loads - its truth's masks, what its
  // line must carry: false leaves the example out - RF3's alone)
  double mirrorProb(const Example&) const { return 0; }
  bool atomizes(const Example&) const { return false; }
  std::string atomizeDraw(const Example&, std::mt19937_64&) const { return ""; }
  bool prepare(Example&) const { return true; }
  static constexpr bool paddingOnly = false;   // (true: it trains on the template padding of an input without templates)
  int smokeEnd(double before, double after) {
    if (!confidence) return -1;
    const bool held = heldDigest() == heldBefore, fell = after < 0.9 * before;
    printf("the confidence loss: %.4f -> %.4f; the held tensors %s\n", before, after, held ? "unchanged" : "CHANGED");
    printf("%s\n", held && fell ? "PASS" : !held ? "FAIL: a held tensor moved" : "FAIL: the confidence loss did not fall by a tenth");
    return held && fell ? 0 : 1;
  }
};
