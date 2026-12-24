// The native CUDA port of RFD4-Proteina.
//
//   cf-rfd4p <input dir> --weights=<dir> [--oracle=<dir>] [--out=<path>]
//
//   cf-rfd4p --job=<spec.json> [--weights=<dir>] [--weights-dir=<dir>] [--out=<design.pdb>]
//
// `<input dir>` is `rfd4p/export_input.mjs`'s `model.idx`/`model.bin`: the trunk's features for
// one sampler step, which is the differential path. `--job=` is the whole thing in one process -
// the spec read, the mmCIF featurised (`featurise/featurise.cpp`, linked in), the flow loop run and
// a structure written. `--weights=` is af3-any-model's rfd4p/ through `Model::loadBundle`, or
// `export_weights.mjs`'s float32 directory (cpp/featurise/weights_dir.h tells them apart; `--int8=` is its old name) - a `--job=` without one fetches that bundle into the weights
// directory (cpp/featurise/fetch.h: `--weights-dir=`, else ~/.cache/localfold); `--oracle=` is the CPU reference's answer stage by
// stage, and turns the first form into the differential that gates the port.
//
// 🔴 THIS HEADER SAID "WHAT THIS IS NOT, YET: A FOLD" LONG AFTER IT WAS ONE, and said the int8
// bundle "is not wired yet" while `gate.py`'s `int8 job` arm folded from it alone. A file's own
// first paragraph is the one thing nobody re-reads; both claims are gone rather than softened.
#include "trunk.cuh"
#include "decoder.cuh"
#include "sampler.cuh"
#include "encoder.cuh"
#include "chirality.cuh"
#include "partial.cuh"
#include "../../cpp/rfd4p/src/generate.cuh"
#include "../../cpp/rfd4p/src/metrics.h"
#include "../../cpp/rfd4p/src/oracle.h"
#include "../../cpp/featurise/fetch.h"
#include "../../cpp/featurise/run_flags.h"
#include "bundle.cuh"
#include <fstream>
#include <climits>
#include <cmath>
#include <sys/file.h>
#include <sys/stat.h>
#include <chrono>
#include <cmath>
#include <set>

// 🔴 OUTSIDE THE ANONYMOUS NAMESPACE. Declared inside it this is `<unnamed>::rfd4p`, which
// shadows the real namespace and makes every `rfd4p::Dims` in the file fail to resolve.
// The featuriser, linked in rather than run as a second process (featurise/featurise.cpp).
namespace rfd4p { namespace featurise { int run(int argc, char** argv); } }

namespace {

struct Opts {
  std::string dir, weights, oracle, gen, genOracle, enc, encOracle, int8, job, dumpSample, metrics,
      out = "design.pdb";
  // `--refold[=af3|af2]`: refold each design that passes the pre-oracle filters with our own
  // AlphaFold 3 (the default) or AlphaFold 2, as upstream's oracles do with DeepMind's (src/oracle.h).
  std::string refold;
  int seed = 0;      // a later design draws its own noise from seed + design
  int designs = 1;   // generate this many times, so a WARM one can be timed
  bool fast = true;  // TF32 and f16 on the tensor cores (the one path); --f32: float32 throughout, the reference
};

int generate(const Opts& o, const rfd4p::Dims& d, rfd4p::Trunk& t);

/** The checkout's own build of an oracle (cf-af3, cf-af2), beside this binary (cf-rfd4p). */
std::string oracleBinary(const std::string& oracle) {
  char self[4096];
  const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  std::string dir = n > 0 ? std::string(self, (size_t)n) : std::string("./cf-rfd4p");
  dir = dir.substr(0, dir.rfind('/'));
  return dir + "/cf-" + oracle;
}

// Validate optional integer metadata before narrowing to int; reject NaN/Inf, fractional values,
// out-of-range values, and negative values below `minValid` (preserving `-1` as the absent sentinel).
int strictOptMetaInt(const char* key, int absentVal, int minValid) {
  if (!M.has(key)) return absentVal;
  const double v = M.meta(key);
  if (!std::isfinite(v) || std::floor(v) != v || v < (double)minValid || v > (double)INT_MAX) {
    fprintf(stderr, "rfd4p: invalid %s=%.6g (expected exact integer >= %d)\n", key, v, minValid);
    lfExit(1);
  }
  return (int)v;
}

// Infer autoencoder block norm from transformer block weights (`node_norm.bias`), never from output heads.
int aeBlockNormType(const char* metaKey, const std::string& root) {
  if (M.has(metaKey)) return (int)M.meta(metaKey);
  const std::string nw = "w/" + root + ".transformer_layers.0.mhba.mha.node_norm.weight";
  const std::string nb = "w/" + root + ".transformer_layers.0.mhba.mha.node_norm.bias";
  if (hasW(nw)) return hasW(nb) ? 1 : 0;
  return 1;
}

int aeActivePairDim(const char* dimKey, const char* flagKey, const std::string& root, int nlayers) {
  bool active = M.meta(flagKey, 0) != 0 ||
                hasW("w/" + root + ".pair_rep_factory.linear_out.weight");
  for (int i = 0; !active && i < nlayers; ++i) {
    active = hasW("w/" + root + ".transformer_layers." + std::to_string(i) + ".mhba.mha.to_bias.weight");
  }
  return active ? (int)M.meta(dimKey, 0) : 0;
}

const float* buildAePairMask(const float* attnMask, int n, const char* slot) {
  const size_t pairs = (size_t)n * (size_t)n;
  float* pm = scratch<float>(slot, pairs);
  rfd4p::pairMaskK<<<blocks(pairs), 256, 0, STREAM>>>(attnMask, pm, n);
  return pm;
}

// Host decoder postprocessing supporting arbitrary `nTokenTypes` and stock `abs_coors` semantics
// (`abs_coors=true`: struct_linear outputs absolute coordinates directly; `abs_coors=false`: CA-relative).
rfd4p::GenOut postprocessDecoded(int n, int nTypes, int nTokenTypes, bool absCoors,
                                 const std::vector<float>& logits, const std::vector<float>& coorsFlat,
                                 const std::vector<float>& presence, const std::vector<float>& caNm,
                                 const std::vector<int>& seq, const std::vector<int>& tokenType,
                                 const std::vector<int>& coordGroup, const std::vector<int>& allowed,
                                 const std::vector<int>& legal, const std::vector<float>& emit,
                                 const std::vector<float>& pad) {
  rfd4p::GenOut out;
  out.coors.assign((size_t)n * 111, 0.f);
  out.atomMask.assign((size_t)n * 37, 0);
  out.residueType.assign(n, -1);
  for (int i = 0; i < n; ++i) {
    if (emit[i] == 0.f) {
      if (pad[i] != 0.f) {
        out.atomMask[(size_t)i * 37 + 1] = 1;
        for (int k = 0; k < 3; ++k) out.coors[(size_t)i * 111 + 3 + k] = caNm[i * 3 + k] * 10.f;
      }
      continue;
    }
    const int tt = std::max(0, std::min(nTokenTypes - 1, tokenType[i]));
    int best = 0;
    float bestV = -3.4028234663852886e38f;
    for (int r = 0; r < nTypes; ++r) {
      const float v = allowed[(size_t)tt * nTypes + r] ? logits[(size_t)i * nTypes + r]
                                                       : -3.4028234663852886e38f;
      if (v > bestV) { bestV = v; best = r; }
    }
    if (seq[i] < 0 || seq[i] >= nTypes) {
      fprintf(stderr, "rfd4p: conditioned residue type condSeq[%d]=%d out of range [0, %d)\n", i, seq[i], nTypes);
      lfExit(1);
    }
    const int rt = seq[i] != 0 ? seq[i] : best;
    if (rt < 0 || (size_t)(rt + 1) * 37 > legal.size()) {
      fprintf(stderr, "rfd4p: residue type %d out of bounds for legal table (%zu)\n", rt, legal.size());
      lfExit(1);
    }
    out.residueType[i] = rt;
    for (int a = 0; a < 37; ++a) {
      const bool required = coordGroup[(size_t)i * 37 + a] >= 0;
      const bool present = presence[(size_t)i * 37 + a] > 0.f || a == 1 || required;
      if (!(legal[(size_t)rt * 37 + a] && present)) continue;
      out.atomMask[(size_t)i * 37 + a] = 1;
      for (int k = 0; k < 3; ++k) {
        const float cNm = a == 1
                              ? caNm[i * 3 + k]
                              : (absCoors ? coorsFlat[(size_t)i * 111 + a * 3 + k]
                                          : coorsFlat[(size_t)i * 111 + a * 3 + k] + caNm[i * 3 + k]);
        out.coors[(size_t)i * 111 + a * 3 + k] = cNm * 10.f;
      }
    }
  }
  return out;
}

int run(const Opts& o) {
  // The encoder check and generation both return before the trunk check.
  if ((!o.encOracle.empty() && (o.enc.empty() || !o.gen.empty() || !o.oracle.empty())) ||
      (!o.genOracle.empty() && o.gen.empty()) || (!o.oracle.empty() && !o.gen.empty())) {
    fprintf(stderr, "use --oracle alone, --enc-oracle with --encoder, or --gen-oracle with --generate\n");
    return 1;
  }
  if (!o.weights.empty()) M.load(o.weights);
  M.load(o.dir);
  if (!o.oracle.empty()) M.load(o.oracle);
  if (!o.gen.empty()) M.load(o.gen);
  if (!o.genOracle.empty()) M.load(o.genOracle);
  if (!o.enc.empty()) M.load(o.enc);
  if (!o.encOracle.empty()) M.load(o.encOracle);
  for (int seg = 0; seg < (int)M.segs.size(); ++seg) M.upload(seg);
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  // The published int8 bundle, decoded on the device into the same names the float32 export writes.
  if (!o.int8.empty()) rfd4p::loadBlob(o.int8);      // af3-any-model's rfd4p/ (a .bin.zst and config.json)
  F32_TF32 = o.fast;
  CB(cublasSetMathMode(H, o.fast ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH));

  rfd4p::Dims d;
  d.n = (int)M.meta("meta/n");
  d.D = (int)M.meta("meta/tokenDim");
  d.P = (int)M.meta("meta/pairDim", 0);
  d.C = (int)M.meta("meta/condDim");
  d.PC = (int)M.meta("meta/pairCondDim", 0);
  d.TRI = (int)M.meta("meta/triMultC", 0);
  d.H = (int)M.meta("meta/nheads");
  d.nlayers = (int)M.meta("meta/nlayers");
  d.everyN = (int)M.meta("meta/updatePairEveryN", 1);
  d.useTriMult = M.meta("meta/useTriMult", 0) != 0;
  d.updatePairRepr = M.meta("meta/updatePairRepr", 0) != 0;
  d.classes = (int)M.meta("meta/seqReadoutClasses", 0);
  d.latent = (int)M.meta("meta/latentDim");
  d.nTokenTypes = (int)M.meta("meta/nTokenTypes", 7);
  d.recycleCondDim = std::max(1, (int)M.meta("meta/recycleCondDim", 1));
  d.recycleCondOff = (int)M.meta("meta/recycleCondOff", -1);
  d.normType = (int)M.meta("meta/normType", 0);
  d.triMultGate = (int)M.meta("meta/triMultGate", 0);
  d.pairWrite = (int)M.meta("meta/pairWrite", 0);
  d.useQkln = M.meta("meta/useQkln", 1) != 0;
  d.seqF = (int)M.meta("meta/seqFeatDim");
  d.condF = (int)M.meta("meta/condFeatDim");
  d.pairF = d.P > 0 ? (int)M.meta("meta/pairFeatDim", 0) : 0;
  d.pairCondF = d.P > 0 ? (int)M.meta("meta/pairCondFeatDim", 0) : 0;
  if (d.n <= 0 || d.D <= 0 || d.H <= 0 || d.D % d.H != 0 || d.latent <= 0 || d.nlayers <= 0 || d.nTokenTypes <= 0) {
    fprintf(stderr, "rfd4p: invalid model dimensions (n=%d D=%d H=%d latent=%d layers=%d nTokenTypes=%d)\n",
            d.n, d.D, d.H, d.latent, d.nlayers, d.nTokenTypes);
    return 1;
  }
  d.hasSeqReadout = hasW(rfd4p::wn("nn.sequence_readout.1.weight"));
  d.hasInsertion = hasW(rfd4p::wn("nn.insertion_q_proj.weight")) && hasW(rfd4p::wn("nn.insertion_k_proj.weight"));
  d.hasRecycle = hasW(rfd4p::wn("nn.s_cycle_proj.weight"));
  if (d.P > 0) {
    d.hasPairUpdate.resize((size_t)d.nlayers, 0);
    d.hasPairToSingle.resize((size_t)d.nlayers, 0);
    d.triInBiasMask.resize((size_t)d.nlayers, 0);
    const bool pairUpdateAllLayers = M.meta("meta/pairUpdateAllLayers", 0) != 0;
    for (int i = 0; i < d.nlayers; ++i) {
      const bool scheduled =
          d.updatePairRepr &&
          (pairUpdateAllLayers || (i < d.nlayers - 1 && d.everyN > 0 && i % d.everyN == 0));
      const std::string pu = "nn.pair_update_layers." + std::to_string(i);
      d.hasPairUpdate[i] = (scheduled && hasW(rfd4p::wn(pu + ".linear_x.weight"))) ? 1 : 0;
      if (d.hasPairUpdate[i] && d.useTriMult) {
        d.triInBiasMask[i] =
            (uint8_t)(rfd4p::triBiasBits(pu + ".tri_mult_out") | (rfd4p::triBiasBits(pu + ".tri_mult_in") << 2));
      }
      d.hasPairToSingle[i] =
          hasW(rfd4p::wn("nn.transformer_layers." + std::to_string(i) + ".mhba.mha.to_bias.weight")) ? 1 : 0;
    }
  }
  const int nRecycle = (int)M.meta("meta/nRecycle");     // (the input directory's)
  const size_t n = d.n, pairs = d.pairs();
  printf("rfd4p: %d tokens, %d layers, %d recycle%s\n", d.n, d.nlayers, nRecycle, nRecycle == 1 ? "" : "s");
  memReport("weights and input");     // (--mem: af3/src/common.cuh)

  rfd4p::Trunk t;
  t.d = d;
  t.mask = Fdev("in/mask");
  float* pairMask = scratch<float>("rfd4p.pairMask", pairs);
  rfd4p::pairMaskK<<<blocks(pairs), 256, 0, STREAM>>>(t.mask, pairMask, d.n);
  t.pairMask = pairMask;
  {  // (every pair live: the FP8 pair transition may accumulate its residual in place - fp8.cuh)
    const std::vector<float> m = download(t.mask, n);
    rfd4p::PAIRS_ALL_LIVE = std::all_of(m.begin(), m.end(), [](float v) { return v != 0.f; });
  }
  t.s = scratch<float>("rfd4p.s", n * d.D);
  // The pair tensor is half under --fast; `forward` picks and casts.
  t.z = d.P > 0 ? (o.fast ? (void*)scratch<half>("rfd4p.z16", pairs * d.P)
                          : (void*)scratch<float>("rfd4p.z", pairs * d.P))
                : nullptr;
  t.bbCa = scratch<float>("rfd4p.bbCa", n * 3);
  t.localLatents = scratch<float>("rfd4p.ll", n * d.latent);
  t.logits = d.hasSeqReadout && d.classes > 0 ? scratch<float>("rfd4p.logits", n * d.classes) : nullptr;
  t.insertion = d.hasInsertion ? scratch<float>("rfd4p.insertion", pairs) : nullptr;

  // Every stage is compared the moment it is produced, so the first one that moves is the one named -
  // a later stage's residual is its own fault plus everything upstream of it.
  // 🔴 THE BAR FOLLOWS THE ARITHMETIC. TF32 carries ten mantissa bits, so the exact path's 1e-5 would
  // fail a --fast run that is working perfectly; these are the bounds the other ports' gates use.
  //
  // 🔴 AND THE DECODER'S FLOOR IS HIGHER THAN THE TRUNK'S, FOR A REASON THAT WAS MEASURED RATHER
  // THAN ASSUMED. Its stages read up to 3.1e-05 where the trunk reads 5.8e-07, and three
  // measurements say that is the comparison's floor and not a defect: its features are BIT-identical
  // (relRMS exactly 0), its adaLN is 1.3e-07, and the error enters at the attention output, 4.3e-06.
  // A one-ulp nudge of the decoder's latent comes out at x1, so nothing here amplifies - what
  // differs is that the reference computes its attention in JS doubles with a two-pass softmax where
  // flash is f32 with an online rescale, and the decoder's softmax is NEAR-UNIFORM over every key
  // where the trunk's is sharpened by its pair bias. 4e-6 is what a 64-dim f32 dot and a 54-key
  // average should differ by. Same shape as docs/PARITY.md's note that an f64 reference cannot agree
  // with an f32 oracle past a model-dependent floor. The decoder therefore runs in f32 on BOTH arms
  // (see decoder.cuh) and takes one bound.
  auto boundFor = [&](const char* name) {
    // 🔴 THE int8 BUNDLE IS HELD TO ITS OWN QUANTISATION, which is upstream's choice and not this
    // port's arithmetic: read against an oracle computed from the FLOAT checkpoint it lands at
    // 1.6e-02, and the structure it generates is 0.15 A of CA from the float one at the same seed.
    if (!o.int8.empty()) return 2.5e-2;
    // The autoencoder's two halves run f32 on both arms (decoder.cuh, encoder.cuh), so one
    // bound serves them and it does not follow --fast.
    const bool autoenc = (name[0] == 'd' || name[0] == 'e') && name[1] == '/';
    if (autoenc) return 1e-4;
    return o.fast ? 5e-3 : 1e-5;
  };
  const double bound = o.fast ? 5e-3 : 1e-5;
  int bad = 0, checked = 0;
  double worst = 0;
  std::string worstAt;
  std::set<std::string> pending;
  std::function<void(const char*, const float*, size_t)> tap;
  if (!o.oracle.empty() || !o.encOracle.empty()) {
    // Require the outputs of the active path. Intermediate snapshots may be absent.
    if (!o.encOracle.empty()) {
      pending = {"e/mean", "e/zLatent"};
    } else {
      pending = {"o/bbCa", "o/localLatents", "o/s"};
      if (t.logits) pending.insert("o/logits");
      else if (M.has("o/logits")) {
        fprintf(stderr, "oracle expects o/logits but the checkpoint has no sequence readout\n");
        return 1;
      }
      if (t.z) pending.insert("o/z");
      else if (M.has("o/z")) {
        fprintf(stderr, "oracle expects o/z but the checkpoint has no pair representation\n");
        return 1;
      }
      if (d.hasInsertion) pending.insert("o/insertion");
      else if (M.has("o/insertion")) {
        fprintf(stderr, "oracle expects o/insertion but the checkpoint has no insertion head\n");
        return 1;
      }
      if (M.has("in/caNm") && M.has("in/zLatent")) pending.insert({"d/logits", "d/coors", "d/presence"});
    }
    tap = [&](const char* name, const float* p, size_t count) {
      if (!pending.erase(name) && !M.has(name)) return;
      const double r = checkOracle(name, p, count, name);
      if (!std::isfinite(r) || r < 0) {
        if (std::isfinite(worst)) { worst = NAN; worstAt = name; }
        ++bad;
        return;
      }
      ++checked;
      if (worstAt.empty() || r > worst) { worst = r; worstAt = name; }
      if (r > boundFor(name)) ++bad;
    };
  }
  auto finishChecks = [&] {
    for (const auto& name : pending) {
      fprintf(stderr, "missing oracle stage %s\n", name.c_str());
      ++bad;
    }
    if (!checked) { fprintf(stderr, "no valid oracle comparisons\n"); if (!bad) ++bad; }
  };

  // The autoencoder ENCODER, when the input directory carries its tensors: clean all-atom
  // coordinates into the local latents a partial-diffusion or inverse-folding run starts from.
  // 🔴 ITS ORACLE IS THE DETERMINISTIC ARM (z is the mean), because the sampled one would compare
  // two Box-Muller implementations rather than the encoder - see export_input.mjs.
  if (!o.enc.empty()) {
    rfd4p::EncDims ed;
    ed.n = d.n;
    ed.D = (int)M.meta("meta/encTokenDim");
    ed.nlayers = (int)M.meta("meta/encLayers");
    ed.P = aeActivePairDim("meta/encPairDim", "meta/encUseAttnPairBias", "autoencoder.encoder", ed.nlayers);
    ed.C = (int)M.meta("meta/encCondDim");
    ed.H = (int)M.meta("meta/encHeads");
    ed.latent = d.latent;
    ed.fdim = (int)M.meta("meta/encFeatDim");
    ed.ttDim = (int)M.meta("meta/encTtDim");
    ed.elDim = (int)(M.has("meta/encElDim") ? M.meta("meta/encElDim") : M.meta("meta/elDim", 0));
    ed.chargeDim = (int)M.meta("meta/encChargeDim");
    ed.nTokenTypes = d.nTokenTypes;
    ed.pairF = (int)M.meta("meta/encPairFeatDim", 0);
    ed.TRI = (int)M.meta("meta/encTriMultC", 0);
    ed.useAttnPairBias = M.meta("meta/encUseAttnPairBias", 0) != 0;
    ed.useTriMult = M.meta("meta/encUseTriMult", 1) != 0;
    ed.triMultGate = (int)M.meta("meta/encTriMultGate", 0);
    ed.pairWrite = (int)M.meta("meta/encPairWrite", 1);
    ed.hasCondFeats = M.meta("meta/encHasCondFeats", 0) != 0;
    ed.normType = aeBlockNormType("meta/encNormType", "autoencoder.encoder");
    const int offsets[7] = {
        (int)M.meta("meta/encOffAbs"),   (int)M.meta("meta/encOffRel"),
        (int)M.meta("meta/encOffChain"), (int)M.meta("meta/encOffBonds"),
        (int)M.meta("meta/encOffElCh"),  (int)M.meta("meta/encTtCreator"),
        (int)M.meta("meta/encElChCreator")};
    float* mean = scratch<float>("rfd4p.enc.mean", (size_t)ed.n * ed.latent);
    float* logScale = scratch<float>("rfd4p.enc.ls", (size_t)ed.n * ed.latent);
    float* zLat = scratch<float>("rfd4p.enc.z", (size_t)ed.n * ed.latent);
    const float* encPairIn = M.has("e/pair") ? Fdev("e/pair") : nullptr;
    const size_t encPairLen = M.has("e/pair") ? M.len("e/pair") : 0;
    const float* aeAttnMask = Fdev("in/attnMask");
    const float* aePairMask = buildAePairMask(aeAttnMask, ed.n, "rfd4p.enc.pairMask");
    rfd4p::encode(ed, Fdev("e/coorsNm"), Fdev("e/atomMask"), Idev("in/tokenType"),
                  Fdev("e/chainIid"), Fdev("e/bondCounts"), Idev("e/element"), Idev("e/charge"),
                  Fdev("in/mask"), aeAttnMask, Fdev("e/emit"), nullptr, mean, logScale,
                  zLat, offsets, o.encOracle.empty() ? nullptr : tap, encPairIn, aePairMask, encPairLen);
    CK(cudaStreamSynchronize(STREAM));
    if (!o.encOracle.empty()) {
      finishChecks();
      printf("encoder: %s, worst %.3e at %s\n", bad ? "FAILED" : "ok", worst, worstAt.c_str());
      return bad ? 1 : 0;
    }
  }

  if (!o.gen.empty()) return generate(o, d, t);

  const float* cond1 = M.has("in/cond1") ? Fdev("in/cond1") : Fdev("in/cond0");
  std::vector<const float*> condBuckets((size_t)std::max(0, d.recycleCondDim), nullptr);
  bool hasAnyBucket = false;
  const size_t condNeed = (size_t)d.n * (size_t)d.condF;
  for (int b = 0; b < d.recycleCondDim; ++b) {
    const std::string key = "in/condRem" + std::to_string(b);
    if (!M.has(key)) continue;
    if (M.len(key) < condNeed) {
      fprintf(stderr, "rfd4p: %s has %zu floats, need at least %zu (%d x %d)\n",
              key.c_str(), M.len(key), condNeed, d.n, d.condF);
      return 1;
    }
    condBuckets[(size_t)b] = Fdev(key);
    hasAnyBucket = true;
  }
  const float* pairIn = (d.P > 0 && M.has("in/pair")) ? Fdev("in/pair") : nullptr;
  const float* pairCondIn = (d.P > 0 && M.has("in/pairCond")) ? Fdev("in/pairCond") : nullptr;
  rfd4p::forward(t, Fdev("in/seq"), Fdev("in/cond0"), cond1, pairIn, pairCondIn, nRecycle, true, tap,
                 hasAnyBucket ? &condBuckets : nullptr);

  // The decoder, when the input directory carries its tensors. It takes the trunk's latent and the
  // sequence that trunk's logits chose - both exported here so the two sides decode the SAME input
  // rather than each its own.
  float* dLogitsOut = nullptr;
  float* dCoorsOut = nullptr;
  float* dPresenceOut = nullptr;
  int decNTypes = 0;
  if (M.has("in/caNm") && M.has("in/zLatent")) {
    rfd4p::DecDims dd;
    dd.n = d.n;
    dd.D = (int)M.meta("meta/decTokenDim");
    dd.nlayers = (int)M.meta("meta/decLayers");
    dd.P = aeActivePairDim("meta/decPairDim", "meta/decUseAttnPairBias", "autoencoder.decoder", dd.nlayers);
    dd.C = (int)M.meta("meta/decCondDim");
    dd.H = (int)M.meta("meta/decHeads");
    dd.nTypes = (int)M.meta("meta/nResidueTypes");
    dd.nTokenTypes = d.nTokenTypes;
    dd.latent = d.latent;
    dd.ttDim = (int)M.meta("meta/decTtDim", 0);
    dd.seqDim = (int)M.meta("meta/decSeqDim", 0);
    dd.caCreator = strictOptMetaInt("meta/decCaCreator", -1, -1);
    dd.latCreator = strictOptMetaInt("meta/decLatCreator", -1, -1);
    dd.ttCreator = strictOptMetaInt("meta/decTtCreator", -2, -1);
    dd.seqCreator = strictOptMetaInt("meta/decSeqCreator", -2, -1);
    dd.caOff = strictOptMetaInt("meta/decCaOff", -1, -1);
    dd.latOff = strictOptMetaInt("meta/decLatOff", -1, -1);
    dd.ttOff = strictOptMetaInt("meta/decTtOff", -1, -1);
    dd.seqOff = strictOptMetaInt("meta/decSeqOff", -1, -1);
    dd.fdim = (int)M.meta("meta/decFeatDim", 0);
    dd.pairF = (int)M.meta("meta/decPairFeatDim", 0);
    dd.TRI = (int)M.meta("meta/decTriMultC", 0);
    dd.useAttnPairBias = M.meta("meta/decUseAttnPairBias", 0) != 0;
    dd.useTriMult = M.meta("meta/decUseTriMult", 1) != 0;
    dd.triMultGate = (int)M.meta("meta/decTriMultGate", 0);
    dd.pairWrite = (int)M.meta("meta/decPairWrite", 1);
    dd.hasCondFeats = M.meta("meta/decHasCondFeats", 0) != 0;
    dd.normType = aeBlockNormType("meta/decNormType", "autoencoder.decoder");
    decNTypes = dd.nTypes;
    dLogitsOut = scratch<float>("rfd4p.out.logits", n * (size_t)dd.nTypes);
    dCoorsOut = scratch<float>("rfd4p.out.coors", n * 111);
    dPresenceOut = scratch<float>("rfd4p.out.presence", n * 37);
    const float* decPairIn = M.has("in/decPair") ? Fdev("in/decPair") : nullptr;
    const size_t decPairLen = M.has("in/decPair") ? M.len("in/decPair") : 0;
    const float* decAttnMask = Fdev("in/attnMask");
    const float* decPairMask = buildAePairMask(decAttnMask, dd.n, "rfd4p.dec.pairMask");
    rfd4p::decode(dd, Fdev("in/caNm"), Fdev("in/zLatent"),
                  M.has("in/tokenType") ? Idev("in/tokenType") : nullptr,
                  M.has("in/decSeq") ? Idev("in/decSeq") : nullptr,
                  decAttnMask, dLogitsOut, dCoorsOut, dPresenceOut, tap, decPairIn, decPairMask, decPairLen);
  }

  if (tap) {
    // o/z is emitted inside forward(), where the pair tensor's type is known.
    for (const char* name : {"o/bbCa", "o/localLatents", "o/logits", "o/insertion", "o/s"}) {
      const float* p = !strcmp(name, "o/bbCa") ? t.bbCa
                     : !strcmp(name, "o/localLatents") ? t.localLatents
                     : !strcmp(name, "o/logits") ? t.logits
                     : !strcmp(name, "o/insertion") ? t.insertion
                     : t.s;
      size_t count = !strcmp(name, "o/bbCa") ? n * 3
                   : !strcmp(name, "o/localLatents") ? n * d.latent
                   : !strcmp(name, "o/logits") ? n * (size_t)d.classes
                   : !strcmp(name, "o/insertion") ? pairs
                   : n * d.D;
      if (p) tap(name, p, count);
    }
  }
  CK(cudaStreamSynchronize(STREAM));

  if (!o.dumpSample.empty()) {
    mkdir(o.dumpSample.c_str(), 0755);
    auto dumpF32 = [&](const char* name, const std::vector<float>& vals) -> bool {
      const std::string full = o.dumpSample + "/" + name;
      FILE* f = fopen(full.c_str(), "wb");
      const bool ok = f && fwrite(vals.data(), sizeof(float), vals.size(), f) == vals.size();
      if (f) fclose(f);
      if (!ok) fprintf(stderr, "cannot write %s\n", full.c_str());
      return ok;
    };
    if (!dumpF32("bbCa.f32", download(t.bbCa, n * 3)) ||
        !dumpF32("localLatents.f32", download(t.localLatents, n * d.latent)) ||
        !dumpF32("s.f32", download(t.s, n * d.D))) {
      return 1;
    }
    if (d.P > 0 && t.z) {
      std::vector<float> zf(pairs * (size_t)d.P);
      if (o.fast) {
        std::vector<half> zh(pairs * (size_t)d.P);
        CK(cudaMemcpy(zh.data(), t.z, zh.size() * sizeof(half), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < zh.size(); ++i) zf[i] = __half2float(zh[i]);
      } else {
        CK(cudaMemcpy(zf.data(), t.z, zf.size() * sizeof(float), cudaMemcpyDeviceToHost));
      }
      if (!dumpF32("z.f32", zf)) return 1;
    }
    if (dLogitsOut && decNTypes > 0) {
      if (!dumpF32("dlogits.f32", download(dLogitsOut, n * (size_t)decNTypes)) ||
          !dumpF32("dcoors.f32", download(dCoorsOut, n * 111)) ||
          !dumpF32("dpresence.f32", download(dPresenceOut, n * 37))) {
        return 1;
      }
    }
  }

  if (!o.oracle.empty()) {
    finishChecks();
    printf("worst stage %s at relRMS %.2e; %d stage%s failed (trunk %.0e, decoder %.0e)\n",
           worstAt.empty() ? "(none)" : worstAt.c_str(), worst, bad, bad == 1 ? "" : "s", bound,
           boundFor("d/"));
  }
  return bad == 0 ? 0 : 1;
}

// ---------------------------------------------------------------- a whole generation
//
// The flow loop: sixty steps of trunk, each advancing x by one Euler-Maruyama step, then one
// decode of the finished state into atoms.
// The sampler the featuriser resolved from the job (flow.js `samplingMeta`), or the released one
// for a directory written before it carried one.
static rfd4p::SamplerCfg samplerFromMeta() {
  rfd4p::SamplerCfg sampler = rfd4p::defaultSampler();
  if (!M.has("meta/sampBbMode")) return sampler;
  static const char* MODES[] = {"vf_tsr", "vf", "sc"};
  static const char* SCHEDS[] = {"uniform", "power", "log"};
  static const char* GTS[] = {"1/t", "1-t/t", "tan", "ode"};
  for (int dm = 0; dm < 2; ++dm) {
    const std::string tag = dm ? "meta/sampLl" : "meta/sampBb";
    auto get = [&](const char* k) { return M.meta(tag + k, 0); };
    rfd4p::ModalityCfg& m = sampler.m[dm];
    const int modeIdx = (int)get("Mode");
    const int schedIdx = (int)get("Sched");
    const int gtIdx = (int)get("Gt");
    if (modeIdx < 0 || modeIdx >= 3 || schedIdx < 0 || schedIdx >= 3 || gtIdx < 0 || gtIdx >= 4) {
      fprintf(stderr, "rfd4p: invalid sampler metadata enum (mode=%d sched=%d gt=%d)\n",
              modeIdx, schedIdx, gtIdx);
      lfExit(1);
    }
    m.step.mode = MODES[modeIdx];
    m.schedule.mode = SCHEDS[schedIdx];
    m.schedule.p = get("P");
    m.schedule.tailSteps = (int)get("Tail");
    m.schedule.tailMult = (int)get("TailMult");
    m.gt.mode = GTS[gtIdx];
    m.gt.p = get("GtP");
    m.gt.clamp = get("HasClamp") != 0;
    m.gt.clampVal = get("Clamp");
    m.step.scScaleNoise = get("Noise");
    m.step.tLimOde = get("Ode");
    m.step.tLimOdeBelow = get("OdeBelow");
    m.step.tsrK = get("TsrK");
    m.step.tsrSigma = get("TsrSigma");
    m.step.center = get("Center") != 0;
  }
  return sampler;
}

// Design 2 of `dir/design.pdb` is `dir/design_2.pdb`. A dot in a directory's name is not an extension.
std::string numbered(std::string path, int design) {
  const size_t dot = path.rfind('.');
  const size_t at = dot == std::string::npos || dot < path.rfind('/') + 1 ? path.size() : dot;
  return design ? path.insert(at, "_" + std::to_string(design + 1)) : path;
}

// An ofstream fails without a word, as it does in a directory that does not exist.
bool writeText(const std::string& path, const std::string& text) {
  if (std::ofstream(path) << text << std::flush) return true;
  fprintf(stderr, "cannot write %s\n", path.c_str());
  return false;
}

int generate(const Opts& o, const rfd4p::Dims& d, rfd4p::Trunk& t) {
  const int n = d.n;
  const rfd4p::SamplerCfg sampler = samplerFromMeta();
  const int steps = (int)M.meta("meta/steps");
  const int condDim = d.condF, pairDim = d.pairF;
  const std::vector<float> emitBb = download(Fdev("g/emitBb"), n);
  const std::vector<float> emitLl = download(Fdev("g/emitLl"), n);
  std::vector<float> noise = download(Fdev("g/noise"), M.len("g/noise"));
  const int* depths = M.i("g/depths");
  const int* stochastic = M.i("g/stochastic");
  const int* coordCond = M.i("g/coordCond");
  const int* moleculeIid = M.i("g/moleculeIid");

  const float scale = (float)M.meta("meta/centeringScale");
  const int latent = d.latent;
  const std::vector<int> groups = rfd4p::offsetGroups(n, emitBb.data(), coordCond, moleculeIid);
  const bool partial = M.meta("meta/partial", 0) != 0;
  const bool inverseFolding = M.meta("meta/inverseFolding", 0) != 0;
  size_t at = 0;
  std::vector<float> bb, ll, targetBb;

  // The starting state, off the head of `noise`. Every design takes its own: a partial run's is its input, corrupted.
  auto startState = [&](bool fromInput) -> int {
  at = 0;
  if (fromInput) {
    // 🔴 A PARTIAL RUN STARTS FROM A STRUCTURE, NOT FROM NOISE. The encoder turns the input's
    // all-atom coordinates into the latent half of a CLEAN sample; its CA is the other half.
    // `corrupt_batch` then puts both part-way back along the flow.
    if (o.enc.empty()) {
      fprintf(stderr, "this input is a partial-diffusion or inverse-folding run and needs "
                      "--encoder=<dir> beside --generate\n");
      return 1;
    }
    rfd4p::EncDims ed;
    ed.n = n;
    ed.D = (int)M.meta("meta/encTokenDim");
    ed.nlayers = (int)M.meta("meta/encLayers");
    ed.P = aeActivePairDim("meta/encPairDim", "meta/encUseAttnPairBias", "autoencoder.encoder", ed.nlayers);
    ed.C = (int)M.meta("meta/encCondDim");
    ed.H = (int)M.meta("meta/encHeads");
    ed.latent = latent;
    ed.fdim = (int)M.meta("meta/encFeatDim");
    ed.ttDim = (int)M.meta("meta/encTtDim");
    ed.elDim = (int)(M.has("meta/encElDim") ? M.meta("meta/encElDim") : M.meta("meta/elDim", 0));
    ed.chargeDim = (int)M.meta("meta/encChargeDim");
    ed.nTokenTypes = d.nTokenTypes;
    ed.pairF = (int)M.meta("meta/encPairFeatDim", 0);
    ed.TRI = (int)M.meta("meta/encTriMultC", 0);
    ed.useAttnPairBias = M.meta("meta/encUseAttnPairBias", 0) != 0;
    ed.useTriMult = M.meta("meta/encUseTriMult", 1) != 0;
    ed.triMultGate = (int)M.meta("meta/encTriMultGate", 0);
    ed.pairWrite = (int)M.meta("meta/encPairWrite", 1);
    ed.hasCondFeats = M.meta("meta/encHasCondFeats", 0) != 0;
    ed.normType = aeBlockNormType("meta/encNormType", "autoencoder.encoder");
    const int offsets[7] = {
        (int)M.meta("meta/encOffAbs"),   (int)M.meta("meta/encOffRel"),
        (int)M.meta("meta/encOffChain"), (int)M.meta("meta/encOffBonds"),
        (int)M.meta("meta/encOffElCh"),  (int)M.meta("meta/encTtCreator"),
        (int)M.meta("meta/encElChCreator")};
    float* mean = scratch<float>("rfd4p.gen.mean", (size_t)n * latent);
    float* logScale = scratch<float>("rfd4p.gen.ls", (size_t)n * latent);
    float* zLat = scratch<float>("rfd4p.gen.z", (size_t)n * latent);
    // The reparameterisation's own draw comes FIRST in the stream, because `encodeLatentsCpu` is
    // handed the generator's rng before `corrupt_batch` touches it.
    rfd4p::requireNoise(at, (size_t)n * latent, noise.size(), "encoder reparameterisation");
    float* encEps = scratch<float>("rfd4p.gen.enceps", (size_t)n * latent);
    CK(cudaMemcpyAsync(encEps, noise.data() + at, (size_t)n * latent * sizeof(float),
                       cudaMemcpyHostToDevice, STREAM));
    at += (size_t)n * latent;
    const float* encPairIn = M.has("e/pair") ? Fdev("e/pair") : nullptr;
    const size_t encPairLen = M.has("e/pair") ? M.len("e/pair") : 0;
    const float* encAttnMask = Fdev("in/attnMask");
    const float* encPairMask = buildAePairMask(encAttnMask, ed.n, "rfd4p.gen.enc.pairMask");
    rfd4p::encode(ed, Fdev("e/coorsNm"), Fdev("e/atomMask"), Idev("in/tokenType"),
                  Fdev("e/chainIid"), Fdev("e/bondCounts"), Idev("e/element"), Idev("e/charge"),
                  Fdev("in/mask"), encAttnMask, Fdev("g/emitLl"), encEps, mean, logScale,
                  zLat, offsets, nullptr, encPairIn, encPairMask, encPairLen);
    CK(cudaStreamSynchronize(STREAM));
    std::vector<float> z = download(zLat, (size_t)n * latent);

    // x1's backbone is the input's own CA, in nanometres. A slot that is not there is zero, as the
    // reference's `Number.isFinite(v) ? v : 0` makes it.
    const std::vector<float> coorsNm = download(Fdev("e/coorsNm"), (size_t)n * 37 * 3);
    std::vector<float> x1Bb((size_t)n * 3, 0.f);
    for (int i = 0; i < n; ++i) {
      for (int k = 0; k < 3; ++k) {
        const float v = coorsNm[((size_t)i * 37 + 1) * 3 + k];
        x1Bb[i * 3 + k] = std::isfinite(v) ? v : 0.f;
      }
    }
    // One unresolved atom makes every latent NaN. Inverse folding starts its latents at t = 0 and needs only the CAs.
    if (!std::all_of(z.begin(), z.end(), [](float v) { return std::isfinite(v); })) {
      bool usable = inverseFolding;
      for (int i = 0; i < n; ++i) usable = usable && (!emitBb[i] || std::isfinite(coorsNm[((size_t)i * 37 + 1) * 3]));
      if (!usable) {
        fprintf(stderr, "the input has unresolved atoms, which this run cannot start from: complete them, "
                        "or leave those residues out of the contig\n");
        return 1;
      }
      std::fill(z.begin(), z.end(), 0.f);
    }
    rfd4p::PartialT pt;
    pt.set = true;
    pt.bbCa = M.meta("meta/partialTBb", 0);
    pt.localLatents = M.meta("meta/partialTLl", 0);
    const rfd4p::Corrupted c =
        rfd4p::corruptBatch(x1Bb, z, pt, n, latent, emitBb.data(), emitLl.data(), coordCond,
                            moleculeIid, groups, noise.data(), noise.size(), at, scale);
    bb = c.bb;
    ll = c.ll;
    if (inverseFolding) {
      // `resampled_forward_marginal`: the CLEAN target is kept and the state is redrawn from its
      // forward marginal at every step, so the backbone never drifts while the sequence is designed.
      targetBb = x1Bb;
      for (int i = 0; i < n; ++i) {
        if (!emitBb[i]) targetBb[i * 3] = targetBb[i * 3 + 1] = targetBb[i * 3 + 2] = 0.f;
      }
      bb = rfd4p::noisedTargetBackbone(targetBb, rfd4p::partialSchedule(0, pt.bbCa, steps,
                                                                        (int)M.meta("meta/fullNsteps", 0),
                                                                        sampler).ts[0],
                                       n, emitBb.data(), coordCond, moleculeIid, groups,
                                       noise.data(), noise.size(), at, scale);
    }
  } else {
    // `sample_noise` for both modalities: standard normal on the emitting tokens, the backbone
    // centred and then offset once a molecule - all of it replayed from the exporter's own draws.
    bb = rfd4p::zeroComBbNoise(noise.data(), noise.size(), at, n, emitBb.data());
    rfd4p::applyPerGroupOffset(bb, n, emitBb.data(), coordCond, moleculeIid, groups, noise.data(),
                               noise.size(), at, scale);
    const size_t llNeed = (size_t)n * latent;
    rfd4p::requireNoise(at, llNeed, noise.size(), "initial latent noise");
    ll.assign(noise.begin() + at, noise.begin() + at + llNeed);
    at += llNeed;
    for (int i = 0; i < n; ++i) {
      if (!emitLl[i]) for (int k = 0; k < latent; ++k) ll[(size_t)i * latent + k] = 0.f;
    }
  }
  return 0;
  };
  if (int rc = startState(partial || inverseFolding)) return rc;

  float* xBb = scratch<float>("gen.xbb", bb.size());
  float* xLl = scratch<float>("gen.xll", ll.size());
  CK(cudaMemcpyAsync(xBb, bb.data(), bb.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  CK(cudaMemcpyAsync(xLl, ll.data(), ll.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* x1Bb = scratch<float>("gen.x1bb", (size_t)n * 3);
  float* x1Ll = scratch<float>("gen.x1ll", (size_t)n * latent);
  float* epsBuf = scratch<float>("gen.eps", (size_t)n * std::max(3, latent));
  // The features are the exporter's, with the two state blocks overwritten each step.
  float* seqF = scratch<float>("gen.seq", (size_t)n * d.seqF);
  const bool hasPair = d.P > 0 && pairDim > 0;
  float* pairF = hasPair ? scratch<float>("gen.pair", (size_t)n * n * pairDim) : nullptr;
  CK(cudaMemcpyAsync(seqF, Fdev("in/seq"), (size_t)n * d.seqF * sizeof(float),
                     cudaMemcpyDeviceToDevice, STREAM));
  if (hasPair) {
    CK(cudaMemcpyAsync(pairF, Fdev("g/pairNoDist"), (size_t)n * n * pairDim * sizeof(float),
                       cudaMemcpyDeviceToDevice, STREAM));
  }

  // 🔴 A SECOND DESIGN IS THE WARM ONE, which is how PyTorch's own warm number is taken (its first
  // pays for torch.compile). Ours pays for cuBLAS's heuristic picks, the lazy f16 weight mirrors
  // and every first-touch allocation; small, but a comparison of warm against cold is not a
  // comparison. The noise is replayed from the start each time, so every design is the same one -
  // this measures time, not variety.
  const size_t noiseStart = at;
  const size_t noiseFloats = noise.size();
  double loopMs = 0;
  int passes = 0;
  // 🔴 EACH DESIGN IS WRITTEN, NOT ONLY THE LAST. `--designs=N` used to replay one noise stream
  // N times so a warm fold could be timed against a cold one; it draws a FRESH stream for every
  // design after the first now, which is what a campaign wants and costs the same. Design 1 keeps
  // the exporter's replayed stream, so the trajectory gate is unchanged: an oracle comparison
  // needs the reference's own draws and nobody else's.
  auto finishDesign = [&](int design) -> int {

    // 🔴 THE WHOLE LOOP AGAINST THE REFERENCE'S OWN, which is the one thing every per-stage gate
    // cannot say: the trunk, the decoder and the schedules are each held to `cpu/rfd4p`, and what is
    // left over is whether they are WIRED together the way `generateRfd4pCpu` wires them - the order
    // of the noise draws, which features move between steps, when the emit masks apply, whether the
    // step advances x or x1. Two steps exercise all of that as well as sixty and cost minutes
    // instead of hours.
    if (!o.genOracle.empty() && design == 0) {
      int bad = 0;
      for (const auto& [name, ptr, count] : std::initializer_list<std::tuple<const char*, const float*, size_t>>{
               {"gen/xBb", xBb, (size_t)n * 3}, {"gen/xLl", xLl, (size_t)n * latent}}) {
        const double r = checkOracle(name, ptr, count, name);
        // 🔴 A TRAJECTORY COMPOUNDS, SO ITS --fast BOUND IS NOT A STAGE'S. The trunk's f16 and TF32
        // residual is ~1e-3 a pass; the step at t = 0.001 amplifies it and the next step starts from
        // the result, so two steps read 1.6e-2 with every input exact. That is arithmetic, not a
        // defect, and the number that says so is the STRUCTURE: a finished 60-step generation is
        // 0.020 A of CA from the exact arm, worst atom 0.034 - far inside the seed-to-seed spread.
        // The gate measures that directly beside this.
        if (!std::isfinite(r) || r < 0 || r > (o.fast ? 5e-2 : 1e-5)) ++bad;
      }
      printf("  the trajectory %s the reference's over %d steps\n",
             bad ? "DIVERGES from" : "matches", steps);
      if (bad) return 1;
    }

    // `sequenceForDecoder`: a conditioned residue stays, an emitted unconditioned one takes the
    // argmax of the trunk's ALLOWED logits.
    const int nTypes = d.classes;
    const int nTokenTypes = d.nTokenTypes;
    const size_t allowedLen = M.len("g/allowedTypes");
    const size_t expectedAllowed = (size_t)nTokenTypes * (size_t)nTypes;
    if (!t.logits || nTypes <= 0 || nTokenTypes <= 0 || allowedLen < expectedAllowed) {
      fprintf(stderr, "rfd4p: missing sequence logits or allowedTypes table (%zu < %zu)\n",
              allowedLen, expectedAllowed);
      return 1;
    }
    if (M.len("in/tokenType") < (size_t)n || M.len("g/condSeq") < (size_t)n ||
        M.len("g/coordGroup") < (size_t)n * 37 || M.len("g/atom37Legal") < (size_t)nTypes * 37) {
      fprintf(stderr, "rfd4p: incomplete generation metadata tensors for n=%d nTypes=%d\n", n, nTypes);
      return 1;
    }
    const std::vector<float> logits = download(t.logits, (size_t)n * nTypes);
    const std::vector<int> allowed(M.i("g/allowedTypes"), M.i("g/allowedTypes") + expectedAllowed);
    const int* tokenType = M.i("in/tokenType");
    for (int i = 0; i < n; ++i) {
      if (tokenType[i] < 0 || tokenType[i] >= nTokenTypes) {
        fprintf(stderr, "rfd4p: tokenType[%d]=%d out of range [0, %d)\n", i, tokenType[i], nTokenTypes);
        return 1;
      }
    }
    std::vector<int> seq(M.i("g/condSeq"), M.i("g/condSeq") + n);
    for (int i = 0; i < n; ++i) {
      if (seq[i] < 0 || seq[i] >= nTypes) {
        fprintf(stderr, "rfd4p: condSeq[%d]=%d out of range [0, %d)\n", i, seq[i], nTypes);
        return 1;
      }
      if (!emitLl[i] || seq[i] != 0) continue;
      const int tt = tokenType[i];
      int best = 0;
      float bestV = -3.4028234663852886e38f;
      for (int r = 0; r < nTypes; ++r) {
        const float v = allowed[(size_t)tt * nTypes + r] ? logits[(size_t)i * nTypes + r]
                                                         : -3.4028234663852886e38f;
        if (v > bestV) { bestV = v; best = r; }
      }
      seq[i] = best;
    }
    int* seqDev = scratch<int>("gen.seqdev", seq.size());
    CK(cudaMemcpyAsync(seqDev, seq.data(), seq.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));

    rfd4p::DecDims dd;
    dd.n = n;
    dd.D = (int)M.meta("meta/decTokenDim");
    dd.nlayers = (int)M.meta("meta/decLayers");
    dd.P = aeActivePairDim("meta/decPairDim", "meta/decUseAttnPairBias", "autoencoder.decoder", dd.nlayers);
    dd.C = (int)M.meta("meta/decCondDim");
    dd.H = (int)M.meta("meta/decHeads");
    dd.nTypes = nTypes;
    dd.nTokenTypes = nTokenTypes;
    dd.latent = d.latent;
    dd.ttDim = (int)M.meta("meta/decTtDim", 0);
    dd.seqDim = (int)M.meta("meta/decSeqDim", 0);
    dd.caCreator = strictOptMetaInt("meta/decCaCreator", -1, -1);
    dd.latCreator = strictOptMetaInt("meta/decLatCreator", -1, -1);
    dd.ttCreator = strictOptMetaInt("meta/decTtCreator", -2, -1);
    dd.seqCreator = strictOptMetaInt("meta/decSeqCreator", -2, -1);
    dd.caOff = strictOptMetaInt("meta/decCaOff", -1, -1);
    dd.latOff = strictOptMetaInt("meta/decLatOff", -1, -1);
    dd.ttOff = strictOptMetaInt("meta/decTtOff", -1, -1);
    dd.seqOff = strictOptMetaInt("meta/decSeqOff", -1, -1);
    dd.fdim = (int)M.meta("meta/decFeatDim", 0);
    dd.pairF = (int)M.meta("meta/decPairFeatDim", 0);
    dd.TRI = (int)M.meta("meta/decTriMultC", 0);
    dd.useAttnPairBias = M.meta("meta/decUseAttnPairBias", 0) != 0;
    dd.useTriMult = M.meta("meta/decUseTriMult", 1) != 0;
    dd.triMultGate = (int)M.meta("meta/decTriMultGate", 0);
    dd.pairWrite = (int)M.meta("meta/decPairWrite", 1);
    dd.hasCondFeats = M.meta("meta/decHasCondFeats", 0) != 0;
    dd.normType = aeBlockNormType("meta/decNormType", "autoencoder.decoder");
    float* dLogits = scratch<float>("gen.dlogits", (size_t)n * nTypes);
    float* dCoors = scratch<float>("gen.dcoors", (size_t)n * 111);
    float* dPresence = scratch<float>("gen.dpresence", (size_t)n * 37);
    const float* decPairIn = M.has("in/decPair") ? Fdev("in/decPair") : nullptr;
    const size_t decPairLen = M.has("in/decPair") ? M.len("in/decPair") : 0;
    const float* decAttnMask = Fdev("in/attnMask");
    const float* decPairMask = buildAePairMask(decAttnMask, dd.n, "rfd4p.gen.dec.pairMask");
    rfd4p::decode(dd, xBb, xLl, M.i("in/tokenType") ? Idev("in/tokenType") : nullptr, seqDev,
                  decAttnMask, dLogits, dCoors, dPresence, nullptr, decPairIn, decPairMask, decPairLen);
    CK(cudaStreamSynchronize(STREAM));

    // Legacy configless float32 exports omit meta/absCoors and use CA-relative coordinates (0);
    // bundles with config.json/manifest always populate meta/absCoors (stock default 1).
    const bool absCoors = M.meta("meta/absCoors", 0) != 0;
    rfd4p::GenOut g = postprocessDecoded(
        n, nTypes, nTokenTypes, absCoors, download(dLogits, (size_t)n * nTypes),
        download(dCoors, (size_t)n * 111), download(dPresence, (size_t)n * 37),
        download(xBb, (size_t)n * 3), seq, std::vector<int>(tokenType, tokenType + n),
        std::vector<int>(M.i("g/coordGroup"), M.i("g/coordGroup") + (size_t)n * 37), allowed,
        std::vector<int>(M.i("g/atom37Legal"), M.i("g/atom37Legal") + (size_t)nTypes * 37), emitLl,
        download(t.mask, n));

    // 🔴 THE SAMPLE, BEFORE ANY OF THE WRITER'S OWN STEPS, so the writer can be held to the page's.
    // `processSampleToAtoms` takes exactly these - the decoded coordinates, the atom mask, the
    // residue types, the padding and the insertion head's logits - and does the grafting, the
    // alignment and the naming itself; rfd4p/check-writer.mjs runs it on this dump and
    // requires the SAME TEXT as the file written below.
    if (!o.dumpSample.empty() && design == 0) {
      mkdir(o.dumpSample.c_str(), 0755);
      auto raw = [&](const char* name, const void* p, size_t bytes) -> bool {
        const std::string full = o.dumpSample + "/" + name;
        FILE* f = fopen(full.c_str(), "wb");
        if (!f) {
          fprintf(stderr, "cannot write %s\n", full.c_str());
          return false;
        }
        const size_t written = fwrite(p, 1, bytes, f);
        const int rc = fclose(f);
        if (written != bytes || rc != 0) {
          fprintf(stderr, "short write to %s\n", full.c_str());
          return false;
        }
        return true;
      };
      if (!raw("coors.f32", g.coors.data(), g.coors.size() * 4) ||
          !raw("atomMask.u8", g.atomMask.data(), g.atomMask.size()) ||
          !raw("residueType.i32", g.residueType.data(), g.residueType.size() * 4)) {
        return 1;
      }
      const std::vector<float> padHost = download(t.mask, n);
      if (!raw("pad.f32", padHost.data(), padHost.size() * 4)) return 1;
      if (t.insertion) {
        const std::vector<float> ins = download(t.insertion, (size_t)n * n);
        if (!raw("insertion.f32", ins.data(), ins.size() * 4)) return 1;
      }
    }
    // The atom and residue names, written beside the tensors by the exporter: the page's own tables.
    std::vector<std::string> atomNames, resNames;
    {
      std::ifstream in(o.gen + "/names.txt");
      std::string line, word;
      for (int which = 0; which < 2 && std::getline(in, line); ++which) {
        std::istringstream ss(line);
        while (ss >> word) (which == 0 ? atomNames : resNames).push_back(word);
      }
    }
    if (atomNames.size() != 37 || resNames.size() != (size_t)nTypes) {
      fprintf(stderr, "%s/names.txt has %zu atom and %zu residue names\n", o.gen.c_str(),
              atomNames.size(), resNames.size());
      return 1;
    }
    // 🔴 THE FORMAT FOLLOWS THE NAME, because mmCIF is what RFD4-Proteina itself writes and a PDB
    // cannot carry a long chain id or more than 99,999 atoms. `--out=design.cif` gets a CIF.
    const std::vector<int> chainOf =
        M.has("g/chainIid")
            ? std::vector<int>(M.i("g/chainIid"), M.i("g/chainIid") + n)
            : std::vector<int>(n, 0);
    const bool wantCif = o.out.size() > 4 && o.out.compare(o.out.size() - 4, 4, ".cif") == 0;
    // One file a design: `design.pdb`, then `design_2.pdb`, `design_3.pdb`. The first keeps the
    // name it was asked for, so a single-design run is unchanged.
    const std::string path = numbered(o.out, design);
    // The input's own numbering and chain letters where a job named a structure; absent for a
    // contig, where the token index IS the residue number. And what the page's writer reads off
    // the input atoms (`outputTables` in the featuriser), which the grafting needs too.
    rfd4p::OutNaming naming;
    if (M.has("g/outResId") && M.has("g/outChain")) {
      naming.resId.assign(M.i("g/outResId"), M.i("g/outResId") + n);
      naming.chain.assign(M.i("g/outChain"), M.i("g/outChain") + n);
    }
    if (M.has("g/inName")) {
      auto ints = [&](const char* key, size_t count, std::vector<int>& into) {
        into.assign(M.i(key), M.i(key) + count);
      };
      const size_t slots = (size_t)n * 37;
      ints("g/outAtomize", n, naming.in.atomize);
      ints("g/outHetero", n, naming.in.hetero);
      ints("g/outEntity", n, naming.in.entity);
      ints("g/outInsCode", n, naming.in.insCode);
      ints("g/outResName", (size_t)n * 2, naming.in.resName);
      ints("g/outSrcComp", (size_t)n * 4, naming.in.srcComp);
      ints("g/inName", slots, naming.in.inName);
      ints("g/inElem", slots, naming.in.inElem);
      ints("g/inCharge", slots, naming.in.inCharge);
      ints("g/inB", slots * 2, naming.in.inB);
      ints("g/inOcc", slots * 2, naming.in.inOcc);
    }
    // Only the INDEXED tokens are written; an unindexed motif was grafted onto one of them.
    if (M.has("g/condIndex")) {
      const int* ci = M.i("g/condIndex");
      naming.emit.assign((size_t)n, 1);
      for (int i = 0; i < n; ++i) naming.emit[i] = !rfd4p::tokenIsUnindexed(ci, i);
    }
    std::vector<int> crdSource, srcAt;
    rfd4p::Insertion proposed;   // the head's mapping as proposed, which the metrics count against
    // 🔴 THE UNINDEXED MOTIFS FIRST, BECAUSE THEY SUPPLY ANCHORS THE ALIGNMENT THEN USES. An
    // unindexed token is in-context conditioning and is never emitted, so its conditioned
    // coordinates reach the output only by being grafted onto a token that was.
    std::vector<uint8_t> isInsertion;
    std::vector<float> condCoordRW, condIntCrdRW;
    std::vector<int> coordGroupRW;
    if (M.has("g/condCoord")) {
      const size_t slots = (size_t)n * 37;
      condCoordRW.assign(M.f("g/condCoord"), M.f("g/condCoord") + slots * 3);
      if (M.has("g/condIntCrd")) {
        condIntCrdRW.assign(M.f("g/condIntCrd"), M.f("g/condIntCrd") + slots * 3);
      }
      if (M.has("g/coordGroup")) {
        coordGroupRW.assign(M.i("g/coordGroup"), M.i("g/coordGroup") + slots);
      }
      if (M.has("g/condIndex")) {
        std::vector<uint8_t> emitted((size_t)n, 1);
        // The insertion head's own logits from the LAST step, which is the only pass that
        // asked for them.
        const std::vector<float> insLogits =
            t.insertion ? download(t.insertion, (size_t)n * n) : std::vector<float>();
        proposed = rfd4p::predictedInsertionMapping(
            n, insLogits.empty() ? nullptr : insLogits.data(), M.i("g/condIndex"), emitted,
            naming.chain);
        const rfd4p::Insertion ins = rfd4p::resolveInsertion(
            g, n, insLogits.empty() ? nullptr : insLogits.data(), M.i("g/condIndex"),
            M.has("g/resType") ? M.i("g/resType") : nullptr,
            M.has("g/coords") ? M.f("g/coords") : nullptr, condCoordRW.data(),
            condIntCrdRW.empty() ? nullptr : condIntCrdRW.data(), emitted, naming);
        if (!ins.source.empty()) {
          printf("  %zu unindexed token%s grafted by the insertion head's mapping\n",
                 ins.source.size(), ins.source.size() == 1 ? "" : "s");
        } else {
          // Upstream warns and writes the design without the motif's annotations; so does this.
          bool anyUnindexed = false;
          for (int i = 0; i < n; ++i) anyUnindexed |= rfd4p::tokenIsUnindexed(M.i("g/condIndex"), i);
          if (anyUnindexed) {
            printf("  WARNING: the insertion head's mapping could not be applied to this design; "
                   "the unindexed motif is written without its annotations\n");
          }
        }
        rfd4p::applyInsertion(g, n, ins, naming, M.has("g/resType") ? M.i("g/resType") : nullptr,
                              M.has("g/coords") ? M.f("g/coords") : nullptr, condCoordRW.data(),
                              condIntCrdRW.empty() ? nullptr : condIntCrdRW.data(),
                              coordGroupRW.empty() ? nullptr : coordGroupRW.data(), isInsertion,
                              &crdSource, false, nullptr, &srcAt);
      }
    }
    // 🔴 INTO THE INPUT'S FRAME BEFORE ANYTHING IS WRITTEN. A contig has no conditioned
    // coordinates, so this is a no-op there; a structure job's output is otherwise in the
    // sampler's centred frame and superposes on nothing.
    // The centroid the featuriser subtracted, so this writer returns the design to the INPUT's frame as the
    // page's does; absent from a work directory written before it was exported, and then zero.
    const double centerShift[3] = {M.meta("meta/centerShift0", 0.0), M.meta("meta/centerShift1", 0.0),
                                   M.meta("meta/centerShift2", 0.0)};
    rfd4p::alignToInputFrame(g, n, condCoordRW.empty() ? nullptr : condCoordRW.data(),
                             condIntCrdRW.empty() ? nullptr : condIntCrdRW.data(),
                             coordGroupRW.empty() ? nullptr : coordGroupRW.data(), naming, centerShift);
    // The records the page's `processSampleToAtoms` builds, from the INPUT's conditioning as it
    // was before any grafting - which atom carried a conditioned coordinate is a fact about the
    // input, and the grafted ones are named by `crdSource`.
    const std::vector<rfd4p::AtomRecord> records = rfd4p::buildRecords(
        g, n, chainOf, naming, M.has("g/condCoord") ? M.f("g/condCoord") : nullptr,
        M.has("g/condIntCrd") ? M.f("g/condIntCrd") : nullptr, isInsertion, crdSource, srcAt,
        M.has("g/coordGroup") ? M.i("g/coordGroup") : nullptr);
    if (!writeText(path, wantCif ? rfd4p::toCif(records) : rfd4p::toPdb(records))) return 1;
    // 🔴 AND WHAT UPSTREAM'S EVALUATION WOULD SAY ABOUT IT (src/metrics.h): its design metrics
    // under the job's `metrics_tags`, and the pre-oracle verdict - over the records just written.
    if (!o.metrics.empty()) {
      if (!M.has("g/mTok")) {
        fprintf(stderr, "--metrics needs a work directory featurised with the metric tables\n");
        return 1;
      }
      rfd4p::metrics::Inputs in;
      in.nTokens = n;
      auto ints = [&](const char* key, size_t count) {
        return std::vector<int>(M.i(key), M.i(key) + count);
      };
      in.tok = ints("g/mTok", (size_t)n * 3);
      in.chainIid = ints("g/mChainIid", (size_t)n * 4);
      in.compType = ints("g/mCompType", (size_t)n * 8);
      in.seq = ints("g/mSeq", (size_t)n * 2);
      in.hot = ints("g/mHot", (size_t)n * 37);
      in.pnUnit = ints("g/mPnUnit", (size_t)n * 4);
      in.tokMol = ints("g/mTokMol", (size_t)n * 2);
      in.inAtom = ints("g/mInAtom", M.len("g/mInAtom"));
      if (M.len("g/mInBonds") > 0) in.inBonds = ints("g/mInBonds", M.len("g/mInBonds"));
      // C_CRD in the records' frame: the featuriser centred it, and `alignToInputFrame` moved the design back out.
      std::vector<float> condCoordIn;
      if (M.has("g/condCoord")) condCoordIn.assign(M.f("g/condCoord"), M.f("g/condCoord") + (size_t)n * 111);
      for (size_t k = 0; k < condCoordIn.size(); ++k) condCoordIn[k] = (float)(condCoordIn[k] + centerShift[k % 3]);
      in.condCoord = condCoordIn.empty() ? nullptr : condCoordIn.data();
      in.condIntCrd = M.has("g/condIntCrd") ? M.f("g/condIntCrd") : nullptr;
      in.coordGroup = M.has("g/coordGroup") ? M.i("g/coordGroup") : nullptr;
      in.resName = naming.in.resName;
      {
        const std::vector<int> bitsOf = ints("g/mSeqProb", (size_t)n * 28);
        in.seqProb.resize(bitsOf.size());
        memcpy(in.seqProb.data(), bitsOf.data(), bitsOf.size() * 4);
      }
      in.condIndex = M.has("g/condIndex") ? M.i("g/condIndex") : nullptr;
      rfd4p::metrics::Result r;
      try {
        r = rfd4p::metrics::designMetrics(records, in, proposed,
                                          rfd4p::metricsTagsFromBits((int)M.meta("meta/metricsTags", 0)));
      } catch (const std::exception& e) {
        fprintf(stderr, "--metrics: %s\n", e.what());
        return 1;
      }
      const std::string mpath = numbered(o.metrics, design);
      if (!writeText(mpath, rfd4p::metrics::toJson(r) + "\n")) return 1;
      printf("  metrics -> %s (%s the pre-oracle filters)\n", mpath.c_str(), r.pass ? "passes" : "fails");
      // The oracle runs on what survives the pre-oracle filters, as upstream's does.
      if (!o.refold.empty() && r.pass) {
        const std::vector<std::string> tags = rfd4p::metricsTagsFromBits((int)M.meta("meta/metricsTags", 0));
        // Named after the design it scores: `<design>.refold.json`, the folds under `<design>_refold/`.
        const size_t dot = path.rfind('.');
        const std::string base = dot == std::string::npos || dot < path.rfind('/') + 1 ? path : path.substr(0, dot);
        const size_t slash = base.rfind('/');
        rfd4p::oracle::Run run;
        run.oracle = o.refold;
        run.binary = oracleBinary(o.refold);
        run.dir = base + "_refold";
        run.name = slash == std::string::npos ? base : base.substr(slash + 1);
        run.seed = (uint32_t)((uint64_t)o.seed + (uint64_t)design);
        run.components = rfd4p::oracle::readComponents(o.gen + "/input-components.cif");
        run.keepRaw = !o.dumpSample.empty();   // a run dumped for a checker keeps what the checker reads
        try {
          const rfd4p::metrics::Array full = rfd4p::metrics::designArray(records, in);
          std::vector<double> cwi;
          if (!rfd4p::metrics::coordsWithInsertion(full, in, proposed, cwi)) cwi.clear();
          const rfd4p::oracle::Scores v = rfd4p::oracle::refoldDesign(full, cwi, run, tags, r.metrics);
          if (!v.values.empty()) {
            if (!writeText(base + ".refold.json", rfd4p::oracle::toJson(v) + "\n")) return 1;
            printf("  refolded -> %s.refold.json\n", base.c_str());
          }
        } catch (const std::exception& e) {
          fprintf(stderr, "--refold: %s\n", e.what());
          return 1;
        }
      }
    }
    // 🔴 COUNTED OVER WHAT IS WRITTEN, NOT OVER EVERY TOKEN. The unindexed tokens are grafted
    // rather than emitted, and counting them made this line disagree with its own file twice:
    // "72 residues" over 112, then "602 atoms" over 562. A count that does not match the
    // output is worse than no count - it is what made the residue bug look like a non-issue.
    int atoms = (int)records.size(), residues = 0;
    for (int i = 0; i < n; ++i) {
      if (naming.skip(i)) continue;
      if (g.residueType[i] >= 0) ++residues;
    }
    printf("generated %d residues, %d atoms over %d steps (%d trunk passes) -> %s\n", residues, atoms,
           steps, passes, path.c_str());
    printf("  sampling %.2f s\n", loopMs / 1000);
    return 0;
  };

  // With two or more coordinate groups, `g/crdPerm` gives the groups new labels at every step.
  const int crdOff = (int)M.meta("meta/crdOff", -1);
  const int nCrd = M.has("g/crdUniq") ? (int)M.len("g/crdUniq") : 0;
  std::vector<int> crdPerm;
  if (nCrd > 0 && M.has("g/crdPerm")) {
    crdPerm.assign(M.i("g/crdPerm"), M.i("g/crdPerm") + M.len("g/crdPerm"));
  }
  auto relabelGroups = [&](int step) {
    if (nCrd <= 0) return;
    if ((size_t)(step + 1) * (size_t)nCrd > crdPerm.size()) {
      lfFailJob("rfd4p: g/crdPerm too small for step " + std::to_string(step));
    }
    const int *group = M.i("g/coordGroup"), *ids = M.i("g/crdUniq"), *perm = crdPerm.data() + (size_t)step * nCrd;
    std::vector<float> labels((size_t)n * 37, -1.f);
    for (size_t k = 0; k < labels.size(); ++k) {
      if (group[k] != -1) {
        const int* it = std::find(ids, ids + nCrd, group[k]);
        if (it == ids + nCrd) lfFailJob("rfd4p: coordGroup id missing from g/crdUniq");
        labels[k] = (float)perm[it - ids];
      }
    }
    CK(cudaMemcpy2DAsync(seqF + crdOff, d.seqF * sizeof(float), labels.data(), 37 * sizeof(float),
                         37 * sizeof(float), n, cudaMemcpyHostToDevice, STREAM));
    CK(cudaStreamSynchronize(STREAM));
  };

  for (int design = 0; design < std::max(1, o.designs); ++design) {
  at = noiseStart;
  passes = 0;
  if (design) {
    // 🔴 A FRESH STREAM, NOT THE SAME ONE AGAIN. Match featurise.cpp's exact interleaved draw order:
    // separate Box-Muller `randn` calls (odd counts discard the unused second normal) and per-step
    // `randperm` draws before each step's modality noise, seeded `(uint64_t)seed + (uint64_t)design`.
    noise.clear();
    noise.reserve(noiseFloats);
    crdPerm.clear();
    if (nCrd > 0) crdPerm.reserve((size_t)steps * nCrd);
    rfd4p::Rng g2((uint64_t)o.seed + (uint64_t)design);
    auto take = [&](size_t count) {
      const size_t pos = noise.size();
      noise.resize(pos + count);
      g2.randn(noise.data() + pos, count);
    };
    if (partial || inverseFolding) {
      take((size_t)n * latent);
      take((size_t)n * 3);
      take((size_t)n * latent);
      for (size_t k = 0; k < groups.size(); ++k) take(3);
      if (inverseFolding) {
        take((size_t)n * 3);
        for (size_t k = 0; k < groups.size(); ++k) take(3);
      }
    } else {
      take((size_t)n * 3);
      for (size_t k = 0; k < groups.size(); ++k) take(3);
      take((size_t)n * latent);
    }
    for (int s2 = 0; s2 < steps; ++s2) {
      if (nCrd > 0) {
        const std::vector<int> perm = g2.randperm(nCrd);
        crdPerm.insert(crdPerm.end(), perm.begin(), perm.end());
      }
      for (int dm = 0; dm < 2; ++dm) {
        if (stochastic[s2 * 2 + dm]) take((size_t)n * (dm ? latent : 3));
      }
      if (inverseFolding && s2 < steps - 1) {
        take((size_t)n * 3);
        for (size_t k = 0; k < groups.size(); ++k) take(3);
      }
    }
    if (int rc = startState(partial || inverseFolding)) return rc;
    CK(cudaMemcpyAsync(xBb, bb.data(), bb.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(xLl, ll.data(), ll.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(seqF, Fdev("in/seq"), (size_t)n * d.seqF * sizeof(float),
                       cudaMemcpyDeviceToDevice, STREAM));
    if (hasPair) {
      CK(cudaMemcpyAsync(pairF, Fdev("g/pairNoDist"), (size_t)n * n * pairDim * sizeof(float),
                         cudaMemcpyDeviceToDevice, STREAM));
    }
  }
  CK(cudaStreamSynchronize(STREAM));
  const auto t0 = std::chrono::steady_clock::now();
  // 🔴 A PARTIAL RUN'S SCHEDULE IS NOT THE ORDINARY ONE WITH ITS HEAD CUT OFF - see partial.cuh.
  const int fullNsteps = (int)M.meta("meta/fullNsteps", 0);
  const rfd4p::Schedule schedBb =
      partial ? rfd4p::partialSchedule(0, M.meta("meta/partialTBb", 0), steps, fullNsteps, sampler)
              : rfd4p::buildSchedule(sampler.m[0], steps);
  const rfd4p::Schedule schedLl =
      partial ? rfd4p::partialSchedule(1, M.meta("meta/partialTLl", 0), steps, fullNsteps, sampler)
              : rfd4p::buildSchedule(sampler.m[1], steps);

  const float* emitBbDev = Fdev("g/emitBb");
  const float* emitLlDev = Fdev("g/emitLl");

  const bool alignsChirality = M.meta("meta/alignChirality", 0) != 0;
  const int chirOff = (int)M.meta("meta/chirOff", -1);
  const int chiralF = (int)M.meta("meta/chiralFrameWidth", 0);

  const size_t condStepNeed = (size_t)steps * (size_t)n * (size_t)condDim;
  if (M.len("g/cond") < condStepNeed || M.len("g/cond1") < condStepNeed) {
    fprintf(stderr, "rfd4p: g/cond (%zu) or g/cond1 (%zu) shorter than %zu (%d steps x %d tokens x %d condDim)\n",
            M.len("g/cond"), M.len("g/cond1"), condStepNeed, steps, n, condDim);
    return 1;
  }
  for (int b = 0; b < d.recycleCondDim; ++b) {
    const std::string key = "g/condRem" + std::to_string(b);
    if (!M.has(key)) continue;
    if (M.len(key) < condStepNeed) {
      fprintf(stderr, "rfd4p: %s has %zu floats, need at least %zu (%d steps x %d tokens x %d condDim)\n",
              key.c_str(), M.len(key), condStepNeed, steps, n, condDim);
      return 1;
    }
  }

  for (int s = 0; s < steps; ++s) {
    rfd4p::writeStateK<<<(unsigned)n, 256, 0, STREAM>>>(seqF, xBb, xLl, n, d.seqF, d.latent);
    if (crdOff >= 0) relabelGroups(s);
    // 🔴 THE CHIRALITY IS THE OTHER FEATURE THAT MOVES. Its packed vectors are written in the
    // CLEAN structure's frame; each step refits a rotation against the noisy CA and rotates them,
    // so freezing them at step zero tells the model a handedness measured against coordinates the
    // sampler no longer has.
    if (alignsChirality) {
      rfd4p::alignChirality(Fdev("g/chir"), Idev("g/chiralFrames"), Idev("g/chiralOwners"), xBb,
                            Fdev("in/mask"), seqF, n, chiralF, d.seqF, chirOff);
    }
    if (hasPair) {
      rfd4p::pairDistBinsK<<<blocks((size_t)n * n), 256, 0, STREAM>>>(
          pairF, xBb, Fdev("in/mask"), n, pairDim, (int)M.meta("meta/distDim"),
          (float)M.meta("meta/distMin"),
          (float)M.meta("meta/distMax"));
    }
    // The loop's INPUT, before anything in the loop can have moved it: the replayed noise against
    // the reference's own draw, and the features this port assembles from it against the ones the
    // reference builds from scratch.
    // 🔴 DESIGN 0, NOT THE LAST ONE. The oracle's draws are the exporter's, which only the FIRST
    // design replays - every later one draws its own, so comparing it would be comparing two
    // different noise streams and calling the difference a port defect.
    if (s == 0 && !o.genOracle.empty() && design == 0 && M.has("gen/x0Bb")) {
      checkOracle("gen/x0Bb", xBb, (size_t)n * 3, "gen/x0Bb");
      checkOracle("gen/x0Ll", xLl, (size_t)n * latent, "gen/x0Ll");
      checkOracle("gen/f0Seq", seqF, (size_t)n * d.seqF, "gen/f0Seq");
      if (hasPair) checkOracle("gen/f0Pair", pairF, (size_t)n * n * pairDim, "gen/f0Pair");
      checkOracle("gen/f0Cond", Fdev("g/cond"), (size_t)n * condDim, "gen/f0Cond");
      checkOracle("gen/f0Cond1", Fdev("g/cond1"), (size_t)n * condDim, "gen/f0Cond1");
      if (hasPair && d.pairCondF > 0)
        checkOracle("gen/f0PairCond", Fdev("g/pairCond"), (size_t)d.pairCondF, "gen/f0PairCond");
    }
    const float* pairCondStep =
        (hasPair && d.pairCondF > 0) ? (Fdev("g/pairCond") + (size_t)s * d.pairCondF) : nullptr;
    std::vector<const float*> stepCondBuckets((size_t)std::max(0, d.recycleCondDim), nullptr);
    bool hasStepBucket = false;
    for (int b = 0; b < d.recycleCondDim; ++b) {
      const std::string key = "g/condRem" + std::to_string(b);
      if (!M.has(key)) continue;
      stepCondBuckets[(size_t)b] = Fdev(key) + (size_t)s * n * condDim;
      hasStepBucket = true;
    }
    rfd4p::forward(t, seqF, Fdev("g/cond") + (size_t)s * n * condDim,
                   Fdev("g/cond1") + (size_t)s * n * condDim, pairF, pairCondStep,
                   depths[s], s == steps - 1, nullptr,
                   hasStepBucket ? &stepCondBuckets : nullptr);
    passes += depths[s];
    rfd4p::maskEmitK<<<blocks((size_t)n * 3), 256, 0, STREAM>>>(t.bbCa, emitBbDev, n, 3);
    rfd4p::maskEmitK<<<blocks((size_t)n * latent), 256, 0, STREAM>>>(t.localLatents, emitLlDev, n, latent);

    const int outParam[2] = {(int)M.meta("meta/outParamBb", 0), (int)M.meta("meta/outParamLl", 0)};
    for (int dm = 0; dm < 2; ++dm) {
      const rfd4p::Schedule& sc = dm == 0 ? schedBb : schedLl;
      const int dim = dm == 0 ? 3 : latent;
      const double tt = (float)sc.ts[s], dt = sc.ts[s + 1] - sc.ts[s];
      const size_t count = (size_t)n * dim;
      const float* eps = nullptr;
      if (stochastic[s * 2 + dm]) {
        rfd4p::requireNoise(at, count, noise.size(), "stochastic simulation step");
        CK(cudaMemcpyAsync(epsBuf, noise.data() + at, count * sizeof(float),
                           cudaMemcpyHostToDevice, STREAM));
        at += count;
        eps = epsBuf;
      }
      rfd4p::simulationStep(dm == 0 ? xBb : xLl, dm == 0 ? t.bbCa : t.localLatents,
                            dm == 0 ? x1Bb : x1Ll, eps, dm == 0 ? emitBbDev : emitLlDev, count, dim,
                            tt, dt, sc.gt[s], sc.step, outParam[dm]);
      CK(cudaStreamSynchronize(STREAM));   // epsBuf is reused by the next modality
    }
    // The resampled target comes after BOTH modalities have stepped, and the last step takes the
    // clean target as it is rather than a noised draw of it.
    if (inverseFolding) {
      std::vector<float> next =
          s == steps - 1
              ? targetBb
              : rfd4p::noisedTargetBackbone(targetBb, schedBb.ts[s + 1], n, emitBb.data(),
                                            coordCond, moleculeIid, groups, noise.data(),
                                            noise.size(), at, scale);
      CK(cudaMemcpyAsync(xBb, next.data(), next.size() * sizeof(float), cudaMemcpyHostToDevice,
                         STREAM));
      CK(cudaMemcpyAsync(x1Bb, targetBb.data(), targetBb.size() * sizeof(float),
                         cudaMemcpyHostToDevice, STREAM));
      CK(cudaStreamSynchronize(STREAM));
    }
    // 🔴 EVERY STEP, SO A DIVERGENCE HAS A STEP NUMBER. The backbone's first step divides by
    // t = 0.001, so a difference the trunk makes in the sixth digit leaves it in the third - and
    // the end alone cannot tell that from the loop being wired wrong.
    if (!o.genOracle.empty() && design == 0) {
      char key[32];
      snprintf(key, sizeof key, "gen/s%dBb", s);
      if (M.has(key)) {
        const double rb = checkOracle(key, xBb, (size_t)n * 3, key);
        snprintf(key, sizeof key, "gen/s%dLl", s);
        const double rl = checkOracle(key, xLl, (size_t)n * latent, key);
        snprintf(key, sizeof key, "gen/s%dX1Bb", s);
        const double qb = M.has(key) ? checkOracle(key, x1Bb, (size_t)n * 3, key) : -1;
        snprintf(key, sizeof key, "gen/s%dX1Ll", s);
        const double ql = M.has(key) ? checkOracle(key, x1Ll, (size_t)n * latent, key) : -1;
        printf("  step %d: x %.3e / %.3e   x1 %.3e / %.3e  (bb / ll)\n", s, rb, rl, qb, ql);
      }
    }
  }

  CK(cudaStreamSynchronize(STREAM));
  loopMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  memReport("sampling");
  if (int rc = finishDesign(design)) return rc;
  }
  return 0;
}

static bool designsFlag(const char* arg, int& count) {
  return strictIntFlag("--designs", arg, count, 1, 100000);
}

int foldMain(int argc, char** argv) {
  Opts o;
  o.dir = argv[1];
  // one precision path; --f32 is the float32 reference path the stage oracles hold to 1e-5, for the gates
  { bool ex = false;   // (--f32: the float32 reference path; processSettings turns --exact into it and drops --fast)
    for (int i = 2; i < argc; ++i) ex |= !strcmp(argv[i], "--f32");
    o.fast = !ex; }
  for (int i = 2; i < argc; ++i) {
    std::string f = argv[i];
    auto value = [&](const char* name) { return f.substr(strlen(name) + 3); };
    if (!f.compare(0, 10, "--weights=")) o.weights = value("weights");
    else if (!f.compare(0, 9, "--oracle=")) o.oracle = value("oracle");
    else if (!f.compare(0, 11, "--generate=")) o.gen = f.substr(11);
    else if (!f.compare(0, 13, "--gen-oracle=")) o.genOracle = f.substr(13);
    else if (!f.compare(0, 13, "--enc-oracle=")) o.encOracle = f.substr(13);
    else if (!f.compare(0, 10, "--encoder=")) o.enc = f.substr(10);
    else if (!f.compare(0, 6, "--job=")) o.job = f.substr(6);
    else if (!f.compare(0, 7, "--seed=")) {   // (strict, cpp/featurise/run_flags.h; an int, as the featuriser's)
      uint64_t seed = 0;
      if (!lf::seedFlag(f.c_str() + 7, seed, INT32_MAX)) return 1;
      o.seed = (int)seed;
    }
    else if (!f.compare(0, 6, "--out=")) o.out = value("out");
    else if (!f.compare(0, 10, "--designs=")) {
      if (!designsFlag(f.c_str() + 10, o.designs)) return 1;
    }
    else if (f == "--f32") {}   // (above)
    else if (!f.compare(0, 14, "--dump-sample=")) o.dumpSample = f.substr(14);
    else if (!f.compare(0, 10, "--metrics=")) o.metrics = f.substr(10);
    else if (f == "--refold") o.refold = "af3";
    else if (f == "--refold=af3" || f == "--refold=af2") o.refold = f.substr(9);
    else { fprintf(stderr, "Error: unknown flag %s (--help lists every flag)\n", argv[i]); return 1; }
  }
  if (!o.weights.empty() && !lf::isFloat32ExportOrExit(o.weights)) { o.int8 = o.weights; o.weights.clear(); }
  if (o.weights.empty() && o.int8.empty()) {
    fprintf(stderr, "--weights=<dir> is required\n");
    return 1;
  }
  return run(o);
}

}  // namespace

// 🔴 `--job=<spec>` IS ONE PROCESS AND NO JAVASCRIPT. The featuriser is linked in, so a condition
// spec is turned into the input directory here - by the same code, with the same bytes, that
// `rfd4p-featurise` writes - and the fold reads it straight after. The directory is still written
// to disk because that is what the port reads and what a second run can reuse; what is gone is
// the second process and the Node it needed.
int jobMain(int argc, char** argv) {
  std::string job, weights, int8, outDir, weightsDir;
  std::vector<std::string> keep;
  for (int i = 1; i < argc; ++i) {
    const std::string f = argv[i];
    if (!f.compare(0, 6, "--job=")) job = f.substr(6);
    else if (!f.compare(0, 10, "--designs=")) {
      int dummy = 0;
      if (!designsFlag(f.c_str() + 10, dummy)) return 1;
      keep.push_back(f);
    }
    else if (!f.compare(0, 7, "--seed=")) {
      uint64_t dummy = 0;
      if (!lf::seedFlag(f.c_str() + 7, dummy, INT32_MAX)) return 1;
      keep.push_back(f);
    }
    else if (!f.compare(0, 10, "--weights=")) { weights = f.substr(10); keep.push_back(f); }
    else if (!f.compare(0, 11, "--work-dir=")) outDir = f.substr(11);
    else if (!f.compare(0, 14, "--weights-dir=")) weightsDir = f.substr(14);
    else if (!f.compare(0, 10, "--ccd-dir=")) {      // (where a structure's components fetched from the RCSB are cached)
      if (f.size() == 10) { fprintf(stderr, "--ccd-dir= names no directory\n"); return 1; }
      lf::setCcdCacheDir(f.substr(10));
    }
    else keep.push_back(f);
  }
  if (job.empty()) { fprintf(stderr, "--job= names no file\n"); return 1; }
  // (neither named: the published int8 bundle, fetched the first time - as every other port's --model is)
  if (!weights.empty() && !lf::isFloat32ExportOrExit(weights)) { int8 = weights; weights.clear(); }
  if (weights.empty() && int8.empty()) {
    try {
      int8 = lf::fetch::model(weightsDir.empty() ? lf::fetch::home() : weightsDir, "rfd4p").dirs[0];
    } catch (const std::exception& e) {
      fprintf(stderr, "%s\n", e.what());
      return 1;
    }
    keep.push_back("--weights=" + int8);
  }
  if (outDir.empty()) {
    if (access(job.c_str(), R_OK)) { fprintf(stderr, "no %s\n", job.c_str()); return 1; }
    // The fold reads this directory until it exits, so another run of the same job file takes the next free one.
    for (int k = 1;; ++k) {
      outDir = job + (k > 1 ? "." + std::to_string(k) : "") + ".featurised";
      mkdir(outDir.c_str(), 0777);
      const int fd = open((outDir + "/lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);   // (held until exit)
      if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB) == 0 || errno != EWOULDBLOCK) break;
      close(fd);
    }
  }
  // 🔴 THE FEATURISER READS THE PUBLISHED BUNDLE TOO, so `--weights=` alone is a whole design with no
  // float checkpoint - which is the difference between a run anybody can make and one that needs
  // NVIDIA's whole float release downloaded. Every table it wants is float32 in that bundle by the
  // bundle's own rule: only the matrices are coded.
  std::vector<std::string> fargs = {"rfd4p-featurise", outDir, "--spec=" + job, "--generate",
                                    "--weights=" + (int8.empty() ? weights : int8)};
  // A seed given to the fold is the job's seed, and both halves need it.
  for (const std::string& f : keep) {
    // (and which example of a spec holding several - upstream's YAML shape: `--example=<name>`)
    if (!f.compare(0, 7, "--seed=") || !f.compare(0, 9, "--config=") || !f.compare(0, 10, "--example="))
      fargs.push_back(f);
  }
  std::vector<char*> fargv;
  for (std::string& f : fargs) fargv.push_back(f.data());
  if (int rc = rfd4p::featurise::run((int)fargv.size(), fargv.data())) return rc;

  // 🔴 A FLAG BELONGS TO ONE HALF OR THE OTHER, and handing the fold a featuriser's flag is how
  // `--job --config=` died in silence: the featuriser ran, wrote its directory, and the fold
  // refused with "unknown flag" after the only lines anybody reads. The featuriser-only ones are
  // named here; everything else goes to the fold, so a new fold flag needs no change.
  static const char* FEATURISER_ONLY[] = {"--config=", "--example="};
  std::vector<std::string> own = {argv[0], outDir, "--generate=" + outDir + "-gen"};
  // 🔴 A PARTIAL RUN NEEDS THE ENCODER'S INPUTS, AND ONLY A PARTIAL RUN. The featuriser writes
  // `<work>-enc` for one and says so in the generation's meta; handing `--encoder=` to an ordinary
  // run would encode a stale directory a previous job left in the same work dir.
  {
    std::ifstream idx(outDir + "-gen/model.idx");
    std::string kind, name;
    double value = 0;
    bool partial = false;
    while (idx >> kind >> name) {
      if (kind == "m") {
        idx >> value;
        if (name == "meta/partial") partial = value != 0;
      } else {
        std::string rest;
        std::getline(idx, rest);
      }
    }
    if (partial) own.push_back("--encoder=" + outDir + "-enc");
  }
  for (const std::string& f : keep) {
    if (f.compare(0, 2, "--") != 0) continue;
    bool theirs = false;
    for (const char* k : FEATURISER_ONLY) theirs = theirs || f.compare(0, strlen(k), k) == 0;
    if (!theirs) own.push_back(f);
  }
  std::vector<char*> ownv;
  for (std::string& f : own) ownv.push_back(f.data());
  return foldMain((int)ownv.size(), ownv.data());
}

int main(int argc, char** argv) {
  processSettings(argc, argv);    // (the process's own flags, out of argv: af3/src/common.cuh)
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--job=", 6)) return jobMain(argc, argv);
  }
  if (argc < 2 || !strncmp(argv[1], "--", 2) || !strcmp(argv[1], "-h")) {
    const bool help = argc >= 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"));
    fprintf(help ? stdout : stderr,
      "cf-rfd4p - RFD4-Proteina, natively: a design job in, a new all-atom protein out.\n"
      "\n"
      "usage: cf-rfd4p --job=<job.json|yaml> [--out=design.pdb] [options]\n"
      "\n"
      "  ./cf-rfd4p --job=cpp/rfd4p/featurise/gate-fold.json --out=design.pdb\n"
      "  ./cf-rfd4p --job=cpp/rfd4p/featurise/gate-oracle-ppi.json --designs=3 --out=binder.pdb\n"
      "  (the job file's fields: rfd4p/README.md)\n"
      "\n"
      "OPTIONS\n"
      "  --out=<path>            design.pdb by default; a .cif name writes mmCIF (design 2 on to <stem>_2, ...)\n"
      "  --designs=N             designs from one featurisation, each with its own noise (seed + design)\n"
      "  --seed=N                the job's seed (0), for the featuriser and the sampler alike\n"
      "  --example=<name>        which example of a spec holding several (upstream's YAML)\n"
      "  --metrics=<file.json>   upstream's design metrics and pre-oracle filters, written per design\n"
      "  --refold[=af3|af2]      with --metrics: refold each design that passes the filters with ./cf-af3 (default) or ./cf-af2\n"
      "  --work-dir=<dir>        where the featurised input is written (<job>.featurised)\n"
      "  --ccd-dir=<dir>         where components fetched from the RCSB are cached (default ~/.cache/localfold/ccd)\n"
      "  --weights-dir=<dir>     where af3-any-model's weights are kept, and downloaded to the first time\n"
      "                          (default ~/.cache/localfold)\n"
      "  --weights=<dir>         a directory holding af3-any-model's rfd4p*.bin.zst and config.json, or float32 weights\n"
      "                          exported from NVIDIA's checkpoint (--int8= and --bundle= are its old names)\n"
      "  --config=<config.json>  the checkpoint's config.json (the one beside the weights by default)\n"
      "\n"
      "PRECISION AND DIAGNOSTICS\n"
      "  --no-fp8                on a card with FP8 tensor instructions (compute capability 8.9 on), the fast path without them\n"
      "  --mem                   device memory in use at each phase, and the largest scratch buffers\n"
      "\n"
      "DEVELOPMENT (checking against the reference)\n"
      "  cf-rfd4p <input dir> --weights=<dir> ...   fold an already featurised directory\n"
      "  --oracle=<dir> --gen-oracle=<dir> --enc-oracle=<dir> --dump-sample=<path>\n"
      "                          the reference's stages compared, and the sampler's state dumped (dev/rfd4p.md)\n");
    return help ? 0 : 1;
  }
  return foldMain(argc, argv);
}
