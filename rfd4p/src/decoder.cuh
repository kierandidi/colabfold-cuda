// RFD4-Proteina's autoencoder DECODER on CUDA: local latents and CA positions in, all-atom
// coordinates out. Held to `cpu/rfd4p/decoder.js` (`decodeLatentsCpu`) stage by stage.
//
// It is a plainer transformer than the trunk and differs from it in three ways that each change
// every number if missed:
//
// 🔴 EVERY NORM IS LayerNorm, NOT RMSNorm. The trunk's `norm_type` is `rmsnorm_torch`; the decoder is
//    built with `layer_norm` and every one of its norms carries a bias.
// 🔴 THERE IS NO PAIR BIAS. `use_attn_pair_bias` is false and the decoder has no pair track at all,
//    so the attention is 12 plain heads - flash still wants a bias pointer, so it gets a zeroed one.
// 🔴 AND ITS CONDITIONING IS A CONSTANT. The cond factory has no features (`feats_cond_seq: null`),
//    so `c` is zero, and the two bias-free SwiGLU transitions leave it zero. The adaLN's `norm_cond`
//    DOES have a bias, so the normed conditioning is that bias broadcast over every token, and each
//    layer's gamma and beta are one vector each - computed once, not per token and not per layer.
#pragma once
#include "trunk.cuh"

namespace rfd4p {

struct DecDims {
  int n = 0, D = 0, P = 0, C = 0, H = 0, nlayers = 0;
  int nTypes = 147, nTokenTypes = 7, latent = 32, ttDim = 0, seqDim = 0, fdim = 0;
  int caCreator = -1, latCreator = -1;   // -1: infer from unoccupied slots, >=0: explicit feats_seq index
  int ttCreator = -2, seqCreator = -2;   // -2: infer, -1: absent, >=0: explicit feat_creators index
  int caOff = -1, latOff = -1, ttOff = -1, seqOff = -1;  // -1: derive from creator order, >=0: explicit column offset
  int pairF = 0, TRI = 0, triMultGate = 0, pairWrite = 1;
  bool useAttnPairBias = false, useTriMult = true, hasCondFeats = false;
  int normType = 1;  // 0: rmsnorm, 1: layernorm
  int dimHead() const { return H > 0 ? D / H : 0; }
};

// 🔴 ONE LAYER SERVES BOTH HALVES OF THE AUTOENCODER. The encoder's transformer is the decoder's
// to the letter - LayerNorm throughout, no pair bias, a conditioning that is identically zero - and
// differs only in its weight prefix, its depth and what is bolted on at each end. A second copy
// would be a second place for a convention to drift; `root` is the whole of the difference.
inline std::string aew(const std::string& root, const std::string& name) {
  return "w/" + root + "." + name;
}
inline std::string dwn(const std::string& name) { return aew("autoencoder.decoder", name); }

// Optional autoencoder pair representation (`pair_rep_factory`) and fail-fast checks for
// unsupported non-empty AE conditioning features or missing/mismatched AE pair features/weights.
inline float* prepareAePair(const std::string& root, const DecDims& d, const float* pairFeats,
                            size_t pairFeatsLen, const float* pairMask, const char* tag) {
  if (d.hasCondFeats || hasW(aew(root, "cond_factory.linear_out.weight"))) {
    fprintf(stderr, "rfd4p: %s non-empty feats_cond_seq is not supported\n", root.c_str());
    lfExit(1);
  }
  const std::string pairW = aew(root, "pair_rep_factory.linear_out.weight");
  const bool hasPairFactory = hasW(pairW);
  bool anyPairBias = false;
  bool allPairBias = d.nlayers > 0;
  int missingBiasLayer = -1;
  for (int i = 0; i < d.nlayers; ++i) {
    const bool has = hasW(aew(root, "transformer_layers." + std::to_string(i) + ".mhba.mha.to_bias.weight"));
    anyPairBias = anyPairBias || has;
    if (!has) {
      allPairBias = false;
      if (missingBiasLayer < 0) missingBiasLayer = i;
    }
  }
  if (!d.useAttnPairBias && (d.P <= 0 || (!hasPairFactory && !anyPairBias))) return nullptr;
  if (d.P <= 0 || !hasPairFactory || !allPairBias || !pairFeats) {
    fprintf(stderr,
            "rfd4p: %s pair track enabled (use_attn_pair_bias=%d, P=%d, missing to_bias.weight at layer %d) "
            "requires pair features, pair_rep_factory weights, and attention pair-bias weights on all %d layers\n",
            root.c_str(), (int)d.useAttnPairBias, d.P, missingBiasLayer, d.nlayers);
    lfExit(1);
  }
  const size_t pairs = (size_t)d.n * d.n;
  const int pairF = d.pairF > 0 ? d.pairF : (int)(lenW(pairW) / (size_t)d.P);
  if (pairF <= 0 || lenW(pairW) != (size_t)pairF * (size_t)d.P) {
    fprintf(stderr, "rfd4p: %s invalid pair_rep_factory shape (%zu vs %d x %d)\n",
            root.c_str(), lenW(pairW), pairF, d.P);
    lfExit(1);
  }
  const size_t expectedLen = pairs * (size_t)pairF;
  if (pairFeatsLen != expectedLen) {
    fprintf(stderr, "rfd4p: %s pair features length %zu != n*n*pairF (%zu = %d*%d*%d)\n",
            root.c_str(), pairFeatsLen, expectedLen, d.n, d.n, pairF);
    lfExit(1);
  }
  float* raw = scratch<float>(std::string("rfd4p.") + tag + ".pair.raw", pairs * (size_t)d.P);
  float* zPair = scratch<float>(std::string("rfd4p.") + tag + ".pair.z", pairs * (size_t)d.P);
  linear<float, float>(pairFeats, raw, pairs, pairF, d.P, pairW, true);
  addOptBias(raw, aew(root, "pair_rep_factory.linear_out.bias"), pairs, d.P);
  const std::string lnW = aew(root, "pair_rep_factory.ln_out.weight");
  if (hasW(lnW)) {
    normSingle(raw, zPair, pairs, d.P, W(lnW), optW(aew(root, "pair_rep_factory.ln_out.bias")), d.normType);
  } else {
    CK(cudaMemcpyAsync(zPair, raw, pairs * (size_t)d.P * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
  }
  if (pairMask) maskRowsK<<<blocks(pairs * (size_t)d.P), 256, 0, STREAM>>>(zPair, pairMask, pairs, d.P);
  return zPair;
}

inline Dims aePairUpdateDims(const std::string& root, const DecDims& d) {
  Dims pu;
  pu.n = d.n; pu.D = d.D; pu.P = d.P; pu.TRI = d.TRI;
  pu.useTriMult = d.useTriMult; pu.triMultGate = d.triMultGate; pu.pairWrite = d.pairWrite;
  pu.triInBiasMask.resize((size_t)d.nlayers, 0);
  for (int i = 0; i < d.nlayers; ++i) {
    const std::string layerPre = root + ".pair_update_layers." + std::to_string(i);
    if (!hasW(wn(layerPre + ".linear_x.weight"))) continue;
    const std::string triOutW = wn(layerPre + ".tri_mult_out.linear_a_p.weight");
    const std::string triInW = wn(layerPre + ".tri_mult_in.linear_a_p.weight");
    if (pu.useTriMult && hasW(triOutW)) {
      if (pu.TRI <= 0 && pu.P > 0) pu.TRI = (int)(lenW(triOutW) / (size_t)pu.P);
      if (pu.TRI <= 0 || lenW(triOutW) != (size_t)pu.TRI * (size_t)pu.P) {
        fprintf(stderr, "rfd4p: %s invalid tri_mult_out shape (%zu vs %d x %d)\n",
                layerPre.c_str(), lenW(triOutW), pu.TRI, pu.P);
        lfExit(1);
      }
      if (hasW(triInW) && lenW(triInW) != (size_t)pu.TRI * (size_t)pu.P) {
        fprintf(stderr, "rfd4p: %s invalid tri_mult_in shape (%zu vs %d x %d)\n",
                layerPre.c_str(), lenW(triInW), pu.TRI, pu.P);
        lfExit(1);
      }
      pu.triInBiasMask[(size_t)i] =
          (uint8_t)(triBiasBits(layerPre + ".tri_mult_out") | (triBiasBits(layerPre + ".tri_mult_in") << 2));
    }
  }
  return pu;
}

// The decoder's input features, `[n, 3 + latent + ttDim + seqDim]` in `feats_seq` order: the CA position in
// nanometres, the latent, and optional token-type / conditioned-residue embeddings placed at their
// resolved feature offsets (with `<M>` == 0 left at zero for unconditioned sequence tokens).
__global__ void decoderFeatsK(const float* __restrict__ caNm, const float* __restrict__ z,
                              const int* __restrict__ tokenType, const int* __restrict__ seq,
                              const float* __restrict__ typeEmb, const float* __restrict__ seqEmb,
                              const float* __restrict__ pad, float* __restrict__ feats, int n,
                              int caOff, int latOff, int latent, int ttOff, int ttDim,
                              int seqOff, int seqDim, int nTokenTypes, int nTypes, int fdim) {
  const int i = blockIdx.x;
  if (i >= n) return;
  float* row = feats + (size_t)i * fdim;
  const bool live = pad[i] != 0.f;
  const int tt = tokenType ? tokenType[i] : 0;
  const int sq = seq ? seq[i] : 0;
  for (int c = threadIdx.x; c < fdim; c += blockDim.x) {
    float v = 0.f;
    if (live) {
      if (c >= caOff && c < caOff + 3) {
        v = caNm[i * 3 + (c - caOff)];
      } else if (latent > 0 && c >= latOff && c < latOff + latent) {
        v = z[(size_t)i * latent + (c - latOff)];
      } else if (typeEmb && ttDim > 0 && c >= ttOff && c < ttOff + ttDim) {
        if (tt >= 0 && tt < nTokenTypes) v = typeEmb[(size_t)tt * ttDim + (c - ttOff)];
      } else if (seqEmb && seqDim > 0 && c >= seqOff && c < seqOff + seqDim) {
        if (sq > 0 && sq < nTypes) v = seqEmb[(size_t)sq * seqDim + (c - seqOff)];
      }
    }
    row[c] = v;
  }
}

// One autoencoder layer. Supports LayerNorm or RMSNorm, optional biases, optional QK norm, and optional pair bias.
inline void aeLayer(const std::string& root, float* s, const float* gammaMha, const float* betaMha, const float* gammaTr,
                    const float* betaTr, const float* scaleMha, const float* scaleTr,
                    const float* mask, const float* zeroBias, int stride, const DecDims& d,
                    const std::string& pre,
                    const std::function<void(const char*, const float*, size_t)>& tap = nullptr,
                    const float* pair = nullptr, const float* pairMask = nullptr) {
  auto dwn = [&](const std::string& name) { return aew(root, name); };
  const size_t n = d.n;
  const int W_ = d.D;
  float* ada = scratch<float>("rfd4p.dec.ada", n * W_);
  float* attn = scratch<float>("rfd4p.dec.attn", n * W_);

  // adaLN: Norm(s) without affine, scaled by sigmoid(gamma) and shifted by beta. gamma and beta
  // are one row each (the conditioning is constant), so `adaLnApplyK` broadcasts them.
  float* normed = scratch<float>("rfd4p.dec.norm", n * W_);
  normSingle(s, normed, n, W_, nullptr, nullptr, d.normType);
  adaLnApplyK<<<blocks(n * W_), 256, 0, STREAM>>>(normed, gammaMha, nullptr, betaMha, mask, ada, n,
                                                  W_, true);
  if (tap) tap("d/ada0", ada, n * W_);

  // Attention: one fused [4W, W] projection, q and k optionally normed into the packed buffer.
  const std::string qkvgW = stacked(dwn(pre + ".mhba.mha.qkvg~"),
                                    {dwn(pre + ".mhba.mha.to_qkv.weight"),
                                     dwn(pre + ".mhba.mha.to_g.weight")});
  float* nodes = scratch<float>("rfd4p.dec.nodes", n * W_);
  normSingle(ada, nodes, n, W_, optW(dwn(pre + ".mhba.mha.node_norm.weight")),
             optW(dwn(pre + ".mhba.mha.node_norm.bias")), d.normType);
  float* qkv = scratch<float>("rfd4p.dec.qkv", n * (size_t)W_ * 4);
  linear<float, float>(nodes, qkv, n, W_, W_ * 4, qkvgW, true);
  const bool hasQkvB = hasW(dwn(pre + ".mhba.mha.to_qkv.bias"));
  const bool hasGB = hasW(dwn(pre + ".mhba.mha.to_g.bias"));
  if (hasQkvB && hasGB) {
    const std::string qkvgB = stacked(dwn(pre + ".mhba.mha.qkvgb~"),
                                      {dwn(pre + ".mhba.mha.to_qkv.bias"),
                                       dwn(pre + ".mhba.mha.to_g.bias")});
    addBias(qkv, W(qkvgB), n, W_ * 4);
  } else if (hasQkvB || hasGB) {
    const float* qb = hasQkvB ? W(dwn(pre + ".mhba.mha.to_qkv.bias")) : nullptr;
    const float* gb = hasGB ? W(dwn(pre + ".mhba.mha.to_g.bias")) : nullptr;
    for (size_t r = 0; r < n; ++r) {
      if (qb) addBias(qkv + r * 4 * W_, qb, 1, 3 * W_);
      if (gb) addBias(qkv + r * 4 * W_ + 3 * W_, gb, 1, W_);
    }
  }

  const bool doQk = hasW(dwn(pre + ".mhba.mha.q_layer_norm.weight")) && hasW(dwn(pre + ".mhba.mha.k_layer_norm.weight"));
  const bool hasBiasW = hasW(dwn(pre + ".mhba.mha.to_bias.weight"));
  if (d.useAttnPairBias && !hasBiasW) {
    fprintf(stderr, "rfd4p: %s.%s missing required mhba.mha.to_bias.weight with use_attn_pair_bias=true\n",
            root.c_str(), pre.c_str());
    lfExit(1);
  }
  const bool doPair = pair != nullptr && d.P > 0 && hasBiasW;
  const size_t packed = n * (size_t)W_ * 4;
  const size_t biasFloats = (size_t)d.H * d.n * stride;
  if (F32_TF32 && flashGridHalfSupported(d.dimHead(), mask)) {
    half* qkvg = scratch<half>("rfd4p.dec.qkvg16", packed);
    half* out = scratch<half>("rfd4p.dec.out16", n * W_);
    if (doQk) {
      normSingle<half>(qkv, qkvg, n, W_, W(dwn(pre + ".mhba.mha.q_layer_norm.weight")),
                       optW(dwn(pre + ".mhba.mha.q_layer_norm.bias")), d.normType, 1e-5f, W_ * 4, W_ * 4);
      normSingle<half>(qkv + W_, qkvg + W_, n, W_, W(dwn(pre + ".mhba.mha.k_layer_norm.weight")),
                       optW(dwn(pre + ".mhba.mha.k_layer_norm.bias")), d.normType, 1e-5f, W_ * 4, W_ * 4);
    } else {
      packQKK<half><<<blocks(n * W_), 256, 0, STREAM>>>(qkv, qkvg, n, W_);
    }
    packVGK<half><<<blocks(n * W_), 256, 0, STREAM>>>(qkv, qkvg, n, W_);
    const half* attnBias = (const half*)zeroBias;
    if (doPair) {
      half* pb = scratch<half>("rfd4p.dec.pb16", biasFloats);
      pairBias<float, half>(pair, dwn(pre + ".mhba.mha.pair_norm.weight"),
                            dwn(pre + ".mhba.mha.to_bias.weight"), pairMask, pb, d.n, stride, d.H,
                            d.P, LOG2E, d.normType, optW(dwn(pre + ".mhba.mha.pair_norm.bias")),
                            optW(dwn(pre + ".mhba.mha.to_bias.bias")));
      attnBias = pb;
    }
    flashGrid<half>(qkvg, attnBias, stride, mask, out, d.n, d.H, d.dimHead(), 0, 1,
                    false, 1.f / sqrtf((float)d.dimHead()), nullptr);
    linear<half, float>(out, attn, n, W_, W_, dwn(pre + ".mhba.mha.to_out_node.weight"), true);
  } else {
    float* qkvg = scratch<float>("rfd4p.dec.qkvg", packed);
    float* out = scratch<float>("rfd4p.dec.out", n * W_);
    if (doQk) {
      normSingle<float>(qkv, qkvg, n, W_, W(dwn(pre + ".mhba.mha.q_layer_norm.weight")),
                        optW(dwn(pre + ".mhba.mha.q_layer_norm.bias")), d.normType, 1e-5f, W_ * 4, W_ * 4);
      normSingle<float>(qkv + W_, qkvg + W_, n, W_, W(dwn(pre + ".mhba.mha.k_layer_norm.weight")),
                        optW(dwn(pre + ".mhba.mha.k_layer_norm.bias")), d.normType, 1e-5f, W_ * 4, W_ * 4);
    } else {
      packQKK<float><<<blocks(n * W_), 256, 0, STREAM>>>(qkv, qkvg, n, W_);
    }
    packVGK<float><<<blocks(n * W_), 256, 0, STREAM>>>(qkv, qkvg, n, W_);
    const float* attnBias = zeroBias;
    if (doPair) {
      float* pb = scratch<float>("rfd4p.dec.pb", biasFloats);
      pairBias<float, float>(pair, dwn(pre + ".mhba.mha.pair_norm.weight"),
                             dwn(pre + ".mhba.mha.to_bias.weight"), pairMask, pb, d.n, stride, d.H,
                             d.P, 1.f, d.normType, optW(dwn(pre + ".mhba.mha.pair_norm.bias")),
                             optW(dwn(pre + ".mhba.mha.to_bias.bias")));
      attnBias = pb;
    }
    flashGrid<float>(qkvg, attnBias, stride, mask, out, d.n, d.H, d.dimHead(), 0, 1,
                     false, 1.f / sqrtf((float)d.dimHead()), nullptr);
    linear<float, float>(out, attn, n, W_, W_, dwn(pre + ".mhba.mha.to_out_node.weight"), true);
  }
  addOptBias(attn, dwn(pre + ".mhba.mha.to_out_node.bias"), n, W_);
  if (tap) tap("d/attn0", attn, n * W_);
  adaScaleAddBroadcastK<<<blocks(n * W_), 256, 0, STREAM>>>(attn, scaleMha, mask, s, n, W_);

  normSingle(s, normed, n, W_, nullptr, nullptr, d.normType);
  adaLnApplyK<<<blocks(n * W_), 256, 0, STREAM>>>(normed, gammaTr, nullptr, betaTr, mask, ada, n, W_,
                                                  true);
  swiGluTransition(ada, attn, n, W_, 4, mask, root + "." + pre + ".transition.transition");
  adaScaleAddBroadcastK<<<blocks(n * W_), 256, 0, STREAM>>>(attn, scaleTr, mask, s, n, W_);
}

/**
 * The six conditioning rows a layer needs, for a stack whose conditioning is identically zero.
 */
inline float* aeConditioning(const std::string& root, int nlayers, int C, int D,
                             const char* tag, int normType = 1) {
  auto dwn = [&](const std::string& name) { return aew(root, name); };
  float* zeroC = scratch<float>(std::string("rfd4p.") + tag + ".c", C);
  CK(cudaMemsetAsync(zeroC, 0, C * sizeof(float), STREAM));
  float* cond = scratch<float>(std::string("rfd4p.") + tag + ".cond", (size_t)nlayers * 6 * D);
  float* normedC = scratch<float>(std::string("rfd4p.") + tag + ".nc", C);
  auto condAt = [&](int layer, int slot) { return cond + ((size_t)layer * 6 + slot) * D; };
  for (int i = 0; i < nlayers; ++i) {
    const std::string L = "transformer_layers." + std::to_string(i);
    const char* adalns[2] = {".mhba.adaln", ".transition.adaln"};
    for (int k = 0; k < 2; ++k) {
      const std::string pre = L + adalns[k];
      normSingle(zeroC, normedC, 1, C, optW(dwn(pre + ".norm_cond.weight")),
                 optW(dwn(pre + ".norm_cond.bias")), normType);
      linear<float, float>(normedC, condAt(i, 2 * k), 1, C, D, dwn(pre + ".to_gamma.0.weight"), true);
      addOptBias(condAt(i, 2 * k), dwn(pre + ".to_gamma.0.bias"), 1, D);
      linear<float, float>(normedC, condAt(i, 2 * k + 1), 1, C, D, dwn(pre + ".to_beta.weight"), true);
      addOptBias(condAt(i, 2 * k + 1), dwn(pre + ".to_beta.bias"), 1, D);
    }
    const char* scales[2] = {".mhba.scale_output", ".transition.scale_output"};
    for (int k = 0; k < 2; ++k) {
      linear<float, float>(zeroC, condAt(i, 4 + k), 1, C, D,
                           dwn(L + scales[k] + ".to_adaln_zero_gamma.0.weight"), true);
      addOptBias(condAt(i, 4 + k), dwn(L + scales[k] + ".to_adaln_zero_gamma.0.bias"), 1, D);
    }
  }
  return cond;
}

/**
 * Decode. `logits [n, nTypes]`, `coors [n, 111]` (37 atoms, CA-relative, nanometres) and
 * `presence [n, 37]` come back on the device; the postprocess that turns them into a structure is
 * per token and runs on the host.
 */
inline void decode(const DecDims& d, const float* caNm, const float* z, const int* tokenType,
                   const int* seq, const float* attnMask, float* logits, float* coors,
                   float* presence,
                   const std::function<void(const char*, const float*, size_t)>& tap = nullptr,
                   const float* pairFeats = nullptr, const float* pairMask = nullptr,
                   size_t pairFeatsLen = 0) {
  // 🔴 THE DECODER RUNS IN f32 EVEN UNDER --fast, AND IT IS FREE. It is ONE pass at the end of a
  // generation against the trunk's nlayers x recycles x nsteps, so its share of the wall clock is
  // a fraction of a percent - and reduced precision costs it far more than it costs the trunk,
  // because its softmax is near-uniform over every key where the trunk's is sharpened by a pair
  // bias. In f16 its stages read 1.3e-02 against 3.1e-05 in f32, for no time worth having.
  const bool wasTf32 = F32_TF32;
  F32_TF32 = false;
  CB(cublasSetMathMode(H, CUBLAS_PEDANTIC_MATH));
  struct Restore {
    bool was;
    ~Restore() {
      F32_TF32 = was;
      cublasSetMathMode(H, was ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH);
    }
  } restore{wasTf32};

  const size_t n = d.n;
  const int D = d.D, C = d.C;
  auto emit = [&](const char* name, const float* p, size_t count) { if (tap) tap(name, p, count); };

  float* zPair = prepareAePair("autoencoder.decoder", d, pairFeats, pairFeatsLen, pairMask, "dec");
  float* cond = aeConditioning("autoencoder.decoder", d.nlayers, C, D, "dec", d.normType);
  auto condAt = [&](int layer, int slot) { return cond + ((size_t)layer * 6 + slot) * D; };

  const std::string linOutName = dwn("init_repr_factory.linear_out.weight");
  const size_t linLen = lenW(linOutName);
  if (D <= 0 || linLen == 0 || linLen % (size_t)D != 0) {
    fprintf(stderr, "rfd4p: decoder init_repr_factory.linear_out.weight length %zu not divisible by D=%d\n",
            linLen, D);
    lfExit(1);
  }
  const int weightInDim = (int)(linLen / (size_t)D);
  const int remDim = weightInDim - 3 - d.latent;
  if (remDim < 0) {
    fprintf(stderr, "rfd4p: decoder linear_out cols %d smaller than 3+latent (%d)\n",
            weightInDim, 3 + d.latent);
    lfExit(1);
  }

  // Discover all decoder `init_repr_factory.feat_creators.<idx>.<subkey>.weight` tables and match
  // each to `token_type` vs `cond_residue_type` by explicit creator metadata, weight name, or
  // embedding shape against `linear_out` width (never hardcoding slot 2 == token_type).
  struct DecCreator {
    int idx;
    std::string subkey;
    std::string key;
    size_t len;
  };
  const std::string creatorPrefix = dwn("init_repr_factory.feat_creators.");
  const std::string weightSuffix = ".weight";
  std::vector<DecCreator> creators;
  for (const auto& [k, e] : M.index) {
    if (e.kind == 'm' || k.size() <= creatorPrefix.size() + weightSuffix.size()) continue;
    if (k.compare(0, creatorPrefix.size(), creatorPrefix) != 0) continue;
    if (k.compare(k.size() - weightSuffix.size(), weightSuffix.size(), weightSuffix) != 0) continue;
    const size_t dot = k.find('.', creatorPrefix.size());
    if (dot == std::string::npos || dot == creatorPrefix.size()) continue;
    bool allDigits = true;
    for (size_t p = creatorPrefix.size(); p < dot; ++p) {
      if (k[p] < '0' || k[p] > '9') { allDigits = false; break; }
    }
    if (!allDigits) continue;
    const int idx = std::stoi(k.substr(creatorPrefix.size(), dot - creatorPrefix.size()));
    const std::string sub = k.substr(dot + 1, k.size() - dot - 1 - weightSuffix.size());
    creators.push_back({idx, sub, k, lenW(k)});
  }
  std::sort(creators.begin(), creators.end(), [](const DecCreator& a, const DecCreator& b) {
    return a.idx != b.idx ? a.idx < b.idx : a.key < b.key;
  });

  if (d.caCreator < -1 || d.latCreator < -1 || d.ttCreator < -2 || d.seqCreator < -2) {
    fprintf(stderr, "rfd4p: invalid decoder creator slot metadata (ca=%d lat=%d tt=%d seq=%d)\n",
            d.caCreator, d.latCreator, d.ttCreator, d.seqCreator);
    lfExit(1);
  }
  if (d.caOff < -1 || d.latOff < -1 || d.ttOff < -1 || d.seqOff < -1) {
    fprintf(stderr, "rfd4p: invalid decoder feature offset metadata (ca=%d lat=%d tt=%d seq=%d)\n",
            d.caOff, d.latOff, d.ttOff, d.seqOff);
    lfExit(1);
  }

  const DecCreator* ttC = nullptr;
  const DecCreator* seqC = nullptr;
  const bool ttLocked = (d.ttCreator >= -1);
  const bool seqLocked = (d.seqCreator >= -1);
  if (d.ttCreator >= 0 && d.seqCreator >= 0 && d.ttCreator == d.seqCreator) {
    fprintf(stderr, "rfd4p: decoder decTtCreator and decSeqCreator cannot both reference slot %d\n", d.ttCreator);
    lfExit(1);
  }
  if (d.ttCreator >= 0) {
    for (const auto& c : creators) {
      if (c.idx == d.ttCreator) { ttC = &c; break; }
    }
    if (!ttC) {
      fprintf(stderr, "rfd4p: decoder token_type creator slot %d has no embedding weight\n", d.ttCreator);
      lfExit(1);
    }
    if (d.nTokenTypes <= 0 || ttC->len % (size_t)d.nTokenTypes != 0) {
      fprintf(stderr, "rfd4p: decoder token_type embedding length %zu not divisible by nTokenTypes=%d\n",
              ttC->len, d.nTokenTypes);
      lfExit(1);
    }
  }
  if (d.seqCreator >= 0) {
    for (const auto& c : creators) {
      if (c.idx == d.seqCreator) { seqC = &c; break; }
    }
    if (!seqC) {
      fprintf(stderr, "rfd4p: decoder seq creator slot %d has no embedding weight\n", d.seqCreator);
      lfExit(1);
    }
    if (d.nTypes <= 0 || seqC->len % (size_t)d.nTypes != 0) {
      fprintf(stderr, "rfd4p: decoder seq embedding length %zu not divisible by nTypes=%d\n",
              seqC->len, d.nTypes);
      lfExit(1);
    }
  }
  std::vector<std::pair<const DecCreator*, const DecCreator*>> roleCandidates;
  if (!ttLocked || !seqLocked) {
    // Assign explicitly named tables first, then infer remaining unlocked role(s) from unclaimed slots.
    std::vector<const DecCreator*> unnamed;
    for (const auto& c : creators) {
      if (&c == ttC || &c == seqC) continue;
      if (!ttLocked && !ttC && c.subkey.find("token_type") != std::string::npos) {
        ttC = &c;
      } else if (!seqLocked && !seqC &&
                 (c.subkey.find("residue") != std::string::npos || c.subkey.find("seq") != std::string::npos)) {
        seqC = &c;
      } else {
        unnamed.push_back(&c);
      }
    }
    auto fitsTt = [&](const DecCreator* c, int expectDim) -> bool {
      if (!c || d.nTokenTypes <= 0 || c->len % (size_t)d.nTokenTypes != 0) return false;
      const int w = (int)(c->len / (size_t)d.nTokenTypes);
      return w > 0 && (expectDim <= 0 || w == expectDim) && (d.ttDim <= 0 || w == d.ttDim);
    };
    auto fitsSeq = [&](const DecCreator* c, int expectDim) -> bool {
      if (!c || d.nTypes <= 0 || c->len % (size_t)d.nTypes != 0) return false;
      const int w = (int)(c->len / (size_t)d.nTypes);
      return w > 0 && (expectDim <= 0 || w == expectDim) && (d.seqDim <= 0 || w == d.seqDim);
    };
    if (unnamed.size() == 2 && !ttLocked && !seqLocked && !ttC && !seqC) {
      const DecCreator *a = unnamed[0], *b = unnamed[1];
      const bool ab = fitsTt(a, 0) && fitsSeq(b, 0) &&
                      (int)(a->len / (size_t)d.nTokenTypes) + (int)(b->len / (size_t)d.nTypes) == remDim;
      const bool ba = fitsSeq(a, 0) && fitsTt(b, 0) &&
                      (int)(a->len / (size_t)d.nTypes) + (int)(b->len / (size_t)d.nTokenTypes) == remDim;
      if (ab && ba) {
        // Defer disambiguation to the joint creator + offset solver below.
        roleCandidates.push_back({a, b});
        roleCandidates.push_back({b, a});
      } else if (ab) {
        roleCandidates.push_back({a, b});
      } else if (ba) {
        roleCandidates.push_back({b, a});
      } else {
        fprintf(stderr,
                "rfd4p: decoder input feature width mismatch: creator tables (slot %d len=%zu, slot %d len=%zu) "
                "do not match nTokenTypes=%d, nTypes=%d, and remaining linear_out width %d\n",
                a->idx, a->len, b->idx, b->len, d.nTokenTypes, d.nTypes, remDim);
        lfExit(1);
      }
    } else if (unnamed.size() == 1) {
      const DecCreator* c = unnamed[0];
      const int knownW = (ttC && d.nTokenTypes > 0 ? (int)(ttC->len / (size_t)d.nTokenTypes) : 0) +
                         (seqC && d.nTypes > 0 ? (int)(seqC->len / (size_t)d.nTypes) : 0);
      const int needW = remDim - knownW;
      const bool canTt = !ttLocked && !ttC && fitsTt(c, needW);
      const bool canSeq = !seqLocked && !seqC && fitsSeq(c, needW);
      if (canTt && !canSeq) {
        ttC = c;
      } else if (canSeq && !canTt) {
        seqC = c;
      } else if (canTt && canSeq) {
        if (!tokenType && seq) seqC = c;
        else if (tokenType && !seq) ttC = c;
        else if (d.seqDim > 0 && d.seqDim == needW && d.ttDim != needW) seqC = c;
        else if (d.ttDim > 0 && d.ttDim == needW && d.seqDim != needW) ttC = c;
        else if (d.ttOff >= 0 && d.seqOff < 0) ttC = c;
        else if (d.seqOff >= 0 && d.ttOff < 0) seqC = c;
        else {
          fprintf(stderr,
                  "rfd4p: ambiguous decoder creator slot %d (len=%zu matches both nTokenTypes=%d and nTypes=%d "
                  "for width %d); supply decoder.feats_seq or meta/decTtCreator,meta/decSeqCreator\n",
                  c->idx, c->len, d.nTokenTypes, d.nTypes, needW);
          lfExit(1);
        }
      } else {
        fprintf(stderr,
                "rfd4p: decoder input feature width mismatch: creator slot %d (len=%zu) does not match "
                "nTokenTypes=%d or nTypes=%d for remaining linear_out width %d\n",
                c->idx, c->len, d.nTokenTypes, d.nTypes, needW);
        lfExit(1);
      }
      roleCandidates.push_back({ttC, seqC});
    } else if (!unnamed.empty()) {
      fprintf(stderr, "rfd4p: unsupported or unmatched decoder creator count (%zu unnamed tables)\n", unnamed.size());
      lfExit(1);
    } else {
      roleCandidates.push_back({ttC, seqC});
    }
  } else {
    roleCandidates.push_back({ttC, seqC});
  }

  struct LayoutSolution {
    enum Status { OK, CONFLICT, AMBIGUOUS, INVALID_EXPLICIT, DUP_SLOT, BAD_DIM } status = CONFLICT;
    const DecCreator* ttC = nullptr;
    const DecCreator* seqC = nullptr;
    int ttDim = 0, seqDim = 0, fdim = 0;
    int caOff = 0, latOff = 0, ttOff = 0, seqOff = 0;
    size_t matchCount = 0;
    std::string err;
  };
  auto solveLayout = [&](const DecCreator* candTt, const DecCreator* candSeq, bool forceSlotCheck) -> LayoutSolution {
    LayoutSolution sol;
    sol.ttC = candTt;
    sol.seqC = candSeq;
    char msg[512];
    if (candTt) {
      if (d.nTokenTypes <= 0 || candTt->len % (size_t)d.nTokenTypes != 0) {
        snprintf(msg, sizeof msg,
                 "rfd4p: decoder token_type embedding length %zu not divisible by nTokenTypes=%d\n",
                 candTt->len, d.nTokenTypes);
        sol.status = LayoutSolution::BAD_DIM;
        sol.err = msg;
        return sol;
      }
      sol.ttDim = (int)(candTt->len / (size_t)d.nTokenTypes);
      if (d.ttDim > 0 && d.ttDim != sol.ttDim) {
        snprintf(msg, sizeof msg, "rfd4p: decoder ttDim=%d disagrees with token_type embedding width %d\n",
                 d.ttDim, sol.ttDim);
        sol.status = LayoutSolution::BAD_DIM;
        sol.err = msg;
        return sol;
      }
    }
    if (candSeq) {
      if (d.nTypes <= 0 || candSeq->len % (size_t)d.nTypes != 0) {
        snprintf(msg, sizeof msg,
                 "rfd4p: decoder seq embedding length %zu not divisible by nTypes=%d\n",
                 candSeq->len, d.nTypes);
        sol.status = LayoutSolution::BAD_DIM;
        sol.err = msg;
        return sol;
      }
      sol.seqDim = (int)(candSeq->len / (size_t)d.nTypes);
      if (d.seqDim > 0 && d.seqDim != sol.seqDim) {
        snprintf(msg, sizeof msg, "rfd4p: decoder seqDim=%d disagrees with seq embedding width %d\n",
                 d.seqDim, sol.seqDim);
        sol.status = LayoutSolution::BAD_DIM;
        sol.err = msg;
        return sol;
      }
    }
    sol.fdim = 3 + d.latent + sol.ttDim + sol.seqDim;
    if (sol.fdim != weightInDim) {
      snprintf(msg, sizeof msg,
               "rfd4p: decoder input feature width mismatch (creators 3+%d+%d+%d=%d vs linear_out cols %d)\n",
               d.latent, sol.ttDim, sol.seqDim, sol.fdim, weightInDim);
      sol.status = LayoutSolution::BAD_DIM;
      sol.err = msg;
      return sol;
    }

    const int ttIdx = candTt ? candTt->idx : -1;
    const int seqIdx = candSeq ? candSeq->idx : -1;
    struct DecBlock {
      int kind;       // 0: ca, 1: lat, 2: tt, 3: seq
      int knownSlot;  // >=0 if fixed by feats_seq or creator key index, -1 if inferred
      int width;
      int off;        // >=0 if explicitly supplied via meta/dec*Off, -1 otherwise
    };
    std::vector<DecBlock> featBlocks;
    featBlocks.push_back({0, d.caCreator, 3, d.caOff});
    if (d.latent > 0) featBlocks.push_back({1, d.latCreator, d.latent, d.latOff});
    if (sol.ttDim > 0) featBlocks.push_back({2, ttIdx, sol.ttDim, d.ttOff});
    if (sol.seqDim > 0) featBlocks.push_back({3, seqIdx, sol.seqDim, d.seqOff});

    int maxKnownSlot = -1;
    for (size_t i = 0; i < featBlocks.size(); ++i) {
      if (featBlocks[i].knownSlot < 0) continue;
      maxKnownSlot = std::max(maxKnownSlot, featBlocks[i].knownSlot);
      for (size_t j = i + 1; j < featBlocks.size(); ++j) {
        if (featBlocks[j].knownSlot == featBlocks[i].knownSlot) {
          snprintf(msg, sizeof msg,
                   "rfd4p: duplicate decoder creator slot %d across feature blocks %d and %d\n",
                   featBlocks[i].knownSlot, featBlocks[i].kind, featBlocks[j].kind);
          sol.status = LayoutSolution::DUP_SLOT;
          sol.err = msg;
          return sol;
        }
      }
    }

    int explicitCount = 0;
    for (const auto& b : featBlocks) {
      if (b.off < -1) {
        snprintf(msg, sizeof msg,
                 "rfd4p: invalid decoder feature block %d offset %d (expected >= 0 or -1)\n",
                 b.kind, b.off);
        sol.status = LayoutSolution::INVALID_EXPLICIT;
        sol.err = msg;
        return sol;
      }
      if (b.off >= 0) ++explicitCount;
    }
    const int K = (int)featBlocks.size();
    if (explicitCount == 0) {
      auto nextFreeSlot = [&](int a, int b, int c) {
        for (int s = 0;; ++s) {
          if (s != a && s != b && s != c) return s;
        }
      };
      const int caSlot = d.caCreator >= 0 ? d.caCreator : nextFreeSlot(ttIdx, seqIdx, d.latCreator);
      const int latSlot = d.latCreator >= 0 ? d.latCreator : nextFreeSlot(caSlot, ttIdx, seqIdx);
      for (auto& b : featBlocks) {
        if (b.kind == 0) b.knownSlot = caSlot;
        else if (b.kind == 1) b.knownSlot = latSlot;
      }
      std::sort(featBlocks.begin(), featBlocks.end(), [](const DecBlock& a, const DecBlock& b) {
        return a.knownSlot != b.knownSlot ? a.knownSlot < b.knownSlot : a.kind < b.kind;
      });
      int cur = 0;
      for (auto& b : featBlocks) {
        b.off = cur;
        cur += b.width;
      }
      sol.status = LayoutSolution::OK;
      sol.matchCount = 1;
    } else {
      std::vector<std::pair<int, int>> used;
      for (const auto& b : featBlocks) {
        if (b.off < 0) continue;
        bool ok = (b.off >= 0 && b.off + b.width <= sol.fdim);
        if (ok) {
          for (const auto& [us, ue] : used) {
            if (b.off < ue && us < b.off + b.width) { ok = false; break; }
          }
        }
        if (!ok) {
          snprintf(msg, sizeof msg,
                   "rfd4p: decoder feature block %d explicit offset [%d, %d) out of range or overlapping (fdim=%d)\n",
                   b.kind, b.off, b.off + b.width, sol.fdim);
          sol.status = LayoutSolution::INVALID_EXPLICIT;
          sol.err = msg;
          return sol;
        }
        used.push_back({b.off, b.off + b.width});
      }
      if (explicitCount == K && !forceSlotCheck) {
        sol.status = LayoutSolution::OK;
        sol.matchCount = 1;
      } else {
        // Solve over all K! (<= 24) permutations enforcing explicit offsets AND known creator slot constraints:
        // - Dense slots (`maxKnownSlot < K`): exact bijection `knownSlot == p`.
        // - Sparse slots (`maxKnownSlot >= K`): exact integer-slot feasibility `p <= knownSlot` (forcing
        //   slot 0 -> position 0) and `knownSlot - prevSlot >= p - prevP` (enforcing strict slot order and
        //   exact gap capacity between known slots).
        std::vector<int> perm(K);
        for (int i = 0; i < K; ++i) perm[i] = i;
        const bool exactSlots = (maxKnownSlot < K);
        std::vector<std::vector<int>> matches;
        do {
          bool valid = true;
          int cur = 0;
          int prevP = -1, prevS = -1;
          for (int p = 0; p < K; ++p) {
            const DecBlock& b = featBlocks[(size_t)perm[p]];
            if (b.off >= 0 && b.off != cur) { valid = false; break; }
            if (b.knownSlot >= 0) {
              if (exactSlots) {
                if (b.knownSlot != p) { valid = false; break; }
              } else {
                if (b.knownSlot < p) { valid = false; break; }
                if (prevP >= 0 && (b.knownSlot - prevS) < (p - prevP)) { valid = false; break; }
              }
              prevP = p;
              prevS = b.knownSlot;
            }
            cur += b.width;
          }
          if (valid) matches.push_back(perm);
        } while (std::next_permutation(perm.begin(), perm.end()));

        sol.matchCount = matches.size();
        if (matches.empty()) {
          snprintf(msg, sizeof msg,
                   "rfd4p: partial decoder feature offsets conflict with creator slot order or feature widths (fdim=%d); "
                   "supply decoder.feats_seq or full meta/decCaOff,meta/decLatOff,meta/decTtOff,meta/decSeqOff\n",
                   sol.fdim);
          sol.status = LayoutSolution::CONFLICT;
          sol.err = msg;
          return sol;
        }
        if (matches.size() > 1) {
          snprintf(msg, sizeof msg,
                   "rfd4p: ambiguous partial decoder feature offsets (%zu valid layouts for fdim=%d); "
                   "supply decoder.feats_seq or explicit meta/decCaOff,meta/decLatOff,meta/decTtOff,meta/decSeqOff\n",
                   matches.size(), sol.fdim);
          sol.status = LayoutSolution::AMBIGUOUS;
          sol.err = msg;
          return sol;
        }
        int cur = 0;
        for (int p = 0; p < K; ++p) {
          DecBlock& b = featBlocks[(size_t)matches[0][p]];
          b.off = cur;
          cur += b.width;
        }
        sol.status = LayoutSolution::OK;
      }
    }
    sol.caOff = 0;
    sol.latOff = 3;
    sol.ttOff = 3 + d.latent;
    sol.seqOff = 3 + d.latent + sol.ttDim;
    for (const auto& b : featBlocks) {
      if (b.kind == 0) sol.caOff = b.off;
      else if (b.kind == 1) sol.latOff = b.off;
      else if (b.kind == 2) sol.ttOff = b.off;
      else if (b.kind == 3) sol.seqOff = b.off;
    }
    return sol;
  };

  LayoutSolution chosen;
  if (roleCandidates.size() == 1) {
    chosen = solveLayout(roleCandidates[0].first, roleCandidates[0].second, false);
    if (chosen.status != LayoutSolution::OK) {
      fprintf(stderr, "%s", chosen.err.c_str());
      lfExit(1);
    }
  } else {
    size_t totalMatches = 0;
    int okIdx = -1;
    std::vector<LayoutSolution> sols;
    sols.reserve(roleCandidates.size());
    for (size_t ci = 0; ci < roleCandidates.size(); ++ci) {
      sols.push_back(solveLayout(roleCandidates[ci].first, roleCandidates[ci].second, true));
      totalMatches += sols.back().matchCount;
      if (sols.back().status == LayoutSolution::OK) okIdx = (int)ci;
    }
    if (totalMatches == 1 && okIdx >= 0) {
      chosen = sols[(size_t)okIdx];
    } else if (totalMatches == 0) {
      for (const auto& s : sols) {
        if (s.status == LayoutSolution::INVALID_EXPLICIT || s.status == LayoutSolution::DUP_SLOT) {
          fprintf(stderr, "%s", s.err.c_str());
          lfExit(1);
        }
      }
      const DecCreator *a = roleCandidates[0].first, *b = roleCandidates[0].second;
      fprintf(stderr,
              "rfd4p: decoder feature offsets conflict with all candidate creator table assignments "
              "(slot %d len=%zu, slot %d len=%zu, fdim=%d)\n",
              a->idx, a->len, b->idx, b->len, weightInDim);
      lfExit(1);
    } else {
      const DecCreator *a = roleCandidates[0].first, *b = roleCandidates[0].second;
      fprintf(stderr,
              "rfd4p: ambiguous decoder creator tables (slot %d len=%zu, slot %d len=%zu both match "
              "nTokenTypes=%d and nTypes=%d for remaining linear_out width %d; %zu valid layouts); "
              "supply decoder.feats_seq or meta/decTtCreator,meta/decSeqCreator\n",
              a->idx, a->len, b->idx, b->len, d.nTokenTypes, d.nTypes, remDim, totalMatches);
      lfExit(1);
    }
  }
  ttC = chosen.ttC;
  seqC = chosen.seqC;
  const int ttDim = chosen.ttDim;
  const int seqDim = chosen.seqDim;
  const int fdim = chosen.fdim;
  const int caOff = chosen.caOff;
  const int latOff = chosen.latOff;
  const int ttOff = chosen.ttOff;
  const int seqOff = chosen.seqOff;
  float* feats = scratch<float>("rfd4p.dec.feats", n * (size_t)fdim);
  decoderFeatsK<<<(unsigned)n, 256, 0, STREAM>>>(
      caNm, z, tokenType, seq, ttC ? W(ttC->key) : nullptr,
      seqC ? W(seqC->key) : nullptr, attnMask, feats, d.n,
      caOff, latOff, d.latent, ttOff, ttDim, seqOff, seqDim,
      d.nTokenTypes, d.nTypes, fdim);
  emit("d/feats", feats, n * (size_t)fdim);

  float* s = scratch<float>("rfd4p.dec.s", n * D);
  linear<float, float>(feats, s, n, fdim, D, linOutName, true);
  addOptBias(s, dwn("init_repr_factory.linear_out.bias"), n, D);
  maskRowsK<<<blocks(n * D), 256, 0, STREAM>>>(s, attnMask, n, D);
  emit("d/sInit", s, n * D);

  // flash needs a bias pointer even where the model has none; one zeroed plane serves every layer.
  const int stride = (d.n + 7) / 8 * 8;
  const size_t biasFloats = (size_t)d.H * d.n * stride;
  void* zeroBias;
  if (F32_TF32 && flashGridHalfSupported(d.dimHead(), attnMask)) {
    zeroBias = scratch<half>("rfd4p.dec.bias16", biasFloats);
    CK(cudaMemsetAsync(zeroBias, 0, biasFloats * sizeof(half), STREAM));
  } else {
    zeroBias = scratch<float>("rfd4p.dec.bias", biasFloats);
    CK(cudaMemsetAsync(zeroBias, 0, biasFloats * sizeof(float), STREAM));
  }

  Dims puDims = zPair ? aePairUpdateDims("autoencoder.decoder", d) : Dims{};
  for (int i = 0; i < d.nlayers; ++i) {
    aeLayer("autoencoder.decoder", s, condAt(i, 0), condAt(i, 1), condAt(i, 2), condAt(i, 3), condAt(i, 4),
            condAt(i, 5), attnMask, (const float*)zeroBias, stride, d,
            "transformer_layers." + std::to_string(i), i == 0 ? tap : nullptr, zPair, pairMask);
    if (zPair && hasW(dwn("pair_update_layers." + std::to_string(i) + ".linear_x.weight"))) {
      pairReprUpdate<float>(s, zPair, attnMask, pairMask, puDims,
                            "autoencoder.decoder.pair_update_layers." + std::to_string(i), i);
    }
    emit(("d/s" + std::to_string(i)).c_str(), s, n * D);
  }

  // Three heads, each a LayerNorm (stock DecoderTransformer hardcodes nn.LayerNorm) and a projection.
  float* h = scratch<float>("rfd4p.dec.h", n * D);
  const std::pair<const char*, std::pair<float*, int>> heads[3] = {
      {"logit_linear", {logits, d.nTypes}}, {"struct_linear", {coors, 111}},
      {"atom_presence_linear", {presence, 37}}};
  for (const auto& [name, out] : heads) {
    normSingle(s, h, n, D, optW(dwn(std::string(name) + ".0.weight")),
               optW(dwn(std::string(name) + ".0.bias")), 1);
    linear<float, float>(h, out.first, n, D, out.second, dwn(std::string(name) + ".1.weight"), true);
    addOptBias(out.first, dwn(std::string(name) + ".1.bias"), n, out.second);
  }
  emit("d/logits", logits, n * (size_t)d.nTypes);
  emit("d/coors", coors, n * 111);
  emit("d/presence", presence, n * 37);
}

}  // namespace rfd4p
