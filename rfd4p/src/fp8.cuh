// The pair transition on the FP8 tensor cores (a card with FP8 tensor instructions, --fast): up, ReLU, down and the
// residual as two cuBLASLt calls where the f16 path was two GEMMs and two passes over [pairs, 768] and [pairs, 384].
//
//   h8 = e4m3( 16 relu(invS1 * norm8 W1q^T + b1) )     the bias and ReLU in the epilogue, h written once and e4m3
//   z  = z + invS2 / 16 * h8 W2q^T + b2                     accumulated in place (beta 1, C = D = z) where every pair is live
//
// norm8 is the pair transition's LayerNorm written e4m3 by whatever produced it (the second triangle's gated add, or
// layerNormIn on a short chain) - unscaled, as the triangle's FP8 operands are: a LayerNorm's output sits well inside
// e4m3's range. Each weight is held e4m3 [out][in] (the TN layout an FP8 GEMM takes) at a per-tensor scale 448 /
// max|W|, undone through alpha; h at H_SCALE. Where a pair is masked the residual cannot be accumulated blindly, so the
// down projection writes f16 and a masked add follows. An approximation; --no-fp8 keeps the f16 transition (with every
// other FP8 form: fp8Tensor()).
#pragma once
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <map>
#include <tuple>

namespace rfd4p {
using F8 = __nv_fp8_e4m3;

// Every pair live (the token mask all ones) - set once a design, read by the transition's in-place residual.
inline bool PAIRS_ALL_LIVE = false;

inline bool transitionFp8() {
  if (fp8Tensor()) return true;
  static const bool forced = [] {
    const char* e = getenv("LF_FORCE_RFD4P_FP8");
    return e && e[0] && strcmp(e, "0") != 0 && ccOf() >= 89;
  }();
  return forced && !proc().noFp8 && !proc().f32;
}     // (--no-fp8: off with every other FP8 form; LF_FORCE_RFD4P_FP8=1 enables testing on Hopper)

// D (m x n, column-major, ld m) = epi(alpha * A^T B + beta * C + bias); A k x m and B k x n e4m3 (ld k); C typed `ct`
// (ld m), a separate buffer from D unless their types agree. A plan a shape, cached.
inline void lt8(int m, int n, int k, float alpha, const F8* A, const F8* B, float beta, const void* C, cudaDataType ct,
                void* D, cudaDataType dt, cublasLtEpilogue_t epi, const void* bias, cudaDataType bt, float* amaxD = nullptr,
                float dScale = 1.f) {
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc, ld; cublasLtMatmulAlgo_t algo; size_t ws; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, int, int, int, int, int, bool, bool>, Plan> plans;
  static LF_TLS std::map<float, float*> scales;     // (a D scale lives on the device: one a value)
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, pl] : plans) {
        if (pl.op) cublasLtMatmulDescDestroy(pl.op);
        if (pl.la) cublasLtMatrixLayoutDestroy(pl.la);
        if (pl.lb) cublasLtMatrixLayoutDestroy(pl.lb);
        if (pl.lc) cublasLtMatrixLayoutDestroy(pl.lc);
        if (pl.ld) cublasLtMatrixLayoutDestroy(pl.ld);
      }
      plans.clear();
      for (auto& [k, sc] : scales) if (sc) CK(cudaFree(sc));
      scales.clear();
      if (lt) { cublasLtDestroy(lt); lt = nullptr; }
    });
    hooked = true;
  }
  if (!lt) CB(cublasLtCreate(&lt));
  float*& sc = scales[dScale];
  if (!sc) {
    CK(cudaMalloc(&sc, sizeof(float)));
    CK(cudaMemcpy(sc, &dScale, sizeof dScale, cudaMemcpyHostToDevice));
  }
  const bool hasBias = bias != nullptr;
  const auto key = std::make_tuple(m, n, k, (int)ct, (int)dt, (int)epi, hasBias ? (int)bt : 0, beta != 0.f, hasBias);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof epi));
    if (hasBias) CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof bt));
    CB(cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, k, m, k));
    CB(cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, k, n, k));
    CB(cublasLtMatrixLayoutCreate(&pl.lc, ct, m, n, m));
    CB(cublasLtMatrixLayoutCreate(&pl.ld, dt, m, n, m));
    cublasLtMatmulPreference_t pref;
    CB(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t res[4];
    int got = 0;
    for (size_t ws : {(size_t)0, (size_t)32 << 20}) {
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws));
      if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.ld, pref, 4, res, &got) == CUBLAS_STATUS_SUCCESS && got) {
        pl.algo = res[0].algo;
        pl.ws = res[0].workspaceSize;
        break;
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (!got) { fprintf(stderr, "rfd4p: no cuBLASLt FP8 algorithm for %d x %d x %d\n", m, n, k); lfExit(1); }
    it = plans.emplace(key, pl).first;
  }
  Plan& pl = it->second;
  if (hasBias) CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias));
  if (dt == CUDA_R_8F_E4M3) {
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &sc, sizeof sc));
    void* am = amaxD;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &am, sizeof am));
  }
  void* ws = pl.ws ? scratch<unsigned char>("rfd4p.lt8.ws", pl.ws) : nullptr;
  CB(cublasLtMatmul(lt, pl.op, &alpha, A, pl.la, B, pl.lb, &beta, C, pl.lc, D, pl.ld, &pl.algo, ws, pl.ws, STREAM));
}

// A weight [out][in] (f32 on the device) held e4m3 at 448 / max|W|; its bias as `T`. Made once a name.
struct W8 { const F8* w; float invS; };
inline W8 weight8(const std::string& name) {
  static LF_TLS std::map<std::string, W8> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) if (v.w) CK(cudaFree(const_cast<F8*>(v.w)));
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(name);
  if (it != cache.end()) return it->second;
  const size_t n = lenW(name);
  std::vector<float> h(n);
  CK(cudaMemcpy(h.data(), W(name), n * sizeof(float), cudaMemcpyDeviceToHost));
  float amax = 0.f;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(h[i]))
      lfFailJob("rfd4p: non-finite weight in " + name + " at index " + std::to_string(i));
    amax = std::max(amax, std::fabs(h[i]));
  }
  const float s = amax > 0.f ? 448.f / amax : 1.f;
  std::vector<F8> q(n);
  for (size_t i = 0; i < n; ++i) {
    const float scaled = std::max(-448.f, std::min(448.f, h[i] * s));
    q[i] = F8(scaled);
  }
  F8* d;
  CK(cudaMalloc(&d, n));
  CK(cudaMemcpy(d, q.data(), n, cudaMemcpyHostToDevice));
  return cache.emplace(name, W8{d, 1.f / s}).first->second;
}
template <class T>
inline const T* biasAs(const std::string& name) {
  if (name.empty() || !hasW(name)) return nullptr;
  static LF_TLS std::map<std::string, const T*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, p] : cache) if (p) CK(cudaFree(const_cast<T*>(p)));
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(name);
  if (it != cache.end()) return it->second;
  const size_t n = lenW(name);
  std::vector<float> h(n);
  CK(cudaMemcpy(h.data(), W(name), n * sizeof(float), cudaMemcpyDeviceToHost));
  std::vector<T> q(n);
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(h[i]))
      lfFailJob("rfd4p: non-finite bias in " + name + " at index " + std::to_string(i));
    q[i] = (T)h[i];
  }
  T* d;
  CK(cudaMalloc(&d, n * sizeof(T)));
  CK(cudaMemcpy(d, q.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  return cache.emplace(name, d).first->second;
}

// `z += o` on the live pairs, o f16 with its bias already added - the masked residual.
__global__ void maskedAddHK(const __half2* __restrict__ o, const float* __restrict__ pairMask, __half2* __restrict__ z,
                            size_t rows, int C2) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * (size_t)C2) return;
  if (pairMask && pairMask[i / C2] == 0.f) return;
  const float2 a = __half22float2(z[i]), b = __half22float2(o[i]);
  z[i] = __floats2half2_rn(a.x + b.x, a.y + b.y);
}

// h is stored at 16x: relu(...) of a normed row measured at most 5.6 over a 256-token generation (every layer, every
// step), so 16 keeps it clear of e4m3's subnormals (below 2^-6) with 5x headroom under 448. A power of two: exact.
constexpr float H_SCALE = 16.f;
// The whole transition, from norm8 [rows][P] e4m3 into z [rows][P] f16.
// (`w1`..`b2`: the four tensors' resolved names - the trunk's wn(); bias names may be absent)
inline void transitionFp8Run(const F8* norm8, half* z, const float* pairMask, size_t rows, int P, int hidden,
                             const std::string& tr, const std::string& w1n, const std::string& b1n,
                             const std::string& w2n, const std::string& b2n) {
  (void)tr;
  const W8 w1 = weight8(w1n), w2 = weight8(w2n);
  F8* h8 = scratch<F8>("rfd4p.pu.h8", rows * (size_t)hidden);
  half* cDummy = scratch<half>("rfd4p.pu.h8c", 8);     // (an e4m3 D's C must be its own buffer; beta 0 never reads it)
  const __nv_bfloat16* b1 = biasAs<__nv_bfloat16>(b1n);
  lt8(hidden, (int)rows, P, w1.invS, w1.w, norm8, 0.f, cDummy, CUDA_R_16BF, h8, CUDA_R_8F_E4M3,
      b1 ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_RELU, b1, CUDA_R_16BF, nullptr, H_SCALE);
  const half* b2 = biasAs<half>(b2n);
  const cublasLtEpilogue_t epi2 = b2 ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
  if (PAIRS_ALL_LIVE) {
    lt8(P, (int)rows, hidden, w2.invS / H_SCALE, w2.w, h8, 1.f, z, CUDA_R_16F, z, CUDA_R_16F, epi2, b2, CUDA_R_16F);
  } else {
    half* o = scratch<half>("rfd4p.pu.o16", rows * (size_t)P);
    lt8(P, (int)rows, hidden, w2.invS / H_SCALE, w2.w, h8, 0.f, o, CUDA_R_16F, o, CUDA_R_16F, epi2, b2, CUDA_R_16F);
    maskedAddHK<<<blocks(rows * (size_t)(P >> 1)), 256, 0, STREAM>>>((const __half2*)o, pairMask, (__half2*)z, rows, P >> 1);
  }
}
}  // namespace rfd4p
