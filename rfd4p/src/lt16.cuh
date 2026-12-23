// The f16 pair transition as two cuBLASLt calls, on every card under --fast: the up projection's bias and ReLU in
// the GEMM's epilogue, and - where every pair is live - the down projection accumulated straight into z with its
// bias (beta 1, C = D = z). The two passes it replaces (`biasRelu` over [pairs, hidden] and `biasAdd` over
// [pairs, P] f32) were 11% of a pair update at 256 tokens on an A100. Same arithmetic as the plain path: f16
// operands, f32 accumulation, one rounding to f16 where the plain path had the same one.
#pragma once
#include <cublasLt.h>
#include <map>
#include <tuple>

namespace rfd4p {
// D (m x n column-major, ld m, f16) = epi(A^T B + beta * D + bias): A k x m f16 (a weight [out][in]), B k x n f16.
inline void ltH(int m, int n, int k, const half* A, const half* B, float beta, half* D, cublasLtEpilogue_t epi,
                const half* bias) {
  struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, ld; cublasLtMatmulAlgo_t algo; size_t ws; };
  static LF_TLS cublasLtHandle_t lt = nullptr;
  static LF_TLS std::map<std::tuple<int, int, int, int, bool, bool>, Plan> plans;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, pl] : plans) {
        if (pl.op) cublasLtMatmulDescDestroy(pl.op);
        if (pl.la) cublasLtMatrixLayoutDestroy(pl.la);
        if (pl.lb) cublasLtMatrixLayoutDestroy(pl.lb);
        if (pl.ld) cublasLtMatrixLayoutDestroy(pl.ld);
      }
      plans.clear();
      if (lt) { cublasLtDestroy(lt); lt = nullptr; }
    });
    hooked = true;
  }
  if (!lt) CB(cublasLtCreate(&lt));
  const bool hasBias = bias != nullptr;
  const auto key = std::make_tuple(m, n, k, (int)epi, beta != 0.f, hasBias);
  auto it = plans.find(key);
  if (it == plans.end()) {
    Plan pl{};
    CB(cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
    CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof epi));
    if (bias) CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias));
    CB(cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_16F, k, m, k));
    CB(cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_16F, k, n, k));
    CB(cublasLtMatrixLayoutCreate(&pl.ld, CUDA_R_16F, m, n, m));
    cublasLtMatmulPreference_t pref;
    CB(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t res[1];
    int got = 0;
    for (size_t ws : {(size_t)0, (size_t)32 << 20}) {
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws));
      if (cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.ld, pl.ld, pref, 1, res, &got) == CUBLAS_STATUS_SUCCESS && got) {
        pl.algo = res[0].algo;
        pl.ws = res[0].workspaceSize;
        break;
      }
    }
    CB(cublasLtMatmulPreferenceDestroy(pref));
    if (!got) { fprintf(stderr, "rfd4p: no cuBLASLt f16 algorithm for %d x %d x %d, epilogue %d\n", m, n, k, (int)epi); lfExit(1); }
    it = plans.emplace(key, pl).first;
  }
  Plan& pl = it->second;
  if (bias) CB(cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias));
  void* ws = pl.ws ? scratch<unsigned char>("rfd4p.lth.ws", pl.ws) : nullptr;
  const float one = 1.f;
  CB(cublasLtMatmul(lt, pl.op, &one, A, pl.la, B, pl.lb, &beta, D, pl.ld, D, pl.ld, &pl.algo, ws, pl.ws, STREAM));
}

// ---------------------------------------------------------------- the triangle's output norm, folded (fallback)
//
// Fallback when triout.cuh declines (sm_75, cZ != 384, F8 below sm_89, no next output, unaligned ps, or low SMEM).
// The contraction leaves x channel-major [cH][pairs]; `layer_norm_out` and `linear_z` then wanted it row-major, so
// the long form paid a transpose over [pairs, cH], a LayerNorm over it and a GEMM. A LayerNorm is affine a row:
//
//   linear_z(LN(x))[p] = (sum_c x_c Wz[p][c] g_c  -  mean * sum_c Wz[p][c] g_c) / std  +  sum_c Wz[p][c] b_c
//
// so the GEMM reads the PLANES as they are (a transposed operand: [pairs x cH] column-major is the plane layout)
// against W' = Wz diag(g) / FOLD_SCALE, a statistics pass reads the planes once for (mean, 1/std) a pair, and the
// gated add - which reads the projection anyway - applies the two per-pair scalars and two per-channel vectors.
// The transpose and the norm (two passes writing [pairs, cH]) become one read. Exact algebra; the projection is
// rounded to f16 before the mean's term is subtracted instead of after, which is why this is --fast only.
constexpr float FOLD_SCALE = 16.f;      // (a power of two: |sum_c x_c W'| stays well inside f16 for an un-normed x)
struct FoldedZ { const half* w; const float* u; const float* v; };
inline FoldedZ foldedZ(const std::string& wz, const float* lnW, const float* lnB, const float* zBias, int P, int cH) {
  static LF_TLS std::map<std::string, FoldedZ> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, f] : cache) {
        if (f.w) CK(cudaFree(const_cast<half*>(f.w)));
        if (f.u) CK(cudaFree(const_cast<float*>(f.u)));
        if (f.v) CK(cudaFree(const_cast<float*>(f.v)));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(wz);
  if (it != cache.end()) return it->second;
  std::vector<float> w((size_t)P * cH), g(cH, 1.f), b(cH, 0.f), zb(P, 0.f);
  CK(cudaMemcpy(w.data(), W(wz), w.size() * sizeof(float), cudaMemcpyDeviceToHost));
  if (lnW) CK(cudaMemcpy(g.data(), lnW, cH * sizeof(float), cudaMemcpyDeviceToHost));
  if (lnB) CK(cudaMemcpy(b.data(), lnB, cH * sizeof(float), cudaMemcpyDeviceToHost));
  if (zBias) CK(cudaMemcpy(zb.data(), zBias, P * sizeof(float), cudaMemcpyDeviceToHost));
  std::vector<half> q((size_t)P * cH);
  std::vector<float> u(P), v(P);
  for (int p = 0; p < P; ++p) {
    double su = 0, sv = zb[p];
    for (int c = 0; c < cH; ++c) {
      const half h = __float2half(w[(size_t)p * cH + c] * g[c] / FOLD_SCALE);
      q[(size_t)p * cH + c] = h;
      su += (double)__half2float(h);          // (the rounded weight the GEMM multiplies by, so the mean cancels exactly)
      sv += (double)w[(size_t)p * cH + c] * b[c];
    }
    u[p] = (float)(su * FOLD_SCALE);
    v[p] = (float)sv;
  }
  half* dq; float* du; float* dv;
  CK(cudaMalloc(&dq, q.size() * sizeof(half)));
  CK(cudaMalloc(&du, P * sizeof(float)));
  CK(cudaMalloc(&dv, P * sizeof(float)));
  CK(cudaMemcpy(dq, q.data(), q.size() * sizeof(half), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(du, u.data(), P * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dv, v.data(), P * sizeof(float), cudaMemcpyHostToDevice));
  return cache.emplace(wz, FoldedZ{dq, du, dv}).first->second;
}
// (mean, 1 / sqrt(var + eps)) of each pair's cH channels, read channel-major: one thread a pair, so every load is
// coalesced across the block.
template <class T>
__global__ void planeStatsK(const T* __restrict__ x, float2* __restrict__ stats, size_t pairs, int C, size_t stride) {
  const size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pairs) return;
  float s = 0.f, ss = 0.f;
  #pragma unroll 8
  for (int c = 0; c < C; ++c) {
    const float v = (float)x[(size_t)c * stride + p];
    s += v;
    ss += v * v;
  }
  const float mean = s / (float)C;
  const float var = fmaxf(ss / (float)C - mean * mean, 0.f);
  stats[p] = make_float2(mean, rsqrtf(var + 1e-5f));
}
// `z += ((S a - mean u) / std + v) * sigmoid(gate)`, then the norm the next stage wants - gateAddThenLnK with the
// folded projection's fixup in front.
template <class TZ, class TO, int K>
__global__ void __launch_bounds__(256)
foldGateAddThenLnK(const half* __restrict__ a, const float2* __restrict__ stats, const float* __restrict__ u,
                   const float* __restrict__ v, const half* __restrict__ gate, const float* __restrict__ pairMask,
                   TZ* __restrict__ z, TO* __restrict__ out, const float* __restrict__ lnW,
                   const float* __restrict__ lnB, size_t rows, int C, float2* __restrict__ statsOut) {
  const size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows) return;
  const bool live = !pairMask || pairMask[row] != 0.f;
  const float2 st = stats[row];
  updateThenLn<TZ, TO, K>(z, out, lnW, lnB, row, C, live, [&](int c) {
    const float g = (float)gate[row * C + c];
    const float xp = (FOLD_SCALE * (float)a[row * C + c] - st.x * u[c]) * st.y + v[c];
    return xp * (1.f / (1.f + __expf(-g)));
  }, statsOut);
}
}  // namespace rfd4p
