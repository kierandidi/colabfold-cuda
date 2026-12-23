// The attention's pair bias on the tensor cores (--fast: z and the bias f16).
//
// `pairBiasK` (ops.cuh) norms a pair's row and takes `heads` dot products off registers - 12 heads x 384 channels of
// scalar multiply-adds a pair, with every weight loaded by every lane. It sat ~4x off its own bandwidth: the cost
// is the arithmetic, not the read of z. An RMSNorm is a scale a row, so
//
//   bias[h] = rsqrt(mean(z^2) + eps) * sum_c z_c (g_c B[h][c])
//
// which is a [pairs, C] x [C, heads] product of the RAW z against the norm's weight folded into the projection, and
// one scalar a pair. A warp takes 16 pairs: z is read straight from global memory in the m16n8k16 A-fragment layout
// (a lane's two rows, four f16 a step), the sum of squares comes off the same registers, and the heads (padded to a
// multiple of 8) are the n-tiles, their weights in shared memory in the B-fragment layout - which is the natural
// [head][channel] row-major one.
#pragma once
#include <map>

namespace rfd4p {
// g_c B[h][c] as f16 [NT * 8][C], zero rows past `heads`. Made once a name.
inline const half* pairBiasFolded(const std::string& normW, const std::string& biasW, int heads, int C) {
  static LF_TLS std::map<std::string, const half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, p] : cache) if (p) CK(cudaFree(const_cast<half*>(p)));
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(biasW);
  if (it != cache.end()) return it->second;
  const int rows = (heads + 7) / 8 * 8;
  std::vector<float> g(C), b((size_t)heads * C);
  CK(cudaMemcpy(g.data(), W(normW), C * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(b.data(), W(biasW), b.size() * sizeof(float), cudaMemcpyDeviceToHost));
  std::vector<half> q((size_t)rows * C, __float2half(0.f));
  for (int h = 0; h < heads; ++h)
    for (int c = 0; c < C; ++c) q[(size_t)h * C + c] = __float2half(g[c] * b[(size_t)h * C + c]);
  half* d;
  CK(cudaMalloc(&d, q.size() * sizeof(half)));
  CK(cudaMemcpy(d, q.data(), q.size() * sizeof(half), cudaMemcpyHostToDevice));
  return cache.emplace(biasW, d).first->second;
}

// SPLIT < HEADS: two layers' biases off one read of z - heads [0, SPLIT) into `bias`, the rest into `bias2`. The pair
// tensor changes every other layer only, so the layer after a pair update and the one after it read the same z.
template <int C, int HEADS, int SPLIT = HEADS>
__global__ void __launch_bounds__(256)
pairBiasMmaK(const __half* __restrict__ z, const __half* __restrict__ wb, const float* __restrict__ pairMask,
             __half* __restrict__ bias, int n, int stride, float scale, __half* __restrict__ bias2 = nullptr) {
  constexpr int NT = (HEADS + 7) / 8;
  __shared__ __half w[NT * 8][C];
  for (int i = threadIdx.x; i < NT * 8 * C / 2; i += blockDim.x)
    reinterpret_cast<uint32_t*>(&w[0][0])[i] = reinterpret_cast<const uint32_t*>(wb)[i];
  __syncthreads();
  const int lane = threadIdx.x & 31, r = lane >> 2, kq = (lane & 3) * 2;
  const size_t pairs = (size_t)n * n;
  const size_t p0 = ((size_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5)) * 16;
  if (p0 >= pairs) return;
  // (a row past the end reads the last pair's and writes nothing)
  const size_t pa = min(p0 + r, pairs - 1), pb = min(p0 + r + 8, pairs - 1);
  const uint32_t* za = reinterpret_cast<const uint32_t*>(z + pa * C + kq);
  const uint32_t* zb = reinterpret_cast<const uint32_t*>(z + pb * C + kq);
  float acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) { acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f; }
  float sa = 0.f, sb = 0.f;
  #pragma unroll
  for (int k = 0; k < C / 16; ++k) {
    uint32_t a[4] = {__ldg(za + k * 8), __ldg(zb + k * 8), __ldg(za + k * 8 + 4), __ldg(zb + k * 8 + 4)};
    {
      const float2 x0 = __half22float2(*reinterpret_cast<__half2*>(&a[0])), x1 = __half22float2(*reinterpret_cast<__half2*>(&a[2]));
      const float2 y0 = __half22float2(*reinterpret_cast<__half2*>(&a[1])), y1 = __half22float2(*reinterpret_cast<__half2*>(&a[3]));
      sa += x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
      sb += y0.x * y0.x + y0.y * y0.y + y1.x * y1.x + y1.y * y1.y;
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const uint32_t* wr = reinterpret_cast<const uint32_t*>(&w[t * 8 + r][k * 16 + kq]);
      mma16816(acc[t], a, wr[0], wr[4]);
    }
  }
  sa += __shfl_xor_sync(~0u, sa, 1); sa += __shfl_xor_sync(~0u, sa, 2);
  sb += __shfl_xor_sync(~0u, sb, 1); sb += __shfl_xor_sync(~0u, sb, 2);
  const float ia = rsqrtf(sa / (float)C + 1e-5f) * scale, ib = rsqrtf(sb / (float)C + 1e-5f) * scale;
  #pragma unroll
  for (int half_ = 0; half_ < 2; ++half_) {
    const size_t pair = p0 + r + half_ * 8;
    if (pair >= pairs) continue;
    const bool dead = pairMask && pairMask[pair] == 0.f;
    const int i = (int)(pair / n), j = (int)(pair % n);
    const float inv = half_ ? ib : ia;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int h = t * 8 + kq + e;
        if (h >= HEADS) continue;
        const float out = dead ? -1e4f : acc[t][half_ * 2 + e] * inv;
        __half* dst = h < SPLIT ? bias : bias2;
        dst[(size_t)(h < SPLIT ? h : h - SPLIT) * n * stride + (size_t)i * stride + j] = __float2half(fmaxf(out, -6e4f));
      }
    }
  }
}

// Two layers' folded weights, one after the other: [2 * heads padded to 8][C].
inline const half* pairBiasFolded2(const std::string& normW, const std::string& biasW, const std::string& normW2,
                                   const std::string& biasW2, int heads, int C) {
  static LF_TLS std::map<std::string, const half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, p] : cache) if (p) CK(cudaFree(const_cast<half*>(p)));
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(biasW + "|" + biasW2);
  if (it != cache.end()) return it->second;
  const int rows = (2 * heads + 7) / 8 * 8;
  std::vector<half> q((size_t)rows * C, __float2half(0.f));
  for (int l = 0; l < 2; ++l) {
    std::vector<float> g(C), b((size_t)heads * C);
    CK(cudaMemcpy(g.data(), W(l ? normW2 : normW), C * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), W(l ? biasW2 : biasW), b.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int h = 0; h < heads; ++h)
      for (int c = 0; c < C; ++c) q[(size_t)(l * heads + h) * C + c] = __float2half(g[c] * b[(size_t)h * C + c]);
  }
  half* d;
  CK(cudaMalloc(&d, q.size() * sizeof(half)));
  CK(cudaMemcpy(d, q.data(), q.size() * sizeof(half), cudaMemcpyHostToDevice));
  return cache.emplace(biasW + "|" + biasW2, d).first->second;
}
inline bool pairBiasMmaOk(int n, int heads, int C) {
  if (ccOf() < 80 || heads != 12 || (C != 384 && C != 256)) return false;
  return !(ccOf() >= 89 && (size_t)n * n >= 90000);      // (see pairBiasMma)
}
// This layer's bias and the next one's, off one read of z. True if it ran.
inline bool pairBiasMma2(const half* z, const std::string& normW, const std::string& biasW, const std::string& normW2,
                         const std::string& biasW2, const float* pairMask, half* bias, half* bias2, int n, int stride,
                         int heads, int C, float scale) {
  if (!pairBiasMmaOk(n, heads, C) || C != 384) return false;
  const half* wb = pairBiasFolded2(normW, biasW, normW2, biasW2, heads, C);
  const unsigned grid = (unsigned)(((size_t)n * n + 127) / 128);
  pairBiasMmaK<384, 24, 12><<<grid, 256, 0, STREAM>>>(z, wb, pairMask, bias, n, stride, scale, bias2);
  if (stride > n) {
    biasPadK<half><<<blocks((size_t)heads * n * (stride - n)), 256, 0, STREAM>>>(bias, n, stride, heads);
    biasPadK<half><<<blocks((size_t)heads * n * (stride - n)), 256, 0, STREAM>>>(bias2, n, stride, heads);
  }
  return true;
}
// True if it ran (f16 tensor cores, a shape it is instantiated for); else the caller keeps `pairBias`.
inline bool pairBiasMma(const half* z, const std::string& normW, const std::string& biasW, const float* pairMask,
                        half* bias, int n, int stride, int heads, int C, float scale) {
  // 🔴 A HAND KERNEL'S WIN IS ONE CARD'S, AND THIS ONE'S INVERTS WITH LENGTH ON BLACKWELL. A 60-step generation with it
  // against without: an A100 1.46 -> 1.43 s at 128 tokens, 3.93 -> 3.83 at 256, 13.87 -> 13.50 at 512 - a win at
  // every length; an RTX PRO 6000 2.08 -> 2.00 at 256, then 5.42 -> 5.48 at 384, 9.50 -> 9.78 at 512 and
  // 14.71 -> 15.18 at 640. So an FP8-generation card (compute capability 8.9 on - the L4 unmeasured, and given the
  // Blackwell's rule) takes it below 90,000 pairs only. More 16-pair tiles a block (4, 16) changed nothing on either.
  if (ccOf() < 80 || heads != 12 || (C != 384 && C != 256)) return false;
  if (ccOf() >= 89 && (size_t)n * n >= 90000) return false;
  const half* wb = pairBiasFolded(normW, biasW, heads, C);
  const size_t pairs = (size_t)n * n;
  const unsigned grid = (unsigned)((pairs + 127) / 128);      // 8 warps x 16 pairs a block
  if (C == 384) pairBiasMmaK<384, 12><<<grid, 256, 0, STREAM>>>(z, wb, pairMask, bias, n, stride, scale);
  else pairBiasMmaK<256, 12><<<grid, 256, 0, STREAM>>>(z, wb, pairMask, bias, n, stride, scale);
  if (stride > n) biasPadK<half><<<blocks((size_t)heads * n * (stride - n)), 256, 0, STREAM>>>(bias, n, stride, heads);
  return true;
}
}  // namespace rfd4p
