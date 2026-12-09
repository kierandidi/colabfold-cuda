// The pair track's e4m3 kernels, shared by the ports that have one (af2/src/fp8pair.cu, af3/src/fp8pair.cu - each a
// translation unit of its own with its launchers; a kernel's code depends on the size of the unit it is compiled in,
// dev/af2.md): gridInK's form (the grid attention's LN + q/k/v/gate and the pair bias, k and v e4m3 for flash8),
// triIn256K's at 128 channels (the triangle multiplication's LN + a/b projection and gate + the gating linear, with
// AlphaFold 2's biases or without), and the pair transition (ReLU with biases, AlphaFold 2's; or SwiGLU, AF3's
// lineage's). The LayerNorm'd rows e4m3 at XN_SCALE as A fragments of m16n8k32 e4m3 MMAs, the weights e4m3 at a
// power-of-two scale and K-contiguous, f32 accumulators scaled back by alpha; the few device helpers copied in, nothing
// of the ports' headers. Measured on a Colab RTX PRO 6000 (dev/af2.md, dev/af3.md).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstddef>
#include <type_traits>
namespace f8k {
// (RectMap's fields, fused256.cuh: a rectangle of the pair's rows, read transposed under T, the a/b steps this launch makes)
struct Rect { int i0 = 0, J = 0, j0 = 0; size_t size = 0; bool T = false; int ab0 = 0, ab1 = -1; };
using F8 = __nv_fp8_e4m3;
constexpr float XN_SCALE = 16.f;      // (= f8m::XN_SCALE, fp8msa.cuh: the LayerNorm'd rows' e4m3 scale)
constexpr float LOG2E = 1.4426950408889634f;
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void cpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void cpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204
#define LF_P8_DEVICE 1
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
#define LF_P8_DEVICE 0
#endif
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float sigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
template <class PT> __device__ __forceinline__ float4 pairLd4(const float* p, size_t i) {
  if constexpr (std::is_same_v<PT, float>) return *reinterpret_cast<const float4*>(p + i);
  else {
    uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(p) + i);
    float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&w.x)), b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&w.y));
    return make_float4(a.x, a.y, b.x, b.y);
  }
}
__host__ __device__ inline int vtPerm64(int lk) {     // (a key's place in flash8's transposed V: flash.cuh's)
  int g = lk & 31;
  return (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
}
template <int C, int R, int WARPS, class PT, class RowOf>
__device__ __forceinline__ void ln8Rows(const float* __restrict__ x, RowOf rowOf, const float* __restrict__ scale,
                                        const float* __restrict__ offset, unsigned char* Xs, int warp, int lane) {
  static_assert(C == 128, "four channels a lane: one 32-bit word of e4m3");
  constexpr int K = C / 32, RPW = R / WARPS, B = RPW % 4 == 0 ? 4 : (RPW % 2 == 0 ? 2 : 1);
  float sc[K], of[K];
#pragma unroll
  for (int k = 0; k < K; ++k) { sc[k] = scale[lane + 32 * k]; of[k] = offset[lane + 32 * k]; }
  for (int base = 0; base < RPW; base += B) {
    PT w[B][K];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      size_t row = rowOf(warp + (base + b) * WARPS);
      const PT* xp = reinterpret_cast<const PT*>(x) + (row != SIZE_MAX ? row * C + lane : 0);
#pragma unroll
      for (int k = 0; k < K; ++k) w[b][k] = row != SIZE_MAX ? xp[32 * k] : PT(0.f);
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float v[K], s = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { v[k] = (float)w[b][k]; s += v[k]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / C;
      float q = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { const float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      const float inv = rsqrtf(q / C + 1e-5f);
      const int r = warp + (base + b) * WARPS;
      // the lane's channels lane + 32 k: four 8-bit stores (a lane's four channels are 32 apart - scalar, as the f16 form's)
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const int c = lane + 32 * k;
        const float y = ((v[k] - mean) * inv * sc[k] + of[k]) * XN_SCALE;
        Xs[r * C + ((((c >> 4) ^ r) & 7) << 4) + (c & 15)] = (unsigned char)__nv_cvt_float_to_fp8(y, __NV_SATFINITE, __NV_E4M3);
      }
    }
  }
}
__device__ __forceinline__ int swx8(int r, int c) { return r * 128 + ((((c >> 4) ^ r) & 7) << 4) + (c & 15); }   // (C 128 rows)
__device__ __forceinline__ uint32_t h2e4(uint32_t h) {    // two f16 (a half2 word) -> two e4m3 in the low 16 bits
  __half2_raw r; r.x = (unsigned short)(h & 0xFFFF); r.y = (unsigned short)(h >> 16);
  return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
}
// the triangle's gate t2 as f16 or e4m3 (fused256.cuh's T2: the output kernel decodes either)
template <class T2> __device__ __forceinline__ void t2St(T2* p, float x, float y) {
  if constexpr (sizeof(T2) == 1) *reinterpret_cast<unsigned short*>(p) = __nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3);
  else *reinterpret_cast<half2*>(p) = __floats2half2_rn(x, y);
}
template <class PT> __device__ __forceinline__ void pairSt4(float* p, size_t i, float4 v) {
  if constexpr (std::is_same_v<PT, float>) *reinterpret_cast<float4*>(p + i) = v;
  else {
    __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
    uint2 w; w.x = *reinterpret_cast<uint32_t*>(&a); w.y = *reinterpret_cast<uint32_t*>(&b);
    *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(p) + i) = w;
  }
}
// an e4m3 [N][C] weight's n-tile fragments for a k32 step: lanes 0-7 rows n0..7 at k lo, 8-15 the same rows at k hi,
// 16-23 rows n0+8..15 at k lo, 24-31 at k hi -> {b0, b1} of n-tile 0, {b0, b1} of n-tile 1
__device__ __forceinline__ void ldB8(uint32_t* fb, const unsigned char* Ws, int n0, int ks, int lane) {
  const int n = n0 + (lane & 7) + ((lane >> 4) << 3);
  ldsm4(fb, Ws + swx8(n, ks * 32 + ((lane >> 3) & 1) * 16));
}
__device__ __forceinline__ void ldA8(uint32_t* xa, const unsigned char* Xs, int r0, int ks, int lane) {
  ldsm4(xa, Xs + swx8(r0 + (lane & 15), ks * 32 + (lane >> 4) * 16));
}

template <int WARPS, class PT>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 8 ? 2 : 3) gridIn8K(const float* __restrict__ pair, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const F8* __restrict__ W8, float alpha, half* __restrict__ out, int n, size_t q0,
    size_t rows, bool tr, const F8* __restrict__ Wb8, float alphaB, half* __restrict__ bias, int heads, int stride, bool swap,
    const float* __restrict__ qb, uint8_t* __restrict__ kv8, uint8_t* __restrict__ vt8, size_t wlo, size_t whi) {
#if LF_P8_DEVICE
  constexpr int C = 128, NQ = 512, NC = 64, R = 16 * WARPS, NTH = 32 * WARPS, LDW = NC + 8, KS = C / 32;
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* Wst = smem;                                 // two stages of [NC n][C k] bytes
  unsigned char* Xs = smem + NC * C;                         // [R][C] bytes in the prologue
  half* YsBase = reinterpret_cast<half*>(smem + 2 * NC * C);   // [WARPS * 16][LDW] halves in the chunk loop
  unsigned char* Wbs = smem;                                 // [16 n][C k] bytes, the bias projection (after the chunks)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  constexpr int ITER = NC * (C / 16) / NTH;
  static_assert(NC * (C / 16) % NTH == 0, "whole stage loads");
  auto issue = [&](int j, int st) {
    unsigned char* w = Wst + st * NC * C;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      const int t = it * NTH + (int)threadIdx.x, nn = t / (C / 16), c = (t % (C / 16)) * 16;
      cpAsync16(w + swx8(nn, c), W8 + ((size_t)j * NC + nn) * C + c, true);
    }
    cpCommit();
  };
  issue(0, 0);
  uint32_t xa[KS][4];
  ln8Rows<C, R, WARPS, PT>(pair, [&](int r) {
      size_t q = row0 + r;
      if (q >= rows) return (size_t)SIZE_MAX;
      size_t Q = q0 + q;
      if (!tr) return Q;
      unsigned u = (unsigned)Q, a = u / (unsigned)n;
      return (size_t)(u - a * (unsigned)n) * n + a;
    }, lnScale, lnOffset, Xs, warp, lane);
  cpWait<0>();
  __syncthreads();
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldA8(xa[ks], Xs, warp * 16, ks, lane);
  __syncthreads();                     // every warp has its fragments: stage 1 and Ys take the rows' memory
  constexpr int chunks = NQ / NC;
  const size_t wRows = (whi < rows ? whi : rows) - wlo;
  auto loadWb = [&] {
    for (int t = threadIdx.x; t < 16 * (C / 16); t += NTH) {
      const int nn = t / (C / 16), c = (t % (C / 16)) * 16;
      cpAsync16(Wbs + swx8(nn, c), Wb8 + (size_t)nn * C + c, true);
    }
    cpCommit();
  };
  if (row0 >= wlo + wRows || row0 + R <= wlo) {       // a block of rows wholly outside the window: its bias alone
    if (!bias) return;
    loadWb();
    goto biasOnly;
  }
  {
  if (1 < chunks) issue(1, 1);
  const int r_base = lane / (NC / 8), c_out = (lane % (NC / 8)) * 8;
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    float2 qbv[NC / 8];
    if (qb && j * NC >= 3 * (NQ / 4)) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qb + j * NC + nt * 8 + tig * 2));
    }
    if (j > 0) {
      cpWait<0>();
      __syncthreads();
      if (j + 1 < chunks) issue(j + 1, st ^ 1);
      else if (bias) loadWb();
    }
    const unsigned char* w = Wst + st * NC * C;
    float acc[NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < NC / 16; ++n2) {
        uint32_t fb[4];
        ldB8(fb, w, n2 * 16, ks, lane);
        mma8f(acc[2 * n2], xa[ks], fb[0], fb[1]); mma8f(acc[2 * n2 + 1], xa[ks], fb[2], fb[3]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] *= alpha; acc[nt][1] *= alpha; acc[nt][2] *= alpha; acc[nt][3] *= alpha; }
    if (qb && j * NC >= 3 * (NQ / 4)) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] += qbv[nt].x; acc[nt][1] += qbv[nt].y; acc[nt][2] += qbv[nt].x; acc[nt][3] += qbv[nt].y; }
    }
    half* Ys = YsBase + warp * 16 * LDW;
    constexpr int WQ = NQ / 4;
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int c = nt * 8 + tig * 2;
      *reinterpret_cast<half2*>(Ys + g * LDW + c) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(Ys + (g + 8) * LDW + c) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
    const size_t tileRow0 = row0 + warp * 16;
    if (kv8 && j * NC >= WQ && j * NC < 3 * WQ) {        // k or v: e4m3, 8 bytes a lane
      const bool isV = j * NC >= 2 * WQ;
      uint8_t* dst = kv8 + (isV ? wRows * WQ : (size_t)0) + (j * NC) % WQ;
      auto e2 = [](uint32_t h) -> uint32_t {
        __half2_raw r; r.x = (unsigned short)(h & 0xFFFF); r.y = (unsigned short)(h >> 16);
        return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
      };
#pragma unroll
      for (int i = 0; i < 16 * (NC / 8) / 32; ++i) {
        const int r = i * (32 / (NC / 8)) + lane / (NC / 8), c = (lane % (NC / 8)) * 8;
        size_t row = tileRow0 + r;
        if (row < rows && row >= wlo && row - wlo < wRows) {
          row -= wlo;
          const uint4 h = *reinterpret_cast<const uint4*>(Ys + r * LDW + c);
          const uint2 v8 = make_uint2(e2(h.x) | e2(h.y) << 16, e2(h.z) | e2(h.w) << 16);
          if (isV && vt8) {
            const unsigned nk = ((unsigned)n + 63u) & ~63u, gr = (unsigned)row / (unsigned)n, pos = (unsigned)row - gr * (unsigned)n;
            uint8_t* col = vt8 + ((size_t)gr * WQ + (j * NC) % WQ + c) * nk + (pos & ~63u);
#pragma unroll
            for (int e = 0; e < 8; ++e)
              col[(size_t)e * nk + vtPerm64(pos & 63u)] = (uint8_t)((e < 4 ? v8.x >> (8 * e) : v8.y >> (8 * (e - 4))) & 0xFFu);
            if (pos == (unsigned)n - 1)
              for (unsigned lk = (pos & 63u) + 1; lk < 64 && (pos & ~63u) + lk < nk; ++lk)
#pragma unroll
                for (int e = 0; e < 8; ++e) col[(size_t)e * nk + vtPerm64(lk)] = 0;
          } else *reinterpret_cast<uint2*>(dst + row * WQ + c) = v8;
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16 * (NC / 8) / 32; ++i) {
        const int r = i * (32 / (NC / 8)) + r_base;
        const size_t row = tileRow0 + r;
        if (row < rows && row >= wlo && row - wlo < wRows)
          *reinterpret_cast<uint4*>(out + (row - wlo) * NQ + j * NC + c_out) = *reinterpret_cast<const uint4*>(Ys + r * LDW + c_out);
      }
    }
    __syncwarp();
  }
  }
  if (bias) {
  biasOnly:
    cpWait<0>();
    __syncthreads();
    float acc[2][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t fb[4];
      ldB8(fb, Wbs, 0, ks, lane);
      mma8f(acc[0], xa[ks], fb[0], fb[1]);
      if (heads > 8) mma8f(acc[1], xa[ks], fb[2], fb[3]);
    }
    if (swap == tr) {
      half* Ys = YsBase + warp * 16 * 20;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        if (nt == 1 && heads <= 8) break;
        const int h = nt * 8 + tig * 2;
        Ys[h * 20 + g] = __float2half(LOG2E * alphaB * acc[nt][0]);
        Ys[(h + 1) * 20 + g] = __float2half(LOG2E * alphaB * acc[nt][1]);
        Ys[h * 20 + g + 8] = __float2half(LOG2E * alphaB * acc[nt][2]);
        Ys[(h + 1) * 20 + g + 8] = __float2half(LOG2E * alphaB * acc[nt][3]);
      }
      __syncwarp();
      const int r = lane & 15;
      const size_t q = row0 + warp * 16 + r;
      if (q < rows) {
        const unsigned Q = (unsigned)(q0 + q), qa = Q / (unsigned)n, qbb = Q - qa * (unsigned)n;
        const size_t base = (size_t)qa * stride + qbb, hStep = (size_t)n * stride;
        for (int h = lane >> 4; h < heads; h += 2) bias[h * hStep + base] = Ys[h * 20 + r];
      }
    } else {
      const size_t r0 = row0 + warp * 16 + g;
#pragma unroll
      for (int half8 = 0; half8 < 2; ++half8) {
        const size_t q = r0 + half8 * 8;
        if (q >= rows) continue;
        const unsigned Q = (unsigned)(q0 + q), qa = Q / (unsigned)n, qbb = Q - qa * (unsigned)n;
        const unsigned a = tr ? qbb : qa, b = tr ? qa : qbb;
        const size_t i = swap ? b : a, jj = swap ? a : b;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = nt * 8 + tig * 2 + e;
            if (h < heads) bias[((size_t)h * n + i) * stride + jj] = __float2half(LOG2E * alphaB * acc[nt][half8 * 2 + e]);
          }
      }
    }
  }
#endif
}

template <class PT, class T2, bool BIAS = true>
__global__ void __launch_bounds__(128, 4) triIn8K(const float* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const F8* __restrict__ Wt8, float alpha,
    F8* __restrict__ a, F8* __restrict__ b, T2* __restrict__ t2, int n, int np, size_t cs,
    const float* __restrict__ bias, Rect rm) {
#if LF_P8_DEVICE
  constexpr int C = 128, WARPS = 4, MT = 2, NC = 16, CH = NC / 2, R = 16 * WARPS * MT, NTH = 32 * WARPS, KS = C / 32, LDT = R + 8;
  constexpr size_t STAGE = (size_t)2 * NC * C;        // two e4m3 tiles [16 n][C k]
  const unsigned pp = rm.J ? (unsigned)rm.size : (unsigned)np * (unsigned)np;
  if (rm.J) cs = rm.size;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)np;
  auto pairOf = [&](unsigned q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = q, iq = u / Jr, i = rm.i0 + iq, j = rm.j0 + (u - iq * Jr);
    if (rm.T) { unsigned x = i; i = j; j = x; }
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  auto t2Row = [&](unsigned q) -> size_t {
    if (!rm.T) return q;
    unsigned u = q, iq = u / Jr; return (size_t)(u - iq * Jr) * (pp / Jr) + iq;
  };
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* Xs = smem;                                        // [R][C] bytes in the prologue
  auto W0 = [&](int s) { return smem + s * STAGE; };
  auto W1 = [&](int s) { return W0(s) + NC * C; };
  F8* Ta = (F8*)(smem + 2 * STAGE);
  F8* Tb = Ta + CH * LDT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const unsigned row0 = blockIdx.x * R;
  const int abSteps = C / CH;
  const int ab0 = rm.ab0, nAb = (rm.ab1 < 0 ? abSteps : rm.ab1) - rm.ab0;
  const int steps = nAb + (t2 ? C / NC / 2 : 0);
  auto stepOf = [&](int i) { return i < nAb ? ab0 + i : abSteps + (i - nAb); };
  constexpr int ITER = NC * (C / 16) / NTH;
  static_assert(NC * (C / 16) % NTH == 0, "whole tile loads");
  // step j's two tiles: a/b step j -> the projection's tile j and the gate's tile j (2 C C halves on); gating step ->
  // the gating linear's tiles 2 (j - abSteps) and + 1 (4 C C halves on)
  auto issue = [&](int j, int st) {
    const size_t t0 = j < abSteps ? (size_t)j : (size_t)4 * C / NC + 2 * (j - abSteps);
    const size_t t1 = j < abSteps ? (size_t)2 * C / NC + j : t0 + 1;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      const int t = it * NTH + (int)threadIdx.x, nn = t / (C / 16), c = (t % (C / 16)) * 16;
      cpAsync16(W0(st) + swx8(nn, c), Wt8 + (t0 * NC + nn) * C + c, true);
      cpAsync16(W1(st) + swx8(nn, c), Wt8 + (t1 * NC + nn) * C + c, true);
    }
    cpCommit();
  };
  uint32_t xa[MT][KS][4];
  ln8Rows<C, R, WARPS, PT>(pair, [&](int r) { return pairOf(row0 + r); }, lnScale, lnOffset, Xs, warp, lane);
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldA8(xa[mt][ks], Xs, (warp * MT + mt) * 16, ks, lane);
  __syncthreads();                    // every warp has its fragments: the stages take the rows' memory
  issue(stepOf(0), 0);
  const int lrBase = warp * (16 * MT) + g;
  const int ch0 = (int)threadIdx.x / (R / 8), r8 = ((int)threadIdx.x % (R / 8)) * 8;
  float m0[MT], m1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
    const size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
    m0[mt] = pr0 != SIZE_MAX ? (mask ? mask[pr0] : 1.f) : 0.f; m1[mt] = pr1 != SIZE_MAX ? (mask ? mask[pr1] : 1.f) : 0.f;
  }
  for (int it = 0; it < steps; ++it) {
    const int j = stepOf(it), st = it & 1;
    const bool gating = j >= abSteps;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) issue(stepOf(it + 1), st ^ 1);
    const unsigned char *w0 = W0(st), *w1 = W1(st);
    float p[MT][NC / 8][4] = {}, q[MT][NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t f0[4], f1[4];
      ldB8(f0, w0, 0, ks, lane); ldB8(f1, w1, 0, ks, lane);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma8f(p[mt][0], xa[mt][ks], f0[0], f0[1]); mma8f(p[mt][1], xa[mt][ks], f0[2], f0[3]);
        mma8f(q[mt][0], xa[mt][ks], f1[0], f1[1]); mma8f(q[mt][1], xa[mt][ks], f1[2], f1[3]);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) { p[mt][nt][e] *= alpha; q[mt][nt][e] *= alpha; }
    if constexpr (BIAS) {        // (AlphaFold 2's biases: [4C, projection | gate][C, the gating linear's]; AF3's lineage has none)
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int col = gating ? 4 * C + 2 * (j - abSteps) * NC + nt * 8 + tig * 2 : j * NC + nt * 8 + tig * 2;
      const int qcol = gating ? col + NC : 2 * C + col;
      const float2 bp = __ldg(reinterpret_cast<const float2*>(bias + col));
      const float2 bq = __ldg(reinterpret_cast<const float2*>(bias + qcol));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        p[mt][nt][0] += bp.x; p[mt][nt][1] += bp.y; p[mt][nt][2] += bp.x; p[mt][nt][3] += bp.y;
        q[mt][nt][0] += bq.x; q[mt][nt][1] += bq.y; q[mt][nt][2] += bq.x; q[mt][nt][3] += bq.y;
      }
    }
    }
    if (gating) {
      const int c0 = 2 * (j - abSteps) * NC;
      if (!rm.T) {
        half* Ys = reinterpret_cast<half*>(smem + 2 * STAGE) + warp * 16 * 32;
        const int sw0 = (g >> 1) & 3;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const int c8p = (nt ^ sw0) * 8 + tig * 2, c8q = ((nt + 2) ^ sw0) * 8 + tig * 2;
            *reinterpret_cast<half2*>(Ys + g * 32 + c8p) = __floats2half2_rn(p[mt][nt][0], p[mt][nt][1]);
            *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8p) = __floats2half2_rn(p[mt][nt][2], p[mt][nt][3]);
            *reinterpret_cast<half2*>(Ys + g * 32 + c8q) = __floats2half2_rn(q[mt][nt][0], q[mt][nt][1]);
            *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8q) = __floats2half2_rn(q[mt][nt][2], q[mt][nt][3]);
          }
          __syncwarp();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int r = i * 8 + g, c = tig * 8, csw = (tig ^ sw0) * 8;
            const unsigned qa = row0 + (warp * MT + mt) * 16 + r;
            if (qa < pp) {
              const uint4 h = *reinterpret_cast<const uint4*>(Ys + r * 32 + csw);
              if constexpr (sizeof(T2) == 1)
                *reinterpret_cast<uint2*>(t2 + (size_t)qa * C + c0 + c) = make_uint2(h2e4(h.x) | h2e4(h.y) << 16, h2e4(h.z) | h2e4(h.w) << 16);
              else *reinterpret_cast<uint4*>(t2 + (size_t)qa * C + c0 + c) = h;
            }
          }
          __syncwarp();
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const int c = c0 + nt * 8 + tig * 2;
            const unsigned qa = row0 + lr0, qb = row0 + lr1;
            const size_t ra = t2Row(qa), rb = t2Row(qb);
            if (qa < pp) t2St(t2 + ra * C + c, p[mt][nt][0], p[mt][nt][1]);
            if (qb < pp) t2St(t2 + rb * C + c, p[mt][nt][2], p[mt][nt][3]);
            if (qa < pp) t2St(t2 + ra * C + c + NC, q[mt][nt][0], q[mt][nt][1]);
            if (qb < pp) t2St(t2 + rb * C + c + NC, q[mt][nt][2], q[mt][nt][3]);
          }
        }
      }
    } else {
      // column 2ch is a's channel ch, 2ch+1 b's: the thread's columns nt*8 + 2 tig are channel nt*4 + tig
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          const int ch = nt * 4 + tig;
          Ta[ch * LDT + lr0] = F8(p[mt][nt][0] * sigmH(q[mt][nt][0]) * m0[mt]);
          Tb[ch * LDT + lr0] = F8(p[mt][nt][1] * sigmH(q[mt][nt][1]) * m0[mt]);
          Ta[ch * LDT + lr1] = F8(p[mt][nt][2] * sigmH(q[mt][nt][2]) * m1[mt]);
          Tb[ch * LDT + lr1] = F8(p[mt][nt][3] * sigmH(q[mt][nt][3]) * m1[mt]);
        }
      }
      __syncthreads();
#pragma unroll
      for (int it_ = 0; it_ < (CH * (R / 8) + NTH - 1) / NTH; ++it_) {
        if ((CH * (R / 8)) % NTH != 0 && it_ * NTH + (int)threadIdx.x >= CH * (R / 8)) break;
        const int ch = ch0 + it_ * (NTH / (R / 8));
        const unsigned row = row0 + r8;
        if (row < cs) {
          const size_t at = (size_t)(j * CH + ch) * cs + row;
          if (a) *reinterpret_cast<uint2*>(a + at) = *reinterpret_cast<const uint2*>(Ta + ch * LDT + r8);
          if (b) *reinterpret_cast<uint2*>(b + at) = *reinterpret_cast<const uint2*>(Tb + ch * LDT + r8);
        }
      }
    }
  }
#endif
}

// The pair transition on e4m3 MMAs: x += ReLU(LN(x) W1 + b1) W2 + b2 at C 128 (fp8msa.cuh's transition8K, the MSA's at
// 256, re-laid for the pair: a pair of warps shares 16 rows and splits each 32-column chunk of the intermediate, then
// meets at a named barrier and each takes the whole chunk against its 64 columns of W2). The LayerNorm'd rows e4m3 at
// XN_SCALE (ln8Rows), W1 [I][C] and W2 [C][I] e4m3 and K-contiguous, the ReLU'd intermediate e4m3 at MID_SCALE in
// shared memory, f32 accumulators (32 a lane) scaled back before the biases; the residual through the shared memory
// 32 columns a pass. WM row tiles of 16 (2 WM warps).
constexpr float MID_SCALE = 8.f;      // (= f8m::MID_SCALE)
constexpr int PT8_NC = 32;
template <int WM, class PT, bool SWIGLU = false>
__global__ void __launch_bounds__(WM * 64, WM == 4 ? 2 : 1) pairTransition8K(float* __restrict__ xf, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const F8* __restrict__ W1t, const void* __restrict__ W2p, size_t rows, int I,
    const float* __restrict__ b1, const float* __restrict__ b2, float s1, float s2) {
#if LF_P8_DEVICE
  // SWIGLU (AF3's lineage): the HYBRID form - W1t [2 I][C] e4m3 (a's rows then b's), no biases, h = a sigmoid(a) b written
  // f16 and the second GEMM on f16 MMAs over W2 f16 as stored ([I][C], W2p, s2 1): the intermediate in e4m3 was the whole
  // of a 3x trunk deviation whatever its scale (dev/af3.md). Else (AlphaFold 2's) ReLU(a + b1) with b2, the intermediate
  // e4m3 at MID_SCALE and W2 e4m3 [C][I]
  constexpr int C = 128, NC = PT8_NC, WARPS = 2 * WM, NTH = 32 * WARPS, R = 16 * WM, KS = C / 32, NTO = C / 16;
  constexpr size_t HS = SWIGLU ? (size_t)2 * R * NC * 2 : (size_t)2 * R * NC;      // the intermediate's two buffers
  constexpr size_t XS = (size_t)R * C > HS ? (size_t)R * C : HS;
  constexpr int T1 = SWIGLU ? 2 : 1;
  constexpr size_t W2S = SWIGLU ? (size_t)NC * C * 2 : (size_t)C * NC;             // a chunk of W2: f16 [NC k][C n], or e4m3 [C n][NC k]
  constexpr size_t STAGE = (size_t)T1 * NC * C + W2S;
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* Xs = smem;                    // [R][C] bytes (swx8), then the intermediate [2][R][NC]
  unsigned char* stages = smem + XS;
  auto W1s = [&](int s) { return stages + s * STAGE; };              // [NC n][C k] (SWIGLU: a's tile then b's), swx8
  auto W2s = [&](int s) { return stages + s * STAGE + T1 * NC * C; };     // [C n][NC k], chunk ^ ((n >> 2) & 1)
  const F8* W2t = static_cast<const F8*>(W2p);
  const half* W2h = static_cast<const half*>(W2p);
  // (SWIGLU) W2's f16 chunk [NC k][C n]: 16-byte pieces XOR-swizzled by k's low three bits (fusedtransition.cuh's w2Sw);
  // the f16 intermediate [R][NC] halves, 64-byte rows, each piece ^ ((r >> 1) & 3)
  auto w2h = [](int k, int c) { return k * C + (c ^ ((k & 7) << 3)); };
  auto swHh = [](int r, int c) { return r * NC + ((((c >> 3) ^ (r >> 1)) & 3) << 3) + (c & 7); };
  auto swH = [](int r, int c) { return r * NC + ((((c >> 4) ^ (r >> 2)) & 1) << 4) + (c & 15); };
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int chunks = I / NC;
  constexpr int N1 = NC * (C / 16), N2 = C * (NC / 16);
  auto issue = [&](int j, int st) {
    unsigned char *a = W1s(st), *w2 = W2s(st);
    for (int t = (int)threadIdx.x; t < N1; t += NTH) {
      const int n = t / (C / 16), c = (t % (C / 16)) * 16;
      cpAsync16(a + swx8(n, c), W1t + ((size_t)j * NC + n) * C + c, true);
      if constexpr (SWIGLU) cpAsync16(a + NC * C + swx8(n, c), W1t + ((size_t)I + (size_t)j * NC + n) * C + c, true);
    }
    if constexpr (SWIGLU) {
      for (int t = (int)threadIdx.x; t < NC * (C / 8); t += NTH) {
        const int k = t / (C / 8), c = (t % (C / 8)) * 8;
        cpAsync16(reinterpret_cast<half*>(w2) + w2h(k, c), W2h + ((size_t)j * NC + k) * C + c, true);
      }
    } else {
      for (int t = (int)threadIdx.x; t < N2; t += NTH) {
        const int n = t / (NC / 16), c = (t % (NC / 16)) * 16;
        cpAsync16(w2 + swH(n, c), W2t + (size_t)n * I + (size_t)j * NC + c, true);
      }
    }
    cpCommit();
  };
  issue(0, 0);
  ln8Rows<C, R, WARPS, PT>(xf, [&](int r) { const size_t row = row0 + r; return row < rows ? row : SIZE_MAX; }, lnScale, lnOffset, Xs, warp, lane);
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldA8(xa[ks], Xs, wm * 16, ks, lane);
  float acc[NTO][4] = {};
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();                 // chunk j's weights landed; every warp done with chunk j - 1's stage and j - 2's intermediate
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
    const unsigned char *a = W1s(st), *w2 = W2s(st);
    unsigned char* Hs = Xs + st * R * NC;
    half* Hsh = reinterpret_cast<half*>(Xs) + st * R * NC;
    float ha[2][4] = {}, hb[2][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {            // this warp's 16 of the chunk's 32 columns
      uint32_t fb[4];
      ldB8(fb, a, wn * 16, ks, lane);
      mma8f(ha[0], xa[ks], fb[0], fb[1]); mma8f(ha[1], xa[ks], fb[2], fb[3]);
      if constexpr (SWIGLU) {
        ldB8(fb, a + NC * C, wn * 16, ks, lane);
        mma8f(hb[0], xa[ks], fb[0], fb[1]); mma8f(hb[1], xa[ks], fb[2], fb[3]);
      }
    }
    auto gate = [&](int nt, int e, float bb) {
      if constexpr (SWIGLU) { const float v = ha[nt][e] * s1; return v * sigmH(v) * (hb[nt][e] * s1); }
      else return fmaxf(ha[nt][e] * s1 + bb, 0.f) * MID_SCALE;
    };
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int c = wn * 16 + nt * 8 + tig * 2;
      const float bb0 = SWIGLU ? 0.f : b1[j * NC + c], bb1 = SWIGLU ? 0.f : b1[j * NC + c + 1];
      const float2 lo = make_float2(gate(nt, 0, bb0), gate(nt, 1, bb1));
      const float2 hi = make_float2(gate(nt, 2, bb0), gate(nt, 3, bb1));
      if constexpr (SWIGLU) {
        *reinterpret_cast<half2*>(Hsh + swHh(wm * 16 + g, c)) = __floats2half2_rn(lo.x, lo.y);
        *reinterpret_cast<half2*>(Hsh + swHh(wm * 16 + g + 8, c)) = __floats2half2_rn(hi.x, hi.y);
      } else {
        *reinterpret_cast<unsigned short*>(Hs + swH(wm * 16 + g, c)) = __nv_cvt_float2_to_fp8x2(lo, __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<unsigned short*>(Hs + swH(wm * 16 + g + 8, c)) = __nv_cvt_float2_to_fp8x2(hi, __NV_SATFINITE, __NV_E4M3);
      }
    }
    asm volatile("bar.sync %0, 64;" ::"r"(1 + wm) : "memory");     // the pair's two halves
    if constexpr (SWIGLU) {
      // the second GEMM on f16 MMAs: the chunk's 32 k as two k16 steps, this warp's 64 columns as 8 n-tiles
      const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
      const half* w2f = reinterpret_cast<const half*>(w2);
#pragma unroll
      for (int t = 0; t < NC / 16; ++t) {
        uint32_t pa[4];
        ldsm4(pa, Hsh + swHh(wm * 16 + (lane & 15), t * 16 + (lane >> 4) * 8));
#pragma unroll
        for (int et = 0; et < NTO; et += 2) {
          uint32_t vb[4];
          ldsm4t(vb, w2f + w2h(t * 16 + kl, (wn * NTO + et) * 8 + cl));
          mma16816(acc[et], pa, vb[0], vb[1]); mma16816(acc[et + 1], pa, vb[2], vb[3]);
        }
      }
    } else {
      uint32_t pa[4];
      ldsm4(pa, Hs + swH(wm * 16 + (lane & 15), (lane >> 4) * 16));
#pragma unroll
      for (int et = 0; et < NTO; et += 2) {
        uint32_t vb[4];
        ldsm4(vb, w2 + swH(wn * (C / 2) + et * 8 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) * 16));
        mma8f(acc[et], pa, vb[0], vb[1]); mma8f(acc[et + 1], pa, vb[2], vb[3]);
      }
    }
  }
  // the residual, 32 columns a pass through the shared memory (free once every warp is past its last chunk)
  __syncthreads();
  constexpr int CW = 32, LDY = CW + 4, IPR = CW / 4, RPI = 32 / IPR;
  float* Ys = reinterpret_cast<float*>(smem) + warp * 16 * LDY;
#pragma unroll
  for (int q = 0; q < (C / 2) / CW; ++q) {
#pragma unroll
    for (int e8 = 0; e8 < CW / 8; ++e8) {
      const int c = e8 * 8 + tig * 2;
      *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[q * (CW / 8) + e8][0], acc[q * (CW / 8) + e8][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[q * (CW / 8) + e8][2], acc[q * (CW / 8) + e8][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 16 / RPI; ++i) {
      const int rl = i * RPI + lane / IPR, cl = (lane % IPR) * 4, c = wn * (C / 2) + q * CW + cl;
      const size_t row = row0 + wm * 16 + rl;
      if (row >= rows) continue;
      const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl);
      float4 v = pairLd4<PT>(xf, row * C + c);
      if constexpr (SWIGLU) { v.x += a4.x * s2; v.y += a4.y * s2; v.z += a4.z * s2; v.w += a4.w * s2; }
      else { v.x += a4.x * s2 + b2[c]; v.y += a4.y * s2 + b2[c + 1]; v.z += a4.z * s2 + b2[c + 2]; v.w += a4.w * s2 + b2[c + 3]; }
      pairSt4<PT>(xf, row * C + c, v);
    }
    __syncwarp();
  }
#endif
}

}  // namespace f8k
