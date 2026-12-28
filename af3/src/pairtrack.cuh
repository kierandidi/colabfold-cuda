// The pair track - triangle multiplication, grid ("triangle") attention, transition -
// shared by the pairformer, the MSA stack and the template stack. Transcribed from
// cpu/af3/trunk/pairformer.js; generic in channels, heads and head width.
#pragma once
#include "q16bytes.h"
#include "sparsegrid80.h"
#if LF_O16_BYTES == 2
#include "o16bprobe.h"
#endif
#include "common.cuh"
#include "multigpu.cuh"
#include "liveunits.cuh"      // the wide models' hidden channels that add nothing
#include "gout_trans8h_ada.h"
#if LF_GOUT_TRANS8H_ADA && defined(LF_AF3_MAIN_TU)
namespace gout_trans8h_ada {
struct FuseState {
  bool want = false; size_t doneRows = 0;
  const float* lnScale = nullptr; const float* lnOffset = nullptr;
  const __nv_fp8_e4m3* W1t = nullptr; const half* W2h = nullptr;
  int I = 0; float s1 = 0.f; unsigned* pvOvf = nullptr;
};
inline LF_TLS FuseState FUSE;
}  // namespace gout_trans8h_ada
#endif

// a device's shared memory an SM, bytes
inline int maxSharedPerSm() {
  static const int b = [] { int d, v = 0; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor, d)); return v; }();
  return b;
}
// Where a pair update adds its residual: its own input (nullptr, every model) or, for chai-1's parallel
// block (trunk.cuh's parallelPairUpdates), the block's running sum - so an update reads the pair ENTERING the
// block and adds into another buffer, with no copy of it. Every residual add of the three updates below
// goes through into(); a kernel that adds in place without it would write the block's input.
inline LF_TLS float* RESIDUAL_INTO = nullptr;
inline float* into(float* x) { return RESIDUAL_INTO ? RESIDUAL_INTO : x; }
// ...and chai's ending-node attention adds its difference TRANSPOSED (AF3's at (j, i) is chai's at (i, j)), which
// is the column pass's own residual without its transpose
inline LF_TLS bool RESIDUAL_UNTRANSPOSED = false;

// ---------------------------------------------------------------- elementwise kernels
// LayerNorm over the last axis with AF3's fast variance E[x^2] - E[x]^2. One warp a row.
template <class TI, class TO, int C_CONST = 0>
__global__ void __launch_bounds__(256, C_CONST >= 384 ? 4 : 8)
layerNormK(const TI* in, TO* out, size_t rows, int C, const float* __restrict__ scale,
           const float* __restrict__ offset) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  if constexpr (C_CONST > 0) {
    constexpr int K = C_CONST / 32;
    const TI* x = in + row * C_CONST;
    TO* y = out + row * C_CONST;
    float xv[K], s = 0, ss = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) xv[k] = toF(x[lane + k * 32]);
#pragma unroll
    for (int k = 0; k < K; ++k) { s += xv[k]; ss += xv[k] * xv[k]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s / C_CONST, inv = rsqrtf(fmaxf(ss / C_CONST - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int c = lane + k * 32;
      xv[k] = (xv[k] - mean) * inv * __ldg(scale + c) + __ldg(offset + c);
    }
#pragma unroll
    for (int k = 0; k < K; ++k) y[lane + k * 32] = fromF<TO>(xv[k]);
    return;
  }
  const TI* x = in + row * C;
  TO* y = out + row * C;
  float s = 0, ss = 0;
  for (int c = lane; c < C; c += 32) { float v = toF(x[c]); s += v; ss += v * v; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
  for (int c = lane; c < C; c += 32)
    y[c] = fromF<TO>((toF(x[c]) - mean) * inv * __ldg(scale + c) + __ldg(offset + c));
}
template <class TI, class TO>
inline void launchLayerNorm(const TI* in, TO* out, size_t rows, int C, const float* scale, const float* offset) {
  unsigned nb = (unsigned)((rows + 7) / 8);
  switch (C) {
    case 64: layerNormK<TI, TO, 64><<<nb, 256, 0, STREAM>>>(in, out, rows, 64, scale, offset); return;
    case 128: layerNormK<TI, TO, 128><<<nb, 256, 0, STREAM>>>(in, out, rows, 128, scale, offset); return;
    case 192: layerNormK<TI, TO, 192><<<nb, 256, 0, STREAM>>>(in, out, rows, 192, scale, offset); return;   // (Mol-1 MSA width)
    case 256: layerNormK<TI, TO, 256><<<nb, 256, 0, STREAM>>>(in, out, rows, 256, scale, offset); return;
    case 320: layerNormK<TI, TO, 320><<<nb, 256, 0, STREAM>>>(in, out, rows, 320, scale, offset); return;   // (Mol-1's two widths)
    case 384: layerNormK<TI, TO, 384><<<nb, 256, 0, STREAM>>>(in, out, rows, 384, scale, offset); return;
    case 448: layerNormK<TI, TO, 448><<<nb, 256, 0, STREAM>>>(in, out, rows, 448, scale, offset); return;
    case 512: layerNormK<TI, TO, 512><<<nb, 256, 0, STREAM>>>(in, out, rows, 512, scale, offset); return;
    default: layerNormK<TI, TO, 0><<<nb, 256, 0, STREAM>>>(in, out, rows, C, scale, offset); return;
  }
}
template <class TI, class TO>
void layerNorm(const TI* in, TO* out, size_t rows, int C, const std::string& w) {
  launchLayerNorm<TI, TO>(in, out, rows, C, W(w + "Scale"), W(w + "Offset"));
}
template <class TI, class TO>
void layerNorm2(const TI* in, TO* out, size_t rows, int C, const std::string& scale,
                const std::string& offset) {
  launchLayerNorm<TI, TO>(in, out, rows, C, W(scale), W(offset));
}
template <class TI, class TO, int C_CONST = 0>
__global__ void __launch_bounds__(256, C_CONST >= 384 ? 4 : 8)
layerNormDualK(const TI* __restrict__ in, TO* __restrict__ out0, TO* __restrict__ out1, size_t rows, int C,
               const float* __restrict__ scale0, const float* __restrict__ offset0,
               const float* __restrict__ scale1, const float* __restrict__ offset1) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  if constexpr (C_CONST > 0) {
    constexpr int K = C_CONST / 32;
    const TI* x = in + row * C_CONST;
    TO* y0 = out0 + row * C_CONST;
    TO* y1 = out1 + row * C_CONST;
    float xv[K], s = 0, ss = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) xv[k] = toF(x[lane + k * 32]);
#pragma unroll
    for (int k = 0; k < K; ++k) { s += xv[k]; ss += xv[k] * xv[k]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s / C_CONST, inv = rsqrtf(fmaxf(ss / C_CONST - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int k = 0; k < K; ++k) {
      int c = lane + k * 32;
      float nrm = (xv[k] - mean) * inv;
      y0[c] = fromF<TO>(nrm * __ldg(scale0 + c) + __ldg(offset0 + c));
      y1[c] = fromF<TO>(nrm * __ldg(scale1 + c) + __ldg(offset1 + c));
    }
    return;
  }
  const TI* x = in + row * C;
  TO* y0 = out0 + row * C;
  TO* y1 = out1 + row * C;
  float s = 0, ss = 0;
  for (int c = lane; c < C; c += 32) { float v = toF(x[c]); s += v; ss += v * v; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
  for (int c = lane; c < C; c += 32) {
    float nrm = (toF(x[c]) - mean) * inv;
    y0[c] = fromF<TO>(nrm * __ldg(scale0 + c) + __ldg(offset0 + c));
    y1[c] = fromF<TO>(nrm * __ldg(scale1 + c) + __ldg(offset1 + c));
  }
}
template <class TI, class TO>
void layerNormDual2(const TI* in, TO* out0, TO* out1, size_t rows, int C,
                    const std::string& scale0, const std::string& offset0,
                    const std::string& scale1, const std::string& offset1) {
  unsigned nb = (unsigned)((rows + 7) / 8);
  const float *s0 = W(scale0), *o0 = W(offset0), *s1 = W(scale1), *o1 = W(offset1);
  if (C == 64) layerNormDualK<TI, TO, 64><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 64, s0, o0, s1, o1);
  else if (C == 128) layerNormDualK<TI, TO, 128><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 128, s0, o0, s1, o1);
  else if (C == 192) layerNormDualK<TI, TO, 192><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 192, s0, o0, s1, o1);
  else if (C == 384) layerNormDualK<TI, TO, 384><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, 384, s0, o0, s1, o1);
  else layerNormDualK<TI, TO, 0><<<nb, 256, 0, STREAM>>>(in, out0, out1, rows, C, s0, o0, s1, o1);
}
// gated = swish(a) * b (* u with `up`: boltz2's conditioned transition up-gate), a row of wide
// being [a | b] or [a | b | u], each I wide
// (E8: the 1,536-wide f16 form's e4m3 output - a template parameter: as a runtime test of `e8` it is paid by every launch)
template <class T, bool UP = false, int I_CONST = 0, bool E8 = false>
__global__ void __launch_bounds__(I_CONST == 512 ? 64 : (I_CONST == 256 || I_CONST == 1024) ? 128 : I_CONST == 1536 ? 192 : I_CONST == 3072 ? 384 : 256,
                                  (I_CONST == 256 || I_CONST == 512 || I_CONST == 1024) ? 16 : I_CONST == 1536 ? 10 : I_CONST == 3072 ? 5 : 8)
swigluK(const T* __restrict__ wide, T* __restrict__ gated, size_t rows, int I, int shift = 0, float e8 = 0.f) {
  const int II = I_CONST > 0 ? I_CONST : I, L = UP ? 3 * II : 2 * II;
  if constexpr (std::is_same_v<T, half>) {
    if constexpr (I_CONST == 256) {
      size_t r = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
      if (r >= rows) return;
      int i = ((int)threadIdx.x & 31) << 3;
      size_t t = r * 256 + i;
      uint4 a = __ldg((const uint4*)(wide + r * L + i)), b = __ldg((const uint4*)(wide + r * L + 256 + i)), o, u;
      if constexpr (UP) u = __ldg((const uint4*)(wide + r * L + 512 + i));
      const half2* a2 = (const half2*)&a; const half2* b2 = (const half2*)&b; half2* o2 = (half2*)&o;
      const half2* u2 = (const half2*)&u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 g = __half22float2(a2[k]), v = __half22float2(b2[k]);
        float x = g.x * sigmH(g.x) * v.x, y = g.y * sigmH(g.y) * v.y;
        if constexpr (UP) { float2 w = __half22float2(u2[k]); x *= w.x; y *= w.y; }
        o2[k] = __floats2half2_rn(x, y);
      }
      *(uint4*)(gated + t) = o;
      return;
    }
    if constexpr (I_CONST == 512 || I_CONST == 1024 || I_CONST == 1536 || I_CONST == 2048 || I_CONST == 3072) {
      size_t r = blockIdx.x;
      int i = (int)threadIdx.x << 3;
      size_t t = r * I_CONST + i;
      uint4 a = __ldg((const uint4*)(wide + r * L + i)), b = __ldg((const uint4*)(wide + r * L + I_CONST + i)), o, u;
      if constexpr (UP) u = __ldg((const uint4*)(wide + r * L + 2 * I_CONST + i));
      const half2* a2 = (const half2*)&a; const half2* b2 = (const half2*)&b; half2* o2 = (half2*)&o;
      const half2* u2 = (const half2*)&u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 g = __half22float2(a2[k]), v = __half22float2(b2[k]);
        float x = g.x * sigmH(g.x) * v.x, y = g.y * sigmH(g.y) * v.y;
        if constexpr (UP) { float2 w = __half22float2(u2[k]); x *= w.x; y *= w.y; }
        if constexpr (E8) { const __nv_fp8x2_e4m3 e(make_float2(x * e8, y * e8)); ((uint16_t*)&o)[k] = *reinterpret_cast<const uint16_t*>(&e); }
        else o2[k] = __floats2half2_rn(x, y);
      }
      // (e8: the gated activation e4m3 at that scale, a byte an element at the element's index - the FP8 down projection's operand)
      if constexpr (E8) *(uint2*)((uint8_t*)gated + t) = make_uint2(o.x, o.y);
      else *(uint4*)(gated + t) = o;
      return;
    }
    if (I_CONST || (I & 7) == 0) {      // eight halves (16 bytes) a thread
      size_t t8 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      size_t t = t8 << 3;
      if (t >= rows * (unsigned)II) return;
      size_t r; int i;
      if constexpr (I_CONST == -1) {
        r = t8 >> shift; i = (int)(t & (unsigned)(II - 1));
      } else if (t8 < (1ull << 32)) {
        unsigned u = (unsigned)t8, i8 = (unsigned)(I >> 3), ru;
        if ((i8 & (i8 - 1)) == 0) ru = u >> (__ffs(i8) - 1);
        else if (i8 == 384u) ru = u / 384u;
        else if (i8 == 192u) ru = u / 192u;
        else if (i8 == 96u) ru = u / 96u;
        else ru = u / i8;
        r = ru; i = (int)((u - ru * i8) << 3);
      } else { r = t / I; i = (int)(t % I); }
      uint4 a = __ldg((const uint4*)(wide + r * L + i)), b = __ldg((const uint4*)(wide + r * L + II + i)), o, u;
      if constexpr (UP) u = __ldg((const uint4*)(wide + r * L + 2 * II + i));
      const half2* a2 = (const half2*)&a; const half2* b2 = (const half2*)&b; half2* o2 = (half2*)&o;
      const half2* u2 = (const half2*)&u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 g = __half22float2(a2[k]), v = __half22float2(b2[k]);
        float x = g.x * sigmH(g.x) * v.x, y = g.y * sigmH(g.y) * v.y;
        if constexpr (UP) { float2 w = __half22float2(u2[k]); x *= w.x; y *= w.y; }
        o2[k] = __floats2half2_rn(x, y);
      }
      *(uint4*)(gated + t) = o;
      return;
    }
  }
  if constexpr (std::is_same_v<T, float>) {
    if (I_CONST == -1 || ((I & 3) == 0 && (((uintptr_t)wide | (uintptr_t)gated) & 15) == 0)) {
      size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      size_t t = t4 << 2;
      if (t >= rows * (size_t)II) return;
      size_t r; int i;
      if constexpr (I_CONST == -1) {
        r = t4 >> shift; i = (int)(t & (size_t)(II - 1));
      } else if (t4 < (1ull << 32)) {
        unsigned u = (unsigned)t4, i4 = (unsigned)(I >> 2), ru;
        if ((i4 & (i4 - 1)) == 0) ru = u >> (__ffs(i4) - 1);
        else if (i4 == 384u) ru = u / 384u;
        else if (i4 == 192u) ru = u / 192u;
        else if (i4 == 96u) ru = u / 96u;
        else ru = u / i4;
        r = ru; i = (int)((u - ru * i4) << 2);
      } else { r = t / (size_t)I; i = (int)(t % (size_t)I); }
      float4 a = __ldg(reinterpret_cast<const float4*>(wide + r * L + i));
      float4 b = __ldg(reinterpret_cast<const float4*>(wide + r * L + II + i));
      float4 o = make_float4(a.x * sigm(a.x) * b.x, a.y * sigm(a.y) * b.y, a.z * sigm(a.z) * b.z, a.w * sigm(a.w) * b.w);
      if constexpr (UP) {
        float4 u = __ldg(reinterpret_cast<const float4*>(wide + r * L + 2 * II + i));
        o.x *= u.x; o.y *= u.y; o.z *= u.z; o.w *= u.w;
      }
      *reinterpret_cast<float4*>(gated + t) = o;
      return;
    }
  }
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * I) return;
  size_t r; int i;
  if (t < (1ull << 32)) {
    unsigned u = (unsigned)t, iu = (unsigned)I, ru = u / iu;
    r = ru; i = (int)(u - ru * iu);
  } else { r = t / I; i = (int)(t % I); }
  float g = toF(wide[r * L + i]);
  float v = g * sigm(g) * toF(wide[r * L + I + i]);
  if constexpr (UP) v *= toF(wide[r * L + 2 * I + i]);
  gated[t] = fromF<T>(v);
}
// the launch: an eighth of the threads for the vector path
inline LF_TLS float SWIGLU_E8 = 0.f;      // (set around a call: the 1,536-wide f16 form writes e4m3 at this scale)
template <class T>
void swiglu(const T* wide, T* gated, size_t rows, int I, bool up = false) {
  size_t work = std::is_same_v<T, half> && (I & 7) == 0 ? rows * I / 8
              : (std::is_same_v<T, float> && (I & 3) == 0 && (((uintptr_t)wide | (uintptr_t)gated) & 15) == 0 ? rows * I / 4 : rows * I);
  unsigned bs = std::is_same_v<T, half> && work <= 108 * 128 ? 128u : 256u;
  auto launch = [&](auto upTag) {
    constexpr bool U = decltype(upTag)::value;
    if constexpr (std::is_same_v<T, half>) {
      if (I == 256 && rows > 0) { swigluK<T, U, 256><<<(unsigned)((rows + 3) / 4), 128, 0, STREAM>>>(wide, gated, rows, 256); return; }
      if (I == 512 && rows > 0) { swigluK<T, U, 512><<<(unsigned)rows, 64, 0, STREAM>>>(wide, gated, rows, 512); return; }
      if (I == 1024 && rows > 0) { swigluK<T, U, 1024><<<(unsigned)rows, 128, 0, STREAM>>>(wide, gated, rows, 1024); return; }
      if (I == 1536 && rows > 0) {
        if (SWIGLU_E8 > 0.f) swigluK<T, U, 1536, true><<<(unsigned)rows, 192, 0, STREAM>>>(wide, gated, rows, 1536, 0, SWIGLU_E8);
        else swigluK<T, U, 1536><<<(unsigned)rows, 192, 0, STREAM>>>(wide, gated, rows, 1536);
        return;
      }
      if (I == 2048 && rows > 0) { swigluK<T, U, 2048><<<(unsigned)rows, 256, 0, STREAM>>>(wide, gated, rows, 2048); return; }
      if (I == 3072 && rows > 0) { swigluK<T, U, 3072><<<(unsigned)rows, 384, 0, STREAM>>>(wide, gated, rows, 3072); return; }
      if (I >= 8 && (I & (I - 1)) == 0) {
        swigluK<T, U, -1><<<blocks(work, bs), bs, 0, STREAM>>>(wide, gated, rows, I, __builtin_ctz(I >> 3)); return;
      }
    } else if constexpr (std::is_same_v<T, float>) {
      if (I >= 4 && (I & (I - 1)) == 0 && (((uintptr_t)wide | (uintptr_t)gated) & 15) == 0) {
        swigluK<T, U, -1><<<blocks(work, bs), bs, 0, STREAM>>>(wide, gated, rows, I, __builtin_ctz(I >> 2)); return;
      }
    }
    swigluK<T, U, 0><<<blocks(work, bs), bs, 0, STREAM>>>(wide, gated, rows, I);
  };
  if (up) launch(std::true_type{});
  else launch(std::false_type{});
}
// a conditioned transition's first weight: transition1, or [transition1 | ffwAToB] where the
// bundle carries boltz2's up-gate (one GEMM for both)
inline std::string upGatedTransition1(const std::string& B, int C, int I, bool& up) {
  up = hasW(B + ".ffwAToB");
  if (!up) return B + ".ffwTransition1";
  return concatColumns(B + ".ffwTransition1|aToB~", C, {{B + ".ffwTransition1", 2 * I, false}, {B + ".ffwAToB", I, false}});
}

// ---------------------------------------------------------------- fused weights
// The triangle's projection and gate as one (C, 4C) matrix: [projection (2C) | gate (2C)].
// (H: the hidden width, the projection's 2H columns over two; C everywhere but Protenix v1's template stack, below)
inline std::string projectionGate(const std::string& pre, int C, int H) {
  return concatColumns(pre + ".projectionGate~", C, {{pre + ".projection", 2 * H, false}, {pre + ".gate", 2 * H, false}});
}
// q, k, v and the gate as one (C, 4W) matrix. The grid attention stores q, k and the gate
// (out, in) and v (in, out); `transposedQkg` says whether that holds.
inline std::string qkvgWeight(const std::string& pre, int C, int Wd, bool transposedQkg) {
  return concatColumns(pre + ".qkvg~", C, {{pre + ".qProjection", Wd, transposedQkg}, {pre + ".kProjection", Wd, transposedQkg},
                                          {pre + ".vProjection", Wd, false}, {pre + ".gatingQuery", Wd, transposedQkg}});
}

// From how many tokens the 128-channel triangle's product is written in e4m3 from the second pass on (Hopper, --fp8 --approx). WARP: 384.
#ifndef LF_PROD8_MIN
#define LF_PROD8_MIN 529      // (385: not scored alone; 529 is as before)
#endif
inline bool prod8Tokens(int n) { return n > 528 || n >= LF_PROD8_MIN; }
// Pass-0 frozen-scale E4M3 triangle product state (--approx only, AF3_TRI_PROD8: 0 off, 1 out TT8, 2 in TG, 3 both).
struct TriProdE8State {
  static constexpr int MAX_SITES = 256;
  float* dScales = nullptr;
  std::unordered_map<std::string, int> siteMap;
  int pass = 0;
  int mode = 3;
  bool enabled = false;
  void beginPass(int p, bool allow) {
    static const int env = 3;
    enabled = allow && env > 0 && lfmath::allowApprox();
    mode = env;
    pass = p;
    if (!enabled) return;
    if (pass == 0) {
      siteMap.clear();
      if (!dScales) {
        CK(keptMalloc(&dScales, MAX_SITES * sizeof(float)));
        static LF_TLS bool hooked = false;
        if (!hooked) {
          FORGET_HOOKS.push_back([this] {
            if (dScales) { CK(cudaFree(dScales)); dScales = nullptr; }
            siteMap.clear();
          });
          hooked = true;
        }
      }
      CK(cudaMemsetAsync(dScales, 0x7f, MAX_SITES * sizeof(float), STREAM));
    }
  }
  float* lookupOrAdd(const std::string& key, bool& useE8) {
    useE8 = false;
    if (!enabled || !dScales) return nullptr;
    if (pass == 0) {
      auto it = siteMap.find(key);
      if (it != siteMap.end()) return dScales + it->second;
      if ((int)siteMap.size() >= MAX_SITES) return nullptr;
      const int idx = (int)siteMap.size();
      siteMap.emplace(key, idx);
      return dScales + idx;
    }
    auto it = siteMap.find(key);
    if (it == siteMap.end()) return nullptr;
    useE8 = true;
    return dScales + it->second;
  }
  void end() { enabled = false; }
};
inline LF_TLS TriProdE8State TRI_PROD8;

// ---------------------------------------------------------------- triangle multiplication
// a, b from [rows][4C] = [projection | gate], the INTERLEAVED split (channel ch's halves
// are 2ch and 2ch+1), masked, written channel-major (c, pairs) through shared memory.
template <class T>
__global__ void __launch_bounds__(256, 6)
triGateK(const T* __restrict__ pg, const float* __restrict__ mask, T* __restrict__ a, T* __restrict__ b, size_t r0, size_t rows, int C,
         size_t pairs, int n, int np) {
  int tx = threadIdx.x, ty = threadIdx.y;
  size_t row0 = (size_t)blockIdx.x * 32;
  if constexpr (std::is_same_v<T, half>) {
    if (r0 == 0 && rows == (size_t)n * n && (C & 31) == 0 && (np & 1) == 0) {
      __shared__ half2 A01[32][33], B01[32][33];
      size_t q0 = (size_t)blockIdx.x * 64;
      int c0 = blockIdx.y * 32, c = c0 + tx;
      if (np == n && q0 + 64 <= pairs && !mask) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          int r2 = ty + m * 8;
          size_t l0 = q0 + 2 * r2;
          const half* p0 = pg + l0 * (4 * C) + c * 2;
          const half* p1 = p0 + 4 * C;
          float2 pv0 = __half22float2(*reinterpret_cast<const half2*>(p0));
          float2 gv0 = __half22float2(*reinterpret_cast<const half2*>(p0 + 2 * C));
          float2 pv1 = __half22float2(*reinterpret_cast<const half2*>(p1));
          float2 gv1 = __half22float2(*reinterpret_cast<const half2*>(p1 + 2 * C));
          A01[r2][tx] = __floats2half2_rn(pv0.x * sigm(gv0.x), pv1.x * sigm(gv1.x));
          B01[r2][tx] = __floats2half2_rn(pv0.y * sigm(gv0.y), pv1.y * sigm(gv1.y));
        }
      } else {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          int r2 = ty + m * 8;
          unsigned q = (unsigned)(q0 + 2 * r2), i = q / (unsigned)np, j = q - i * (unsigned)np;
          float a0 = 0.f, b0 = 0.f, a1 = 0.f, b1 = 0.f;
          if (i < (unsigned)n && j < (unsigned)n) {
            size_t l0 = (size_t)i * n + j;
            float m0 = mask ? mask[l0] : 1.f;
            const half* p0 = pg + l0 * (4 * C) + c * 2;
            float2 pv0 = __half22float2(*reinterpret_cast<const half2*>(p0));
            float2 gv0 = __half22float2(*reinterpret_cast<const half2*>(p0 + 2 * C));
            a0 = pv0.x * m0 * sigm(gv0.x);
            b0 = pv0.y * m0 * sigm(gv0.y);
            if (j + 1 < (unsigned)n) {
              float m1 = mask ? mask[l0 + 1] : 1.f;
              const half* p1 = p0 + 4 * C;
              float2 pv1 = __half22float2(*reinterpret_cast<const half2*>(p1));
              float2 gv1 = __half22float2(*reinterpret_cast<const half2*>(p1 + 2 * C));
              a1 = pv1.x * m1 * sigm(gv1.x);
              b1 = pv1.y * m1 * sigm(gv1.y);
            }
          }
          A01[r2][tx] = __floats2half2_rn(a0, a1);
          B01[r2][tx] = __floats2half2_rn(b0, b1);
        }
      }
      __syncthreads();
      size_t q = q0 + 2 * tx;
      if (q + 1 < pairs) {
        half* ap = a + (size_t)(c0 + ty) * pairs + q;
        half* bp = b + (size_t)(c0 + ty) * pairs + q;
        half2 a01[4], b01[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) { a01[m] = A01[tx][ty + m * 8]; b01[m] = B01[tx][ty + m * 8]; }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          size_t off = (size_t)(8 * m) * pairs;
          *reinterpret_cast<half2*>(ap + off) = a01[m];
          *reinterpret_cast<half2*>(bp + off) = b01[m];
        }
      }
      return;
    }
    if ((C & 63) == 0) {
      __shared__ half2 A01[32][33], B01[32][33];
      int c0 = blockIdx.y * 64, c = c0 + tx * 2;
      if (row0 + 32 <= rows && !mask) {
        uint2 pv[4], gv[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const half* p = pg + (row0 + ty + m * 8) * (4 * C) + c * 2;
          pv[m] = *reinterpret_cast<const uint2*>(p);
          gv[m] = *reinterpret_cast<const uint2*>(p + 2 * C);
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pv[m].x));
          float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pv[m].y));
          float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv[m].x));
          float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv[m].y));
          A01[ty + m * 8][tx] = __floats2half2_rn(p0.x * sigm(g0.x), p1.x * sigm(g1.x));
          B01[ty + m * 8][tx] = __floats2half2_rn(p0.y * sigm(g0.y), p1.y * sigm(g1.y));
        }
      } else {
#pragma unroll
        for (int ry = ty; ry < 32; ry += 8) {
          size_t local = row0 + ry;
          half2 a01 = __float2half2_rn(0.f), b01 = a01;
          if (local < rows) {
            float m = mask ? mask[r0 + local] : 1.f;
            const half* p = pg + local * 4 * C; const half* g = p + 2 * C;
            uint2 pv = *reinterpret_cast<const uint2*>(p + c * 2);
            uint2 gv = *reinterpret_cast<const uint2*>(g + c * 2);
            float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&pv.x));
            float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&pv.y));
            float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gv.x));
            float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gv.y));
            a01 = __floats2half2_rn(p0.x * m * sigm(g0.x), p1.x * m * sigm(g1.x));
            b01 = __floats2half2_rn(p0.y * m * sigm(g0.y), p1.y * m * sigm(g1.y));
          }
          A01[ry][tx] = a01; B01[ry][tx] = b01;
        }
      }
      __syncthreads();
      size_t local = row0 + tx;
      if (local < rows) {
        unsigned p = (unsigned)(r0 + local), i = p / (unsigned)n;
        size_t q = (size_t)i * np + (p - i * (unsigned)n);
        T* ap = a + (size_t)(c0 + ty * 2) * pairs + q;
        T* bp = b + (size_t)(c0 + ty * 2) * pairs + q;
        half2 a01[4], b01[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) { a01[m] = A01[tx][ty + m * 8]; b01[m] = B01[tx][ty + m * 8]; }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          size_t off = (size_t)(16 * m) * pairs;
          ap[off] = __low2half(a01[m]); ap[off + pairs] = __high2half(a01[m]);
          bp[off] = __low2half(b01[m]); bp[off + pairs] = __high2half(b01[m]);
        }
      }
      return;
    }
  } else {
    __shared__ float A[32][33], B[32][33];
    int c0 = blockIdx.y * 32, c = c0 + tx;
#pragma unroll
    for (int ry = ty; ry < 32; ry += 8) {
      size_t local = row0 + ry;
      float va = 0, vb = 0;
      if (local < rows && c < C) {
        float m = mask ? mask[r0 + local] : 1.f;
        const T* p = pg + local * 4 * C; const T* g = p + 2 * C;
        va = toF(p[c * 2]) * m * sigm(toF(g[c * 2]));
        vb = toF(p[c * 2 + 1]) * m * sigm(toF(g[c * 2 + 1]));
      }
      A[ry][tx] = va; B[ry][tx] = vb;
    }
    __syncthreads();
    size_t local = row0 + tx;
    if (local < rows) {
      unsigned p = (unsigned)(r0 + local), i = p / (unsigned)n;
      size_t q = (size_t)i * np + (p - i * (unsigned)n);     // the padded (np x np) position
#pragma unroll
      for (int cy = ty; cy < 32; cy += 8) {
        int ch = c0 + cy;
        if (ch < C) {
          a[(size_t)ch * pairs + q] = fromF<T>(A[tx][cy]);
          b[(size_t)ch * pairs + q] = fromF<T>(B[tx][cy]);
        }
      }
    }
  }
}
// center_norm over the channels of a (c, pairs) array -> row-major, 32 pairs a block.
template <class TO, int C_CONST = 0>
__global__ void __launch_bounds__(256, C_CONST <= 64 && C_CONST > 0 ? 6 : C_CONST <= 256 && C_CONST > 0 ? 4 : C_CONST == 384 || C_CONST == 320 ? 3 : 2)
centerNormK(const float* __restrict__ prod, TO* __restrict__ out, size_t r0, size_t rows, int C, size_t pairs,
            const float* __restrict__ scale, const float* __restrict__ offset, int n, int np) {
  extern __shared__ float T_[];
  __shared__ float ps[8][33], pss[8][33], mean[32], inv[32];
  const int CC = C_CONST > 0 ? C_CONST : C;
  size_t i0 = (size_t)blockIdx.x * 32; int tx = threadIdx.x, ty = threadIdx.y;
  size_t local = i0 + tx;
  unsigned p = (unsigned)(r0 + local), i = p / (unsigned)n;
  size_t at = (size_t)i * np + (p - i * (unsigned)n);
  float s = 0, ss = 0;
  if (local < rows) {
    const float* pr = prod + at + (size_t)ty * pairs;
    const size_t step = 8 * pairs;
    if constexpr (C_CONST > 0) {
#pragma unroll
      for (int k = 0; k < C_CONST / 8; ++k) {
        float v = pr[(size_t)k * step];
        T_[(ty + k * 8) * 33 + tx] = v;
        s += v; ss += v * v;
      }
    } else {
#pragma unroll 4
      for (int c = ty; c < CC; c += 8, pr += step) { float v = *pr; T_[c * 33 + tx] = v; s += v; ss += v * v; }
    }
  } else {
    if constexpr (C_CONST > 0) {
#pragma unroll
      for (int k = 0; k < C_CONST / 8; ++k) T_[(ty + k * 8) * 33 + tx] = 0.f;
    } else {
      for (int c = ty; c < CC; c += 8) T_[c * 33 + tx] = 0.f;
    }
  }
  if (CC >= 256) { ps[ty][tx] = s; pss[ty][tx] = ss; }
  __syncthreads();
  if (ty == 0) {
    float a = 0, b = 0;
    if (CC >= 256) {
#pragma unroll
      for (int k = 0; k < 8; ++k) { a += ps[k][tx]; b += pss[k][tx]; }
    } else {
#pragma unroll 8
      for (int c = 0; c < CC; ++c) { float v = T_[c * 33 + tx]; a += v; b += v * v; }
    }
    float m = a / CC; mean[tx] = m; inv[tx] = rsqrtf(b / CC - m * m + 1e-5f);
  }
  __syncthreads();
  float m0 = mean[ty], m1 = mean[ty + 8], m2 = mean[ty + 16], m3 = mean[ty + 24];
  float iv0 = inv[ty], iv1 = inv[ty + 8], iv2 = inv[ty + 16], iv3 = inv[ty + 24];
  if (i0 + 32 <= rows) {
    TO *o0 = out + (i0 + ty) * CC, *o1 = o0 + 8 * CC, *o2 = o0 + 16 * CC, *o3 = o0 + 24 * CC;
    if constexpr (C_CONST > 0) {
#pragma unroll
      for (int k = 0; k < C_CONST / 32; ++k) {
        int c = tx + k * 32;
        float sc = __ldg(scale + c), of = __ldg(offset + c);
        const float* tc = T_ + c * 33 + ty;
        o0[c] = fromF<TO>((tc[0] - m0) * iv0 * sc + of);
        o1[c] = fromF<TO>((tc[8] - m1) * iv1 * sc + of);
        o2[c] = fromF<TO>((tc[16] - m2) * iv2 * sc + of);
        o3[c] = fromF<TO>((tc[24] - m3) * iv3 * sc + of);
      }
      return;
    } else {
#pragma unroll 4
      for (int c = tx; c < CC; c += 32) {
        float sc = __ldg(scale + c), of = __ldg(offset + c);
        const float* tc = T_ + c * 33 + ty;
        o0[c] = fromF<TO>((tc[0] - m0) * iv0 * sc + of);
        o1[c] = fromF<TO>((tc[8] - m1) * iv1 * sc + of);
        o2[c] = fromF<TO>((tc[16] - m2) * iv2 * sc + of);
        o3[c] = fromF<TO>((tc[24] - m3) * iv3 * sc + of);
      }
      return;
    }
  }
  if constexpr (C_CONST > 0) {
#pragma unroll
    for (int k = 0; k < C_CONST / 32; ++k) {
      int c = tx + k * 32;
      float sc = __ldg(scale + c), of = __ldg(offset + c);
#pragma unroll
      for (int ry = ty; ry < 32; ry += 8) {
        size_t lr = i0 + ry;
        if (lr < rows) out[lr * C_CONST + c] = fromF<TO>((T_[c * 33 + ry] - mean[ry]) * inv[ry] * sc + of);
      }
    }
    return;
  } else {
#pragma unroll 4
    for (int c = tx; c < CC; c += 32) {
      float sc = __ldg(scale + c), of = __ldg(offset + c);
#pragma unroll
      for (int ry = ty; ry < 32; ry += 8) {
        size_t lr = i0 + ry;
        if (lr < rows) out[lr * CC + c] = fromF<TO>((T_[c * 33 + ry] - mean[ry]) * inv[ry] * sc + of);
      }
    }
  }
}
template <class TO>
inline void launchCenterNorm(const float* prod, TO* out, size_t r0, size_t rows, int C, size_t pairs,
                             const float* scale, const float* offset, int n, int np) {
  unsigned nb = (unsigned)((rows + 31) / 32);
  int smem = C * 33 * 4;
  auto run = [&](auto ctag) {
    constexpr int CC = decltype(ctag)::value;
    static LF_TLS int granted = 0;
    if (smem > granted) { smemAttr((centerNormK<TO, CC>), smem); granted = smem; }
    centerNormK<TO, CC><<<nb, dim3(32, 8), smem, STREAM>>>(prod, out, r0, rows, C, pairs, scale, offset, n, np);
  };
  switch (C) {
    case 64: run(std::integral_constant<int, 64>{}); return;
    case 128: run(std::integral_constant<int, 128>{}); return;
    case 256: run(std::integral_constant<int, 256>{}); return;
    case 320: run(std::integral_constant<int, 320>{}); return;
    case 384: run(std::integral_constant<int, 384>{}); return;
    case 448: run(std::integral_constant<int, 448>{}); return;
    case 512: run(std::integral_constant<int, 512>{}); return;
    default: run(std::integral_constant<int, 0>{}); return;
  }
}

// the same in two passes over prod (the statistics, then the normalised rows) when its C x 33 tile does not
// fit (IntelliFold-2's 512 channels on a T4: 67.5 KB)
template <class TO>
__global__ void centerNormStreamK(const float* prod, TO* out, size_t r0, size_t rows, int C, size_t pairs,
                                  const float* scale, const float* offset, int n, int np) {
  __shared__ float ps[8][33], pss[8][33], mean[32], inv[32];
  size_t i0 = (size_t)blockIdx.x * 32; int tx = threadIdx.x, ty = threadIdx.y;
  size_t local = i0 + tx;
  unsigned p = (unsigned)(r0 + local), i = p / (unsigned)n;
  size_t at = (size_t)i * np + (p - i * (unsigned)n);
  float s = 0, ss = 0;
  if (local < rows) for (int c = ty; c < C; c += 8) { float v = prod[(size_t)c * pairs + at]; s += v; ss += v * v; }
  ps[ty][tx] = s; pss[ty][tx] = ss;
  __syncthreads();
  if (ty == 0) {
    float a = 0, b = 0;
    for (int k = 0; k < 8; ++k) { a += ps[k][tx]; b += pss[k][tx]; }
    float m = a / C; mean[tx] = m; inv[tx] = rsqrtf(b / C - m * m + 1e-5f);
  }
  __syncthreads();
  for (int ry = ty; ry < 32; ry += 8) {
    size_t lr = i0 + ry; if (lr >= rows) continue;
    unsigned q = (unsigned)(r0 + lr), qi = q / (unsigned)n;
    size_t qa = (size_t)qi * np + (q - qi * (unsigned)n);
    for (int c = tx; c < C; c += 32)
      out[lr * C + c] = fromF<TO>((prod[(size_t)c * pairs + qa] - mean[ry]) * inv[ry] * scale[c] + offset[c]);
  }
}

inline LF_TLS bool TIGHT_STACK = false;          // the template stack on a trunk short of room (triangle, templateEmbedding)
constexpr size_t CHUNK = (size_t)64 << 20;   // elements in a chunk tensor
constexpr size_t NEVER_WHOLE = ~(size_t)0;     // (transition's rowsMost: always in chunks)
#include "fusedtriangle.cuh"
#include "fused256.cuh"
#include "../../ef2/src/trii8.cuh"
#include "triin80.cuh"
#include "triin128_i8.cuh"
template <class T, class PT = float>
__global__ void __launch_bounds__(256, 6)
gatedAddK(float* pair, const T* proj, const T* gate, size_t n) {
  if constexpr (std::is_same_v<T, half> && std::is_same_v<PT, P16>) {
    if ((n & 7) == 0) {
      size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      if (i >= (n >> 3)) return;
      uint4 p = reinterpret_cast<uint4*>(pair)[i], pr = reinterpret_cast<const uint4*>(proj)[i],
            gt = reinterpret_cast<const uint4*>(gate)[i];
      P162* pp = reinterpret_cast<P162*>(&p);
      const half2* pr2 = reinterpret_cast<const half2*>(&pr);
      const half2* gt2 = reinterpret_cast<const half2*>(&gt);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 x = p2f(pp[k]), a = __half22float2(pr2[k]), g = __half22float2(gt2[k]);
        pp[k] = f2p(x.x + a.x * sigm(g.x), x.y + a.y * sigm(g.y));
      }
      reinterpret_cast<uint4*>(pair)[i] = p;
      return;
    }
  } else if constexpr (std::is_same_v<T, half> && std::is_same_v<PT, float>) {
    if ((n & 3) == 0) {
      size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      if (i >= (n >> 2)) return;
      float4 p = reinterpret_cast<float4*>(pair)[i];
      uint2 pr = reinterpret_cast<const uint2*>(proj)[i], gt = reinterpret_cast<const uint2*>(gate)[i];
      float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&pr.x)), a1 = __half22float2(*reinterpret_cast<const half2*>(&pr.y));
      float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gt.x)), g1 = __half22float2(*reinterpret_cast<const half2*>(&gt.y));
      p.x += a0.x * sigm(g0.x); p.y += a0.y * sigm(g0.y); p.z += a1.x * sigm(g1.x); p.w += a1.y * sigm(g1.y);
      reinterpret_cast<float4*>(pair)[i] = p;
      return;
    }
  }
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) pairSt<PT>(pair, i, pairLd<PT>(pair, i) + toF(proj[i]) * sigm(toF(gate[i])));
}
// ---- the pair's rows in either element type (PAIR16): a row's address, a LayerNorm of rows, a product added in
inline float* pairRow(float* pair, size_t row, int C) {
  return PAIR16 ? reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(pair) + row * C) : pair + row * C;
}
inline const float* pairRow(const float* pair, size_t row, int C) { return pairRow(const_cast<float*>(pair), row, C); }
// pair16[r] += h[r] for rows of C halves (the bf16 pair's row-direction grid output, after its f16 GEMM)
__global__ void __launch_bounds__(256, 6)
addHalfToBf16K(P16* pair, const half* h, size_t n8) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  uint4 p = reinterpret_cast<uint4*>(pair)[i], a = reinterpret_cast<const uint4*>(h)[i];
  P162* pp = reinterpret_cast<P162*>(&p); const half2* aa = reinterpret_cast<const half2*>(&a);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 x = p2f(pp[k]), y = __half22float2(aa[k]);
    pp[k] = f2p(x.x + y.x, x.y + y.y);
  }
  reinterpret_cast<uint4*>(pair)[i] = p;
}
inline void rowOut16(const half* gathered, float* pair, size_t rows, int Wd, int C, const std::string& w, const char* via) {
  // (in chunks: a whole pass's product would be a pair-sized f16 tensor, the bytes the bf16 pair saves)
  size_t per = std::max<size_t>(1, std::min(rows, CHUNK / C));
  half* o = scratch<half>(via, per * C);
  for (size_t r0 = 0; r0 < rows; r0 += per) {
    size_t r = std::min(per, rows - r0);
    linear<half, half>(gathered + r0 * Wd, o, r, Wd, C, w);
    addHalfToBf16K<<<blocks(r * C / 8), 256, 0, STREAM>>>(reinterpret_cast<P16*>(pair) + r0 * C, o, r * C / 8);
  }
}
// LN of pair rows [r0, r0 + rows) into out (the pair f32 or, under PAIR16, bf16)
template <class TO>
inline void lnPairRows(const float* pair, size_t r0, TO* out, size_t rows, int C, const std::string& scale,
                       const std::string& offset) {
  WITH_PAIR_T(launchLayerNorm<PT, TO>(
    reinterpret_cast<const PT*>(pair) + r0 * C, out, rows, C, W(scale), W(offset)));
}
#ifndef LF_GRID_DIRECT
#define LF_GRID_DIRECT 1
#endif
// Fused transposed pair LayerNorm for streamNorm column gridAttention:
// out[(rl * n + j) * C + c] = LN(pair[(j * n + r0 + rl) * C + c]).
// Eliminates the gatherTransposedK pass and grid.act32 temp buffer (sm_75-safe).
template <class PT, class TO, int C_CONST = 0>
__global__ void __launch_bounds__(256, C_CONST >= 384 ? 4 : 8)
lnPairRowsTransposedK(const PT* __restrict__ pair, TO* __restrict__ out, int n, int C, size_t r0, size_t rows,
                      const float* __restrict__ scale, const float* __restrict__ offset) {
  const size_t idx = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const size_t total = rows * (size_t)n;
  if (idx >= total) return;
  const int lane = threadIdx.x & 31;
  size_t rl, j;
  if (total <= 0xffffffffull) {
    const unsigned u = (unsigned)idx, nu = (unsigned)n;
    rl = u / nu; j = u - rl * nu;
  } else {
    rl = idx / (size_t)n; j = idx - rl * (size_t)n;
  }
  const size_t srcRow = j * (size_t)n + (r0 + rl);
  if constexpr (C_CONST > 0) {
    constexpr int K = C_CONST / 32;
    const PT* x = pair + srcRow * C_CONST;
    TO* y = out + idx * C_CONST;
    constexpr int VEC = std::is_same_v<PT, float>
                          ? ((K % 4 == 0) ? 4 : (K % 2 == 0) ? 2 : 1)
                          : ((K % 8 == 0) ? 8 : (K % 4 == 0) ? 4 : (K % 2 == 0) ? 2 : 1);
    if constexpr (VEC >= 2) {
      constexpr int KK = K / VEC;
      using InVT = std::conditional_t<std::is_same_v<PT, float>,
                     std::conditional_t<VEC == 4, float4, float2>,
                     std::conditional_t<VEC == 8, uint4, std::conditional_t<VEC == 4, uint2, uint32_t>>>;
      float xv[K], s = 0.f, ss = 0.f;
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        const int ch = (lane + 32 * kk) * VEC;
        const InVT w = __ldg(reinterpret_cast<const InVT*>(x + ch));
        if constexpr (std::is_same_v<PT, float>) {
          const float* wf = reinterpret_cast<const float*>(&w);
#pragma unroll
          for (int e = 0; e < VEC; ++e) { const float v = wf[e]; xv[kk * VEC + e] = v; s += v; ss += v * v; }
        } else {
          const PT* wp = reinterpret_cast<const PT*>(&w);
#pragma unroll
          for (int e = 0; e < VEC / 2; ++e) {
            const float2 f = ld2f(wp + 2 * e);
            xv[kk * VEC + 2 * e] = f.x; xv[kk * VEC + 2 * e + 1] = f.y;
            s += f.x + f.y; ss += f.x * f.x + f.y * f.y;
          }
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      const float mean = s / C_CONST, inv = rsqrtf(fmaxf(ss / C_CONST - mean * mean, 0.f) + 1e-5f);
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        const int ch = (lane + 32 * kk) * VEC;
        if constexpr (std::is_same_v<TO, half>) {
          using OutVT = std::conditional_t<VEC == 8, uint4, std::conditional_t<VEC == 4, uint2, uint32_t>>;
          OutVT ov;
          half2* oh = reinterpret_cast<half2*>(&ov);
#pragma unroll
          for (int e = 0; e < VEC / 2; ++e) {
            const int idx0 = kk * VEC + 2 * e;
            const float a = (xv[idx0] - mean) * inv * __ldg(scale + ch + 2 * e) + __ldg(offset + ch + 2 * e);
            const float b = (xv[idx0 + 1] - mean) * inv * __ldg(scale + ch + 2 * e + 1) + __ldg(offset + ch + 2 * e + 1);
            oh[e] = __floats2half2_rn(a, b);
          }
          *reinterpret_cast<OutVT*>(y + ch) = ov;
        } else {
#pragma unroll
          for (int e = 0; e < VEC; ++e)
            y[ch + e] = fromF<TO>((xv[kk * VEC + e] - mean) * inv * __ldg(scale + ch + e) + __ldg(offset + ch + e));
        }
      }
      return;
    }
    float xv[K], s = 0.f, ss = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) xv[k] = toF(x[lane + k * 32]);
#pragma unroll
    for (int k = 0; k < K; ++k) { s += xv[k]; ss += xv[k] * xv[k]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    const float mean = s / C_CONST, inv = rsqrtf(fmaxf(ss / C_CONST - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const int c = lane + k * 32;
      xv[k] = (xv[k] - mean) * inv * __ldg(scale + c) + __ldg(offset + c);
    }
#pragma unroll
    for (int k = 0; k < K; ++k) y[lane + k * 32] = fromF<TO>(xv[k]);
    return;
  }
  const PT* x = pair + srcRow * C;
  TO* y = out + idx * C;
  float s = 0.f, ss = 0.f;
  for (int c = lane; c < C; c += 32) { const float v = toF(x[c]); s += v; ss += v * v; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  const float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
  for (int c = lane; c < C; c += 32)
    y[c] = fromF<TO>((toF(x[c]) - mean) * inv * __ldg(scale + c) + __ldg(offset + c));
}
template <class PT, class TO>
inline void launchLnPairRowsTransposed(const PT* pair, TO* out, int n, int C, size_t r0, size_t rows,
                                       const float* scale, const float* offset) {
  const unsigned nb = (unsigned)((rows * (size_t)n + 7) / 8);
  switch (C) {
    case 64:  lnPairRowsTransposedK<PT, TO, 64><<<nb, 256, 0, STREAM>>>(pair, out, n, 64, r0, rows, scale, offset); return;
    case 128: lnPairRowsTransposedK<PT, TO, 128><<<nb, 256, 0, STREAM>>>(pair, out, n, 128, r0, rows, scale, offset); return;
    case 192: lnPairRowsTransposedK<PT, TO, 192><<<nb, 256, 0, STREAM>>>(pair, out, n, 192, r0, rows, scale, offset); return;
    case 256: lnPairRowsTransposedK<PT, TO, 256><<<nb, 256, 0, STREAM>>>(pair, out, n, 256, r0, rows, scale, offset); return;
    case 320: lnPairRowsTransposedK<PT, TO, 320><<<nb, 256, 0, STREAM>>>(pair, out, n, 320, r0, rows, scale, offset); return;
    case 384: lnPairRowsTransposedK<PT, TO, 384><<<nb, 256, 0, STREAM>>>(pair, out, n, 384, r0, rows, scale, offset); return;
    case 448: lnPairRowsTransposedK<PT, TO, 448><<<nb, 256, 0, STREAM>>>(pair, out, n, 448, r0, rows, scale, offset); return;
    case 512: lnPairRowsTransposedK<PT, TO, 512><<<nb, 256, 0, STREAM>>>(pair, out, n, 512, r0, rows, scale, offset); return;
    default:  lnPairRowsTransposedK<PT, TO, 0><<<nb, 256, 0, STREAM>>>(pair, out, n, C, r0, rows, scale, offset); return;
  }
}
template <class TO>
inline void lnPairRowsTransposed(const float* pair, TO* out, int n, int C, size_t r0, size_t rows,
                                 const std::string& scale, const std::string& offset) {
  if (PAIR16)
    launchLnPairRowsTransposed<P16, TO>(reinterpret_cast<const P16*>(pair), out, n, C, r0, rows, W(scale), W(offset));
  else
    launchLnPairRowsTransposed<float, TO>(pair, out, n, C, r0, rows, W(scale), W(offset));
}
// pair rows [r0, r0 + rows) += X W: the GEMM's own beta into an f32 pair, an f16 product and an add into a bf16 one
// (via: that product's scratch, of X's OWN family - another family's may share X's slot)
template <class T>
inline void linearIntoPairRows(const T* X, float* pair, size_t r0, size_t rows, int in, int C, const std::string& w, const char* via = "grid.out16") {
  if constexpr (std::is_same_v<T, half>) if (PAIR16) { rowOut16(X, pairRow(pair, r0, C), rows, in, C, w, via); return; }
  needF32Pair("a precise-path product into the pair");
  linear<T, float>(X, pair + r0 * C, rows, in, C, w, false, 1.f);
}

// The 256-channel pair track's fused kernels (fused256.cuh, ESMFold2's): af3's at 128 channels hold
// a whole output tile or weight on the chip, which at 256 is past the registers and shared memory a block
// gets; these stream their weights in narrower steps, two blocks an SM. Below ~80 tokens their tiles leave
// the device idle (ESMFold2's measurement), and a T4's 64 KB fits none of them.
constexpr int FUSED_WIDE_MIN_TOKENS = 80;
namespace glu80 {     // (glu80.cuh, included below)
bool triWide(const float* pair, const float* mask, const float* scale, const float* offset, const half* Wp, const half* Wgate, const half* Wl,
             uint8_t* a8, uint8_t* b8, half* t2, int n, int np, size_t cs, int C, bool T);
}
// ...and at OpenDDE's 384 and IntelliFold-2's 512 too, now. They fit one block an SM there and once lost to the unfused
// path (262 tokens: trunk 2160 against 1925 ms, 3360 against 2821); re-measured 2026-10-07 on the kernels as they stand,
// each wins on its own - see dev/af3.md, "The wider pair tracks" (the unfused arm removed in 40aeaf6)
constexpr size_t wideUpFitsSmem(int C) {
  return C == 384 ? transitionUpSmem<384, 8, 16, 4>()
       : C == 512 ? transitionUpSmem<512, 8, 16, 8>() : transitionUpSmem<256, 8>();
}
inline bool wideFits(int C) {
  return (C == 256 || C == 384 || C == 512) && fitsSmem(wideUpFitsSmem(C));
}
// ...and the TRIANGLE's two at 128 channels, where the 128-channel fused kernels do not fit (a T4's 64 KB: the
// output kernel holds the whole 128 x 128 weight, 71 KB, where these stream it 16 columns a stage, ~35 KB)
// the input kernel's forms: 8 warps holding all their rows, else 16 warps norming their rows 32 at a time
// (TRIIN_ROUNDED: a T4 at 256 channels, where 8 warps' rows are 67.6 KB), else 4 warps. A row's
// arithmetic does not depend on the form, so all three are byte-identical.
// TRIIN_TWO_TILES (a form's tag, not a warp count): 4 warps of two 16-row tiles each - 8 warps' 128 rows, shared
// memory and grid, each weight fragment feeding two MMAs (the kernel is shared-memory bound: dev/ef2.md,
// 742 -> 714 ms of ESMFold2's 988-token fold). Where an SM holds two of its blocks, at 256 channels
constexpr int TRIIN_ROUNDED = 16, TRIIN_XROUNDS = 8, TRIIN_TWO_TILES = 2;
constexpr int triInWarpsOf(int form) { return form == TRIIN_TWO_TILES ? 4 : form; }
constexpr int triInRowsOf(int form) { return form == TRIIN_TWO_TILES ? 128 : 16 * form; }
constexpr size_t wideTriInSmemW(int C, int warps) {
  return warps == TRIIN_ROUNDED ? triIn256Smem<__nv_bfloat16>(C, warps, TRIIN_XROUNDS)
       : warps == TRIIN_TWO_TILES ? triIn256Smem<__nv_bfloat16>(C, 8) : triIn256Smem<__nv_bfloat16>(C, warps);
}
inline int wideTriInWarps(int C) {
  // (measured on a Colab T4: at 256 channels the rounded form is 1768 -> 1477 ms of protenix2's input kernel
  // against the 4-warp one; at 128, where 8 warps fit, 428 -> 420 against them - so only where 8 do not fit,
  // and an L4, unmeasured, keeps its 8)
  // (past 256 channels 8 warps' rows are one block an SM - ~100 KB at 384, 133 at 512 - and 4 are faster on an A100:
  // OpenDDE's trunk 1476 -> 1449 ms at 261 tokens, IntelliFold-2's 2323 -> 2301; level at 256)
  if (C > 256) return 4;
  if (fitsSmem(wideTriInSmemW(C, 8))) {
    int dev, perSm = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    if ((size_t)perSm >= 2 * (wideTriInSmemW(C, 8) + 1024)) return TRIIN_TWO_TILES;
    // one 8-warp block an SM (~100 KB at 256 channels: an RTX PRO 6000): the rounded form fits two - measured there
    // through ESMFold2's same kernel, 457 -> 428 ms at 988 tokens and 4490 -> 3882 at 2,964 (ef2/src/fused256.cuh)
    if (C == 256 && fitsSmem(wideTriInSmemW(C, TRIIN_ROUNDED))) return TRIIN_ROUNDED;
    // a T4 at 128 channels (one 8-warp block an SM): the rounded form's 16 warps, re-measured on a Colab T4 (AF3, 5CAJ
    // 261 tokens, two alternating profiles against the unchanged fused transition): 1.169x -> 1.060x its time, PDB
    // byte-identical - not the 2% recorded above; the two-tile form 1.30x
    if (ccMajor() < 8 && fitsSmem(wideTriInSmemW(C, TRIIN_ROUNDED))) return TRIIN_ROUNDED;
    return 8;
  }
  return fitsSmem(wideTriInSmemW(C, TRIIN_ROUNDED)) ? TRIIN_ROUNDED : 4;
}
// (the output kernel as triangleOutRun launches it: the bf16 tile at 16-column stages, either product type)
inline size_t wideTriOutSmemReal(int C) {
  auto at = [](auto width) {
    constexpr int CC = decltype(width)::value;
    return std::max(triangleOutSmem<CC, 4, __nv_bfloat16, 16, __nv_bfloat16>(), triangleOutSmem<CC, 4, __nv_bfloat16, 16, float>());
  };
  switch (C) {
    case 64: return at(std::integral_constant<int, 64>{});
    case 128: return at(std::integral_constant<int, 128>{});
    case 320: return at(std::integral_constant<int, 320>{});
    case 384: return at(std::integral_constant<int, 384>{});
    case 448: return at(std::integral_constant<int, 448>{});
    case 512: return at(std::integral_constant<int, 512>{});
    default: return at(std::integral_constant<int, 256>{});
  }
}
inline size_t wideTriFitsSmem(int C) { return std::max(wideTriInSmemW(C, 4), wideTriOutSmemReal(C)); }
template <class F> void wideWidth256(int C, F f) {
  if (C == 128) f(std::integral_constant<int, 128>{});
  else f(std::integral_constant<int, 256>{});
}
template <class F> void wideWidth(int C, F f) {
  switch (C) {
    case 64: f(std::integral_constant<int, 64>{}); break;
    case 128: f(std::integral_constant<int, 128>{}); break;
    case 320: f(std::integral_constant<int, 320>{}); break;
    case 384: f(std::integral_constant<int, 384>{}); break;
    case 448: f(std::integral_constant<int, 448>{}); break;
    case 512: f(std::integral_constant<int, 512>{}); break;
    default: f(std::integral_constant<int, 256>{});
  }
}
template <int CC = 256, class F> void wideWarps(int C, F f) {
  if constexpr (CC > 256) {
    f(std::integral_constant<int, 4>{});
  } else {
    int w = wideTriInWarps(C);
    if (w == 8) f(std::integral_constant<int, 8>{});
    else if (w == TRIIN_TWO_TILES) f(std::integral_constant<int, TRIIN_TWO_TILES>{});
    else if (w == TRIIN_ROUNDED) f(std::integral_constant<int, TRIIN_ROUNDED>{});
    else f(std::integral_constant<int, 4>{});
  }
}
// triIn256K's template for a warp count (the rounded form at TRIIN_ROUNDED)
template <int CC, int WI, class TA, class PT = float> constexpr auto triIn256For() {
  if constexpr (WI == TRIIN_ROUNDED) return triIn256K<CC, WI, TA, TRIIN_XROUNDS, false, PT>;
  else if constexpr (WI == TRIIN_TWO_TILES) return triIn256K<CC, 4, TA, 1, false, PT, 2>;
  else return triIn256K<CC, WI, TA, 1, false, PT>;
}
inline bool bf16Tensor() {         // bf16 MMA: Ampere on (a T4's contraction stays f16 into f32)
  static LF_TLS int major = ccMajor();
  return major >= 8;
}
#if defined(LF_AF3_MAIN_TU)
#include "triinh16host.cuh"
#endif
#include "mx8triin12.h"
#if LF_MXFP8_TRIIN_SM12 && defined(LF_AF3_MAIN_TU)
#include "mx8triin12host.cuh"
#endif
#include "mx8grid12.h"
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
#include "mx8grid12host.cuh"
#endif
#include "mx8gout12.h"
#if LF_MXFP8_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
#include "mx8gout12host.cuh"
#endif

#include "tricontract.cuh"
#if LF_TRICONTRACT_H16_SM12
#include "th16h.cuh"        // (sm_120 --approx: the bf16 contraction on TMA + f16 MMAs, the scale hoisted into triIn256K)
#endif
#include "triingemm.cuh"
#include "widei8_80.cuh"
namespace widegemm80 {
// Wide pair transition (C in {320, 448} on all non-Hopper sm_80+; C = 384 on RTX 30, 512 on RTX 30 and 50: useTransition).
inline bool runTransition(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre,
                          bool neverWhole, size_t rowsMost) {
#if LF_WIDEGEMM80
  if (!useTransition(C, I, rows)) return false;
  const half* Wg = transUpWeights(Wh(pre + ".transition1"), C, I);
  // Budget accounts for BOTH gated [r, I] and xLn [r, C] (C = I/4 -> +25% of gated).
  const size_t budget = widei8::transitionBudget(rows, rowsMost, C, (size_t)(I + C), neverWhole, CHUNK / 2, {"tr.gated", "tr.gatedbf", "tr.wg80ln"});
  const size_t budgetRows = budget / (size_t)(I + C);
#if LF_WIDE_I8_80
  const size_t rowsPer = (widei8::ampere80() && rows <= budgetRows) ? rows : std::max<size_t>(128, budgetRows / 128 * 128);
#else
  const size_t rowsPer = std::max<size_t>(128, budgetRows / 128 * 128);
#endif
  const size_t allocRows = std::min(rowsPer, rows);
  P16* gated = scratch<P16>("tr.gatedbf", allocRows * (size_t)I);
  half* xLn = scratch<half>("tr.wg80ln", allocRows * (size_t)C);
  const float* sc = W(pre + ".inputLayerNormScale");
  const float* of = W(pre + ".inputLayerNormOffset");
#if LF_TRANSDOWN_H16_SM12 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16
  unsigned* tdOvf = nullptr;
  const half* tdWd = nullptr;
  const std::string t2w = pre + ".transition2";
  if (I >= 64 && (I & 63) == 0 && (C == 320 || C == 448 || C == 512) &&
      (ccOf() == 120 || ccOf() == 121 || (LF_WIDE_H16_SM89 && ccOf() == 89)) && lfmath::allowApprox() && haccAllowed() &&
      !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
      ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(gated)) & 15) == 0 &&
      lenW(t2w) == (size_t)I * (size_t)C && h16KernReady<transDownGemm80K>()) {
    const bool upReady = (C == 320) ? h16KernReady<transUpGemm80K<320, half>>()
                       : (C == 448) ? h16KernReady<transUpGemm80K<448, half>>()
                                    : h16KernReady<transUpGemm80K<512, half>>();
    const size_t maxRowTiles = (allocRows + 127) / 128;
    const size_t maxN = (size_t)std::max(I >> 6, (C + 127) >> 7);
    if (upReady && (maxRowTiles <= 65535 || maxRowTiles * maxN <= (size_t)INT_MAX)) {
      tdWd = packedH16Weights(Wh(t2w), I, C);
      if (tdWd) tdOvf = f8a::pvHaccAcquire();
    }
  }
#endif
  for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
    const size_t r = std::min(rowsPer, rows - r0);
    const float* xRow = pairRow(x, r0, C);
#if LF_TRANSDOWN_H16_SM12 && defined(LF_AF3_MAIN_TU) && !LF_PAIR_FP16
    if (tdOvf) {
      float* dstRow = pairRow(dst, r0, C);
      if (C == 320)      launchTransUpDownH16Chunk<320>(xRow, dstRow, sc, of, Wg, tdWd, xLn, gated, r, I, tdOvf);
      else if (C == 448) launchTransUpDownH16Chunk<448>(xRow, dstRow, sc, of, Wg, tdWd, xLn, gated, r, I, tdOvf);
      else               launchTransUpDownH16Chunk<512>(xRow, dstRow, sc, of, Wg, tdWd, xLn, gated, r, I, tdOvf);
      continue;
    }
#endif
    if (C == 320)      launchTransUpChunk<320>(xRow, sc, of, Wg, xLn, gated, r, I);
    else if (C == 384) launchTransUpChunk<384>(xRow, sc, of, Wg, xLn, gated, r, I);
    else if (C == 448) launchTransUpChunk<448>(xRow, sc, of, Wg, xLn, gated, r, I);
    else               launchTransUpChunk<512>(xRow, sc, of, Wg, xLn, gated, r, I);
    linear<P16, P16>(gated, reinterpret_cast<P16*>(pairRow(dst, r0, C)), r, I, C, pre + ".transition2", false, 1.f);
  }
  return true;
#else
  (void)x; (void)dst; (void)rows; (void)C; (void)I; (void)pre; (void)neverWhole; (void)rowsMost;
  return false;
#endif
}
}  // namespace widegemm80
#include "fp8host.cuh"
#include "triprod8h.h"
#if LF_TRIPROD8H && defined(LF_AF3_MAIN_TU)
#include "triprod8hhost.cuh"
#endif
#include "tin90.cuh"       // (Hopper: the triangle input kernel on wgmma)
#ifndef LF_TC5_FP8
#define LF_TC5_FP8 1
#endif
#if LF_TC5_FP8 && defined(LF_AF3_MAIN_TU)
#include "tc5fp8host.cuh"
#endif
// ...and, for the family's 256-channel models (Protenix-2, Chai-1, IntelliFold-2, OpenDDE, Mol-1), ESMFold2's: its trunk is this
// pairformer at 256 channels, the weights under the same names. Its headers find their weights through these, and its pool
// (ESMFold2's own build has both already - ef2/src/ops.cuh, included ahead of this file there - and never takes this file's branch)
#ifndef LF_EF2_BUILD
#define TRI90_F(n) W(n)
#define TRI90_FH(n) Wh(n)
template <class T> T* wpool(size_t n) {
  static LF_TLS char* chunk = nullptr; static LF_TLS size_t used = 0, have = 0;
  // (given back with the derived weights: each cache that points in here is cleared by a hook of its own. Kept, a server
  // whose inputs bring their own weights lost a quarter of a GB a job - CODEX)
  static LF_TLS std::vector<char*> chunks;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (char* c : chunks) CK(lfFree(c)); chunks.clear(); chunk = nullptr; used = have = 0; }); hooked = true; }
  const size_t bytes = (n * sizeof(T) + 255) / 256 * 256;
  if (used + bytes > have) { have = std::max<size_t>(bytes, (size_t)16 << 20); CK(keptMalloc(&chunk, have)); chunks.push_back(chunk); used = 0; }
  T* p = (T*)(chunk + used); used += bytes; return p;
}
#endif
#include "../../ef2/src/pair90.cuh"
#include "gin256.cuh"      // (Hopper: the grid attention's input projection at 256 channels)
#include "ginw90.cuh"      // (Hopper: the grid attention's input projection at 384 / 512 channels)
#include "pairfuse80.cuh"  // (Ampere sm_80..sm_87: C=128 cross-module pairformer fusion)
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
#include "pair_mla_host.cuh"
#endif
inline uint8_t* tri90_wpool8(size_t n) { return wpool<uint8_t>(n); }

// ---------------------------------------------------------------- the triangle multiplication in blocks
// A RECTANGLE of the padded pair space - rows [i0, i0 + I), columns [j0, j0 + J) - with q = (i - i0) J
// + (j - j0) its own index: the operands of one block of the contraction and its output live there.
struct TriRect { int i0, I, j0, J; size_t size() const { return (size_t)I * J; } };
__device__ __forceinline__ size_t rectPair(const TriRect& r, size_t q, int n) {     // the pair at q, SIZE_MAX for padding
  size_t i = r.i0 + q / r.J, j = r.j0 + q % r.J;
  return i < (size_t)n && j < (size_t)n ? i * n + j : SIZE_MAX;
}
// LayerNorm of rows [q0, q0 + cnt) of a rectangle, read from the pair where they lie (zeros for padding),
// and their mask - a warp a row
template <class TO, class PT = float>
__global__ void rectLayerNormK(const float* pair, const float* mask, TO* out, float* m, TriRect r, size_t q0, size_t cnt,
                               int n, int C, const float* scale, const float* offset) {
  size_t row = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (row >= cnt) return;
  size_t p = rectPair(r, q0 + row, n);
  const bool live = p != SIZE_MAX;
  float s = 0, ss = 0;
  for (int c = lane; c < C; c += 32) { float v = live ? pairLd<PT>(pair, p * C + c) : 0.f; s += v; ss += v * v; }
  for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
  float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
  for (int c = lane; c < C; c += 32)
    out[row * C + c] = fromF<TO>(((live ? pairLd<PT>(pair, p * C + c) : 0.f) - mean) * inv * scale[c] + offset[c]);
  if (lane == 0 && m) m[row] = p != SIZE_MAX ? (mask ? mask[p] : 1.f) : 0.f;
}
// one operand from a chunk's (rows, 2C) [projection | gate] rows, channel-major into the rectangle's
// buffer at q0 + row - through a 32 x 32 tile, so the reads run along the channels and the writes along
// the rows
template <class T>
__global__ void rectGateK(const T* pg, const float* m, T* out, size_t q0, size_t cnt, int C, size_t size) {
  __shared__ float A[32][33];
  size_t row0 = (size_t)blockIdx.x * 32; int c0 = blockIdx.y * 32;
  int tx = threadIdx.x, ty = threadIdx.y;
  for (int ry = ty; ry < 32; ry += 8) {
    size_t row = row0 + ry; int c = c0 + tx;
    float v = 0;
    if (row < cnt && c < C) { const T* p = pg + row * 2 * C; v = toF(p[c]) * m[row] * sigm(toF(p[C + c])); }
    A[ry][tx] = v;
  }
  __syncthreads();
  for (int cy = ty; cy < 32; cy += 8) {
    size_t row = row0 + tx; int c = c0 + cy;
    if (row < cnt && c < C) out[(size_t)c * size + q0 + row] = fromF<T>(A[tx][cy]);
  }
}
// center_norm of rows [q0, q0 + cnt) of a rectangle's product (channel-major), row-major out: the
// channel-major tile read along the rows, 32 rows a block
template <class TO>
__global__ void rectCenterNormK(const float* prod, TO* out, size_t q0, size_t cnt, int C, size_t size,
                                const float* scale, const float* offset) {
  __shared__ float ps[8][33], pss[8][33], mean[32], inv[32];
  size_t row0 = (size_t)blockIdx.x * 32; int tx = threadIdx.x, ty = threadIdx.y;
  size_t row = row0 + tx;
  float s = 0, ss = 0;
  if (row < cnt) for (int c = ty; c < C; c += 8) { float v = prod[(size_t)c * size + q0 + row]; s += v; ss += v * v; }
  ps[ty][tx] = s; pss[ty][tx] = ss;
  __syncthreads();
  if (ty == 0) {
    float a = 0, b = 0;
    for (int k = 0; k < 8; ++k) { a += ps[k][tx]; b += pss[k][tx]; }
    float mu = a / C; mean[tx] = mu; inv[tx] = rsqrtf(b / C - mu * mu + 1e-5f);
  }
  __syncthreads();
  // out[row][c]: each warp row of the block writes a row's channels; the reads of prod are strided by
  // `size`, a channel a lane - the norm's pass above was the coalesced one
  for (int ry = ty; ry < 32; ry += 8) {
    size_t lr = row0 + ry; if (lr >= cnt) continue;
    for (int c = tx; c < C; c += 32)
      out[lr * C + c] = fromF<TO>((prod[(size_t)c * size + q0 + lr] - mean[ry]) * inv[ry] * scale[c] + offset[c]);
  }
}
// pair[at q] += t1 * sigmoid(t2) for the chunk's real rows
template <class T, class PT = float>
__global__ void rectGatedAddK(float* pair, const T* t1, const T* t2, TriRect r, size_t q0, size_t cnt, int n, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cnt * C) return;
  size_t row = t / C; int c = (int)(t % C);
  size_t p = rectPair(r, q0 + row, n);
  if (p != SIZE_MAX) pairSt<PT>(pair, p * C + c, pairLd<PT>(pair, p * C + c) + toF(t1[t]) * sigm(toF(t2[t])));
}

// [projection | gate] of ONE operand (side 0 = a, 1 = b) as a (C, 2C) matrix, from the interleaved (C, 2C)
// projection and gate (column 2ch is a's channel ch, 2ch + 1 b's)
__global__ void operandWeightK(const float* proj, const float* gate, float* out, int C, int side) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)C * 2 * C) return;
  int k = (int)(t / (2 * C)), o = (int)(t % (2 * C));
  out[t] = o < C ? proj[(size_t)k * 2 * C + 2 * o + side] : gate[(size_t)k * 2 * C + 2 * (o - C) + side];
}
inline std::string operandWeight(const std::string& pre, int C, int side) {
  std::string key = pre + ".operand" + std::to_string(side) + "~";
  if (!WF.count(key) && !WH.count(key)) {
    float* d = dalloc((size_t)C * 2 * C);
    operandWeightK<<<blocks((size_t)C * 2 * C), 256, 0, STREAM>>>(W(pre + ".projection"), W(pre + ".gate"), d, C, side);
    deviceWeight(key, d, (size_t)C * 2 * C);
  }
  return key;
}
// ...and its bias (helixfold3's): the same split of [projectionBias | gateBias], one row
inline std::string operandBias(const std::string& pre, int C, int side) {
  std::string key = pre + ".operandBias" + std::to_string(side) + "~";
  if (!WF.count(key) && !WH.count(key)) {
    float* d = dalloc((size_t)2 * C);
    operandWeightK<<<blocks((size_t)2 * C), 256, 0, STREAM>>>(W(pre + ".projectionBias"), W(pre + ".gateBias"), d, C, side);
    deviceWeight(key, d, (size_t)2 * C);
  }
  return key;
}
// The whole triangle multiplication in BLOCKS, for a card short of room: the fixed operand b built whole
// (np^2 x C), then per block of OUTPUT rows (outgoing) or columns (incoming) the free operand a, the
// contraction and the output on that block alone - never a LayerNorm'd plane, a whole a or a whole
// product. Outgoing P[i, j] = sum_k a[i, k] b[j, k]: a row block reads pair rows the earlier blocks did
// not write. Incoming P[i, j] = sum_k a[k, j] b[k, i]: a COLUMN block reads pair columns the earlier
// blocks did not write - a row block would read rows they had. The reduction over k is never split.
// triangleBlocked on the whole form's streaming kernels: the input kernel (LN, projection, gate, gating linear) over
// the whole plane for b alone, then over each block's rectangle for a and its gating rows (RectMap); the contraction
// into a bf16 product; the output kernel (centre norm, output projection, gate, residual) over the rectangle - where
// the blocks ran an LN, a GEMM and a transposing gate pass a chunk, and the centre norm, two GEMMs, a second LN and a
// gated add on the way out. a, b and the product bf16 as the whole form's
// (Mol-1's pair is 320 channels in its pairformer and 448 in its MSA and pair-mixer blocks: --define=LF_TRI_MOL1=0 keeps
// their triangles on the unfused path, the LN, a [C, 4C] GEMM, the gate, an f16 contraction into f32, the centre norm, two
// GEMMs and a gated add)
#ifndef LF_TRI_MOL1
#define LF_TRI_MOL1 1
#endif
inline bool wideTriWidth(int C) { return C == 128 || C == 256 || C == 384 || C == 512 || (LF_TRI_MOL1 && (C == 320 || C == 448)); }
inline bool blockedFused(int n, int C) {
  return bf16Tensor() && n >= FUSED_WIDE_MIN_TOKENS && wideTriWidth(C) && fitsSmem(wideTriFitsSmem(C));
}
// Size of the fixed operand `b` kept live across blocks in triangleBlocked* (used as LEVER_FLOOR).
inline size_t blockedTriBFloor(int n, int C, bool fast) {
  const bool fp8 = fast && blockedFused(n, C) && fp8Tensor();
  const int np = (fp8 || triPlane16(n)) ? (n + 15) / 16 * 16 : (n + 7) / 8 * 8;
  return (size_t)np * np * C * (fp8 ? 1 : fast ? 2 : 4);
}
// ...and FP8 where the card has FP8 tensor instructions (fp8Tensor): b and each block's a e4m3, both directions in the
// outgoing GEMM's layout (TN) - the incoming one's operands read transposed (RectMap::T: b' whole, a' a block of
// z^T's rows, which are z's columns), its t2 rows landing at their own pair's place in the block - on a plane and blocks
// padded to 16 (an FP8 GEMM's leading dimensions)
inline void triangleBlockedTN(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
                              bool divideByLength) {
  using B16 = __nv_bfloat16; using TQ = __nv_fp8_e4m3;
  const int np = (n + 15) / 16 * 16; const size_t cs = (size_t)np * np;
  const int K = live::planes(pre, C);
  const float alpha = divideByLength ? 1.f / n : 1.f;
  const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
  TQ* b = scratch<TQ>("trib.bq", cs * K);
  int width = (int)std::max<size_t>(16, std::min<size_t>(np, (CHUNK / C) / np / 16 * 16));
  {
    const size_t perRow = (size_t)np * ((size_t)K * (sizeof(TQ) + 2) + (size_t)C * 2);   // a, the product (K planes), t2 (C)
    width = (int)std::max<size_t>(width, std::min<size_t>(np, leverRows("tri.blockRows", perRow, 1024, spareKept(cardBytes(), 16), false) / 16 * 16));
  }
  TQ* a = scratch<TQ>("trib.aq", (size_t)width * np * K);
  B16* prod = scratch<B16>("trib.pbf", (size_t)width * np * K);
  half* t2 = scratch<half>("trib.t2", (size_t)width * np * C);
  const float* lnS = W(pre + ".leftNormInputScale"); const float* lnO = W(pre + ".leftNormInputOffset");
  auto gemm = [&](int m, int nn, const TQ* A, int lda, long long sA, const TQ* B, long long sB, int ldc, long long sC) {
    fp8GemmTN(m, nn, np, alpha, A, lda, sA, B, np, sB, prod, ldc, sC, K);
  };
  wideWidth(C, [&](auto cw) {
    constexpr int CC = decltype(cw)::value, WO = 4;
#if LF_WIDEGEMM80
    if constexpr (CC == 320 || CC == 384 || CC == 448 || CC == 512) {
      if (widegemm80::canRunBlocked<__nv_fp8_e4m3>(C, K)) {
        const half* wBlk = widegemm80::blockedWeights(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C);
        widegemm80::runBlockedB<CC, __nv_fp8_e4m3>(pair, mask, lnS, lnO, wBlk, t2, (size_t)width * np, b, n, np, cs, !outgoing, K);
        const size_t xLnRows = ((size_t)width * (size_t)np * (size_t)K) / (size_t)C;
        int lo, hi; mg::myShare(pair, np, 16, lo, hi);       // (multi-GPU: this rank's blocks)
        for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
          int w = std::min(width, hi - k0);
          const size_t rs = (size_t)w * np;
          if (outgoing) {
            RectMap rm{k0, np, 0, rs};
            widegemm80::runBlockedAT2<CC, __nv_fp8_e4m3>(pair, mask, lnS, lnO, wBlk, reinterpret_cast<half*>(prod), xLnRows, a, t2, n, np, false, k0, np, 0, rs, K);
            gemm(np, w, b, np, (long long)cs, a, (long long)rs, np, (long long)rs);
            triangleOutRun<CC, WO, __nv_bfloat16>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                  Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, rm, nullptr, true, K);
          } else {
            widegemm80::runBlockedAT2<CC, __nv_fp8_e4m3>(pair, mask, lnS, lnO, wBlk, reinterpret_cast<half*>(prod), xLnRows, a, t2, n, np, true, k0, np, 0, rs, K);
            gemm(w, np, a, np, (long long)rs, b, (long long)cs, w, (long long)rs);
            triangleOutRun<CC, WO, __nv_bfloat16>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                  Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, RectMap{0, w, k0, rs}, nullptr, true, K);
          }
        }
        return;
      }
    }
#endif
    wideWarps<CC>(C, [&](auto warps) {
      constexpr int WI = decltype(warps)::value;
      WITH_PAIR_T(
        static LF_TLS bool attr = false;
        constexpr auto kern = triIn256For<CC, WI, TQ, PT>();
        if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
        auto in = [&](RectMap rm, size_t rows, TQ* ao, TQ* bo, half* t2o) {
          kern<<<(unsigned)((rows + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
            pair, mask, lnS, lnO, wt, ao, bo, t2o, n, np, cs, nullptr, rm, /*m8tile=*/false);
        };
        RectMap whole; whole.T = !outgoing; if (K < C) whole.ab1 = K / 8;
        in(whole, cs, nullptr, b, nullptr);
        int lo, hi; mg::myShare(pair, np, 16, lo, hi);       // (multi-GPU: this rank's blocks)
        for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
          int w = std::min(width, hi - k0);
          const size_t rs = (size_t)w * np;
          if (outgoing) {
            // p[i][j] (i in the block) = sum_k a[i][k] b[j][k]
            RectMap rm{k0, np, 0, rs}; if (K < C) rm.ab1 = K / 8;
            in(rm, rs, a, nullptr, t2);
            gemm(np, w, b, np, (long long)cs, a, (long long)rs, np, (long long)rs);
            triangleOutRun<CC, WO, B16>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                        Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, rm, nullptr, true, K);
          } else {
            // p[i][j] (j in the block) = sum_k a[k][j] b[k][i] = sum_k a'[j][k] b'[i][k], a' z^T's rows j (z's columns)
            RectMap rin{k0, np, 0, rs}; rin.T = true; if (K < C) rin.ab1 = K / 8;
            in(rin, rs, a, nullptr, t2);
            gemm(w, np, a, np, (long long)rs, b, (long long)cs, w, (long long)rs);
            triangleOutRun<CC, WO, B16>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                        Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, RectMap{0, w, k0, rs}, nullptr, true, K);
          }
        }
      );
    });
  });
  releaseScratch({ "trib." });
  if (mg::splitting(pair)) mg::exchange(!outgoing, n, C, PAIR16 ? 2 : 4, np, 16);
}
inline void triangleBlockedFused(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
                                 bool divideByLength, int np) {
  if (fp8Tensor()) { triangleBlockedTN(pair, mask, n, C, pre, outgoing, divideByLength); return; }
  using B16 = __nv_bfloat16;
  const size_t cs = (size_t)np * np;
  const int K = live::planes(pre, C);
  const float alpha = divideByLength ? 1.f / n : 1.f;
  const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
  B16* b = scratch<B16>("trib.bbf", cs * K);
  // as wide a block as fits beside b (a, its gating rows and the product, 6 bytes a channel a pair; up to 1024 rows):
  // every block re-reads the whole of b. (Beside b, a 64th of the card kept - b is made and nothing else is asked for
  // before the blocks' buffers are given back: with a 16th kept, 8,300 tokens on 40 GB ran 100-row blocks, the GEMMs on
  // cuBLAS's small tiles, 238.7 s of them a pass against 60.5 at 7,800)
  int width = (int)std::max<size_t>(8, std::min<size_t>(np, (CHUNK / C) / np / 8 * 8));
  {
    const size_t perRow = (size_t)np * (2 * (size_t)C + 4 * (size_t)K);
    width = (int)std::max<size_t>(width, std::min<size_t>(np, leverRows("tri.blockRows", perRow, 1024, spareKept(cardBytes(), 64), false) / 8 * 8));
  }
  // ...and narrower where the card refuses that: the free memory counts the pool's idle pages, and pages idle among a
  // stage's live buffers cannot be one block's - OpenDDE's refiner at 1,768 residues (3,384 structural tokens) on a
  // 40 GB A100 sized 648 rows, 5.05 GB, where a cudaMalloc had 3.39 GB, and ran out
  B16 *a, *prod; half* t2;
  for (;; width = std::max(8, width / 2 / 8 * 8)) {
    const bool last = width == 8;
    a = scratch<B16>("trib.abf", (size_t)width * np * K, last);
    prod = a ? scratch<B16>("trib.pbf", (size_t)width * np * K, last) : nullptr;
    t2 = prod ? scratch<half>("trib.t2", (size_t)width * np * C, last) : nullptr;
    if (t2) break;
    releaseScratch({ "trib.abf", "trib.pbf", "trib.t2" });
  }
  const float* lnS = W(pre + ".leftNormInputScale"); const float* lnO = W(pre + ".leftNormInputOffset");
  wideWidth(C, [&](auto cw) {
    constexpr int CC = decltype(cw)::value, WO = 4;
#if LF_WIDEGEMM80
    if constexpr (CC == 320 || CC == 384 || CC == 448 || CC == 512) {
      if (widegemm80::canRunBlocked<__nv_bfloat16>(C, K)) {
        const half* wBlk = widegemm80::blockedWeights(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C);
        widegemm80::runBlockedB<CC, __nv_bfloat16>(pair, mask, lnS, lnO, wBlk, t2, (size_t)width * np, b, n, np, cs, false, K);
        const size_t xLnRows = ((size_t)width * (size_t)np * (size_t)K) / (size_t)C;
        int lo, hi; mg::myShare(pair, np, 8, lo, hi);        // (multi-GPU: this rank's blocks)
        for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
          int w = std::min(width, hi - k0);
          RectMap rm = outgoing ? RectMap{k0, np, 0, (size_t)w * np} : RectMap{0, w, k0, (size_t)np * w};
          widegemm80::runBlockedAT2<CC, __nv_bfloat16>(pair, mask, lnS, lnO, wBlk, reinterpret_cast<half*>(prod), xLnRows, a, t2, n, np, false, rm.i0, rm.J, rm.j0, rm.size, K);
          if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, w, np, alpha, b, np, cs, a, np, rm.size, prod, np, rm.size, K);
          else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, w, np, np, alpha, a, w, rm.size, b, np, cs, prod, w, rm.size, K);
          triangleOutRun<CC, WO, __nv_bfloat16>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, rm, nullptr, true, K);
        }
        return;
      }
    }
#endif
    wideWarps<CC>(C, [&](auto warps) {
      constexpr int WI = decltype(warps)::value;
      WITH_PAIR_T(
        static LF_TLS bool attr = false;
        constexpr auto kern = triIn256For<CC, WI, B16, PT>();
        if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
        auto in = [&](RectMap rm, size_t rows, B16* ao, B16* bo, half* t2o) {
          kern<<<(unsigned)((rows + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
            pair, mask, lnS, lnO, wt, ao, bo, t2o, n, np, cs, nullptr, rm, /*m8tile=*/false);
        };
        RectMap rmWhole{}; if (K < C) rmWhole.ab1 = K / 8;
        in(rmWhole, cs, nullptr, b, nullptr);
        int lo, hi; mg::myShare(pair, np, 8, lo, hi);        // (multi-GPU: this rank's blocks)
        for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
          int w = std::min(width, hi - k0);
          RectMap rm = outgoing ? RectMap{k0, np, 0, (size_t)w * np} : RectMap{0, w, k0, (size_t)np * w};
          RectMap rmIn = rm; if (K < C) rmIn.ab1 = K / 8;
          in(rmIn, rm.size, a, nullptr, t2);
          if (outgoing) bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, np, w, np, alpha, b, np, cs, a, np, rm.size, prod, np, rm.size, K);
          else bf16Gemms(CUBLAS_OP_N, CUBLAS_OP_T, w, np, np, alpha, a, w, rm.size, b, np, cs, prod, w, rm.size, K);
          triangleOutRun<CC, WO, B16>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                      Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, rm, nullptr, true, K);
        }
      );
    });
  });
  releaseScratch({ "trib." });
  if (mg::splitting(pair)) mg::exchange(!outgoing, n, C, PAIR16 ? 2 : 4, np, 8);
}
// x rounded to bfloat16 and back, nearest even (jax.lax.reduce_precision(x, 8, 7))
__global__ void roundBf16K(float* x, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) x[t] = __bfloat162float(__float2bfloat16_rn(x[t]));
}
// helixfold3's triangle biases (colabfold-jax TRIMUL_BIAS): [projection | gate]'s 4H, the output projection's and the
// gating linear's C, each added to its GEMM's rows. A biased triangle runs the unfused forms only (the fused kernels
// carry no bias), so these are its whole cost
template <class T>
__global__ void triBiasRowsK(T* x, const float* __restrict__ b, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) x[t] = fromF<T>(toF(x[t]) + b[t % C]);
}
inline bool triangleBiased(const std::string& pre) { return hasW(pre + ".projectionBias"); }
inline std::string projectionGateBias(const std::string& pre, int H) {
  return concatColumns(pre + ".projectionGateBias~", 1, {{pre + ".projectionBias", 2 * H, false}, {pre + ".gateBias", 2 * H, false}});
}
template <class T>
inline void triBias(T* x, const std::string& key, size_t rows, int C) {
  triBiasRowsK<T><<<blocks(rows * C), 256, 0, STREAM>>>(x, W(key), rows, C);
}
template <class T>
void triangleBlocked(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
                     bool divideByLength, int np) {
  const bool biased = triangleBiased(pre);
  if constexpr (std::is_same_v<T, half>)
    if (!biased && blockedFused(n, C)) { triangleBlockedFused(pair, mask, n, C, pre, outgoing, divideByLength, np); return; }
  size_t cs = (size_t)np * np;
  // each operand's own half of [projection | gate], so the two passes together project once
  std::string pgOf[2] = { operandWeight(pre, C, 0), operandWeight(pre, C, 1) };
  float alpha = divideByLength ? 1.f / n : 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  size_t per = std::min(cs, std::max<size_t>(32, CHUNK / (4 * C)));      // rows a chunk of the row-wise steps (no rectangle is over a plane: at 96 tokens 6 MB of scratch, not 161)
  float* m = scratch<float>("trib.mask", per);
  T* ln = scratch<T>("trib.ln", per * C); T* pgOut = scratch<T>("trib.pg", per * 2 * C);
  // LN(pair) -> [projection | gate] -> one operand (side 0 = a, 1 = b), over a rectangle in chunks
  auto operands = [&](const TriRect& r, T* out, int side) {
    for (size_t q0 = 0; q0 < r.size(); q0 += per) {
      size_t cnt = std::min(per, r.size() - q0);
      WITH_PAIR_T(rectLayerNormK<T, PT><<<(unsigned)((cnt + 7) / 8), 256, 0, STREAM>>>(pair, mask, ln, m, r, q0, cnt, n, C,
        W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset")));
      linear<T, T>(ln, pgOut, cnt, C, 2 * C, pgOf[side]);
      if (biased) triBias<T>(pgOut, operandBias(pre, C, side), cnt, 2 * C);
      rectGateK<T><<<dim3((unsigned)((cnt + 31) / 32), (C + 31) / 32), dim3(32, 8), 0, STREAM>>>(pgOut, m, out, q0, cnt, C, r.size());
    }
  };
  T* b = scratch<T>("trib.b", cs * C);
  operands({0, np, 0, np}, b, 1);
  // a block of the free operand and its product: at least CHUNK / C rows of the rectangle, and as many more (up
  // to 1024) as what is free beside b allows - every block reads the whole of b (np^2 x C), so narrow blocks
  // are bound by re-reading it: at 10761 tokens 48-row blocks read 29.6 GB 224 times a triangle, 4.4 s of
  // memory traffic for 1.1 s of arithmetic
  int width = (int)std::max<size_t>(8, std::min<size_t>(np, (CHUNK / C) / np / 8 * 8));
  {
    const size_t perRow = (size_t)np * C * (sizeof(T) + 4);    // a and prod, a row each
    width = (int)std::max<size_t>(width, std::min<size_t>(np, leverRows("tri.blockRows", perRow, 1024, spareKept(cardBytes(), 16), false) / 8 * 8));
  }
  T* a = scratch<T>("trib.a", (size_t)width * np * C);
  float* prod = scratch<float>("trib.prod", (size_t)width * np * C);
  T* t1 = scratch<T>("trib.t1", per * C); T* t2 = scratch<T>("trib.t2", per * C);
  int lo, hi; mg::myShare(pair, np, 8, lo, hi);              // (multi-GPU: this rank's blocks)
  for (int k0 = lo; k0 < std::min(hi, n); k0 += width) {
    int w = std::min(width, hi - k0);
    TriRect r = outgoing ? TriRect{k0, w, 0, np} : TriRect{0, np, k0, w};
    operands(r, a, 0);
    if (outgoing)          // (as the whole contraction, with w output rows)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, np, w, np, &alpha, b, cudaType<T>(), np, cs, a,
        cudaType<T>(), np, r.size(), &zero, prod, CUDA_R_32F, np, r.size(), C, CUBLAS_COMPUTE_32F, algo));
    else                   // (with w output columns)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, w, np, np, &alpha, a, cudaType<T>(), w, r.size(), b,
        cudaType<T>(), np, cs, &zero, prod, CUDA_R_32F, w, r.size(), C, CUBLAS_COMPUTE_32F, algo));
    for (size_t q0 = 0; q0 < r.size(); q0 += per) {
      size_t cnt = std::min(per, r.size() - q0);
      rectCenterNormK<T><<<(unsigned)((cnt + 31) / 32), dim3(32, 8), 0, STREAM>>>(prod, ln, q0, cnt, C, r.size(),
        W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"));
      linear<T, T>(ln, t1, cnt, C, C, pre + ".outputProjection");
      if (biased) triBias<T>(t1, pre + ".outputProjectionBias", cnt, C);
      WITH_PAIR_T(rectLayerNormK<T, PT><<<(unsigned)((cnt + 7) / 8), 256, 0, STREAM>>>(pair, mask, ln, nullptr, r, q0, cnt, n, C,
        W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset")));
      linear<T, T>(ln, t2, cnt, C, C, pre + ".gatingLinear");
      if (biased) triBias<T>(t2, pre + ".gatingLinearBias", cnt, C);
      WITH_PAIR_T(rectGatedAddK<T, PT><<<blocks(cnt * C), 256, 0, STREAM>>>(into(pair), t1, t2, r, q0, cnt, n, C));
    }
  }
  // given back at once: the fixed operand is a plane, and the next stage (the MSA attention, the grid
  // attention) peaks beside the pair too - at these sizes a reallocation a call is nothing
  releaseScratch({ "trib." });
  if (mg::splitting(pair)) mg::exchange(!outgoing, n, C, PAIR16 ? 2 : 4, np, 8);
}
// 128B-aligned Hopper triangle contraction row strides (WARP 22c280a0 + c2e089ff): logical contraction stays at
// triangleContractM(n) while row stride widens to 128B (16b n >= 640; 8b m == 1200 -> 1280, over 128 channels 1216).
inline bool triangle16Ld() {
  static const bool on = true;
  return on && hopperKernels() && !fp8TriHopper() && !fp8Tensor();
}
inline int triangle8LdGran() {
  static const int g = -1;
  return g;
}
inline int trianglePlaneM(int n);
#ifndef LF_TRI8_STRIDE
#define LF_TRI8_STRIDE 1
#endif
#ifndef LF_TRI_ROW32
#define LF_TRI_ROW32 1
#endif
#ifndef LF_TRI_ROW32_ADA
#define LF_TRI_ROW32_ADA 1
#endif
inline int triangleContractM(int n) { return trianglePlaneM(n); }
// Logical contraction dimension for Hopper wide-C FP8 triangles (C > 128): contract mC = min(triangleContractM(n), np8)
// inside widened stride np8 (zero extra FLOPs, matching C == 128), keeping m == 1200 -> 1216 and non-Hopper cards square.
inline int triangleWideContractM(int n, int np8) {
  if (!hopperKernels() || !fp8TriHopper()) return np8;
  const int m0 = triangleContractM(n);
  return (m0 == 1200 || m0 >= np8) ? np8 : m0;
}
inline int trianglePlaneSize(int n, int C) {
  const int m = trianglePlaneM(n);
  if (n >= 640 && triangle16Ld() && (m * 2) % 128) return (m + 63) / 64 * 64;
  const int g = triangle8LdGran();
  if (g != 0 && n >= 512 && hopperKernels() && fp8TriHopper()) {
    if (g > 0) return (m + g - 1) / g * g;
    // (1,200 is a bad plane: its best plan 8 to 9% behind 1,280's at 256, 320 and 448 channels. 1,216, the next with 128-byte
    // rows, is better than both - the contraction 5.4 to 5.6% ahead of 1,280 and the pair a tenth smaller; Mol-1 at 1,200 tokens
    // -1.6%, identical bytes: #198, gelnesr. Not at 128 channels or fewer, which contract 1,200 inside a 1,280 stride)
    if (m == 1200) return C > 128 ? 1216 : 1280;
    // 128 channels, between those: a plane whose rows are not a multiple of 32 bytes goes up to a multiple of 64, and one 32 short of
    // a multiple of 128 goes up to it, over the widths that were timed. The same bytes. (WARP q260 and C263, 57e031f0, H100 and
    // GH200: 650 tokens -4.7% of the trunk, 1,100 -3.7%, 1,110 -2.9%, 1,240 -1.4%.) At 256 channels (Protenix-2/Chai-1, no t2 gate
    // buffer), ceil32 (+16) wins across off-grid widths (Protenix-2 1,040 -1.26%, Chai-1 1,040 -0.63%); m%128 == 96 (+32) and
    // C >= 320 (t2-bound) stay unpadded. Off: --define=LF_TRI8_STRIDE=0
    if (LF_TRI8_STRIDE) {
      if (C == 128) {
        if (m % 32) return (m + 63) / 64 * 64;
        if (m >= 736 && m <= 1376 && m % 128 == 96) return m + 32;
      } else if (C == 256 && (m % 32)) {
        return (m + 31) / 32 * 32;
      }
    }
  }
  // sm_120: cuBLASLt's e4m3 contraction wants 32-byte rows. An RTX PRO 4000, 128 channels, a plane of 16 mod 32 against the next
  // multiple of 32: 17 to 28% less from 496 to 1,392 (1,008: 2.32 -> 1.68 ms a call). Below 496 the other kernels' padded
  // rows cost what it saves. Off: --define=LF_TRI_ROW32=0
  if (LF_TRI_ROW32 && ccOf() == 120 && fp8Tensor() && m >= 496) return (m + 31) / 32 * 32;
  // sm_89 (Ada / L40S): cuBLASLt's e4m3->bf16 contraction also wants 32-byte rows for C <= 256 from m >= 880 (L40S R=3 trunk:
  // openbind0 1,200 -1.17%, boltz2 1,200 -1.44%, protenix2 1,200 -0.10%; C >= 320 stays unpadded). Off: --define=LF_TRI_ROW32_ADA=0
  if (LF_TRI_ROW32_ADA && ccOf() == 89 && fp8Tensor() && C <= 256 && m >= 880) return (m + 31) / 32 * 32;
  return m;
}
inline int trianglePlaneM(int n) {
  int np8 = (n + 15) / 16 * 16;
  {
    // Bump odd multiples of 16 to 32 only where cuBLASLt runs (skip <=384 when tc8::contractK runs and 400..528 when tc8::contract528K runs).
    // AF3_LP32=0: never bump; AF3_LP32=2: legacy bump including tc8 sizes.
    static const int lp32 = 1;
    static const bool tc8On = true;
    static const bool tc8_528On = tc8On;
    static const int faster32[] = { 272, 304, 400, 432, 528, 624, 688, 752, 784, 816, 848, 880, 976, 1008 };
    if (lp32 && fp8TriHopper()) {
      const bool handTc8 = (lp32 == 1) && ((tc8On && np8 >= 160 && np8 <= 384) || (tc8_528On && np8 > 384 && np8 <= 528));
      if (!handTc8) {
        for (int v : faster32) { if (v == np8) { np8 += 16; break; } }
      }
    }
  }
  return np8;
}

// The 16-bit path uses ESMFold2's Hopper kernels without the intermediate
// gate tensor. A padded square grid can transpose the incoming operands
// on load, so both directions contract with the same GEMM layout. (H100A f047871)
// (114 SMs and up, as on WARP: it stood at the PCIe card's 114 alone, and an SXM H100 or an H200, 132 SMs, kept triIn256K and
// triangleOutK. Chai-1 at 400 tokens on an SXM H100: 1,206 -> 1,060 ms)
inline bool hopperTriangle16(int n) {
  return PAIR16 && !fp8TriHopper() && tri90::use(n) && tri90::smCount() >= 114;
}
inline void triangle256Bf16(float* pair, const float* mask, int n, int np, const std::string& pre,
                            bool outgoing, float alpha, float* residual, float* output = nullptr) {
  constexpr int C = tri90::CZ;
  np = tri16Ld(n, np);
  const size_t plane = (size_t)np * np;
  const int K = live::planes(pre, C);
  auto* a = scratch<__nv_bfloat16>("tri.abf", 2 * plane * C);
  auto* b = a + plane * C;
  auto* prod = scratch<__nv_bfloat16>("tri.pbf", plane * C);
  const bool transpose = !outgoing && np != n;
  tri90::triIn(pair, MASK_ALL_ONES ? nullptr : mask, pre + ".", a, nullptr, n, np, transpose, false, 0, 16.f, (n + 7) / 8 * 8);
  if (np == n) {
    triContractBf16(outgoing, np, plane, K, alpha, a, b, prod);
  } else {
    const int le = (n + 7) / 8 * 8;
    bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, le, le, le, alpha, transpose ? a : b, np, plane,
              transpose ? b : a, np, plane, prod, np, plane, K);
  }
  toutw90::zeroPlanes(prod, plane, K, C);
  tri90::triOutGated(prod, pair, n, np, pre + ".", residual, output);
}

// For the first update of a parallel block, read the residual from the input
// but store the result in a different buffer. Later updates add in place there.
inline void triangle256(float* pair, const float* mask, int n, int np8, const std::string& pre, bool outgoing,
                        __nv_bfloat16* pb, float* residual, float* output = nullptr) {
  constexpr int C = tri90::CZ;
  static const bool ldAlign = true;
  const int ld8 = (ldAlign && np8 != n && tri90::smCount() == 114)
                    ? (np8 < 512 ? ((np8 + 31) & ~31) : ((np8 + 63) & ~63)) : np8;
  const size_t csA = (size_t)np8 * ld8, csC = (size_t)np8 * np8;
  const int K = live::planes(pre, C);
  uint8_t* ab8 = scratch<uint8_t>("tri.ab90f8", 2 * csA * C);
  tri90::triIn(pair, MASK_ALL_ONES ? nullptr : mask, pre + ".", ab8, nullptr, n, np8, !outgoing, true, ld8);
  e8Sat("trunk: triangle planes, 256 channels", ab8, 2 * csA * C, csA, (size_t)ld8, (size_t)n);
  const int mC = triangleWideContractM(n, np8);
  if (outgoing) triContractTN(mC, ld8, csA, np8, csC, K, 1.f, ab8, ab8 + csA * C, pb, true);
  else triContractTN(mC, ld8, csA, np8, csC, K, 1.f, ab8 + csA * C, ab8, pb, true);
  toutw90::zeroPlanes(pb, csC, K, C);
  tri90::triOutGated(pb, pair, n, np8, pre + ".", residual, output);
}
// Fused dual parallel triangles (Chai-1): compute both outgoing and incoming contractions off src,
// then fuse both gated outputs (and optionally the 512-wide pair transition) into one pass over src -> dst.
inline bool triangle256DualBf16(float* pair, const float* mask, int n, int np,
                                const std::string& preOut, const std::string& preIn, float alpha, float* output,
                                const std::string& preTrans = "") {
  constexpr int C = tri90::CZ;
  np = tri16Ld(n, np);
  const size_t plane = (size_t)np * np;
  auto* a = scratch<__nv_bfloat16>("tri.abf", 2 * plane * C);
  auto* b = a + plane * C;
  auto* prod1 = scratch<__nv_bfloat16>("tri.pbf", plane * C);
  auto* prod2 = scratch<__nv_bfloat16>("tri.pbf2", plane * C);
  auto contract = [&](bool outgoing, const std::string& pre, __nv_bfloat16* prod) {
    const bool transpose = !outgoing && np != n;
    tri90::triIn(pair, MASK_ALL_ONES ? nullptr : mask, pre + ".", a, nullptr, n, np, transpose, false, 0, 16.f, (n + 7) / 8 * 8);
    if (np == n) {
      triContractBf16(outgoing, np, plane, C, alpha, a, b, prod);
    } else {
      const int le = (n + 7) / 8 * 8;
      bf16Gemms(CUBLAS_OP_T, CUBLAS_OP_N, le, le, le, alpha, transpose ? a : b, np, plane,
                transpose ? b : a, np, plane, prod, np, plane, C);
    }
  };
  contract(true, preOut, prod1);
  contract(false, preIn, prod2);
  if (!preTrans.empty() && tri90::triOutDualTrans16(prod1, prod2, pair, output, n, np, preOut + ".", preIn + ".", preTrans + ".")) return true;
  tri90::triOutDual(prod1, prod2, pair, output, n, np, preOut + ".", preIn + ".");
  return false;
}
inline bool triangle256Dual(float* pair, const float* mask, int n, int np8,
                            const std::string& preOut, const std::string& preIn, float* output,
                            const std::string& preTrans = "") {
  constexpr int C = tri90::CZ;
  static const bool ldAlign = true;
  const int ld8 = (ldAlign && np8 != n && tri90::smCount() == 114)
                    ? (np8 < 512 ? ((np8 + 31) & ~31) : ((np8 + 63) & ~63)) : np8;
  const size_t csA = (size_t)np8 * ld8, csC = (size_t)np8 * np8;
  uint8_t* ab8 = scratch<uint8_t>("tri.ab90f8", 2 * csA * C);
  auto* pb1 = scratch<__nv_bfloat16>("tri.pbf", csC * C);
  auto* pb2 = scratch<__nv_bfloat16>("tri.pbf2", csC * C);
  const int mC = triangleWideContractM(n, np8);
  tri90::triIn(pair, MASK_ALL_ONES ? nullptr : mask, preOut + ".", ab8, nullptr, n, np8, false, true, ld8);
  e8Sat("trunk: triangle planes, 256 channels", ab8, 2 * csA * C, csA, (size_t)ld8, (size_t)n);
  triContractTN(mC, ld8, csA, np8, csC, C, 1.f, ab8, ab8 + csA * C, pb1, true);
  tri90::triIn(pair, MASK_ALL_ONES ? nullptr : mask, preIn + ".", ab8, nullptr, n, np8, true, true, ld8);
  e8Sat("trunk: triangle planes, 256 channels", ab8, 2 * csA * C, csA, (size_t)ld8, (size_t)n);
  triContractTN(mC, ld8, csA, np8, csC, C, 1.f, ab8 + csA * C, ab8, pb2, true);
  if (!preTrans.empty() && tri90::triOutDualTrans(pb1, pb2, pair, output, n, np8, preOut + ".", preIn + ".", preTrans + ".")) return true;
  tri90::triOutDual(pb1, pb2, pair, output, n, np8, preOut + ".", preIn + ".");
  return false;
}
// Called both before arming the Hopper fusion and by triangle itself. Both
// directions use the same planes even when the input kernel runs separately.
template <class T>
inline bool triangleWhole(float* pair, int n, int C, int np) {
  if (TIGHT_STACK || mg::splitting(pair)) return false;
  const bool wide = std::is_same_v<T, half> && wideTriWidth(C) && n >= FUSED_WIDE_MIN_TOKENS && bf16Tensor() &&
                    maxSharedPerSm() >= 96 * 1024 && fitsSmem(wideTriFitsSmem(C));
  const bool hopper = wide && hopperKernels();
  if (hopper && C == 128 && PAIR16 && into(pair) == pair && n >= h90TriMin() && !SCRATCH_NS) {
    const size_t ld = trianglePlaneSize(n, C), plane = ld * ld * C;
    // tin90::run/run16 require a multiple of 16. Both return through runGated
    // before allocating t2whole. Budget the cuBLASLt fallback workspace too.
    if (ld % 16 == 0 && fp8TriHopper())
      return leverForScratch("tri.whole", { {"tri.a8", plane}, {"tri.b8", plane}, {"tri.pbf", 2 * plane},
                                            {"tri.fp8ws", TRI_FP8_WS_LIMIT} });
    if (ld % 16 == 0 && !fp8Tensor())
      return leverForScratch("tri.whole", { {"tri.abf16", 2 * plane}, {"tri.bbf16", 2 * plane}, {"tri.pbf", 2 * plane} });
  }
  // Preserve the off-Hopper estimate including the f16 gate (KITE, QWEN3).
  // Count the smaller FP8 planes only at C=128.
  const bool planesFused = wide && !hopper;
  if (planesFused && C == 128 && fp8Tensor()) {
    const size_t ld = trianglePlaneSize(n, C);
    return lever("tri.whole", 6 * ld * ld * C, { "tri.a8", "tri.b8", "tri.pbf", "tri.t2whole" });
  }
  return lever("tri.whole", (planesFused ? 8 : 10) * (size_t)np * np * C,
               { "tri.a", "tri.b", "tri.prod", "tri.norm", "tri.abf", "tri.bbf", "tri.abf16", "tri.bbf16", "tri.pbf", "tri.t2whole" });
}
// (Ada's: rdk, #261 - its last digits change, on since FoldBench passed it on an L40S)
#ifndef LF_TRI64_WIDE_SM89
#define LF_TRI64_WIDE_SM89 1
#endif
#ifndef LF_TRI64_WIDE_SM80
#define LF_TRI64_WIDE_SM80 1
#endif
namespace tri64e {      // (tri64e.cuh, which wants flash.cuh's tensor core helpers)
inline bool on(int Cz, int HW, bool biased, int n, size_t cs);
inline void runIn(const float* pair, const float* mask, const float* lnS, const float* lnO, const half* wt, half* a, half* b, size_t cs, int n, int np);
inline void runOut(const float* prod, const float* cnS, const float* cnO, const float* lnS, const float* lnO, const half* wo, const half* wg,
                   float* pair, size_t cs, int n, int np);
}
#ifndef LF_MOL1_COMPACT_SCRATCH
#define LF_MOL1_COMPACT_SCRATCH 0
#endif
// Keep the gate at C and the operands and product at least K wide, including
// the center-norm stand-ins. Keep a shared slot shared even across small jobs.
template <class T>
inline size_t triPlaneElements(size_t plane, int C, int K) {
#if LF_MOL1_COMPACT_SCRATCH
  const size_t floor = SHARED_MIN / sizeof(T);
  if (K < C) return plane * C < floor ? plane * K : std::max(plane * K, floor);
#else
  (void)K;
#endif
  return plane * C;
}
template <class T>
void triangle(float* pair, const float* mask, int n, int C, const std::string& pre, bool outgoing,
              bool divideByLength) {
  if (isDeadTriangle(pre)) {
#if LF_GT3_TIN8
    if (outgoing) gout90::FUSE_TIN8 = {};
#endif
    if (tin90::LNH.want) tin90::lnhStandalone();      // (the block before's pair logits, asked of this triangle: made before an update writes the pair - CODEX's finding)
    return;
  }
  if (MASK_ALL_ONES) mask = nullptr;     // every token real: the mask multiplies by one - skipped, in both paths
  size_t pairs = (size_t)n * n;
  // the hidden width H: the projection's 2H columns over two - C in every model but one, Protenix v1's (Helico's) template
  // stack, whose triangle is 128 wide on a 64-channel pair (protenix2's, v2, is 64). Every fused and blocked form below
  // assumes H == C, so a wider triangle takes the unfused form - a 64-channel template stack's own already
  const int HW = (int)(lenW(pre + ".projection") / (2 * (size_t)C));
  if ((size_t)2 * HW * C != lenW(pre + ".projection") || HW <= 0) {
    fprintf(stderr, "%s.projection has %zu elements, not C %d x 2H\n", pre.c_str(), lenW(pre + ".projection"), C); lfExit(1);
  }
  if (HW != C && (mg::splitting(pair) || TIGHT_STACK)) {
    fprintf(stderr, "%s: a triangle %d wide on a %d-channel pair runs unsharded and with room only\n", pre.c_str(), HW, C); lfExit(1);
  }
  // (LNH, trunk.cuh: armed single-track pair logits go to tin90's first call here; run standalone unless this surely reaches tin90)
  if (tin90::LNH.want) {
    const bool route = outgoing && !triangleBiased(pre) && std::is_same_v<T, half> && HW == C && C == 128 && PAIR16 && into(pair) == pair && hopperKernels() &&
                       n >= FUSED_WIDE_MIN_TOKENS && n >= h90TriMin() && !TIGHT_STACK && !mg::splitting(pair) && !shortPair(pairs, C) &&
                       (fp8TriHopper() || !fp8Tensor());
    if (!route) tin90::lnhStandalone();
  }
  // a, b and their product live in a PADDED np x np space per channel, np a multiple of 8, the
  // padding zero: the contraction is unchanged and cuBLAS's GEMM runs twice as fast on an aligned
  // size (1044: 5.4 against 2.7 ms the pair of them; 522 the same). A multiple of 8 is enough for
  // the GEMM, and 32 padded the fused kernels' rows too (68 tokens: 96^2 against 72^2): trunk
  // 76.6 -> 72.3 ms at 68 tokens, 442 -> 438 at 261, 1617 -> 1606 at 522, flat at 150 and 1044
  // (from 640 tokens a multiple of 16: cuBLAS's batched bf16 kernel is 6-16% slower on an odd multiple of 8 - A100 ed4b3a8 / H100A a2144cb)
  int np = triPlane16(n) ? (n + 15) / 16 * 16 : (n + 7) / 8 * 8;
  size_t cs = (size_t)np * np;
  // on a card short of room, in blocks of the output (triangleBlocked): no whole a, product or
  // LayerNorm'd plane - whichever kernels the device would otherwise run
  // (blocking costs time - a fifth of a trunk at 2096 tokens - so only where the whole form's operands,
  // product and gate, five planes, would not fit with room to spare)
  // (whichever form runs gives back the other's buffers first: scratch outlives the call, so a whole form
  // taken while there was room would otherwise sit beside the blocks of the next call, which had none)
  if (HW == C && (shortPair(pairs, C) || TIGHT_STACK || mg::splitting(pair))) {
    // (TIGHT_STACK: a narrower stack - the template's 64 channels - on a trunk short of room, where its own pair is
    // under the threshold but the card is not: its whole form, 1.5 GB at 1530 tokens, was what ran out)
    // (multi-GPU: the blocked form, whose blocks the ranks share)
    if (!triangleWhole<T>(pair, n, C, np)) {
      releaseScratch({ "tri.a", "tri.b", "tri.prod", "tri.norm", "tri.abf", "tri.bbf", "tri.abf16", "tri.bbf16", "tri.pbf", "tri.t2whole", "tri.a8", "tri.b8", "tri.lnplane", "tri.mxrhad64" });
      triangleBlocked<T>(pair, mask, n, C, pre, outgoing, divideByLength, np);
      return;
    }
    releaseScratch({ "trib." });
  }
  std::string pg = projectionGate(pre, C, HW);
  const bool biased = triangleBiased(pre);
  T *a = nullptr, *b = nullptr;
  float* prod = nullptr;          // f32: in f16 the contraction (a sum over n of products) overflows
  auto buffers = [&](bool writesPad = false) {
    a = scratch<T>("tri.a", cs * HW); b = scratch<T>("tri.b", cs * HW); prod = scratch<float>("tri.prod", cs * HW);
    if (np != n && !writesPad) {  // the padding is written by nothing here unless triGateK covers cs
      CK(cudaMemsetAsync(a, 0, cs * HW * sizeof(T), STREAM)); CK(cudaMemsetAsync(b, 0, cs * HW * sizeof(T), STREAM));
    }
  };
  float alpha = divideByLength ? 1.f / n : 1.f, zero = 0.f;
  auto algo = std::is_same_v<T, float> ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
  auto contract = [&]() {         // one n x n GEMM per channel: outgoing P = A B^T, incoming P = B^T A
    if (outgoing)
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, &alpha, b, cudaType<T>(), np,
        cs, a, cudaType<T>(), np, cs, &zero, prod, CUDA_R_32F, np, cs, HW, CUBLAS_COMPUTE_32F, algo));
    else
      CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, np, np, np, &alpha, a, cudaType<T>(), np,
        cs, b, cudaType<T>(), np, cs, &zero, prod, CUDA_R_32F, np, cs, HW, CUBLAS_COMPUTE_32F, algo));
  };
  if constexpr (std::is_same_v<T, half>) {
    // 🔴 AT 128 CHANNELS THE STREAMING KERNELS BEAT THE NARROW ONES on an SM with an A100's shared memory: the input
    // kernel at two row tiles a warp, and the output kernel streaming its weight 16 columns a stage (four blocks an SM)
    // where triOutPK holds the whole 128 x 128 weight (one block an SM, 255 registers, the tensor pipe at 10%). The
    // triangle's kernels 339 -> 313 ms at 494 tokens, the trunk -1.6% there and -1% at 261; 5CAJ with its alignment
    // 1.970 -> 1.967 A, self-templated 0.206 -> 0.207, boltz2/rf3/openbind0 within rounding. ...and on a part with
    // ~100 KB an SM too, measured on Colab's RTX PRO 6000 (sm_120): the triangle's two kernels 742 -> 615 ms of a
    // 988-token fold, the trunk 3185 -> 3063 ms, and -1% of a 2,964-token pass. A T4 (64 KB) keeps the narrow ones; an
    // L4 (100 KB) takes the streaming ones, unmeasured
    const bool wide128 = maxSharedPerSm() >= 96 * 1024 && bf16Tensor();
    bool narrowFused = C == 128 && !wide128 && triFusedFits<__nv_bfloat16>() && !biased;
    // (384 and 512 channels - OpenDDE, IntelliFold-2 - too: their unfused triangle was the LN, a [C, 4C] GEMM, the gate,
    // the centre norm, two GEMMs and a gated add)
    // Template-stack C=64 triangles on Hopper via fused wide BF16 path (AF3_TRI64_WIDE=0 restores unfused).
    static const bool tri64Wide = true;
    bool wide = !biased && HW == C && ((C != 128 && wideTriWidth(C)) || (C == 128 && !narrowFused) ||
                            (C == 64 && tri64Wide && (hopperKernels() || (LF_TRI64_WIDE_SM89 && ccOf() == 89) ||
                             (LF_TRI64_WIDE_SM80 && bf16Kernels() && (ccOf() == 80 || ccOf() == 86) && !(into(pair) == pair && tri64e::on(C, HW, biased, n, cs)))))) && fitsSmem(wideTriFitsSmem(C));
    if (n >= FUSED_WIDE_MIN_TOKENS && wide) {
      // LN, the projection, the gate and the gating linear in one kernel (writing the padding), the f16
      // contraction into f32, then the centre norm, the output projection, the gate and the residual
      // FP8 operands where the card has FP8 tensor instructions (fp8Tensor, at 128 and 256 channels): both directions in
      // the outgoing layout - the incoming one's input kernel reading the pair transposed (RectMap's T) - through an e4m3
      // GEMM into the bf16 product, on a plane padded to 16 (an FP8 GEMM's leading dimensions)
      // Hopper C > 256 (OpenDDE 384, IntelliFold-2 512, Mol-1 320/448): default FP8 ON (AF3_WIDE_FP8=0 disables).
      static const bool wideFp8 = true;
      const bool f8 = C != 64 && bf16Tensor() && (fp8Tensor() || fp8TriHopper()) && !(fp8TriHopper() && C > 256 && !wideFp8);
      // (...a Hopper card: to the next 32 at the padded sizes where cuBLASLt's FP8 contraction is 7%+ faster there than on the
      // odd 16 below - ef2/src/trunk.cuh's table, the same sizes at 128 planes as at 256 (us a call, 128: 272 20 / 288 18, 304
      // 25 / 320 21, 528 81 / 544 65, 688 151 / 704 105). AF3_LP32=0 for 16)
      const int np8 = trianglePlaneSize(n, C);
      const size_t cs8 = (size_t)np8 * np8;
      if (C == tri90::CZ && hopperTriangle16(n)) {
        triangle256Bf16(pair, mask, n, n <= 320 ? ((n + 15) & ~15) : np8, pre, outgoing, alpha, into(pair));
        return;
      }
      if (f8) {
        using F8 = __nv_fp8_e4m3;
        int slots8 = C;
#if LF_MOL1_TMA_LIVE && defined(LF_AF3_MAIN_TU)
        int liveBatch8 = 0;
        if ((C == 320 || C == 448) && PAIR16 && approxAllowed(1) && M.flag("trunk.dialect.pairMixer") &&
            hopperKernels() && fp8TriHopper() && n >= h90TriMin() && !(np8 & 15)) {
          const int padded = live::planes(pre, C);
          if (padded == 64 || padded == 128) {
            liveBatch8 = std::max(8, (live::products(pre, C) + 7) & ~7);
            // Form 2 rounds inputs up to 32. Its fallback writes at most padded.
#if LF_MOL1_TMA_LIVE >= 2
            if (liveBatch8 < padded) slots8 = padded;
#endif
          }
        }
#endif
        __nv_bfloat16* pb = scratch<__nv_bfloat16>("tri.pbf", triPlaneElements<__nv_bfloat16>(cs8, C, slots8));
        // (a Hopper card at 256 channels: ESMFold2's kernels - ef2/src/triin90.cuh, pair90.cuh - the planes e4m3 in one allocation, the
        // output kernel making the gate itself; as ef2/src/trunk.cuh calls them)
        // (a GH200, trunk ms warm: Protenix-2 301 -> 246 at 256 tokens, 1,220 -> 1,020 at 512; Chai-1 216 -> 196, 913 -> 835. 5CAJ
        // with its alignment, the old kernels against these: Protenix-2 pLDDT 94.90 / 94.89 and 0.04 A apart, Chai-1 93.76 / 93.77
        // and 0.04 A)
        if (C == tri90::CZ && PAIR16 && fp8TriHopper() && tri90::use(n)) {      // (chai-1's parallel update: the residual into(pair))
          triangle256(pair, mask, n, np8, pre, outgoing, pb, into(pair));
          return;
        }
        const size_t abElems8 = triPlaneElements<F8>(cs8, C, slots8);
        F8* a8 = scratch<F8>("tri.a8", abElems8); F8* b8 = scratch<F8>("tri.b8", abElems8);
        // (a Hopper card at 128 channels: tin90 without t2 + tout90::runGated - eliminates the t2 write & read;
        //  with FUSE_TIN8, TriOut's toutgTin90K8 also produces TriIn's e4m3 planes in registers, eliminating the 70 MB pair read)
#if LF_GT3_TIN8
        const bool skipGtTin8 = outgoing && gout90::FUSE_TIN8.done &&
                                gout90::FUSE_TIN8.L == n && gout90::FUSE_TIN8.Lp == np8 &&
                                !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
        F8* inA8 = skipGtTin8 ? reinterpret_cast<F8*>(gout90::FUSE_TIN8.a8) : a8;
        F8* inB8 = skipGtTin8 ? reinterpret_cast<F8*>(gout90::FUSE_TIN8.b8) : b8;
        if (outgoing) gout90::FUSE_TIN8 = {};
        const bool skipTin8 = (!outgoing && tout90::FUSE_TIN8.done &&
                               tout90::FUSE_TIN8.a8 == (uint8_t*)a8 && tout90::FUSE_TIN8.b8 == (uint8_t*)b8) || skipGtTin8;
        if (!outgoing) tout90::FUSE_TIN8 = {};
        if (skipGtTin8 && tin90::LNH.want) tin90::lnhStandalone();
#else
        F8* inA8 = a8; F8* inB8 = b8;
        const bool skipTin8 = !outgoing && tout90::FUSE_TIN8.done && tout90::FUSE_TIN8.a8 == (uint8_t*)a8 && tout90::FUSE_TIN8.b8 == (uint8_t*)b8;
        if (skipTin8) tout90::FUSE_TIN8 = {};
#endif
#if defined(LF_AF3_MAIN_TU)
        // (tin90's products in e4m3 as toutgTin90K8H's already are, with its weight)
        static const bool tinE8 = LF_TT8H && haccAllowed();
        tin90::E8_WEIGHT = tinE8 && n >= LF_TT8H_MIN ? tout90::tinE8Weight : nullptr;
        struct Drop { ~Drop() { tin90::E8_WEIGHT = nullptr; } } drop;
#endif
        if (C == 128 && PAIR16 && fp8TriHopper() && into(pair) == pair &&
            (skipTin8 || tin90::run(true, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                    Wh(pre + ".projection"), Wh(pre + ".gate"), nullptr, (uint8_t*)a8, (uint8_t*)b8, nullptr, n, np8, !outgoing))) {
          e8Sat("trunk: triangle planes x1, 128 channels", inA8, cs8 * C, cs8, (size_t)np8, (size_t)n);
          e8Sat("trunk: triangle planes x1, 128 channels", inB8, cs8 * C, cs8, (size_t)np8, (size_t)n);
          const bool fuseTin8 = outgoing && tout90::canFuseTin8(n, np8);
          const int mC = triangleContractM(n) < np8 ? triangleContractM(n) : np8;
          const bool prodE8Dir = outgoing ? ((TRI_PROD8.mode & 1) != 0) : ((TRI_PROD8.mode & 2) != 0);
          bool useProdE8 = false;
          float* prodScPtr = (TRI_PROD8.enabled && prodE8Dir && (prod8Tokens(n) || (mC == np8 && tc8::takes400P8(np8, n, C))) &&
                              tout90::canConsumeProdE8(n, np8, outgoing))
                                 ? TRI_PROD8.lookupOrAdd(pre, useProdE8)
                                 : nullptr;
          const void* lhs = (outgoing && !fuseTin8) ? (const void*)inA8 : (const void*)inB8;
          const void* rhs = (outgoing && !fuseTin8) ? (const void*)inB8 : (const void*)inA8;
          if (useProdE8 && tc8::contract400P8(np8, cs8, C, alpha, lhs, rhs, reinterpret_cast<uint8_t*>(pb), n, prodScPtr)) {}
          else if (useProdE8) triContractTN8(mC, np8, cs8, C, alpha, lhs, rhs, reinterpret_cast<uint8_t*>(pb), CUDA_R_8F_E4M3, prodScPtr);
          else triContractTN(mC, np8, cs8, np8, cs8, C, alpha, lhs, rhs, pb, true, n);
          if (!outgoing && tin90::LNH.deferMode == 4) tin90::lnhFlushDeferred();
          if (fuseTin8) {
            tout90::FUSE_TIN8.a8 = (uint8_t*)a8; tout90::FUSE_TIN8.b8 = (uint8_t*)b8;
          }
          if (!tout90::runGated(true, pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                Wh(pre + ".outputProjection"), Wh(pre + ".gatingLinear"), pair, n, np8,
                                nullptr, nullptr, useProdE8, prodScPtr)) {
            fprintf(stderr, "tin90::run ran and tout90::runGated did not\n"); lfExit(1);
          }
          if (fuseTin8 && !tout90::FUSE_TIN8.done) {
            fprintf(stderr, "tout90::FUSE_TIN8 armed with transposed contraction but did not run\n"); lfExit(1);
          }
          return;
        }
        // (a small sm_120 card or sm_89: the output kernel makes the gate, no t2 is written or read)
        const bool outG8 = into(pair) == pair && live::planes(pre, C) == C && f8a::triOutG8Takes(pb, pair, np8, C);
        const bool skipTinG8 = !outgoing && outG8 && C == 128 && f8a::FUSE_TIN_G8.done &&
                               f8a::FUSE_TIN_G8.a8 == a8 && f8a::FUSE_TIN_G8.b8 == b8 &&
                               f8a::FUSE_TIN_G8.n == n && f8a::FUSE_TIN_G8.np == np8;
        if (skipTinG8) f8a::FUSE_TIN_G8 = {};
        half* t2 = outG8 ? nullptr : scratch<half>("tri.t2whole", cs8 * C);
        RectMap rm; rm.T = !outgoing;
        wideWidth(C, [&](auto width) {
          constexpr int CC = decltype(width)::value, WO = 4;
          // (a B200: pair_tc5.cuh's triInTc where it takes this form)
#if LF_TC5_FP8 && defined(LF_AF3_MAIN_TU)
          const bool tcIn = !skipTinG8 && CC == 128 &&
            (tc5fp8::triInTc2F8Run(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                                   Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, !outgoing) ||
             ptc::triInTcRun(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                             Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, !outgoing));
#else
          const bool tcIn = !skipTinG8 && CC == 128 &&
            ptc::triInTcRun(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                            Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, !outgoing);
#endif
          // (...and tc5wide activation-stationary / wide_tc5.cuh's triWideTc from 256 channels)
#if LF_TC5_WIDE && defined(LF_AF3_MAIN_TU)
          bool tcWide = false;
          if constexpr (CC == 256 || CC == 320 || CC == 384 || CC == 448 || CC == 512)
            if (!skipTinG8 && C == CC && PAIR16)
              tcWide = tc5wide::triInWideRunF8<CC>(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                                   Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"),
                                                   (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, live::planes(pre, C), !outgoing);
          if (!skipTinG8 && !tcWide && CC >= 256 && PAIR16)
            tcWide = glu80::triWide(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                                    Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, CC, !outgoing);
#else
          const bool tcWide = !skipTinG8 && CC >= 256 && PAIR16 &&
            glu80::triWide(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                           Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, cs8, CC, !outgoing);
#endif
          // (an FP8 card: the input kernel itself on e4m3 MMAs, fp8host.cuh - triIn256K's form at 128 channels, half its
          // fragments and stage bytes; the f16-MMA kernels where that form does not apply)
          // ...writing the output gate t2 e4m3 as well (half the bytes the output kernel, at the memory, reads back: AF2's
          // triangleOutK 81 -> 66 ms at 522 residues on the same card)
          // (in t2's own buffer, which is twice the bytes an e4m3 gate wants: no second allocation, and the next call's
          // f16 path finds it at its own size)
          const int K = live::planes(pre, C);
          const bool t28 = !skipTinG8 && !tcIn && CC == 128 && f8a::triIn8Applies(C);
          __nv_fp8_e4m3* t2q = t28 ? reinterpret_cast<__nv_fp8_e4m3*>(t2) : nullptr;
#if LF_TRIPROD8H && defined(LF_AF3_MAIN_TU)
          unsigned* tp8Ovf = nullptr;
          const float* tp8Sc = (t28 && C == 128)
              ? triprod8h::plan(np8, cs8, C, K, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                Wh(pre + ".projection"), a8, b8, pb, &tp8Ovf)
              : nullptr;
          const bool in8 = skipTinG8 || (t28 && (tp8Sc
              ? triprod8h::runIn(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16),
                                 pair, mask, (__nv_fp8_e4m3*)a8, (__nv_fp8_e4m3*)b8, t2q, true, n, np8, cs8, rm, C, tp8Sc)
              : f8a::triIn8(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16),
                            pair, mask, (__nv_fp8_e4m3*)a8, (__nv_fp8_e4m3*)b8, t2q, true, n, np8, cs8, rm, C)));
          const bool fuseTinG8 = outgoing && outG8 && in8 && !tp8Sc && f8a::toutTinG8Takes(pb, pair, a8, b8, n, np8);
          const bool fuseGinG8 = !outgoing && outG8 && in8 && !tp8Sc && f8a::toutGinP16Takes(pb, pair, n);
#else
          const bool in8 = skipTinG8 || (t28 &&
            f8a::triIn8(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), pair, mask,
                        (__nv_fp8_e4m3*)a8, (__nv_fp8_e4m3*)b8, t2q, true, n, np8, cs8, rm, C));
          const bool fuseTinG8 = outgoing && outG8 && in8 && f8a::toutTinG8Takes(pb, pair, a8, b8, n, np8);
          const bool fuseGinG8 = !outgoing && outG8 && in8 && f8a::toutGinP16Takes(pb, pair, n);
#endif
          // (a Hopper card: tin90.cuh - the planes e4m3, the gate f16)
          const bool in90 = !tcIn && !in8 && CC == 128 &&
            tin90::run(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                       Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), (uint8_t*)a8, (uint8_t*)b8, t2, n, np8, !outgoing);
#if LF_MXFP8_TRIIN_SM12 && defined(LF_AF3_MAIN_TU)
          const bool inMx12 = !tcIn && !tcWide && !in8 && !in90 && CC >= 256 && C == CC &&
            mx8ti12::run(pre, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                         Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"),
                         a8, b8, t2, n, np8, cs8, C, K, !outgoing);
#else
          constexpr bool inMx12 = false;
#endif
#if LF_TRI_WIDE_ADA && defined(LF_AF3_MAIN_TU)
          const bool inAda = !tcIn && !tcWide && !in8 && !in90 && !inMx12 && CC >= 256 && C == CC &&
            triwa::runIn(pre, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                         Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"),
                         a8, b8, t2, n, np8, cs8, C, K, !outgoing);
#else
          constexpr bool inAda = false;
#endif
          int inputPlanes = 0;
#if LF_MOL1_TMA_LIVE && defined(LF_AF3_MAIN_TU)
          int products = K;
          if constexpr (CC == 320 || CC == 448) {
            if (liveBatch8 && !outG8 && !in8 && !inAda && !inMx12 && !tcWide && t2) {
              products = liveBatch8;
#if LF_MOL1_TMA_LIVE >= 2
              inputPlanes = (products + 31) & ~31;
#endif
            }
          }
#endif
          ScopedSet<const void*> wideT2E8Guard(toutw90::WIDE_T2_E8_PTR, nullptr);
          if (!tcIn && !tcWide && !in8 && !in90 && !inMx12 && !inAda && !triInGemm<CC, F8>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                 pre, a8, b8, t2, n, np8, cs8, !outgoing, inputPlanes)) {
            const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
            RectMap rmIn = rm; if (K < C) rmIn.ab1 = K / 8;
            wideWarps<CC>(C, [&](auto warps) {
              constexpr int WI = decltype(warps)::value;
              WITH_PAIR_T(
                static LF_TLS bool attr = false;
                constexpr auto kern = triIn256For<CC, WI, F8, PT>();
                if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
                kern<<<(unsigned)((cs8 + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
                  pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, a8, b8, t2, n, np8, cs8, nullptr, rmIn, /*m8tile=*/false));
            });
          }
#if LF_MOL1_TMA_LIVE && defined(LF_AF3_MAIN_TU)
          if constexpr (CC == 320 || CC == 448) {
            if (products < K) {
#if LF_MOL1_TMA_LIVE >= 3
              triContractTN(np8, cs8, products, alpha, outgoing ? a8 : b8, outgoing ? b8 : a8, pb, true);
#else
              fp8GemmTN(np8, np8, np8, alpha, outgoing ? b8 : a8, np8, (long long)cs8,
                        outgoing ? a8 : b8, np8, (long long)cs8, pb, np8, (long long)cs8, products);
#endif
              const float* g = W(pre + ".centerNormScale");
              const float* z = W(pre + ".centerNormOffset");
              const half* w = Wh(pre + ".outputProjection");
              const bool direct = toutw90::run<CC>(PAIR16, pb, g, z, w, t2, into(pair), n, np8, K, products);
              if (!direct) {
                toutw90::zeroPlanes(pb, cs8, products, K);
                triangleOutRun<CC, WO, __nv_bfloat16>(pb, g, z, w, t2, into(pair), n, np8, nullptr, {}, nullptr, true, K);
              }
#ifdef LF_MOL1_TMA_LOG
              if (!capturingNow()) fprintf(stderr, "mol1-tma %s n=%d width=%d padded=%d input=%d batch=%d direct=%d\n",
                  pre.c_str(), n, C, K, inputPlanes ? inputPlanes : K, products, (int)direct);
#endif
              return;
            }
          }
#endif
          // (incoming P[i][j] = sum_k a[k][j] b[k][i]: with the transposed operands, sum_k b'[i][k] a'[j][k];
          //  outgoing with fuseTinG8 swaps operands to produce prodT[c][j][i] = pb[c][i][j] for contiguous incoming a/b stores)
#if LF_TRIPROD8H && defined(LF_AF3_MAIN_TU)
          if (tp8Sc && in8)
            triprod8h::runProd(np8, cs8, K, alpha, outgoing ? a8 : b8, outgoing ? b8 : a8, pb, tp8Sc + 2 * C, tp8Ovf);
          else if (outgoing && !fuseTinG8) triContractTN(np8, cs8, K, alpha, a8, b8, pb, f8);
          else triContractTN(np8, cs8, K, alpha, b8, a8, pb, f8);
#else
          if (outgoing && !fuseTinG8) triContractTN(np8, cs8, K, alpha, a8, b8, pb, f8);
          else triContractTN(np8, cs8, K, alpha, b8, a8, pb, f8);
#endif
          if (fuseTinG8) {
            f8a::toutTinG8(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), pb, pair, a8, b8, n, np8);
          } else if (fuseGinG8) {
            if (f8a::FUSE_GIN_G8.h16 && f8a::FUSE_GIN_G8.pvOvf) fl90::PV_HACC_USED = true;
            f8a::toutGinP16(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), pb, pair, n, np8);
          } else if (outG8) {
            if (!in8) { fprintf(stderr, "triOutG8K wants triIn8K\n"); lfExit(1); }
            f8a::triOutG8(pre, triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), pb, pair, n, np8, !outgoing);
          } else if (in8 || inAda) triangleOutRun<CC, WO, __nv_bfloat16, __nv_fp8_e4m3>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                                        Wh(pre + ".outputProjection"), reinterpret_cast<__nv_fp8_e4m3*>(t2), into(pair), n, np8, nullptr, {}, nullptr, true, K);
          else triangleOutRun<CC, WO, __nv_bfloat16>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                     Wh(pre + ".outputProjection"), t2, into(pair), n, np8, nullptr, {}, nullptr, true, K);
        });
        return;
      }
      // Form BF16 planes directly and compute the gate with the output to avoid storing t2 (GH200 62bbeb0 / H100A a8ee80f).
      if (C == 128 && PAIR16 && bf16Tensor() && into(pair) == pair && hopperKernels() && n >= h90TriMin()) {
        __nv_bfloat16* a16 = scratch<__nv_bfloat16>("tri.abf16", cs8 * C);
        __nv_bfloat16* b16 = scratch<__nv_bfloat16>("tri.bbf16", cs8 * C);
        const bool skipTin = !outgoing && tout90::FUSE_TIN16.done && tout90::FUSE_TIN16.a16 == a16 && tout90::FUSE_TIN16.b16 == b16;
        if (skipTin) tout90::FUSE_TIN16 = {};
        if (skipTin || tin90::run16(true, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                    Wh(pre + ".projection"), Wh(pre + ".gate"), a16, b16, n, np8, !outgoing)) {
          __nv_bfloat16* pb16 = scratch<__nv_bfloat16>("tri.pbf", cs8 * C);
          const bool fuseTin = outgoing && tout90::canFuseTin16(n, np8);
          const int mC = triangleContractM(n) < np8 ? triangleContractM(n) : np8;
          if (outgoing && !fuseTin) triContractTN(mC, np8, cs8, np8, cs8, C, alpha, a16, b16, pb16, false);
          else triContractTN(mC, np8, cs8, np8, cs8, C, alpha, b16, a16, pb16, false);
          if (!outgoing && tin90::LNH.deferMode == 4) tin90::lnhFlushDeferred();
          if (fuseTin) {
            tout90::FUSE_TIN16.a16 = a16; tout90::FUSE_TIN16.b16 = b16;
          }
          if (!tout90::runGated(true, pb16, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                Wh(pre + ".outputProjection"), Wh(pre + ".gatingLinear"), pair, n, np8)) {
            fprintf(stderr, "tin90::run16 ran and tout90::runGated did not\n"); lfExit(1);
          }
          if (fuseTin && !tout90::FUSE_TIN16.done) {
            fprintf(stderr, "tout90::FUSE_TIN16 armed with transposed contraction but did not run\n"); lfExit(1);
          }
          return;
        }
      }
      half* t2 = scratch<half>("tri.t2whole", cs * C);
      if (bf16Tensor()) {
        // as the 128-channel path: a, b and the product in bf16, the product half the bytes both ways
        wideWidth(C, [&](auto width) {
          constexpr int CC = decltype(width)::value, WO = 4;
          const int K = live::planes(pre, C);
          // The packed center norm still needs the two groups of stand-ins.
          // Their A and B weights are zero, so only contract the live prefix.
          int products = K;
#if LF_TRIOUT80_COMPACT && LF_TRIOUT80_I8 && LF_TRIOUT80_F16 && !LF_TRI_BEAN80
          if constexpr (CC == 320 || CC == 448) {
            if (C == CC && approxAllowed(1) && (K == 64 || K == 128) && PAIR16 && ccOf() == 80 && bf16Kernels() && n >= 160 &&
                !(np & 7) && !(((uintptr_t)t2 | (uintptr_t)into(pair)) & 15))
              products = std::max(1, live::products(pre, C));
          }
#endif
          const size_t elems = triPlaneElements<__nv_bfloat16>(cs, C, products < K ? K : C);
          __nv_bfloat16 *ab, *bb, *pb;
          auto reservePlanes = [&](size_t count) {
            ab = scratch<__nv_bfloat16>("tri.abf", count);
            bb = scratch<__nv_bfloat16>("tri.bbf", count);
            pb = scratch<__nv_bfloat16>("tri.pbf", count);
          };
          reservePlanes(elems);
          if (products < K && ((uintptr_t)pb & 15)) {
            products = K;
            if (elems < cs * C) reservePlanes(cs * C);
          }
#if LF_TRICONTRACT_H16_SM12
          // (a 5090 / GB10 under --approx: a and b f16 at the weights' per-channel scale, th16h.cuh's contraction, the same output)
          if constexpr (CC == 128) {
            unsigned* h16ovf = nullptr;
            const float* h16sc = (C == 128 && HW == C && wideTriInWarps(C) == TRIIN_TWO_TILES)
              ? th16::plan(np, cs, C, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pre + ".projection"),
                           ab, bb, pb, &h16ovf)
              : nullptr;
            if (h16sc) {
              half* ah = reinterpret_cast<half*>(ab);
              half* bh = reinterpret_cast<half*>(bb);
#if LF_TRIIN_H16_SM12 && defined(LF_AF3_MAIN_TU)
              if (triinh16::runImpl<half>(pre, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                          Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), h16sc,
                                          ah, bh, t2, n, np, cs, K, h16ovf)) {
                th16::run(outgoing, np, cs, K, alpha, ah, bh, pb, h16sc, C, h16ovf);
                triangleOutRun<CC, WO, __nv_bfloat16>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                      Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, {}, nullptr, true, K);
                return;
              }
#endif
              const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
              constexpr size_t smIn = wideTriInSmemW(128, TRIIN_TWO_TILES);
              const unsigned nbIn = (unsigned)((cs + triInRowsOf(TRIIN_TWO_TILES) - 1) / triInRowsOf(TRIIN_TWO_TILES));
              const unsigned ntIn = (unsigned)(32 * triInWarpsOf(TRIIN_TWO_TILES));
              if (PAIR16) {
                static LF_TLS bool attr16 = false;
                if (!attr16) { smemAttr((triIn256K<128, 4, half, 1, false, P16, 2, 4, half, true>), (int)smIn); attr16 = true; }
                triIn256K<128, 4, half, 1, false, P16, 2, 4, half, true><<<nbIn, ntIn, smIn, STREAM>>>(
                    pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ah, bh, t2,
                    n, np, cs, h16sc, RectMap{});
              } else {
                static LF_TLS bool attr32 = false;
                if (!attr32) { smemAttr((triIn256K<128, 4, half, 1, false, float, 2, 4, half, true>), (int)smIn); attr32 = true; }
                triIn256K<128, 4, half, 1, false, float, 2, 4, half, true><<<nbIn, ntIn, smIn, STREAM>>>(
                    pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ah, bh, t2,
                    n, np, cs, h16sc, RectMap{});
              }
              th16::run(outgoing, np, cs, K, alpha, ah, bh, pb, h16sc, C, h16ovf);
              triangleOutRun<CC, WO, __nv_bfloat16>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                    Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, {}, nullptr, true, K);
              return;
            }
          }
#endif
          // (the GEMM-shaped input kernel where this device has its shared memory; else triIn256K)
          // (512 channels on an A100 - IntelliFold-2: trii8.cuh's INT8 form at two blocks an SM, ahead of the GEMM-shaped kernel
          // and its LN pass - 2.30 ms at 512 tokens and 8.47 at 1,024, where triInGemmK<512> alone is 2.9 and 13.4)
          const bool skipTin80 = !outgoing && CC == 128 && pairfuse80::FUSE_TIN.done &&
                                 pairfuse80::FUSE_TIN.a == ab && pairfuse80::FUSE_TIN.b == bb &&
                                 pairfuse80::FUSE_TIN.t2 == t2 && pairfuse80::FUSE_TIN.np == np &&
                                 pairfuse80::FUSE_TIN.cs == cs;
          if (skipTin80) pairfuse80::FUSE_TIN = {};
          bool i8In = skipTin80;
          if constexpr (CC == 128 && LF_TRIIN128_I8) {
            if (!i8In && C == 128 && PAIR16 && int8Asked() &&
                triin128_i8::run(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                 pre, ab, bb, t2, n, np, cs, products)) {
              i8In = true;
            }
          }
          if constexpr (CC == 512 || CC == 448 || CC == 384 || CC == 320)      // (320 and 448: Mol-1)
          if (!i8In && C == CC && PAIR16 && int8Asked() &&
              triin80::run<CC>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                               pre, ab, bb, t2, n, np, cs, products)) {
            i8In = true;
          }
          if constexpr (CC == 512 || CC == 448 || CC == 384 || CC == 320)      // (320 and 448: Mol-1)
          if (!i8In && C == CC && PAIR16 && int8Asked() && smHolds(2, tri8::smem<CC>()) && tri8::wavesFilled512((size_t)np * np)) {
            const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
            const unsigned char* wq = i8Packed(pre + ".tri8", tri8::packedBytes<CC>(), [&](unsigned char* d) { tri8::pack<CC>(wt, d); });
            tri8::run<P16, __nv_bfloat16, CC>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wq, ab, bb, t2, n, np, cs, RectMap{}, nullptr, (products + 31) & ~31);
            i8In = true;
          }
#if LF_TC5_FP16 && defined(LF_AF3_MAIN_TU)
          if constexpr (CC == 128)
            if (!i8In && C == 128 && K == 128 && tc5f16::triInTc16Run(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                                                       Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), ab, bb, t2, n, np, cs))
              i8In = true;
#endif
#if LF_TC5_WIDE && defined(LF_AF3_MAIN_TU)
          if constexpr (CC == 256 || CC == 320 || CC == 384 || CC == 448 || CC == 512)
            if (!i8In && C == CC && PAIR16 &&
                tc5wide::triInWideRunBf16<CC>(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                              Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"),
                                              ab, bb, t2, n, np, cs, K, false))
              i8In = true;
#endif
          ScopedSet<const void*> wideT2E8Guard(toutw90::WIDE_T2_E8_PTR, nullptr);
          if (i8In) {} else
          if (!triInGemm<CC, __nv_bfloat16>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                           pre, ab, bb, t2, n, np, cs, false, products)) {
            const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
            // (256 channels on an A100: trii8.cuh's INT8 form - ESMFold2's, 1.37-1.41x of triIn256K from 512 tokens)
            if (CC == 256 && C == 256 && PAIR16 && int8Asked() && smHolds(4, tri8::smem<256>())) {
              const unsigned char* wq = i8Packed(pre + ".tri8", tri8::packedBytes<256>(), [&](unsigned char* d) { tri8::pack<256>(wt, d); });
              tri8::run<P16, __nv_bfloat16, 256>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wq, ab, bb, t2, n, np, cs, RectMap{}, nullptr, K);
            } else
            if (!(C == 128 && triInSets(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ab, bb, t2, n, np, cs, nullptr)))
#if LF_TRIIN_H16_SM12 && defined(LF_AF3_MAIN_TU)
            if (!(CC == 128 && C == 128 && HW == C && n <= 640 &&
                  triinh16::runImpl<__nv_bfloat16>(pre, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                                                   Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), nullptr,
                                                   ab, bb, t2, n, np, cs, K, nullptr)))
#endif
            wideWarps<CC>(C, [&](auto warps) {
              constexpr int WI = decltype(warps)::value;
              RectMap rmIn{}; if (products < C) rmIn.ab1 = (products + 7) / 8;
              WITH_PAIR_T(
                static LF_TLS bool attr = false;
                constexpr auto kern = triIn256For<CC, WI, __nv_bfloat16, PT>();
                if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
                kern<<<(unsigned)((cs + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
                  pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, ab, bb, t2, n, np, cs, nullptr, rmIn, /*m8tile=*/false));
            });
          }
          triContractBf16(outgoing, np, cs, products, alpha, ab, bb, pb);
#if LF_TRIOUT80_COMPACT && LF_TRIOUT80_I8 && LF_TRIOUT80_F16 && !LF_TRI_BEAN80
          if constexpr (CC == 320 || CC == 448) {
            if (products < K) {
              triout80::runCompact<CC>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                       Wh(pre + ".outputProjection"), t2, into(pair), n, np, K, products);
              return;
            }
          }
#endif
          bool outFused80 = false;
          if constexpr (CC == 128) {
            if (into(pair) == pair) {
              if (outgoing)
                outFused80 = pairfuse80::runToutTin(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                    Wh(pre + ".outputProjection"), t2, pair, ab, bb, n, np, cs, K);
              else
                outFused80 = pairfuse80::runToutGin(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                    Wh(pre + ".outputProjection"), t2, pair, n, np, cs, K);
            }
          }
          if (!outFused80)
            triangleOutRun<CC, WO, __nv_bfloat16>(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"),
                                                  Wh(pre + ".outputProjection"), t2, into(pair), n, np, nullptr, {}, nullptr, true, K);
        });
        return;
      }
      const half* wt = triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16);
      a = scratch<T>("tri.a", cs * C); b = scratch<T>("tri.b", cs * C); prod = scratch<float>("tri.prod", cs * C);
      wideWidth(C, [&](auto width) {
        constexpr int CC = decltype(width)::value, WO = 4;
        wideWarps<CC>(C, [&](auto warps) {
          constexpr int WI = decltype(warps)::value;
          WITH_PAIR_T(
            static LF_TLS bool attr = false;
            constexpr auto kern = triIn256For<CC, WI, half, PT>();
            if (!attr) { smemAttr(kern, (int)wideTriInSmemW(CC, WI)); attr = true; }
            kern<<<(unsigned)((cs + triInRowsOf(WI) - 1) / triInRowsOf(WI)), 32 * triInWarpsOf(WI), wideTriInSmemW(CC, WI), STREAM>>>(
              pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), wt, a, b, t2, n, np, cs, nullptr, RectMap{}, /*m8tile=*/false));
        });
        contract();
        triangleOutRun<CC, WO>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), Wh(pre + ".outputProjection"), t2, into(pair), n, np);
      });
      return;
    }
    if (!biased && HW == C && C == 128 && triFusedFits<__nv_bfloat16>()) {   // see fusedtriangle.cuh
      half* t2 = scratch<half>("tri.t2whole", cs * C);
      // a, b and the contraction's product in bf16: f32's range at half the bytes (f16's
      // range is what overflowed), AF3's own activation precision
      __nv_bfloat16* ab = scratch<__nv_bfloat16>("tri.abf", cs * C);
      __nv_bfloat16* bb = scratch<__nv_bfloat16>("tri.bbf", cs * C);
      __nv_bfloat16* pb = scratch<__nv_bfloat16>("tri.pbf", cs * C);
      // (a small pair: the kernels in warp sets, fused256.cuh's triInSets)
      if (!triInSets(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                     triInTiles(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, 16), ab, bb, t2, n, np, cs, nullptr))
        triIn128(pair, mask, pre, pg, ab, bb, t2, n, np, cs);
      triContractBf16(outgoing, np, cs, C, alpha, ab, bb, pb);
      if (!triOutSets(pb, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), Wh(pre + ".outputProjection"), nullptr, t2,
                      into(pair), n, np, cs))
        triOut128(pb, pre, t2, into(pair), n, np, cs);
      return;
    }
  }
  if constexpr (std::is_same_v<T, half>) {
    if (into(pair) == pair && tri64e::on(C, HW, biased, n, cs)) {      // (tri64e.cuh: each side of the product in one kernel)
      buffers(true);
      tri64e::runIn(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pg), a, b, cs, n, np);
      contract();
      tri64e::runOut(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                     Wh(pre + ".outputProjection"), Wh(pre + ".gatingLinear"), pair, cs, n, np);
      return;
    }
  }
  size_t rowsPer = std::max<size_t>(1, CHUNK / (4 * HW));
  if (pairs > rowsPer && lever("tri.pgWhole", pairs * 4 * HW * sizeof(T), {"tri.pg"})) rowsPer = pairs;   // (as the transition's)
  buffers(std::is_same_v<T, half> && rowsPer >= pairs && (HW & 31) == 0 && (np & 1) == 0);
  T* norm = scratch<T>("tri.norm", pairs * C);
  T* pgOut = scratch<T>("tri.pg", std::min(rowsPer, pairs) * 4 * HW);
  for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {
    size_t rows = std::min(rowsPer, pairs - r0);
    lnPairRows<T>(pair, r0, norm + r0 * C, rows, C, pre + ".leftNormInputScale", pre + ".leftNormInputOffset");
    linear<T, T>(norm + r0 * C, pgOut, rows, C, 4 * HW, pg);
    if (biased) triBias<T>(pgOut, projectionGateBias(pre, HW), rows, 4 * HW);
    if (std::is_same_v<T, half> && r0 == 0 && rows == pairs && (HW & 31) == 0 && (np & 1) == 0) {
      triGateK<T><<<dim3((unsigned)((cs + 63) / 64), (unsigned)(HW / 32)), dim3(32, 8), 0, STREAM>>>(
        pgOut, mask, a, b, r0, rows, HW, cs, n, np);
    } else {
      unsigned gc = std::is_same_v<T, half> && (HW & 63) == 0 ? (unsigned)(HW / 64) : (unsigned)((HW + 31) / 32);
      triGateK<T><<<dim3((unsigned)((rows + 31) / 32), gc), dim3(32, 8), 0, STREAM>>>(
        pgOut, mask, a, b, r0, rows, HW, cs, n, np);
    }
  }
  contract();
  rowsPer = std::max<size_t>(1, CHUNK / std::max(C, HW));
  T* centred = scratch<T>("tri.centred", std::min(rowsPer, pairs) * HW);
  T* t1 = scratch<T>("tri.t1", std::min(rowsPer, pairs) * C);
  T* t2 = scratch<T>("tri.t2", std::min(rowsPer, pairs) * C);
  for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {
    size_t rows = std::min(rowsPer, pairs - r0);
    if (fitsSmem((size_t)HW * 33 * 4)) {   // C * 33 floats of shared memory: past the 48 KB default from C = 373 (IntelliFold-2's 512)
      launchCenterNorm<T>(prod, centred, r0, rows, HW, cs, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), n, np);
    } else {
      centerNormStreamK<T><<<(unsigned)((rows + 31) / 32), dim3(32, 8), 0, STREAM>>>(prod, centred, r0,
        rows, HW, cs, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), n, np);
    }
    linear<T, T>(centred, t1, rows, HW, C, pre + ".outputProjection");
    linear<T, T>(norm + r0 * C, t2, rows, C, C, pre + ".gatingLinear");
    if (biased) { triBias<T>(t1, pre + ".outputProjectionBias", rows, C); triBias<T>(t2, pre + ".gatingLinearBias", rows, C); }
    WITH_PAIR_T(
      size_t gw = std::is_same_v<T, half> && std::is_same_v<PT, P16> && ((rows * C) & 7) == 0 ? (rows * C) >> 3
                : std::is_same_v<T, half> && std::is_same_v<PT, float> && ((rows * C) & 3) == 0 ? (rows * C) >> 2 : rows * C;
      gatedAddK<T, PT><<<blocks(gw), 256, 0, STREAM>>>(pairRow(into(pair), r0, C), t1, t2, rows * C));
  }
}

// ---------------------------------------------------------------- transition
#include "fusedtransition.cuh"
#include "mx8trans12.h"
#if LF_MXFP8_TRANS_SM12 && defined(LF_AF3_MAIN_TU)
#include "mx8trans12host.cuh"
#endif
#include "mx8wide12.h"
#if LF_MXFP8_WIDE_SM12 && defined(LF_AF3_MAIN_TU)
#include "mx8wide12host.cuh"
#endif
#include "trans_wide_ada.h"
#if LF_TRANS_WIDE_ADA && defined(LF_AF3_MAIN_TU)
#include "trans_wide_ada_host.cuh"
#endif
#include "glu90.cuh"
#include "glu80.cuh"
#include "../../ef2/src/transi8.cuh"
#include "gridi8.cuh"
#if LF_MX8_HYBTRANS12 && defined(LF_AF3_MAIN_TU)
#include "mx8hyb12host.cuh"
#endif
#include "tc5glu.h"
#if LF_TC5_GLU_WIDE && defined(LF_AF3_MAIN_TU)
#include "tc5gluhost.cuh"
#endif
#include "glu256_80.h"
#if LF_GLU256_80 && defined(LF_AF3_MAIN_TU)
#include "glu256_80host.cuh"
#endif
template <class T>
// rowsMost: the most rows this call site is ever handed (an MSA's trunk.Smax x tokens) - its whole-rows levers are
// decided against that, so a pass with few rows cannot take room a later pass with more needs elsewhere; NEVER_WHOLE
// for a call site that always takes its rows in chunks
void transition(float* x, size_t rows, int C, int factor, const std::string& pre, T* xnGiven = nullptr, size_t rowsMost = 0) {
  if (isDeadTransition(pre)) return;
  const bool neverWhole = rowsMost == NEVER_WHOLE;
  if (neverWhole) rowsMost = rows;
  // the width is the weight's (OpenDDE's refiner is factor 2 where its trunk is 4)
  (void)factor;
  size_t w1 = lenW(pre + ".transition1");
  if (w1 % (2 * (size_t)C)) { fprintf(stderr, "%s.transition1 has %zu elements, not C %d x 2I\n", pre.c_str(), w1, C); lfExit(1); }
  int I = (int)(w1 / (2 * (size_t)C));
  // Keep the last trunk pair transition on the existing 16-bit paths, including when another
  // 8-bit implementation would take the call after the first one declines it.
  const bool last16 = std::is_same_v<T, half> && !xnGiven && lastTrunkTransition(pre);
#if LF_MX8_HYBTRANS12 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !last16 && mx8hyb12::run(x, into(x), rows, C, I, pre)) return;
#endif
  // (the fused 128-channel kernel adds in place, so not under a redirected residual - nothing parallel is 128 wide)
  // (an FP8 card at 128 channels under --approx: the transition on e4m3 MMAs, fp8host.cuh's SwiGLU form; else the f16 fused kernel)
#if LF_MXFP8_TRANS_SM12 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !last16 && !RESIDUAL_INTO && mx8tr12::run(x, rows, C, I, pre)) return;
#endif
#if LF_MXFP8_WIDE_SM12 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !last16 && mx8w12::run(x, into(x), rows, C, I, pre)) return;
#endif
#if LF_TRANS_WIDE_ADA && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !last16 && trans_wide_ada::run(x, into(x), rows, C, I, pre)) return;
#endif
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !last16 && !RESIDUAL_INTO && f8a::transition8(x, rows, C, I, pre)) return;
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !RESIDUAL_INTO && fusedTransition(x, rows, C, I, pre)) return;
#if LF_TC5_GLU_WIDE && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && tc5glu::run(x, into(x), rows, C, I, pre, neverWhole, rowsMost)) return;
#endif
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C == tri90::CZ && (I == tri90::TI || I == 512) && rows >= (size_t)h90Min() * h90Min() && hopperKernels()) {
    // Hopper, C=256, I=1024 (Protenix-2): single fused wgmma SwiGLU kernel (no [rows, 1024] HBM round-trip)
    // (...with its e4m3 up-projection where the card's FP8 forms are on, as ESMFold2 runs it: that form measured FREE there - the
    // same seed 0.07 A from --no-fp8, pLDDT -0.00, dev/ef2.md - and here: Protenix-2 on 5CAJ with its alignment 94.89 with glu90,
    // 94.87 f16, 95.02 e4m3, each within 0.03 A of the first. A GH200, warm trunk: 245 -> 225 (f16) -> 214 ms at 256 tokens,
    // 1,020 -> 944 -> 907 at 512. Chai-1's parallel updates come this way since the kernels took a residual of their own (dst).)
    tri90::transition(x, rows, pre + ".", !last16, into(x), I);  // (chai-1's parallel update: the residual into(x); its hidden width 512)
    return;
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !PAIR16 && glu90::use8Float(C, I, rows) && !last16) {
    // Hopper float MSA track (Mol-1 C=192 I=768, optional Chai-1 C=256): LN->e4m3 + glu90Fp8K + FP8->FP32 residual down-proj.
    const size_t rowsPer = std::max<size_t>(glu90::BM, std::min<size_t>((size_t)65536, ((size_t)1 << 29) / I / glu90::BM * glu90::BM));
    const size_t chunk = std::min(rowsPer, rows);
    uint8_t* x8 = scratch<uint8_t>("tr.x8", chunk * C);
    uint8_t* gated8 = scratch<uint8_t>("tr.gated8", chunk * I);
    float* dst = into(x);
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      glu90::upDown8Float(x + r0 * C, dst + r0 * C, r, C, I, pre, x8, gated8);
      e8Sat("trunk: msa transition LN (tr.x8)", x8, r * C);
      e8Sat("trunk: msa transition gated (tr.gated8)", gated8, r * I);
    }
    return;
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && !PAIR16 && glu90::use16Float(C, I, rows)) {
    // 100% 16-bit Hopper float MSA track (--no-fp8 Mol-1 C=192 I=768): floatToBf16StatsK + glu90K + bf16->f32 residual.
    const size_t rowsPer = std::max<size_t>(glu90::BM, std::min<size_t>((size_t)65536, ((size_t)1 << 28) / I / glu90::BM * glu90::BM));
    const size_t chunk = std::min(rowsPer, rows);
    using B16 = __nv_bfloat16;
    B16* xbf = scratch<B16>("tr.xbf", chunk * C);
    B16* gated = scratch<B16>("tr.gatedbf", chunk * I);
    float* dst = into(x);
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      glu90::upDown16Float(x + r0 * C, dst + r0 * C, r, C, I, pre, xbf, gated);
    }
    return;
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C >= 256 && glu90::use8(C, I, rows) && !last16) {
    // Hopper, a bf16 wide pair with FP8 on: LN->e4m3 + persistent ping-pong wgmma m64n256k32 SwiGLU.
    // Default writes e4m3 gated at x2 (max +-224, no clipping) -> fp8GemmTN; AF3_GLU90_DOWN8=0 keeps bf16 down-projection.
    using B16 = __nv_bfloat16;
    // Align only the chunk limit: TMA masks the final partial tile so it shares the body launch and down-proj (H100A 5e1ac52).
    const size_t rowsPer = std::max<size_t>(glu90::BM, ((size_t)1 << 29) / I / glu90::BM * glu90::BM);
    const size_t chunk = std::min(rowsPer, rows);
    uint8_t* x8 = scratch<uint8_t>("tr.x8", chunk * C);
    if (glu90::down8On(C)) {
      uint8_t* gated8 = scratch<uint8_t>("tr.gated8", chunk * I);
      for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
        size_t r = std::min(rowsPer, rows - r0);
        glu90::upDown8(reinterpret_cast<const B16*>(pairRow(x, r0, C)), reinterpret_cast<B16*>(pairRow(into(x), r0, C)),
                       r, C, I, pre, x8, gated8);
        e8Sat("trunk: pair transition LN (tr.x8)", x8, r * C);
        e8Sat("trunk: pair transition gated (tr.gated8)", gated8, r * I);
      }
    } else {
      B16* gated = scratch<B16>("tr.gatedbf", chunk * I);
      for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
        size_t r = std::min(rowsPer, rows - r0);
        glu90::up8Bf16(reinterpret_cast<const B16*>(pairRow(x, r0, C)), r, C, I, pre, x8, gated);
        linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
      }
    }
    return;
  }
  // The preceding 8-bit transitions finish with tr.x8 and tr.gated8 on this
  // stream. Give the last 16-bit transition at most half as many rows in
  // the same bytes. Distinct tr.* names would take distinct scratch slots.
  auto lastChunk = [rows, I](size_t tile) {
    const size_t bound = std::min(rows / 2, (size_t(1) << 27) / I);
    return std::max(tile, bound / tile * tile);
  };
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C >= 256 && glu90::use16Hacc(C, I, rows)) {
    using B16 = __nv_bfloat16;
    if (glu90::tryFusedWide16(reinterpret_cast<const B16*>(pairRow(x, 0, C)), reinterpret_cast<B16*>(pairRow(into(x), 0, C)), rows, C, I, pre)) return;
    static const bool useDown = false;
    const bool reuse = fp8Asked90() && last16;
    // On short-of-room paths keep both temporary matrices within the per-buffer budget.
    // A narrowing transition can have more columns in tr.x16 than in tr.gatedbf.
    const int width = SCRATCH_DIRECT ? std::max(C, I) : I;
    const size_t rowsPer = reuse ? lastChunk(128) : std::max<size_t>(128, ((size_t)1 << 29) / width / 128 * 128);
    const size_t chunk = std::min(rowsPer, rows);
    half* x16 = scratch<half>(reuse ? "tr.x8" : "tr.x16", chunk * C);
    if (useDown) {
      half* gated16 = scratch<half>(reuse ? "tr.gated8" : "tr.gated16", chunk * I);
      for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
        size_t r = std::min(rowsPer, rows - r0);
        glu90::upDown16Hacc(reinterpret_cast<const B16*>(pairRow(x, r0, C)), reinterpret_cast<B16*>(pairRow(into(x), r0, C)),
                            r, C, I, pre, x16, gated16);
      }
    } else {
      B16* gated = scratch<B16>(reuse ? "tr.gated8" : "tr.gatedbf", chunk * I);
      for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
        size_t r = std::min(rowsPer, rows - r0);
        glu90::up16HaccBf16(reinterpret_cast<const B16*>(pairRow(x, r0, C)), r, C, I, pre, x16, gated);
        linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
      }
    }
    return;
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && C >= 256 && glu90::use(C, I, rows)) {
    // Hopper, a bf16 pair: the widening as a wgmma GEMM with the LayerNorm folded into it (glu90.cuh), then the second GEMM into the
    // pair as below. Rows a chunk within the same 512M-element budget for the [rows, I] gated activation
    using B16 = __nv_bfloat16;
    // (all the rows in one chunk where they fit the budget: rounding a single chunk down to BM rows launched every
    // transition twice, the second for a tail of fewer than BM rows - NEON's 450aa28a)
    const bool reuse = fp8Asked90() && last16;
    const size_t budget = ((size_t)1 << 29) / I;
    const size_t rowsPer = reuse ? lastChunk(glu90::BM) :
        (rows <= budget ? rows : std::max<size_t>(glu90::BM, budget / glu90::BM * glu90::BM));
    B16* gated = scratch<B16>(reuse ? "tr.gated8" : "tr.gatedbf", std::min(rowsPer, rows) * I);
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      glu90::up(reinterpret_cast<const B16*>(pairRow(x, r0, C)), r, C, I, pre, gated);
      linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
    }
    return;
  }
  // (256 channels on an A100, a bf16 pair: the whole transition in one kernel on the INT8 tensor cores - transi8.cuh's ti8f, ESMFold2's)
  if constexpr (std::is_same_v<T, half>)
    if (!xnGiven && !last16 && PAIR16 && C == ti8::C && I % ti8f::NC == 0 && int8Asked() && smHolds(3, ti8f::smem()) &&
        rows >= (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS) {
      const unsigned char* wq = i8Packed(pre + ".ti8f", ti8f::packedBytes(I),
                                         [&](unsigned char* d) { ti8f::pack(Wh(pre + ".transition1"), Wh(pre + ".transition2"), d, I); });
      ti8f::run<P16>(x, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), wq, rows, I, into(x));   // (Chai-1's parallel update: into another pair)
      return;
    }
  // (512 channels on an A100, a bf16 pair - IntelliFold-2: the widening on the INT8 tensor cores, ti8w, 1.4x transitionUpK<512>'s;
  // then the second GEMM into the pair as below)
  // (and 384 channels - OpenDDE: with the INT8 triangle input and output below, its trunk 624 -> 556 ms on 5CAJ's alignment,
  // 171 -> 158 at 128 tokens, 10.76 -> 9.30 s at 1,024, never behind from 64; pLDDT 96.35 -> 96.24 over eight seeds)
  if constexpr (std::is_same_v<T, half>) if (!last16) {
    bool done = false;
    auto wide8 = [&](auto width) {
    constexpr int CW = decltype(width)::value;
#if LF_WIDE_I8_80
    if (!xnGiven && C == CW && widei8::runTransition<CW>(x, into(x), rows, I, pre, neverWhole, rowsMost, CHUNK / 2)) {
      done = true;
      return;
    }
#endif
    using G5 = ti8w::Geo<CW, 8, 16>;
    if (!xnGiven && PAIR16 && C == CW && I % 16 == 0 && int8Asked() && smHolds(2, G5::smem()) &&
        rows >= (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS) {
      using B16 = P16;
      const unsigned char* wq = i8Packed(pre + ".ti8w", (size_t)(I / 16) * G5::CHUNK,
                                         [&](unsigned char* d) { ti8w::quantiseW1<CW, 16>(Wh(pre + ".transition1"), d, I); });
      const size_t budget = widei8::transitionBudget(rows, rowsMost, C, (size_t)I, neverWhole, CHUNK / 2, {"tr.gated", "tr.gatedbf"});
      static const int sms = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
      const size_t wave = (size_t)sms * 2 * G5::R;                       // (whole waves of blocks a chunk)
      size_t rowsPer = std::max<size_t>(G5::R, budget / I);
#if LF_WIDE_I8_80
      rowsPer = (widei8::ampere80() && rows <= rowsPer) ? rows : (rowsPer >= wave ? rowsPer / wave * wave : rowsPer >= wave / 2 ? wave / 2 : rowsPer / G5::R * G5::R);
#else
      rowsPer = rowsPer >= wave ? rowsPer / wave * wave : rowsPer >= wave / 2 ? wave / 2 : rowsPer / G5::R * G5::R;   // (...or a block an SM)
#endif
      B16* gated = scratch<B16>("tr.gatedbf", std::min(rowsPer, rows) * I);
      for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
        const size_t r = std::min(rowsPer, rows - r0);
        ti8w::run<B16, B16, CW, 8, 16, 2>(pairRow(x, r0, C), W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), wq, gated, r, I);
        linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
      }
      done = true;
    }
    };
    wide8(std::integral_constant<int, 512>{}); if (!done) wide8(std::integral_constant<int, 384>{});
    if (!done) wide8(std::integral_constant<int, 448>{}); if (!done) wide8(std::integral_constant<int, 320>{});      // (Mol-1)
    if (done) return;
  }
  if constexpr (std::is_same_v<T, half>) {
#if LF_GLU256_80 && defined(LF_AF3_MAIN_TU)
    if (!xnGiven && PAIR16 && !(bf16Kernels() && glutc::use(C, I, rows)) &&
        glu256_80::run(x, into(x), rows, C, I, pre))
      return;
#endif
#if LF_WIDEGEMM80
    if (!xnGiven && PAIR16 && !(bf16Kernels() && glutc::use(C, I, rows)) &&
        widegemm80::runTransition(x, into(x), rows, C, I, pre, neverWhole, rowsMost))
      return;
#endif
    // 256 channels: LN, the widening and SwiGLU in one kernel (fused256.cuh), then the second GEMM with the
    // residual as its beta - the [rows, 2I] widening never written
    // Both the 16- and 32-column stages read complete 32-column W1 tiles. A partial tile
    // would leave channels unwritten or read past the packed weight. Use the generic path for it.
    if (!xnGiven && rows >= (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS && wideFits(C) && I % 32 == 0 && !(PAIR16 && bf16Kernels() && glutc::use(C, I, rows))) {   // (the B200: glu80.cuh below, on tcgen05)
      const half* w1t = transitionW1Tiles<false>(Wh(pre + ".transition1"), C, I, 32);
      wideWidth(C, [&](auto width) {
        constexpr int CC = decltype(width)::value;
        // whole waves of transitionUpK<CC, WU, NC, XR> inside a 512M-element budget where the card has the room (as ef2's
        // transition256): at 261 tokens (5CAJ) the 32M-element CHUNK/2 budget split each transition into 3 chunks
        // (624 GEMMs a fold), where 512M runs every block unchunked (208 GEMMs; opendde transition2 100.5 -> 70.8 ms
        // and transitionUpK<384> 56.1 -> 45.0 ms, protenix2 transition 70.4 -> 61.6 ms). The room asked for is only what
        // the rows need under that cap, and a short pair takes CHUNK/2; a 144M cap instead cost 988 tokens on the A100
        // (protenix2 trunk 11,457 -> 11,574 ms, opendde 20,663 -> 20,743) with roomFor already guarding long folds.
        // On a 99 KB shared-memory device (Blackwell sm_120, Ada sm_89), C = 512's 8-warp 32-column form (130 KB) does not
        // fit and previously fell back to the unfused 4-pass path (~112 ms/pass = ~450 ms/fold on intellifold2); the 8-warp
        // 16-column 4-round form (96.5 KB) runs on-chip at 72.3 ms/pass and is byte-identical (with FP8 triangle and direct
        // bf16/transposed grid attention, intellifold2 5CAJ trunk on RTX PRO 6000: 1513.6 -> 1292.8 ms cold, 1482.3 -> 1265.7 ms warm).
        auto runUp = [&](auto wuTag, auto ncTag, auto xrTag, auto mbTag) {
          constexpr int WU = decltype(wuTag)::value, NC = decltype(ncTag)::value, XR = decltype(xrTag)::value, R = 16 * WU;
          constexpr int MB = decltype(mbTag)::value > 0 ? decltype(mbTag)::value
                           : (CC <= 256 && WU == 8 && XR == 1) ? 2 : 1;      // (transitionUpK's own default)
          constexpr size_t smem = transitionUpSmem<CC, WU, NC, XR>();
          const size_t budget = widei8::transitionBudget(rows, rowsMost, C, (size_t)I, neverWhole, CHUNK / 2, {"tr.gated", "tr.gatedbf"});
          const size_t budgetRows = std::max<size_t>(R, budget / I);
#if LF_WIDE_I8_80
          size_t rowsPer = (widei8::ampere80() && rows <= budgetRows) ? rows : transitionUpChunkRows<CC, WU, NC, XR>(smem, budgetRows);
#else
          size_t rowsPer = transitionUpChunkRows<CC, WU, NC, XR>(smem, budgetRows);
#endif
          if (PAIR16) {
            // a bf16 pair: the gated rows in bf16 and the second GEMM bf16 throughout, accumulating straight into the
            // pair - no f16 product and add pass
            using B16 = P16;
            B16* gated = scratch<B16>("tr.gatedbf", std::min(rowsPer, rows) * I);
#if LF_AF3_UP2
            if constexpr (CC == 256 && WU == 8 && NC == 32 && XR == 1) {
              if (ccOf() == 80 && bf16Kernels() && (I & 31) == 0) {
                constexpr size_t smem2 = transitionUpSmem<256, 4, 32, 1, 2>();
                static_assert(smem2 == smem, "MT=2 row footprint matches 8-warp smem");
                static LF_TLS bool attr2 = false;
                if (!attr2) { smemAttr((transitionUpK<256, 4, 32, 1, P16, P16, 2, 2>), (int)smem2); attr2 = true; }
                for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
                  size_t r = std::min(rowsPer, rows - r0);
                  transitionUpK<256, 4, 32, 1, P16, P16, 2, 2><<<(unsigned)((r + 127) / 128), 128, smem2, STREAM>>>(
                    pairRow(x, r0, C), W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), w1t, gated, r, I);
                  linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
                }
                return;
              }
            }
#endif
            static LF_TLS bool attr = false;
            if (!attr) { smemAttr((transitionUpK<CC, WU, NC, XR, B16, B16, MB>), (int)smem); attr = true; }
            for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
              size_t r = std::min(rowsPer, rows - r0);
              transitionUpK<CC, WU, NC, XR, B16, B16, MB><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
                pairRow(x, r0, C), W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), w1t, gated, r, I);
              linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
            }
            return;
          }
          half* gated = scratch<half>("tr.gated", std::min(rowsPer, rows) * I);
          static LF_TLS bool attr = false;
          if (!attr) { smemAttr((transitionUpK<CC, WU, NC, XR, float, half, MB>), (int)smem); attr = true; }
          for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
            size_t r = std::min(rowsPer, rows - r0);
            transitionUpK<CC, WU, NC, XR, float, half, MB><<<(unsigned)((r + R - 1) / R), 32 * WU, smem, STREAM>>>(
              x + r0 * C, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), w1t, gated, r, I);
            linear<half, float>(gated, into(x) + r0 * C, r, I, C, pre + ".transition2", false, 1.f);
          }
        };
        using I0 = std::integral_constant<int, 0>;
        // A ~100 KB-an-SM card (a GB10: 102,400 bytes) holds ONE block of the 8-warp 32-column form at 256 channels
        // (67.6 KB), which fitsSmem alone still picks: there the 16-column 4-round form held to 128 registers (MINB 2,
        // 33 KB) runs two. Byte-identical (the same k order).
        static const bool oneBlock = [] {
          int dev = 0, perSm = 0; CK(cudaGetDevice(&dev));
          CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
          return (size_t)perSm < 2 * (transitionUpSmem<256, 8, 32, 1>() + 1024);
        }();
        if constexpr (CC == 256) {
          if (oneBlock && fitsSmem(transitionUpSmem<CC, 8, 16, 4>())) {
            runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
            return;
          }
        }
        if (fitsSmem(transitionUpSmem<CC, 8, 32, 1>()))
          runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{}, I0{});
        else if (fitsSmem(transitionUpSmem<CC, 8, 16, 4>()))
          runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, I0{});
        else if (fitsSmem(transitionUpSmem<CC, 8, 16, 8>()))
          runUp(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{}, I0{});
        else
          runUp(std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{}, I0{});
      });
      return;
    }
    // (a T4's form of it - transitionUpK<256, 16, 16, 8>, rows normed in rounds, ~49 KB - is what ESMFold2 takes
    // there; here it measured LEVEL on a Colab T4: protenix2's fused transition 1083 ms against the LN, GEMM and
    // SwiGLU passes' ~1100, the folds within the card's drift. Not taken.)
  }
  if constexpr (std::is_same_v<T, half>) if (!xnGiven && PAIR16 && rows >= 16384 && glu80::use(C, I)) {
    // a width the per-width kernels above are not built for (Mol-1's 448), off Hopper: the widening as one GEMM at any width a multiple
    // of 64, the LayerNorm folded into it (glu80.cuh), then the second GEMM into the pair. (Hopper takes glu90.cuh at every width; here
    // the per-width kernels stay where they exist, glu80 measuring 6-7% slower than them on an A100 and 2-14% on an RTX PRO 6000.)
    using B16 = P16;
    const size_t budget = widei8::transitionBudget(rows, rowsMost, C, (size_t)I, neverWhole, CHUNK / 2, {"tr.gatedbf"});
    const size_t budgetRows = budget / I;
#if LF_WIDE_I8_80
    const size_t rowsPer = (widei8::ampere80() && rows <= budgetRows) ? rows : std::max<size_t>(glu80::BM, std::min<size_t>(rows, budgetRows) / glu80::BM * glu80::BM);
#else
    const size_t rowsPer = std::max<size_t>(glu80::BM, std::min<size_t>(rows, budgetRows) / glu80::BM * glu80::BM);
#endif
    B16* gated = scratch<B16>("tr.gatedbf", std::min(rowsPer, rows) * I);
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      glu80::up(reinterpret_cast<const P16*>(pairRow(x, r0, C)), r, C, I, pre, gated);
      linear<B16, B16>(gated, reinterpret_cast<B16*>(pairRow(into(x), r0, C)), r, I, C, pre + ".transition2", false, 1.f);
    }
    return;
  }
  // every row in one pass where the card has the room (OpenDDE at 255 tokens: the trunk's transitions 370 -> 353
  // ms for 0.6 GB; chunks of 1-8k rows, small enough for L2 to hold the widening, are 397-615 - the GEMMs lose more)
  size_t rowsPer = std::max<size_t>(1, CHUNK / (2 * I));
  if (rows > rowsPer && !neverWhole && lever(rowsMost ? "tr.whole.msa" : "tr.whole", std::max(rows, rowsMost) * (C + 3 * (size_t)I) * sizeof(T), {"tr.x", "tr.wide", "tr.gated"})) rowsPer = rows;
  T* xn = xnGiven ? xnGiven : scratch<T>("tr.x", std::min(rowsPer, rows) * C);
  T* wide = scratch<T>("tr.wide", std::min(rowsPer, rows) * 2 * I);
  T* gated = scratch<T>("tr.gated", std::min(rowsPer, rows) * I);
  for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
    size_t r = std::min(rowsPer, rows - r0);
    if (!xnGiven) lnPairRows<T>(x, r0, xn, r, C, pre + ".inputLayerNormScale", pre + ".inputLayerNormOffset");
    // (f16 rows on an Ampere card - the MSA's transition at a width with no fused kernel, Mol-1's 192: the widening and its SwiGLU
    // in one kernel, glu80's with the rows already normed - `wide` never written)
    bool plain = false;
    if constexpr (std::is_same_v<T, half>)
      // (192 channels only - Mol-1's MSA: in this tree the 64- and 128-wide transitions, the pair's included, reach here too, and
      // the A100 branch had them on fused kernels before this; held to their bytes, not moved by a kernel meant for another width)
      if (C == 192 && rows >= 16384 && glu80::usePlain(C, I)) { glu80::upPlain<half>(xnGiven ? xnGiven + r0 * C : xn, r, C, I, pre, gated); plain = true; }
    if (!plain) {
      linear<T, T>(xnGiven ? xnGiven + r0 * C : xn, wide, r, C, 2 * I, pre + ".transition1");
      swiglu<T>(wide, gated, r, I);
    }
    linearIntoPairRows<T>(gated, into(x), r0, r, I, C, pre + ".transition2", "tr.x");
  }
}

// ---------------------------------------------------------------- grid attention kernels
#include "flash.cuh"
#include "tri64e.cuh"
#if LF_PTRANS8H_SM12 || LF_TG_H16_SM12 || (LF_WIDEGEMM80 && (LF_TRANSDOWN_H16_SM12 || LF_GRIDIN_H16_SM12))
namespace f8a {
inline unsigned* pvHaccAcquire() {
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return nullptr;
  static LF_TLS unsigned* ovf = nullptr;
  if (!ovf) {
    if (capturingNow()) return nullptr;
    ovf = fl90::pvOvfDev();
  }
  fl90::PV_HACC_USED = true;
  return ovf;
}
}  // namespace f8a
#endif

// act[r][j] = norm[j][r] for the column direction, 16 bytes a thread (C * elem a multiple of 16)
__global__ void gatherTransposedK(const void* normV, void* actV, int n, int C, size_t r0, size_t R,
                                  int elem) {
  int chunks = C * elem / 16;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * n * chunks) return;
  int c = (int)(t % chunks); size_t rest = t / chunks; size_t j = rest % n; size_t r = r0 + rest / n;
  reinterpret_cast<uint4*>(actV)[t] = reinterpret_cast<const uint4*>(normV)[(j * n + r) * chunks + c];
}
// bias[h][i][stride] (j padded to a multiple of 8, zeros past n), scaled by `scale`
template <class TB>
__global__ void biasLayoutK(const float* raw, TB* bias, int n, int stride, int heads, bool swap,
                            float scale) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)heads * n * stride;
  if (t >= total) return;
  int j = (int)(t % stride); size_t rest = t / stride; int i = (int)(rest % n); int h = (int)(rest / n);
  float v = j < n ? scale * raw[(swap ? ((size_t)j * n + i) : ((size_t)i * n + j)) * heads + h] : 0.f;
  bias[t] = fromF<TB>(v);
}
// the same from head-major raw logits [hp][pairs] (hp >= heads, the padded projection's width)
template <class TB>
__global__ void biasLayoutHeadMajorK(const float* raw, TB* bias, int n, int stride, int heads, bool swap,
                                     float scale) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)heads * n * stride, pairs = (size_t)n * n;
  if (t >= total) return;
  int j = (int)(t % stride); size_t rest = t / stride; int i = (int)(rest % n); int h = (int)(rest / n);
  float v = j < n ? scale * raw[(size_t)h * pairs + (swap ? ((size_t)j * n + i) : ((size_t)i * n + j))] : 0.f;
  bias[t] = fromF<TB>(v);
}
// the same from a chunk of pairs [r0, r0 + cnt) of raw (head-major over the chunk: [heads'][cnt]) - the
// padding columns are the caller's to zero
template <class TB>
__global__ void biasFromRawRowsK(const float* raw, TB* bias, size_t r0, size_t cnt, int n, int stride, int heads,
                                 bool swap, float scale) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)heads * cnt) return;
  size_t h = t / cnt, q = t % cnt, p = r0 + q, a = p / n, b = p % n;      // pair p is (a, b)
  size_t i = swap ? b : a, j = swap ? a : b;
  bias[(h * n + i) * stride + j] = fromF<TB>(scale * raw[h * cnt + q]);
}
// a (C, k) weight zero-padded to (C, kp) columns
inline std::string paddedColumns(const std::string& w, int C, int k, int kp) {
  return concatColumns(w + "~pad" + std::to_string(kp), C, {{w, k, false}, {"", kp - k, false}});
}
// pair[(r, j) or (j, r)] += out[r][j], eight channels a thread for bf16+f16 (else four)
template <class PT = float, class TO = float>
__global__ void __launch_bounds__(256, 6)
addGridK(float* __restrict__ pair, const TO* __restrict__ out, int n, int C, size_t r0, size_t R, bool tr) {
  if constexpr (std::is_same_v<PT, P16> && std::is_same_v<TO, half>) {
    if ((C & 7) == 0) {
      int c8 = C >> 3;
      size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      if (t >= R * n * c8) return;
      size_t idx8;
      if (!tr) {
        idx8 = (r0 * n) * (size_t)c8 + t;
      } else {
        unsigned u = (unsigned)t, cu = (unsigned)c8, rest, c;
        if ((cu & (cu - 1)) == 0) { c = u & (cu - 1); rest = u >> (__ffs(cu) - 1); }
        else { rest = u / cu; c = u - rest * cu; }
        unsigned nu = (unsigned)n, r_rel = rest / nu, j = rest - r_rel * nu;
        size_t to = (size_t)j * nu + (r0 + r_rel);
        idx8 = to * (size_t)c8 + c;
      }
      uint4 p = reinterpret_cast<uint4*>(pair)[idx8], a = reinterpret_cast<const uint4*>(out)[t];
      P162* pp = reinterpret_cast<P162*>(&p);
      const half2* aa = reinterpret_cast<const half2*>(&a);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 x = p2f(pp[k]), y = __half22float2(aa[k]);
        pp[k] = f2p(x.x + y.x, x.y + y.y);
      }
      reinterpret_cast<uint4*>(pair)[idx8] = p;
      return;
    }
  }
  int c4 = C >> 2;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= R * n * c4) return;
  size_t idx4;
  if (!tr) {
    idx4 = (r0 * n) * (size_t)c4 + t;
  } else {
    unsigned u = (unsigned)t, cu = (unsigned)c4, rest, c;
    if ((cu & (cu - 1)) == 0) { c = u & (cu - 1); rest = u >> (__ffs(cu) - 1); }
    else { rest = u / cu; c = u - rest * cu; }
    unsigned nu = (unsigned)n, r_rel = rest / nu, j = rest - r_rel * nu;
    size_t to = (size_t)j * nu + (r0 + r_rel);
    idx4 = to * (size_t)c4 + c;
  }
  float4 v = pairLd4<PT>(pair, idx4 * 4), o;
  if constexpr (std::is_same_v<TO, float>) o = reinterpret_cast<const float4*>(out)[t];
  else { o.x = toF(out[t * 4]); o.y = toF(out[t * 4 + 1]); o.z = toF(out[t * 4 + 2]); o.w = toF(out[t * 4 + 3]); }
  v.x += o.x; v.y += o.y; v.z += o.z; v.w += o.w;
  pairSt4<PT>(pair, idx4 * 4, v);
}
#ifndef LF_VEC_GATE_BIAS
#define LF_VEC_GATE_BIAS 1
#endif
template <class T>
__global__ void addGateBiasK(T* __restrict__ qkvg, const float* __restrict__ bias, size_t rows, int Wd) {
#if LF_VEC_GATE_BIAS
  if constexpr (std::is_same_v<T, half> || std::is_same_v<T, float>) {
    if ((Wd & 3) == 0 && (((uintptr_t)qkvg | (uintptr_t)bias) & 15) == 0) {
      const unsigned w4 = (unsigned)(Wd >> 2);
      const size_t n4 = rows * (size_t)w4;
      const size_t t4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
      if (t4 >= n4) return;
      const size_t r = (n4 <= UINT32_MAX) ? (size_t)((unsigned)t4 / w4) : (t4 / w4);
      const int c = (int)(t4 - r * (size_t)w4) << 2;
      const float4 b = __ldg(reinterpret_cast<const float4*>(bias + c));
      T* gp = qkvg + r * ((size_t)Wd * 4) + (size_t)Wd * 3 + c;
      if constexpr (std::is_same_v<T, half>) {
        uint2 v = *reinterpret_cast<const uint2*>(gp);
        half2* h = reinterpret_cast<half2*>(&v);
        float2 a0 = __half22float2(h[0]), a1 = __half22float2(h[1]);
        h[0] = __floats2half2_rn(a0.x + b.x, a0.y + b.y);
        h[1] = __floats2half2_rn(a1.x + b.z, a1.y + b.w);
        *reinterpret_cast<uint2*>(gp) = v;
      } else {
        float4 v = *reinterpret_cast<const float4*>(gp);
        v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
        *reinterpret_cast<float4*>(gp) = v;
      }
      return;
    }
  }
#endif
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * (size_t)Wd) return;
  size_t r = t / (size_t)Wd; int c = (int)(t % (size_t)Wd);
  T& g = qkvg[r * ((size_t)Wd * 4) + (size_t)Wd * 3 + c];
  g = fromF<T>(toF(g) + bias[c]);
}
template <class T>
inline void launchAddGateBias(T* qkvg, const float* bias, size_t rows, int Wd) {
  if (!rows || Wd <= 0) return;
#if LF_VEC_GATE_BIAS
  const bool vec = (std::is_same_v<T, half> || std::is_same_v<T, float>) &&
                   (Wd & 3) == 0 && (((uintptr_t)qkvg | (uintptr_t)bias) & 15) == 0;
  const size_t n = vec ? (rows * (size_t)(Wd >> 2)) : (rows * (size_t)Wd);
#else
  const size_t n = rows * (size_t)Wd;
#endif
  addGateBiasK<T><<<blocks(n), 256, 0, STREAM>>>(qkvg, bias, rows, Wd);
}

// The unfused grid attention's LayerNorm and its pair-bias projection in one pass: the pair normed as
// layerNormK norms it (the same arithmetic, so `norm` is byte-identical) into `norm` AND shared memory, then
// projected on the tensor cores to 16 padded heads, head-major (out[h][row]) - where cuBLAS took the
// few-column GEMM as a 16x16 WMMA kernel that read the whole normed pair back.
template <int C, int WARPS, class PT = float,
          int MINB = C <= 64 ? 6 : C == 128 ? 5 : C == 256 ? 4 : C == 384 ? 3 : 2>
__global__ void __launch_bounds__(WARPS * 32, MINB) lnNormHeadsK(const float* __restrict__ x, const float* __restrict__ scale,
    const float* __restrict__ offset, const half* __restrict__ Wp, half* __restrict__ norm, float* __restrict__ out,
    size_t rows, int heads, int ntr, half* __restrict__ biasOut = nullptr, int biasN = 0, int biasStride = 0,
    bool biasSwap = false, float biasScale = 1.f
#if LF_STRUCTURAL_FAST
    , const float* __restrict__ extraBias = nullptr
#endif
    ) {
  constexpr int N = 16, R = 16 * WARPS, KS = C / 16, K = C / 32;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem; half* Ws = Xs + R * C;
  auto swX = [](int r, int c) { return r * C + (c ^ ((r & 7) << 3)); };
  auto swW = [](int k, int c0) { return k * 16 + (c0 ^ ((k & 4) << 1)); };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  {
    const int k0 = (int)threadIdx.x >> 1, c0 = ((int)threadIdx.x & 1) << 3;
#pragma unroll
    for (int it = 0; it < (C * (N / 8)) / (WARPS * 32); ++it) {
      int k = k0 + it * (WARPS * 16);
      cpAsync16(Ws + swW(k, c0), Wp + (size_t)k * N + c0, true);
    }
  }
  cpCommit();
  constexpr int B = C >= 384 ? 4 : 8;
  // C >= 256: 8/16-byte vectorised global loads (uint4 at C 256/512, uint2 at C 384, float4 when PT is float),
  // swizzled shared stores (swX only touches bits 3..5 of c, so 4/8-half chunks stay contiguous) and global norm
  // stores, with MINB 3 at C 384 and 2 at C 512 (5CAJ: protenix2 35.4 -> 31.3 ms, opendde 25.4 -> 22.2 ms,
  // intellifold2 68.1 -> 61.3 ms)
  if constexpr (C >= 256 && (K % 4 == 0)) {
    constexpr int VEC = (!std::is_same_v<PT, float> && K % 8 == 0) ? 8 : 4, KK = K / VEC;
    using InVT = std::conditional_t<std::is_same_v<PT, float>, float4, std::conditional_t<VEC == 8, uint4, uint2>>;
    using OutVT = std::conditional_t<VEC == 8, uint4, uint2>;
    float sc[K], of[K];
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      int ch = (lane + 32 * kk) * VEC;
#pragma unroll
      for (int e = 0; e < VEC / 4; ++e) {
        *reinterpret_cast<float4*>(sc + kk * VEC + 4 * e) = __ldg(reinterpret_cast<const float4*>(scale + ch + 4 * e));
        *reinterpret_cast<float4*>(of + kk * VEC + 4 * e) = __ldg(reinterpret_cast<const float4*>(offset + ch + 4 * e));
      }
    }
    const bool full = row0 + R <= rows;
#pragma unroll 1
    for (int i0 = 0; i0 < 16; i0 += B) {
      InVT w[B][KK];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        size_t row = row0 + warp * 16 + i0 + b;
        bool live = full || row < rows;
        const PT* xp = reinterpret_cast<const PT*>(x) + (live ? row * C : 0);
#pragma unroll
        for (int kk = 0; kk < KK; ++kk)
          w[b][kk] = live ? *reinterpret_cast<const InVT*>(xp + (lane + 32 * kk) * VEC) : InVT{};
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        int r = warp * 16 + i0 + b;
        size_t row = row0 + r, wrow = row;
        bool live = full || row < rows;
        if (ntr) {
          unsigned ru = (unsigned)row, nu = (unsigned)ntr, qi = ru / nu;
          wrow = (size_t)(ru - qi * nu) * nu + qi;
        }
        float v[K], s = 0.f, ss = 0.f;
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
          if constexpr (std::is_same_v<PT, float>) {
            v[kk * 4 + 0] = w[b][kk].x; v[kk * 4 + 1] = w[b][kk].y;
            v[kk * 4 + 2] = w[b][kk].z; v[kk * 4 + 3] = w[b][kk].w;
            s += w[b][kk].x + w[b][kk].y + w[b][kk].z + w[b][kk].w;
            ss += w[b][kk].x * w[b][kk].x + w[b][kk].y * w[b][kk].y + w[b][kk].z * w[b][kk].z + w[b][kk].w * w[b][kk].w;
          } else {
            const PT* h = reinterpret_cast<const PT*>(&w[b][kk]);
#pragma unroll
            for (int e = 0; e < VEC / 2; ++e) {
              float2 f = ld2f(h + 2 * e);
              v[kk * VEC + 2 * e] = f.x; v[kk * VEC + 2 * e + 1] = f.y;
              s += f.x + f.y; ss += f.x * f.x + f.y * f.y;
            }
          }
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
          int ch = (lane + 32 * kk) * VEC;
          OutVT o4 = OutVT{};
          if (live) {
            half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
            for (int e = 0; e < VEC / 2; ++e) {
              int idx = kk * VEC + 2 * e;
              oh[e] = __floats2half2_rn((v[idx] - mean) * inv * sc[idx] + of[idx],
                                        (v[idx + 1] - mean) * inv * sc[idx + 1] + of[idx + 1]);
            }
          }
          *reinterpret_cast<OutVT*>(Xs + swX(r, ch)) = o4;
          if (norm && live) *reinterpret_cast<OutVT*>(norm + wrow * C + ch) = o4;
        }
      }
    }
  } else {
  float sc[K], of[K];
#pragma unroll
  for (int k = 0; k < K; ++k) { sc[k] = __ldg(scale + lane + 32 * k); of[k] = __ldg(offset + lane + 32 * k); }
  if (row0 + R <= rows) {
#pragma unroll 1
    for (int i0 = 0; i0 < 16; i0 += B) {
      float v[B][K];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        size_t row = row0 + warp * 16 + i0 + b;
#pragma unroll
        for (int k = 0; k < K; ++k) v[b][k] = pairLd<PT>(x, row * C + lane + 32 * k);
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        int r = warp * 16 + i0 + b;
        size_t row = row0 + r, wrow = row;
        if (ntr) {
          unsigned ru = (unsigned)row, nu = (unsigned)ntr, qi = ru / nu;
          wrow = (size_t)(ru - qi * nu) * nu + qi;
        }
        float s = 0, ss = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) { s += v[b][k]; ss += v[b][k] * v[b][k]; }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        half hv[K];
#pragma unroll
        for (int k = 0; k < K; ++k) hv[k] = __float2half((v[b][k] - mean) * inv * sc[k] + of[k]);
#pragma unroll
        for (int k = 0; k < K; ++k) Xs[swX(r, lane + 32 * k)] = hv[k];
        if (norm) {
#pragma unroll
          for (int k = 0; k < K; ++k) norm[wrow * C + lane + 32 * k] = hv[k];
        }
      }
    }
  } else {
#pragma unroll 1
    for (int i0 = 0; i0 < 16; i0 += B) {
      float v[B][K];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        size_t row = row0 + warp * 16 + i0 + b;
#pragma unroll
        for (int k = 0; k < K; ++k) v[b][k] = row < rows ? pairLd<PT>(x, row * C + lane + 32 * k) : 0.f;
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        int r = warp * 16 + i0 + b;
        size_t row = row0 + r, wrow = row;
        if (ntr) {
          unsigned ru = (unsigned)row, nu = (unsigned)ntr, qi = ru / nu;
          wrow = (size_t)(ru - qi * nu) * nu + qi;
        }
        float s = 0, ss = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) { s += v[b][k]; ss += v[b][k] * v[b][k]; }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        half hv[K];
#pragma unroll
        for (int k = 0; k < K; ++k) hv[k] = row < rows ? __float2half((v[b][k] - mean) * inv * sc[k] + of[k]) : __float2half(0.f);
#pragma unroll
        for (int k = 0; k < K; ++k) Xs[swX(r, lane + 32 * k)] = hv[k];
        if (norm && row < rows) {
#pragma unroll
          for (int k = 0; k < K; ++k) norm[wrow * C + lane + 32 * k] = hv[k];
        }
      }
    }
  }
  }
  cpWait<0>();
  __syncthreads();
  float acc[N / 8][4] = {};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  uint32_t xa[2][4], f[2][4];
  ldsm4(xa[0], Xs + swX(warp * 16 + (lane & 15), cl));
  ldsm4t(f[0], Ws + swW(kl, cl));
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int cur = ks & 1;
    if (ks + 1 < KS) {
      ldsm4(xa[cur ^ 1], Xs + swX(warp * 16 + (lane & 15), (ks + 1) * 16 + cl));
      ldsm4t(f[cur ^ 1], Ws + swW((ks + 1) * 16 + kl, cl));
    }
    mma16816(acc[0], xa[cur], f[cur][0], f[cur][1]); mma16816(acc[1], xa[cur], f[cur][2], f[cur][3]);
  }
  __syncthreads();
  constexpr int LDO = R + 4;
  float* Os = (float*)Xs;
  int r0 = warp * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    int h = nt * 8 + tig * 2;
    Os[h * LDO + r0] = acc[nt][0]; Os[h * LDO + r1] = acc[nt][2];
    Os[(h + 1) * LDO + r0] = acc[nt][1]; Os[(h + 1) * LDO + r1] = acc[nt][3];
  }
  __syncthreads();
  if (biasOut) {
    const unsigned nu = (unsigned)biasN;
    for (int h = warp; h < heads; h += WARPS) {
#pragma unroll
      for (int r = lane; r < R; r += 32) {
        const size_t row = row0 + r;
        if (row < rows) {
          const unsigned ru = (unsigned)row, i = ru / nu, j = ru - i * nu;
          const unsigned bi = biasSwap ? j : i, bj = biasSwap ? i : j;
          half* dstRow = biasOut + ((size_t)h * nu + bi) * biasStride;
          dstRow[bj] = __float2half(biasScale * Os[h * LDO + r]);
          if (biasStride > biasN && bj + 1 == nu) {
            for (int pj = biasN; pj < biasStride; ++pj) dstRow[pj] = __float2half(0.f);
          }
        }
      }
    }
  } else {
    for (int h = warp; h < heads; h += WARPS) {
#pragma unroll
      for (int r = lane; r < R; r += 32)
        if (row0 + r < rows)
#if LF_STRUCTURAL_FAST
          out[(size_t)h * rows + row0 + r] = extraBias ? Os[h * LDO + r] + extraBias[row0 + r] : Os[h * LDO + r];
#else
          out[(size_t)h * rows + row0 + r] = Os[h * LDO + r];
#endif
    }
  }
}
template <int C> constexpr size_t lnNormHeadsSmem(int warps) { return (size_t)16 * warps * C * 2 + (size_t)C * 16 * 2; }
// norm + head-major raw bias for C 64/256/384/512 (false: not this width, or the device's shared memory); ntr > 0: the
// norm written transposed over an ntr x ntr grid (the column direction's rows, which a gather pass otherwise makes)
#ifndef LF_LNH_MOL1
#define LF_LNH_MOL1 1   // (Mol-1's 320 and 448: the pair-logits LN + head projection fused, as at 384/512; 0 = layerNormK + GEMM + layout)
#endif
inline bool lnNormHeads(const float* pair, half* norm, float* raw, size_t rows, int C, int heads,
                        const std::string& scaleName, const std::string& offsetName, const std::string& projName, int ntr = 0,
                        half* biasOut = nullptr, int biasN = 0, int biasStride = 0, bool biasSwap = false, float biasScale = 1.f
#if LF_STRUCTURAL_FAST
                        , const float* extraBias = nullptr
#endif
                        ) {
  if (heads > 16) return false;
  const bool wideOk = (C == 256 || C == 384 || C == 512 || (LF_LNH_MOL1 && (C == 320 || C == 448)));
  if (!norm && !biasOut && raw && wideOk && lnh90::canRunWide(PAIR16, C, pair, rows, heads)) {
    std::string wb = heads == 16 ? projName
                                 : concatColumns(projName + "~pad16", C, {{projName, heads, false}, {"", 16 - heads, false}});
#if LF_STRUCTURAL_FAST
    if (lnh90::runWide(PAIR16, C, pair, W(scaleName), W(offsetName), Wh(wb), raw, rows, heads, extraBias)) return true;
#else
    if (lnh90::runWide(PAIR16, C, pair, W(scaleName), W(offsetName), Wh(wb), raw, rows, heads)) return true;
#endif
  }
  auto runW = [&](auto width, auto warpsTag) -> bool {
    constexpr int CC = decltype(width)::value, WARPS = decltype(warpsTag)::value, R = 16 * WARPS;   // (8 warps: no faster; 2 warps: 48 KB at C 512 on T4)
    constexpr size_t smem = lnNormHeadsSmem<CC>(WARPS);
    if (!fitsSmem(smem)) return false;
    std::string wb = heads == 16 ? projName
                                 : concatColumns(projName + "~pad16", CC, {{projName, heads, false}, {"", 16 - heads, false}});
    WITH_PAIR_T(
      static LF_TLS bool attr = false;
      if (!attr) { smemAttr((lnNormHeadsK<CC, WARPS, PT>), (int)smem); attr = true; }
      lnNormHeadsK<CC, WARPS, PT><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
        pair, W(scaleName), W(offsetName), Wh(wb), norm, raw, rows, heads, ntr, biasOut, biasN, biasStride, biasSwap, biasScale
#if LF_STRUCTURAL_FAST
        , extraBias
#endif
        ));
    return true;
  };
  auto run = [&](auto width) -> bool {
    return runW(width, std::integral_constant<int, 4>{}) || runW(width, std::integral_constant<int, 2>{});
  };
  switch (C) {
    case 64: return run(std::integral_constant<int, 64>{});
    case 128: return run(std::integral_constant<int, 128>{});
    case 256: return run(std::integral_constant<int, 256>{});
#if LF_LNH_MOL1
    case 320: return run(std::integral_constant<int, 320>{});
    case 448: return run(std::integral_constant<int, 448>{});
#endif
    case 384: return run(std::integral_constant<int, 384>{});
    case 512: return run(std::integral_constant<int, 512>{});
    default: return false;
  }
}
inline bool lnNormHeads(const float* pair, half* norm, float* raw, size_t rows, int C, int heads, const std::string& pre,
                        int ntr = 0, half* biasOut = nullptr, int biasN = 0, int biasStride = 0, bool biasSwap = false, float biasScale = 1.f) {
  return lnNormHeads(pair, norm, raw, rows, C, heads, pre + ".actNormScale", pre + ".actNormOffset", pre + ".pairBiasProjection", ntr,
                     biasOut, biasN, biasStride, biasSwap, biasScale);
}
// the pair's row `row` (of C channels) as a float* base in whichever storage PAIR16 says it has
// Grid attention over the pair, rows (tr = false) or columns (tr = true), residual added.
// Parallel Chai-1 gridRow + gridCol output GEMM merge (K=2*Wd single GEMM into dst, halving dst DRAM traffic).
__global__ void packJoinW2e4K(const half* __restrict__ w1, const half* __restrict__ w2, uint8_t* __restrict__ out,
                              float s1, float s2, int Wd, int C) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)C * (2 * Wd);
  if (e >= tot) return;
  const int c = (int)(e / (2 * Wd)), k = (int)(e % (2 * Wd));
  const float v = (k < Wd) ? (__half2float(w1[(size_t)k * C + c]) * s1) : (__half2float(w2[(size_t)(k - Wd) * C + c]) * s2);
  const __nv_fp8_e4m3 q(v);
  out[e] = *reinterpret_cast<const uint8_t*>(&q);
}
#include "grid80.cuh"
#include "grid16_80.cuh"
#include "gridout80.cuh"
#include "grid128_80.cuh"
struct GridJoinState {
  bool want = false, done8 = false, done16 = false;
  uint8_t* g8 = nullptr;
  __nv_bfloat16* g16 = nullptr;
  size_t colOff = 0;
  float sc8 = 4.f;
  size_t rows = 0;      // the rows a chunk the first half settled on; the second takes the same
};
inline LF_TLS GridJoinState GRID_JOIN;

inline int gridBiasStride(int n) {
  static const int env = 0;
  static const bool hop = hopperKernels();
  const int a = (env == 8 || env == 16 || env == 32 || env == 64) ? env
              : (!hop || n > 1400) ? 8 : (n % 64 >= 1 && n % 64 <= 16) ? 16 : 64;
  return (n + a - 1) / a * a;
}

#ifndef LF_GRID_EVEN_CHUNKS
#define LF_GRID_EVEN_CHUNKS 1
#endif

#ifndef LF_GRID_CHAIN_F8
#define LF_GRID_CHAIN_F8 1
#endif
// FP8 grid attention's rows in one chunk (they split from 725 tokens): from where it wins. OpenBind-0's trunk, the same bytes: an
// RTX 5090 at every such length (Azuromalachite, #135); a B200 level at 730, then -2.1% at 800, -3.6% at 1,000, -5.7% at 1,400; an
// L40S and an RTX PRO 6000 +0.9% at 730, +0.7% at 800, -1.3% at 1,000, -2% at 1,200 and 1,400; an Ada card of 60 SMs -0.8% at 800
// already, about -0.15% at 730 and -0.13% at 760 (QWEN3, order effect taken out)
#ifndef LF_GRID_CHAIN_F8_SM89
#define LF_GRID_CHAIN_F8_SM89 0
#endif
#if LF_GRID_QG_PACK
inline bool adaGridPackOn() { return ccOf() == 89 && fp8Attn(); }
#endif
inline bool gridChainF8(int n) {
  static const int from = [] {
    if (!LF_GRID_CHAIN_F8 || !fp8Tensor()) return INT_MAX;
    int dev = 0, sms = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return ccMajor() == 10 ? 760 : (ccOf() == 120 && sms <= 170) ? 0 : (ccOf() == 89 && sms == 128) ? LF_GRID_CHAIN_F8_SM89 : (ccOf() == 89 && sms <= 70) ? 725 : 900;
  }();
  return n >= from;
}
#include "triattn_ada.h"
#include "triattn_ada_f32.h"
#if (LF_TRIATTN_ADA || LF_TRIATTN_ADA_FP16IN || LF_TRIATTN_ADA_FP16IN_H16) && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
#include "triattn_ada_host.cuh"
#endif
#include "gridin_wide_ada.h"
#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
#include "gridin_wide_ada_host.cuh"
#endif
__global__ void wideVCorrK(const half* __restrict__ Wq, const float* __restrict__ beta,
                           float* __restrict__ outV, float* __restrict__ outV16, int C, int Wd) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= Wd) return;
  // fp8TriHopper() keeps the full half weights. Adjacent lanes read adjacent V
  // columns directly, without retaining a transposed copy of all four projections.
  const half* v = Wq + 2 * Wd + j;
  float acc = 0.f;
  for (int k = 0; k < C; ++k) acc = fmaf(beta[k], __half2float(v[(size_t)k * 4 * Wd]), acc);
  outV[j] = acc;
  outV16[j] = acc * 0.0625f;
}
static inline std::pair<const float*, const float*> wideVCorr(const half* Wq, const float* beta, int C, int Wd) {
  struct Entry { float* v = nullptr; bool eager = false; };
  static LF_TLS std::map<std::tuple<const half*, const float*, int, int>, Entry> cache;
  static LF_TLS const bool hook = (FORGET_HOOKS.push_back([] {
    for (auto& kv : cache) if (kv.second.v) CK(lfFree(kv.second.v));
    cache.clear();
  }), true);
  (void)hook;
  auto& entry = cache[std::make_tuple(Wq, beta, C, Wd)];
  if (!entry.v) CK(keptMalloc(&entry.v, (size_t)2 * Wd * sizeof(float)));
  if (!entry.eager) {
    // A capture may be discarded before launch. Keep the fill on the reader's
    // stream, and reuse it across captures only after an eager enqueue.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(STREAM, &cap));
    wideVCorrK<<<(unsigned)((Wd + 63) / 64), 64, 0, STREAM>>>(Wq, beta, entry.v, entry.v + Wd, C, Wd);
    CK(cudaGetLastError());
    entry.eager = cap == cudaStreamCaptureStatusNone;
  }
  return {entry.v, entry.v + Wd};
}
template <class T>
void gridAttention(float* pair, const float* mask, int n, int C, int heads, int D,
                   const std::string& pre, bool tr, bool swapBias) {
  // The moment handoff is exactly one row->column pair long. Both of the ways it could outlive
  // that pair are closed here (PLUMB, issue 5 #8114137399).
  //
  // 1. A PASS THAT NEVER RUNS must not leave the latch armed. isDeadGridAttention returns below
  //    without reaching any consumer, so a dead pass used to carry one block's verdict into the
  //    next: row A arms, column A is dead, row B is dead, and column B then normalises B's pair
  //    with A's moments. VERIFY cannot see it, because LF_GOUT_SKIP_ROW's skipped row still runs
  //    the row gin that clears. A row pass may always clear on entry -- it is the producer, and
  //    its own gin reads nothing -- and a column pass clears on the way out by whichever road it
  //    leaves, which is a no-op whenever its consumer already cleared.
  // 2. THE TWO PASSES MUST NORMALISE THE SAME TENSOR. Under trunk.cuh's parallelPairUpdates (and
  //    anywhere else RESIDUAL_INTO is set) the row pass adds into the block's running sum while
  //    the column pass reads the pair ENTERING the block, so the moments describe a plane the
  //    consumer never sees. Refusing on either side is enough; this refuses on both, since
  //    RESIDUAL_INTO is thread-local and need not agree between the two passes.
  if (!tr || RESIDUAL_INTO) { lf_stats::ARMED = false; lf_stats::ARMED_N = 0; }
  struct ArmGuard {
    bool on;
    ~ArmGuard() { if (on) { lf_stats::ARMED = false; lf_stats::ARMED_N = 0; } }
  } armGuard{tr};
#if LF_GIN_MOMENTS_DEBUG
  // The dead-pass road, on demand (KITE, issue 5 #8114649367). LF_GOUT_SKIP_ROW cannot reach
  // this shape: it injects inside tu_launchGoutwE8, AFTER this function has been entered, so its
  // skipped row still runs the row gin that clears the latch. This returns by the same road
  // isDeadGridAttention takes and from below ArmGuard, so the two guards are what is under test.
  //
  // LF_GRID_SKIP_PASS=k kills eligible-width calls k and k+1, once each. With the row pass at an
  // odd index the two cases are adjacent values of k:
  //   k odd  -> skip A row + A column: A never arms and nothing reads it.
  //             799 arms, 1598/1598 passes/whole, 287,640,000 VERIFY rows at n=600.
  //   k even -> skip A column + B row: A writes with no reader, B reads with no producer and
  //             must REFUSE. 799 arms, 1598/1598, 287,280,000 rows.
  // The second is the discriminating one: without either clear the stale plane is compared and
  // the count returns to 287,640,000.
  {
    static const int skipPass = getenv("LF_GRID_SKIP_PASS") ? atoi(getenv("LF_GRID_SKIP_PASS")) : 0;
    static int seen = 0;
    if (skipPass && ginmoments::at(C)) {
      ++seen;
      if (seen == skipPass || seen == skipPass + 1) return;
    }
  }
#endif
  if (isDeadGridAttention(pre)) return;
  size_t pairs = (size_t)n * n; int Wd = heads * D;
  if constexpr (std::is_same_v<T, half>) {
    // three fused kernels (fusedtriangle.cuh): LN + the bias projection (head-major), then per
    // chunk LN + q/k/v/gate (reading the column direction's rows transposed in place, with gatingQueryBias
    // on the gate quarter), the flash kernel, and the output projection (with outputProjectionBias) added into
    // the pair (RoseTTAFold3 on 5CAJ: trunk 385.5 -> 295.2 ms warm / 428.4 -> 344.3 ms cold, -90.3 ms / -23.4%)
    if (C == 128 && Wd == 128 && heads <= 16 && gridFusedFits() && !RESIDUAL_UNTRANSPOSED && !M.flag("trunk.dialect.bf16TriAttBias")) {
      int stride = gridBiasStride(n);
      const bool fusedRowGin = !tr && tout90::FUSE_GIN.done;
      const bool fusedColGin = tr && gout90::FUSE_GIN.done;
      const bool fusedRowGin80 = !tr && pairfuse80::FUSE_GIN.done && pairfuse80::FUSE_GIN.n == n && pairfuse80::FUSE_GIN.stride == stride;
      const bool fusedColGin80 = tr && pairfuse80::FUSE_GOUT_GIN.done && pairfuse80::FUSE_GOUT_GIN.n == n && pairfuse80::FUSE_GOUT_GIN.stride == stride;
      const bool fusedRowGinG8 = !tr && f8a::FUSE_GIN_G8.done && f8a::FUSE_GIN_G8.n == n && f8a::FUSE_GIN_G8.stride == stride && f8a::FUSE_GIN_G8.heads == heads;
      const bool fusedGin = fusedRowGin || fusedColGin || fusedRowGin80 || fusedColGin80 || fusedRowGinG8;
      half* bias = fusedRowGin ? tout90::FUSE_GIN.bias
                 : fusedColGin ? gout90::FUSE_GIN.bias
                 : fusedRowGin80 ? pairfuse80::FUSE_GIN.bias
                 : fusedColGin80 ? pairfuse80::FUSE_GOUT_GIN.bias
                 : fusedRowGinG8 ? f8a::FUSE_GIN_G8.bias
                 : scratch<half>("grid.bias", (size_t)heads * n * stride);
      const float* gateBias = hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr;
      const float* outBias = hasW(pre + ".outputProjectionBias") ? W(pre + ".outputProjectionBias") : nullptr;
      float scale = 1.f / sqrtf((float)D);
      // FP8 attention where the card has it (flash8Run): k and v written e4m3 by the projection, the f16 kernel's
      // k and v never written
      const bool f8 = D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn();
#if LF_GRID_QG_PACK
      const bool wantQ8 = (lfmath::allowApprox() ? gridQ8hBuilt() : gridQ8Built()) && f8 &&
                          (ccOf() == 120 || (LF_GRID_Q8_SM89 && ccOf() == 89)) &&
                          gemm16Sms() < 150 && !tc5a::ready() && C == 128 && Wd == 128;
      const bool wantQgPack = wantQ8 && ccOf() == 89 && !LF_GRIDIN8H_SM89;
      const bool kv8CanHalf = f8 && ccOf() == 89 && LF_GRID_VT16 && Wd == 128 && n >= gp12::minTokens() && !mg::splitting(pair);
      const size_t qStrideAlloc = wantQgPack ? (size_t)(3 * Wd / 2) : (size_t)(4 * Wd);
#endif
      const size_t f8Row = f8 ? (size_t)3 * Wd : 0;          // (k8, v8 and the transposed v: bytes an element)
      // 🔴 THE BIAS IS MADE BY THE FIRST CHUNK'S PROJECTION, NOT A PASS OF ITS OWN: that kernel reads every pair once - its
      // LN, the bias from it, and q, k, v and gate for the chunk's rows alone (gridInK's window) - so a fold whose rows
      // fit one chunk runs exactly the old whole form (every row in one pass, the bias in the same kernel), and a larger
      // one keeps that form's single read of the pair for the bias without its buffers for every row. The whole form
      // was its own branch and lever (grid.whole): 1.6-2.0% of a fold at 256-1,536 tokens, and at 3,072 and 4,096 on a
      // GH200 1.3% and 1.0% for 11 and 15 GB (and on a 40 GB A100 at 3,072 the 24 GB that crowded the card: 168 s
      // against 117)
      const bool lean = shortPair(pairs, C) || mg::splitting(pair);
      const bool g128I8 = !fusedGin && !f8 && !lean && grid128_80::prepare(pre, heads, pairs, tr);
      std::string qkvg = g128I8 ? std::string() : qkvgWeight(pre, C, Wd, true);
      std::string wb = g128I8 ? std::string() : paddedColumns(pre + ".pairBiasProjection", C, heads, 16);
      if (fusedGin) {
        // toutGin90K already wrote bias with inline zero-padding to stride
      } else if (lean) {
        // on a card short of room the 16-column projection in chunks of pairs, each laid into the bias
        size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / 16));
        float* raw = scratch<float>("grid.raw16", per * 16);
        CK(cudaMemsetAsync(bias, 0, (size_t)heads * n * stride * 2, STREAM));     // the padding columns
        for (size_t r0 = 0; r0 < pairs; r0 += per) {
          size_t r = std::min(per, pairs - r0);
          lnHeads128<16>(pairRow(pair, r0, C), pre + ".actNormScale", pre + ".actNormOffset", wb, raw, r);
          biasFromRawRowsK<half><<<blocks((size_t)heads * r), 256, 0, STREAM>>>(raw, bias, r0, r, n, stride, heads,
                                                                              tr && swapBias, LOG2E);
        }
      } else if (!g128I8) CK(cudaMemsetAsync(bias, 0, (size_t)heads * n * stride * 2, STREAM));    // (the padding columns)
      size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * 4 * Wd)));
      // as many rows a chunk (up to 256) as what is free allows, where 64M elements is ~18 rows at 6,916 tokens: 43,120
      // flash launches a trunk pass become 3,136, the grid attention 166.2 -> 163.2 s and gridInK 7.2 -> 6.3 of a 6,916-
      // token pass
      size_t perRow = (size_t)n * (5 * Wd * 2 + f8Row), spFixed = 0;
#if LF_GRID_QG_PACK
      // Outside Ada FP8 keep the existing chunk boundaries, including on
      // cards where the K dimension is not already a multiple of 64.
      if (wantQgPack || kv8CanHalf) {
        const size_t nkPad = ((size_t)n + 63) / 64 * 64;
        perRow = (size_t)n * ((qStrideAlloc + (size_t)Wd) * 2 + (size_t)2 * Wd) + nkPad * Wd;
        spFixed = 128 * qStrideAlloc * sizeof(half);
      }
#endif
#if LF_SPARSE_GRID80 && defined(LF_AF3_MAIN_TU)
      const bool spWide128 = LF_SPARSE_GRID80_WIDE_SM80 && lfmath::allowApprox() && !f8 && (MASK_ALL_ONES || !mask) &&
                             !mg::splitting(pair) && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                             sparsegrid80::eligibleWide(ccOf(), n, heads, D, n, pre.c_str());
      if (spWide128) {
        perRow += sparsegrid80::bytesPerRowWide(n, heads); spFixed = sparsegrid80::fixedBytesWide(n, heads);
      } else if (lfmath::allowApprox() && !f8 && (MASK_ALL_ONES || !mask) && !mg::splitting(pair) &&
                 !(LF_SPARSE_GRID80_QB16 && (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD)) &&
                 sparsegrid80::eligible(ccOf(), n, heads, D, n, pre.c_str())) {
        perRow += sparsegrid80::bytesPerRow(n); spFixed = sparsegrid80::fixedBytes(n);
      }
#endif
      size_t maxR = lean ? 256 : std::max<size_t>(256, ((size_t)1 << 19) / std::max(n, 1));
      R = std::max<size_t>(R, std::min<size_t>(n, leverRows("grid.rows", perRow, maxR, spareKept(cardBytes(), 16) + spFixed)));
      // OPUS 83265dd7 (AF3_GRID_CHAIN=2 default): keep a single chunk of n rows when memory allows, including lengths where
      // the old last chunk was under 64 rows (e.g. 1044 -> 502 + 502 + 40), unlocking Hopper fusion on every row.
      static const bool chain = true;
      static const int chainMax = 2048;
      if (chain && !lean && !f8 && n <= chainMax && R == maxR && R < (size_t)n && C == 128 && Wd == 128 && !mg::splitting(pair)) {
        const size_t last = n % R ? n % R : R;
        const size_t bytes = (size_t)n * perRow + spFixed + 128 * 4 * Wd * sizeof(half);
        static const bool chainAll = true;
        if ((chainAll || (last >= 64 && last * n >= (size_t)h90Min() * h90Min())) &&
            ((!outBias && !gateBias) || gridbias90::enabled() || grid128_80::allowBiasChain() || pairfuse80::allowBiasChain()) &&
            lever("grid.chain", bytes, {"grid.qkvg", "grid.gathered", "grid.sp.meta", "grid.sp.pbsel"}))
          R = n;
      }
      // With FP8 grid attention (f8), keep a single chunk of n rows when memory allows, avoiding the 724->725
      // launch split and redundant pair reads/LN across extra chunks (bit-identical on bf16 pair; --define=LF_GRID_CHAIN_F8=0 disables).
      if (gridChainF8(n) && chain && !lean && f8 && n <= chainMax && maxR < (size_t)n &&
          C == 128 && Wd == 128 && !mg::splitting(pair) && strcmp(MEM_PHASE, "diffusion") != 0) {
        const size_t nk = ((size_t)n + 63) / 64 * 64;
#if LF_GRID_QG_PACK
        const size_t bytes = (size_t)n * n * ((qStrideAlloc + (size_t)Wd) * 2 + (size_t)(kv8CanHalf ? Wd : 2 * Wd)) +
                             (size_t)n * Wd * nk + 128 * qStrideAlloc * sizeof(half);
#else
        const size_t bytes = (size_t)n * n * (5 * Wd * 2 + 2 * Wd) + (size_t)n * Wd * nk + 128 * 4 * Wd * sizeof(half);
#endif
        const char* key = strcmp(MEM_PHASE, "confidence") == 0 ? "grid.chain.conf" : "grid.chain";
        if (lever(key, bytes, {"grid.qkvg", "grid.gathered", "grid.kv8", "attn.vt8"}))
          R = n;
      }
      if ((fusedColGin || fusedRowGin80 || fusedColGin80 || fusedRowGinG8) && !lean && !mg::splitting(pair)) R = n;
      // Wave-aware chunk sizing above 1,400 tokens (OPUS C96 / AF3_GRID_WAVE=0 opt-out): chooses multiple-of-4 R in
      // [R - 64, min(n - 1, leverRows(R + R/16))] minimizing total waves under fl90::rowItems (e.g. R=228 at 2048 & 4096
      // for 4x3 on 114 SMs -> exact 44.000 full waves/chunk at 4096), while banning 1..63-row tails that break GATE_OUT.
      static const bool waveRows = true;
      if (waveRows && hopperKernels() && !f8 && PAIR16 && MASK_ALL_ONES && C == 128 && Wd == 128 && D == 32 &&
          n > 1400 && R >= 64 && R < (size_t)n && !mg::splitting(pair)) {
        static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
        const bool k8 = fp8TriHopper();
        const bool q8 = k8;
        if (fl90::rowItems(n, (int)R, heads, k8, q8) > 0) {
          const size_t up = std::min<size_t>((size_t)n - 1,
                                             std::max(R, leverRows("grid.rows", perRow, R + R / 16, spareKept(cardBytes(), 16) + spFixed)));
          const size_t minPairs = (size_t)h90Min() * h90Min();
          auto fits = [&](size_t r) { const size_t t = n % r; return r * n >= minPairs && (t == 0 || (t >= 64 && t * n >= minPairs)); };
          auto waves = [&](size_t r) -> size_t {
            const size_t full = (size_t)fl90::rowItems(n, (int)r, heads, k8, q8), t = n % r;
            const size_t tail = t ? (size_t)fl90::rowItems(n, (int)t, heads, k8, q8) : 0;
            if (!full || (t && !tail)) return SIZE_MAX;
            return n / r * ((full + sms - 1) / sms) + (tail + sms - 1) / sms;
          };
          size_t best = R, bw = fits(R) ? waves(R) : SIZE_MAX, bc = (n + R - 1) / R;
          for (size_t r = std::max<size_t>(64, (R - 64) & ~(size_t)3); r <= up; r += 4) {
            if (r == R || !fits(r)) continue;
            const size_t w = waves(r), c = (n + r - 1) / r;
            if (w != SIZE_MAX && (w < bw || (w == bw && c < bc))) { best = r; bw = w; bc = c; }
          }
          R = best;
        }
      }
      // On Hopper a 1..63-row tail loses GATE_OUT (including K8/Q8) and can rule out transition fusion for the
      // entire grid. Keep the same number of chunks and a uniform step, as runGateTrans predicts the tail from
      // the first step. At n=800, R=256 this gives four chunks of 200. Leave the wave choice alone if it fits.
      if (LF_GRID_EVEN_CHUNKS && R >= 64 && R < (size_t)n && !f8 && PAIR16 && D == 32 && MASK_ALL_ONES &&
          hopperKernels() && !mg::splitting(pair)) {
        const size_t tail = n % R;
        if (tail && tail < 64) {
          const size_t chunks = n / R + 1, r = (n + chunks - 1) / chunks;
          if ((chunks - 1) * r + 64 <= (size_t)n) R = r;
        }
      }
#if LF_SPARSE_GRID80 && defined(LF_AF3_MAIN_TU)
      // End a chunk on a group boundary. Splitting a group changes its selected keys (KITE).
      const size_t spGroupRows = spWide128 ? sparsegrid80::WIDE_RB : sparsegrid80::RB;
      if (lfmath::allowApprox() && !f8 && (MASK_ALL_ONES || !mask) && !mg::splitting(pair) && R < (size_t)n && R > spGroupRows &&
          !(LF_SPARSE_GRID80_QB16 && (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD)) &&
          (spWide128 || sparsegrid80::eligible(ccOf(), n, heads, D, R, pre.c_str()))) R -= R % spGroupRows;
#endif
      int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);          // (multi-GPU: this rank's rows or columns)
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
      // Pick one Q/K width for the full grid, including a last chunk below MIN_BLOCKS.
      const bool useMla8 = f8 && pair_mla::active8(n) && !gateBias && !fusedGin && !lean && glo == 0 && ghi == n &&
                           C == 128 && Wd == 128 && heads == 4 && D == 32 && (stride & 7) == 0;
#endif
#if LF_GRID_QG_PACK
      const size_t chunkR = std::min(R, (size_t)n);
      const size_t chunkPairs = chunkR * (size_t)n;
      const size_t kv8AllocBytes = kv8CanHalf
          ? std::max(chunkPairs * (size_t)Wd,
                     std::min(chunkPairs, (size_t)(MIN_BLOCKS - 1) * 128) * (size_t)(2 * Wd))
          : chunkPairs * (size_t)(2 * Wd);
#endif
      for (size_t r0 = glo; r0 < (size_t)ghi; r0 += R) {
        size_t rows = std::min(R, (size_t)ghi - r0), prs = rows * n;
        half* qkvgOut = (fusedRowGin && r0 == 0 && prs == pairs) ? tout90::FUSE_GIN.out
                      : (fusedColGin && r0 == 0 && prs == pairs) ? gout90::FUSE_GIN.out
                      : (fusedRowGin80 && r0 == 0 && prs == pairs) ? pairfuse80::FUSE_GIN.out
                      : (fusedColGin80 && r0 == 0 && prs == pairs) ? pairfuse80::FUSE_GOUT_GIN.out
                      : (fusedRowGinG8 && r0 == 0 && prs == pairs) ? f8a::FUSE_GIN_G8.out
#if LF_GRID_QG_PACK
                      : scratch<half>("grid.qkvg", (std::min(R, (size_t)n) * n + 128) * qStrideAlloc);   // padding: the last query block
#else
                      : scratch<half>("grid.qkvg", (std::min(R, (size_t)n) * n + 128) * 4 * Wd);   // padding: the last query block
#endif
        uint8_t* kv8 = (fusedRowGinG8 && r0 == 0 && prs == pairs) ? f8a::FUSE_GIN_G8.kv8
#if LF_GRID_QG_PACK
                     : f8 ? scratch<uint8_t>("grid.kv8", kv8AllocBytes) : nullptr;
#else
                     : f8 ? scratch<uint8_t>("grid.kv8", std::min(R, (size_t)n) * n * 2 * Wd) : nullptr;
#endif
        // (the projection on e4m3 MMAs - fp8host.cuh's gridIn8, gridInK's form - is built and NOT called: measured on a Colab
        // RTX PRO 6000 it is the largest of the three e4m3 forms' deviations from the f16 trunk for the smallest gain,
        // dev/af3.md; `f8a::gridIn8(pre, qkvg, pair, qkvgOut, n, 0, pairs, tr, wb, bias, heads, stride, tr && swapBias, kv8,
        // gateBias ? gateBias - 3 * C : nullptr, r0 * n, r0 * n + prs, C, 4 * Wd)` before each gridIn128 is the arm)
        // (a Hopper card, the chunk all three of its kernels': the gate made by the output kernel - flash90.cuh's GATE_OUT)
        static const bool gateOutOn = hopperKernels();
        fl90::GATE_OUT = fl90::GateOut{};
        fl90::GATE_OUT.want = gateOutOn && !f8 && PAIR16 && C == 128 && Wd == 128 && D == 32 && MASK_ALL_ONES && glo == 0 && n >= h90Min() &&
                              rows >= 64 && prs >= (size_t)h90Min() * h90Min();
#if LF_FL_SP_PASSES != 0
        fl90::GATE_OUT.sparseOk = fl90::pairformerSparseEligible(pre.c_str()) && lfmath::allowApprox() &&
                                  !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#endif
        // (the attention's score scale, for gin90 to write the queries e4m3 at: AF3_Q8=0 leaves them f16)
        static const bool q8on = true;
        if (fl90::GATE_OUT.want && (q8on || fl90::q16PreWant(n, heads, D, false))) fl90::GATE_OUT.qs = 1.f / sqrtf((float)D) * LOG2E;
#if LF_GATE_OUT_SM12
        // (GeForce Blackwell, the same contract on mma.sync - flash.cuh's go12: gridInK writes q, k and v alone, flash8,
        // flash8hSm12K or flashGrid2R leave O ungated, gridOutGK makes the gate. The pair its LayerNorm reads must be the one
        // gridOutGK adds into: no RESIDUAL_INTO)
        go12::GATE_OUT12 = go12::GateOut12{};
        if (go12::on() && PAIR16 && D == 32 && (MASK_ALL_ONES || !mask) && !RESIDUAL_INTO && !mg::splitting(pair) && !fusedGin &&
            fitsSmem(go12::gridOutGSmem())) {
          go12::GATE_OUT12.want = true;
          go12::GATE_OUT12.Wq = Wh(qkvg);
          go12::GATE_OUT12.gamma = W(pre + ".actNormScale"); go12::GATE_OUT12.beta = W(pre + ".actNormOffset");
          go12::GATE_OUT12.qb = gateBias;
        }
#endif
        // (sm_120's FP8 chunk, where #299's kernel, on 150 SMs and more, reads f16 queries: the queries e4m3 out of gridInK, or gridIn8hSm12K under --approx, GRID_Q8)
        GRID_Q8 = GridQ8{};
#if LF_GRID_QG_PACK
        if (wantQ8) { GRID_Q8.qs = scale * LOG2E; GRID_Q8.takesLines = heads == 4 && (!lfmath::allowApprox() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD); GRID_Q8.qgPack = wantQgPack; }
#else
        if ((lfmath::allowApprox() ? gridQ8hBuilt() : gridQ8Built()) && f8 && (ccOf() == 120 || (LF_GRID_Q8_SM89 && ccOf() == 89)) && gemm16Sms() < 150 && !tc5a::ready() && C == 128 && Wd == 128) { GRID_Q8.qs = scale * LOG2E; GRID_Q8.takesLines = heads == 4 && (!lfmath::allowApprox() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD); }      // (--approx on 16-bit sums is flash8hSm12's)
#endif
        const bool whole = !lean && r0 == 0 && prs == pairs && C == 128 && Wd == 128;
        // (sm_89/sm_12x: v straight into flash8's transposed form, 16 bytes at a time - no fp8VtK pass. From gp12::minTokens(), 240 for gridInK: a grid
        // row's last tile is padded to 16 keys, which cost more than the pass at 161, 209 and 225 on an RTX PRO 4000)
#if LF_TC5_GRID128 && defined(LF_AF3_MAIN_TU)
        const bool vtTc5G2 = f8 && LF_GRID_VT16 && PAIR16 && !LF_PAIR_FP16 && C == 128 && Wd == 128 && n >= 240 && (!bias || heads <= 16) && tc5grid128::ready();
#endif
#if LF_TC5_FP8 && defined(LF_AF3_MAIN_TU)
        const bool vtTc5 = f8 && LF_GRID_VT16 && PAIR16 && !LF_PAIR_FP16 && C == 128 && Wd == 128 && n >= 240 && (!bias || heads <= 16) && tc5fp8::ready();
        bool vtDone = (f8 && LF_GRID_VT16 && (ccMajor() == 12 || (ccOf() == 89 && ((!lean && r0 == (size_t)glo) || (prs + 127) / 128 >= MIN_BLOCKS))) && Wd == 128 && n >= gp12::minTokens()) || vtTc5;
#else
        bool vtDone = f8 && LF_GRID_VT16 && (ccMajor() == 12 || (ccOf() == 89 && ((!lean && r0 == (size_t)glo) || (prs + 127) / 128 >= MIN_BLOCKS))) && Wd == 128 && n >= gp12::minTokens();
#endif
#if LF_TC5_GRID128 && defined(LF_AF3_MAIN_TU)
        if (vtTc5G2) vtDone = true;
#endif
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
        if (useMla8) vtDone = true;  // The MLA projection always writes transposed V, even for one row.
#endif
        uint8_t* vt8 = (fusedRowGinG8 && r0 == 0 && prs == pairs) ? f8a::FUSE_GIN_G8.vt8
                     : vtDone ? scratch<uint8_t>("attn.vt8", rows * Wd * ((n + 63) / 64 * 64)) : nullptr;
        // GeForce Blackwell, v not written transposed (--no-fp8): gridInK at 16 warps and 16-column stages, 256 rows a block, from 3.5
        // waves of such blocks (#136: fewer lose to a thin last wave at 221, 256 and 300 tokens on 170 SMs). The same bytes
#ifndef LF_GRID_IN_WIDE
#define LF_GRID_IN_WIDE 1
#endif
#if LF_GATE_OUT_SM12
        const bool wantGo12 = go12::GATE_OUT12.want;
#else
        const bool wantGo12 = false;
#endif
        const auto wideIn = [&](size_t rowsN) { return LF_GRID_IN_WIDE && !vt8 && !wantGo12 && ccOf() == 120 && (rowsN + 255) / 256 * 2 >= (size_t)gemm16Sms() * 7; };
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
        bool mla16Done = false, mla8Done = false;
        uint8_t* mlaQ8 = nullptr;
        half* mlaG16 = nullptr;
#endif
        if (fusedRowGin && whole) {
          fl90::GATE_OUT.in = true;
          fl90::GATE_OUT.k8 = tout90::FUSE_GIN.k8;
          fl90::GATE_OUT.q8 = tout90::FUSE_GIN.q8;
          fl90::GATE_OUT.q16Pre = tout90::FUSE_GIN.q16Pre;
          fl90::GATE_OUT.qs = tout90::FUSE_GIN.qs;
          fl90::GATE_OUT.vScale = tout90::FUSE_GIN.vScale;
          fl90::GATE_OUT.Wq = tout90::FUSE_GIN.Wq;
          fl90::GATE_OUT.gamma = tout90::FUSE_GIN.g_gin;
          fl90::GATE_OUT.beta = tout90::FUSE_GIN.b_gin;
          fl90::GATE_OUT.qb = gateBias ? gateBias - 3 * C : nullptr;
          tout90::FUSE_GIN = {};
        } else if (fusedColGin) {
          if (!whole || qkvgOut != gout90::FUSE_GIN.out || bias != gout90::FUSE_GIN.bias || !fl90::GATE_OUT.want) {
            fprintf(stderr, "grid attention: goutgGin90 handoff mismatch\n"); lfExit(1);
          }
          fl90::GATE_OUT.in = true;
          fl90::GATE_OUT.k8 = gout90::FUSE_GIN.k8;
          fl90::GATE_OUT.q8 = gout90::FUSE_GIN.q8;
          fl90::GATE_OUT.q16Pre = gout90::FUSE_GIN.q16Pre;
          fl90::GATE_OUT.qs = gout90::FUSE_GIN.qs;
          fl90::GATE_OUT.vScale = gout90::FUSE_GIN.vScale;
          fl90::GATE_OUT.Wq = gout90::FUSE_GIN.WqCol;
          fl90::GATE_OUT.gamma = gout90::FUSE_GIN.gmQ;
          fl90::GATE_OUT.beta = gout90::FUSE_GIN.btQ;
          fl90::GATE_OUT.qb = gateBias ? gateBias - 3 * C : nullptr;
          gout90::FUSE_GIN = {};
        } else if (fusedRowGin80 && whole && !kv8 && qkvgOut == pairfuse80::FUSE_GIN.out && bias == pairfuse80::FUSE_GIN.bias) {
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
          mla16Done = pairfuse80::FUSE_GIN.mla;
#endif
          pairfuse80::FUSE_GIN = {};
          vtDone = false;
        } else if (fusedColGin80 && whole && !kv8 && qkvgOut == pairfuse80::FUSE_GOUT_GIN.out && bias == pairfuse80::FUSE_GOUT_GIN.bias) {
          pairfuse80::FUSE_GOUT_GIN = {};
          vtDone = false;
        } else if (fusedRowGinG8 && whole && qkvgOut == f8a::FUSE_GIN_G8.out && kv8 == f8a::FUSE_GIN_G8.kv8 &&
                   vt8 == f8a::FUSE_GIN_G8.vt8 && bias == f8a::FUSE_GIN_G8.bias) {
          GRID_Q8.done = true;
#if LF_GRID_QG_PACK
          GRID_Q8.qgPack = f8a::FUSE_GIN_G8.qgPack;
#endif
          vtDone = true;
          f8a::FUSE_GIN_G8 = {};
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
        } else if (!f8 && !g128I8 && !fusedRowGin && !fusedColGin && pair_mla::active16(n) && !gateBias &&
                   C == 128 && Wd == 128 && heads == 4 && D == 32 && (stride & 7) == 0 && !lean && glo == 0) {
          const bool firstChunk = (r0 == (size_t)glo);
          const bool hacc16 = lfmath::allowApprox() && haccAllowed() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
          pair_mla::launchGridIn16Mla(hacc16, reinterpret_cast<const __nv_bfloat16*>(pair),
                                      W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                      pair_mla::wFor(tr), qkvgOut,
                                      n, firstChunk ? 0 : (int)r0, firstChunk ? n : (int)rows, (int)rows, tr,
                                      firstChunk ? Wh(wb) : nullptr, firstChunk ? bias : nullptr,
                                      heads, stride, tr && swapBias,
                                      hacc16 ? pair_mla::ovfDev() : nullptr, STREAM);
          CK(cudaGetLastError());
          if (hacc16) fl90::PV_HACC_USED = true;
          mla16Done = true;
        } else if (useMla8) {
          const bool firstChunk = (r0 == (size_t)glo);
          mlaQ8  = reinterpret_cast<uint8_t*>(qkvgOut);
          mlaG16 = qkvgOut + ((((size_t)rows * n * 64u + 255u) & ~size_t(255)) >> 1);
          pair_mla::launchGridInP16Q8Mla(reinterpret_cast<const __nv_bfloat16*>(pair),
                                         W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                         pair_mla::wFor(tr), mlaQ8, mlaG16, kv8, vt8,
                                         n, firstChunk ? 0 : (int)r0, firstChunk ? n : (int)rows, (int)rows, tr,
                                         firstChunk ? Wh(wb) : nullptr, firstChunk ? bias : nullptr,
                                         heads, stride, tr && swapBias,
                                         scale * LOG2E, pair_mla::ovfDev(), STREAM);
          CK(cudaGetLastError());
          fl90::PV_HACC_USED = true;
          mla8Done = true;
#endif
        } else if (g128I8) {
          if (r0 == (size_t)glo)
            grid128_80::runIn(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, tr, tr && swapBias, 0, pairs, r0 * n, r0 * n + prs);
          else
            grid128_80::runIn(pair, pre, gateBias, qkvgOut, nullptr, n, 0, heads, tr, false, r0 * n, prs, r0 * n, r0 * n + prs);
        } else if (whole &&     // (a small pair, every row in this chunk: the projection in warp sets)
            gridInSets(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg), gateBias ? gateBias - 3 * C : nullptr,
                       qkvgOut, n, pairs, tr, Wh(wb), bias, heads, stride, kv8, C, 4 * Wd, tr && swapBias)) vtDone = false;
#if LF_TC5_GRID128 && defined(LF_AF3_MAIN_TU)
        else if (vtTc5G2 && !lean && r0 == (size_t)glo &&
                 tc5grid128::gridInTc2Vt8Run(PAIR16, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg),
                                             gateBias, qkvgOut, n, 0, pairs, tr, Wh(wb), bias,
                                             heads, stride, tr && swapBias, kv8, vt8, r0 * n, r0 * n + prs)) {}
        else if (vtTc5G2 && !(!lean && r0 == (size_t)glo) &&
                 tc5grid128::gridInTc2Vt8Run(PAIR16, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg),
                                             gateBias, qkvgOut, n, r0 * n, prs, tr, nullptr, nullptr,
                                             0, 0, false, kv8, vt8, 0, SIZE_MAX)) {}
#if !LF_TC5_FP8
        else if (vtTc5G2 && (vtDone = false, vt8 = nullptr, false)) {}
#endif
#endif
#if LF_TC5_FP8 && defined(LF_AF3_MAIN_TU)
        else if (!lean && r0 == (size_t)glo) {   // (every pair's LN and bias, this chunk's q, k, v and gate)
          if (!(vtTc5 && tc5fp8::gridInTc1Vt8Run(PAIR16, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg),
                                                 gateBias, qkvgOut, n, 0, pairs, tr, Wh(wb), bias,
                                                 heads, stride, tr && swapBias, kv8, vt8, r0 * n, r0 * n + prs))) {
            if (vtTc5) { vtDone = false; vt8 = nullptr; }
            gridIn128(pair, pre, qkvg, qkvgOut, n, 0, pairs, tr, Wh(wb), bias, heads, stride, tr && swapBias, kv8, gateBias,
                      wideIn(pairs), vt8, r0 * n, r0 * n + prs);
          }
        } else {
          if (!(vtTc5 && tc5fp8::gridInTc1Vt8Run(PAIR16, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg),
                                                 gateBias, qkvgOut, n, r0 * n, prs, tr, nullptr, nullptr,
                                                 0, 0, false, kv8, vt8, 0, SIZE_MAX))) {
            if (vtTc5) { vtDone = false; vt8 = nullptr; }
            gridIn128(pair, pre, qkvg, qkvgOut, n, r0 * n, prs, tr, nullptr, nullptr, 0, 0, false, kv8, gateBias, wideIn(prs), vt8);
          }
        }
#else
        else if (!lean && r0 == (size_t)glo)     // (every pair's LN and bias, this chunk's q, k, v and gate)
          gridIn128(pair, pre, qkvg, qkvgOut, n, 0, pairs, tr, Wh(wb), bias, heads, stride, tr && swapBias, kv8, gateBias,
                    wideIn(pairs), vt8, r0 * n, r0 * n + prs);
        else gridIn128(pair, pre, qkvg, qkvgOut, n, r0 * n, prs, tr, nullptr, nullptr, 0, 0, false, kv8, gateBias, wideIn(prs), vt8);
#endif
        half* gathered = scratch<half>("grid.gathered", std::min(R, (size_t)n) * n * Wd);
        fl90::GATE_OUT.wantGatherE8 = whole && !f8 && PAIR16 && (!outBias || gridbias90::enabled()) && fl90::GATE_OUT.want && fl90::GATE_OUT.in &&
                                      fl90::GATE_OUT.k8 && fl90::GATE_OUT.q8 && (lfmath::allowApprox() || gout90::ggE8F32On()) &&
                                      gout90::canConsumeGatherE8(n, tr, outBias != nullptr, gateBias != nullptr);
        fl90::GATE_OUT.gatherE8 = false;
#if LF_O16_BYTES
        const bool o16b = whole && !f8 && PAIR16 && fl90::GATE_OUT.want && fl90::GATE_OUT.in && !fl90::GATE_OUT.k8 && !fl90::GATE_OUT.q8 && C == 128 && Wd == 128 &&
                          gout90::canConsumeO16(n, tr, outBias != nullptr, gateBias != nullptr);
#if LF_O16_BYTES == 1
        fl90::GATE_OUT.wantGatherE8 = fl90::GATE_OUT.wantGatherE8 || o16b;
#endif
#endif
        const bool q8 = GRID_Q8.done, lines = GRID_Q8.lines;
#if LF_GRID_QG_PACK
        const bool qgPack = q8 && GRID_Q8.qgPack;
        // Post-launch guard ensuring buffer layout matched the kernel that wrote qkvgOut.
        if (wantQgPack && f8 && !qgPack
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
            && !mla8Done
#endif
           ) {
          fprintf(stderr, "grid attention: packed Q8+Gate16 requested but producer did not honor LF_GRID_QG_PACK\n");
          lfExit(1);
        }
#endif
        GRID_Q8 = GridQ8{};
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
        if (mla8Done) {
          pair_mla::launchFlash8hBfwMla(mlaQ8, mlaG16, kv8, vt8, bias, stride, gathered,
                                        n, (n + 63) / 64 * 64, heads, rows, n >= 3500 ? 4 : 0,
                                        pair_mla::ovfDev(), STREAM);
          CK(cudaGetLastError());
        } else if (mla16Done) {
          // The fused row path can bypass launchGridIn16Mla and its usage flag.
          fl90::PV_HACC_USED = true;
          pair_mla::launchFg2r16Mla(qkvgOut, bias, stride, gathered, n, heads, scale, rows,
                                    n >= 3500 ? 4 : FA2_SW_SMALL, pair_mla::ovfDev(), STREAM);
          CK(cudaGetLastError());
        } else
#endif
#if LF_GRID_LINES
        if (lines) flash8LinesRun(qkvgOut, kv8, vt8, bias, stride, gathered, n, heads, rows);
        else
#endif
        if (f8) {
#if LF_GRID_QG_PACK
          if (!(fusedRowGinG8 && r0 == 0 && prs == pairs) &&
              (size_t)prs * (vtDone ? (size_t)Wd : (size_t)(2 * Wd)) > kv8AllocBytes) {
            fprintf(stderr, "grid attention: grid.kv8 (%zu B) smaller than required (%zu B, vtDone=%d)\n",
                    kv8AllocBytes, (size_t)prs * (vtDone ? (size_t)Wd : (size_t)(2 * Wd)), (int)vtDone);
            lfExit(1);
          }
#endif
          flash8Run(qkvgOut, kv8, vtDone ? vt8 : kv8 + prs * Wd, bias, stride, gathered, n, heads, rows, scale, nullptr, -1, vtDone, true, q8
#if LF_GRID_QG_PACK
              , qgPack
#endif
              );
        }
#if LF_SPARSE_GRID80 && defined(LF_AF3_MAIN_TU)
        else if (spWide128 && !q8 && !fl90::GATE_OUT.in
#if LF_GATE_OUT_SM12
                 && !go12::GATE_OUT12.in
#endif
                 && (R >= (size_t)n || R % sparsegrid80::WIDE_RB == 0) &&
                 r0 % sparsegrid80::WIDE_RB == 0 && (rows % sparsegrid80::WIDE_RB == 0 || r0 + rows == (size_t)ghi) &&
                 sparsegrid80::eligibleWide(ccOf(), n, heads, D, rows, pre.c_str())) {
          char* spMeta = scratch<char>("grid.sp.meta", sparsegrid80::metaBytesWide(n, rows, heads));
          if (sparsegrid80::launchWide<half>(qkvgOut, bias, stride, gathered, n, heads, rows, scale, false,
                                             spMeta, fl90::pvOvfDev(), STREAM)) {
            fl90::PV_HACC_USED = true;
            CK(cudaGetLastError());
          } else {
            flashGrid<half>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D, r0, rows, tr, scale);
          }
        } else if (lfmath::allowApprox() && !q8 && (MASK_ALL_ONES || !mask) && !fl90::GATE_OUT.in
#if LF_GATE_OUT_SM12
                 && !go12::GATE_OUT12.in
#endif
                 && !(LF_SPARSE_GRID80_QB16 && (spWide128 || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD))
                 && (!LF_SPARSE_GRID80_QB16 || (rows % sparsegrid80::RB == 0 || r0 + rows == (size_t)ghi))
                 && !mg::splitting(pair) && r0 % sparsegrid80::RB == 0 && sparsegrid80::eligible(ccOf(), n, heads, D, rows, pre.c_str())) {
          char* spMeta = scratch<char>("grid.sp.meta", sparsegrid80::metaBytes(n, rows));
          const size_t spBiasElems = sparsegrid80::biasSelElements(n, rows);
          half* spBias = spBiasElems ? scratch<half>("grid.sp.pbsel", spBiasElems) : nullptr;
          if (LF_SPARSE_GRID80_QB16) fl90::PV_HACC_USED = true;
          sparsegrid80::launch(qkvgOut, bias, stride, gathered, n, rows, scale, spMeta, spBias,
                               LF_SPARSE_GRID80_QB16 ? fl90::pvOvfDev() : nullptr, STREAM);
          CK(cudaGetLastError());
        }
#endif
        else flashGrid<half>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D, r0, rows, tr, scale);
#if LF_O16_BYTES == 2
        if (o16b && fl90::GATE_OUT.att) {
          static half* o8 = nullptr; static size_t room = 0;
          if (prs * 128 > room) { room = prs * 128; CK(cudaMalloc(&o8, room)); fprintf(stderr, "o16b: the attention's output stored as bytes, n %d\n", n); }
          fl90::o16bPackK<<<8192, 256, 0, STREAM>>>(gathered, reinterpret_cast<uint8_t*>(o8), prs * 8); CK(cudaGetLastError());
          gathered = o8; fl90::GATE_OUT.gatherE8 = true;
        }
#endif
        if (gout90::FUSE_GIN.want) {
          if (!tr && whole && fl90::GATE_OUT.want && fl90::GATE_OUT.att && !f8 && PAIR16 && (!outBias || gridbias90::enabled())) {
            gout90::FUSE_GIN.out = qkvgOut;
            gout90::FUSE_GIN.bias = bias;
            gout90::FUSE_GIN.stride = stride;
          } else {
            gout90::FUSE_GIN.want = false;
          }
        }
        bool outFused80 = false;
        if (!fl90::GATE_OUT.in && into(pair) == pair
#if LF_GATE_OUT_SM12
            && !go12::GATE_OUT12.att
#endif
        ) {
#if LF_GOUT_TRANS8H_ADA && defined(LF_AF3_MAIN_TU)
          if (tr && C == 128 && Wd == 128 && !g128I8 && gout_trans8h_ada::FUSE.want) {
            const half* Wout = Wh(pre + ".outputProjection");
            if ((((uintptr_t)gathered | (uintptr_t)Wout | (uintptr_t)pair | (uintptr_t)gout_trans8h_ada::FUSE.W1t | (uintptr_t)gout_trans8h_ada::FUSE.W2h) & 15) == 0 &&
                (!outBias || ((uintptr_t)outBias & 15) == 0)) {
              gout_trans8h_ada::launch(gathered, Wout, outBias, pair,
                                       gout_trans8h_ada::FUSE.lnScale, gout_trans8h_ada::FUSE.lnOffset,
                                       gout_trans8h_ada::FUSE.W1t, gout_trans8h_ada::FUSE.W2h,
                                       n, r0, rows, gout_trans8h_ada::FUSE.I, gout_trans8h_ada::FUSE.s1,
                                       gout_trans8h_ada::FUSE.pvOvf, STREAM);
              gout_trans8h_ada::FUSE.doneRows += rows * (size_t)n;
              outFused80 = true;
            }
          }
#endif
          if (!outFused80 && !tr && whole && !f8 && !vtDone && pairfuse80::FUSE_GOUT_GIN.want)
            outFused80 = pairfuse80::runGoutGin(gathered, Wh(pre + ".outputProjection"), outBias, pair, qkvgOut, bias, n, heads, stride);
          else if (!outFused80 && tr && C == 128 && Wd == 128 && pairfuse80::FUSE_TRANS.want) {
            const int cc = ccOf();
            if (LF_TRANS_HEADS && LF_TRANS_HEADS_SM80 && cc >= 80 && cc < 89 &&
                pairfuse80::FUSE_TRANS.doneRows == 0 && !pairfuse80::FUSE_TRANS.hOut &&
                TRANS_HEADS.arm && TRANS_HEADS.rows == (size_t)n * n && !TRANS_HEADS.made && pairfuse80::canRunGoutTrans()) {
              TRANS_HEADS.arm();
              pairfuse80::FUSE_TRANS.hScale = TRANS_HEADS.scale;
              pairfuse80::FUSE_TRANS.hOffset = TRANS_HEADS.offset;
              pairfuse80::FUSE_TRANS.Wh = TRANS_HEADS.w;
              pairfuse80::FUSE_TRANS.hOut = TRANS_HEADS.out;
            }
            outFused80 = pairfuse80::runGoutTrans(gathered, Wh(pre + ".outputProjection"), outBias, pair,
                                                 [&] { return transitionW1Tiles<false>(pairfuse80::FUSE_TRANS.W1, 128, pairfuse80::FUSE_TRANS.I, 16); },
                                                 n, r0, rows);
          }
        }
        if (outFused80) {}
        else if (g128I8) grid128_80::runOut(gathered, pre, outBias, into(pair), n, r0 * n, prs, tr);
        else if (!tr && !PAIR16 && !outBias) linear<half, float>(gathered, into(pair) + r0 * n * C, prs, Wd, C, pre + ".outputProjection", false, 1.f);
        else if (r0 == 0 && prs == pairs && C == 128 && Wd == 128 &&
                 gridOutSets<128>(gathered, Wh(pre + ".outputProjection"), outBias, into(pair), n, 0, prs, tr)) {}
        else gridOut128(gathered, pre + ".outputProjection", into(pair), n, r0 * n, prs, tr, outBias);
        if (fl90::GATE_OUT.in && !fl90::GATE_OUT.out) { fprintf(stderr, "grid attention: gin90 wrote no gate and no kernel after it made one\n"); lfExit(1); }
        fl90::GATE_OUT = fl90::GateOut{};
#if LF_GATE_OUT_SM12
        if (go12::GATE_OUT12.in && (!go12::GATE_OUT12.att || !go12::GATE_OUT12.out)) {
          fprintf(stderr, "grid attention: gridInK wrote no gate and %s\n", go12::GATE_OUT12.att ? "gridOutGK did not make it" : "the attention read one");
          lfExit(1);
        }
        go12::GATE_OUT12 = go12::GateOut12{};
#endif
      }
      // (on a card short of room given back: the next triangle's blocks size themselves by what is free)
      if (lean) releaseScratch({ "grid.qkvg", "grid.gathered", "grid.kv8", "attn.vt8", "grid.sp." });
      if (mg::splitting(pair)) mg::exchange(tr, n, C, PAIR16 ? 2 : 4, n, 1);
      return;
    }
  }
  // On a card short of room the LayerNorm'd pair is not kept: it is per pair position, so the bias pass and
  // each chunk's q/k/v/gate take it again from the pair (a column chunk gathered transposed first). In
  // place that is safe: a row chunk writes only its own rows, a column chunk only its own columns, and the
  // bias is all taken before any is written.
  const bool streamNorm = shortPair(pairs, C);
  // (a Hopper card at 256 channels: gin256.cuh makes the bias and each chunk's q, k, v and gate from the pair itself - no normed
  // copy, no bias layout pass, no transposed gather, no GEMM)
  bool g256 = false, gw90 = false;
  const bool rawBias = M.flag("trunk.dialect.bf16TriAttBias");     // (its bias is rounded before it is laid out: the raw one is wanted)
#if (LF_TRIATTN_ADA_FP16IN || LF_TRIATTN_ADA_FP16IN_H16) && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) {
    const bool hasOutBias = hasW(pre + ".outputProjectionBias");
    if (ada::tryGridInWide16Ada(PAIR16, C, Wd, D, heads, n, pairs, rawBias, MASK_ALL_ONES, hasOutBias,
                                RESIDUAL_UNTRANSPOSED, mg::splitting(pair), GRID_JOIN.want)) {
      unsigned* const ovfA16 = fl90::pvOvfDev();      // (allocated at the model's load, af3.cu)
      if (ovfA16) {
        const std::string wbName = pre + ".pairBiasProjection";
        const float *lnSA = W(pre + ".actNormScale"), *lnOA = W(pre + ".actNormOffset");
        fl90::PV_HACC_USED = true;
        const int strideA = gridBiasStride(n);
        const int nkA = (n + 63) / 64 * 64;
        half* biasA = scratch<half>("grid.bias", (size_t)heads * n * strideA);
        half* qgA = scratch<half>("grid.adaQg", pairs * 2 * (size_t)C);
        uint8_t* k8A = scratch<uint8_t>("grid.adaK8", pairs * (size_t)C);
        uint8_t* vt8A = scratch<uint8_t>("attn.vt8", (size_t)n * (size_t)C * (size_t)nkA);
        P16* g16A = scratch<P16>("grid.gathered", pairs * (size_t)Wd);
        const float* gateBiasA = hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr;
#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
        const bool didGridWa = gridwa::runCompact(pre, C, pair, lnSA, lnOA, Wh(wbName), gateBiasA,
                                                  qgA, k8A, vt8A, biasA, n, heads, strideA, tr, tr && swapBias, ovfA16);
#else
        constexpr bool didGridWa = false;
#endif
        if (!didGridWa) {
          const std::string qkvgName = qkvgWeight(pre, C, Wd, true);
          const half* WqA = Wh(qkvgName);
          CK(cudaMemsetAsync(biasA, 0, (size_t)heads * n * strideA * 2, STREAM));
          constexpr bool qkvF32A = LF_TRIATTN_ADA_FP16IN != 0;
          ada::launchGridInWide16Ada(qkvF32A, C, pair, lnSA, lnOA,
                                     WqA, Wh(wbName), gateBiasA, qgA, k8A, vt8A, biasA, n, heads, strideA,
                                     0u, (unsigned)pairs, tr, tr && swapBias, 0u, (unsigned)pairs, ovfA16, STREAM);
        }
        const int swA = n >= 3500 ? 4 : 0;
#if LF_TRIATTN_ADA_F32
        if (ada::F32_READY) {
          const int swF32 = n >= 3500 ? 4 : -1;
          ada_f32::launchFlash8AdaF32(tr, qgA, k8A, vt8A, biasA, strideA, g16A,
                                      n, nkA, heads, (size_t)n, 1.f / sqrtf((float)D), swF32, ovfA16, STREAM);
        } else
#endif
        {
          const int rrA = ada::pickFlash8hRR(n, heads, (size_t)n);
          const bool fmaA = (rrA == 4);
          ada::launchFlash8hAdaV2(tr, rrA, fmaA, qgA, k8A, vt8A, biasA, strideA, g16A,
                                  n, nkA, heads, (size_t)n, 1.f / sqrtf((float)D), swA, ovfA16, STREAM);
        }
        linear<P16, P16>(g16A, reinterpret_cast<P16*>(into(pair)), pairs, Wd, C, pre + ".outputProjection", false, 1.f);
        return;
      }
    }
  }
#endif
#if LF_TRIATTN_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) {
    const bool hasOutBias = hasW(pre + ".outputProjectionBias");
    if (ada::tryGridInWide8H16(PAIR16, C, Wd, D, heads, n, pairs, rawBias, MASK_ALL_ONES, hasOutBias,
                               RESIDUAL_UNTRANSPOSED, mg::splitting(pair), GRID_JOIN.want)) {
      static LF_TLS unsigned* ovfA = nullptr;
      if (!ovfA && !capturingNow()) ovfA = fl90::pvOvfDev();
      if (ovfA) {
        const std::string qkvgName = qkvgWeight(pre, C, Wd, true);
        const std::string wbName = pre + ".pairBiasProjection";
        const half* WqA = Wh(qkvgName);
        const float *lnSA = W(pre + ".actNormScale"), *lnOA = W(pre + ".actNormOffset");
        const ada::PackedQkvE4* w8 = (C == 256)
            ? ada::getPackedQkvE4<256>(pre + "|" + qkvgName, WqA, lnSA, lnOA)
            : ada::getPackedQkvE4<384>(pre + "|" + qkvgName, WqA, lnSA, lnOA);
        if (w8) {
          fl90::PV_HACC_USED = true;
          const int strideA = gridBiasStride(n);
          const int nkA = (n + 63) / 64 * 64;
          half* biasA = scratch<half>("grid.bias", (size_t)heads * n * strideA);
          half* qgA = scratch<half>("grid.adaQg", pairs * 2 * (size_t)C);
          uint8_t* k8A = scratch<uint8_t>("grid.adaK8", pairs * (size_t)C);
          uint8_t* vt8A = scratch<uint8_t>("attn.vt8", (size_t)n * (size_t)C * (size_t)nkA);
          P16* g16A = scratch<P16>("grid.gathered", pairs * (size_t)Wd);
          const float* gateBiasA = hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr;
          CK(cudaMemsetAsync(biasA, 0, (size_t)heads * n * strideA * 2, STREAM));
          ada::launchGridInWide8H16(C, pair, lnSA, lnOA,
                                    w8->w8, WqA, w8->inv[0], w8->inv[1], w8->inv[2],
                                    Wh(wbName), gateBiasA, qgA, k8A, vt8A, biasA, n, heads, strideA,
                                    0u, (unsigned)pairs, tr, tr && swapBias, 0u, (unsigned)pairs, ovfA, STREAM);
          const int rrA = ada::pickFlash8hRR(n, heads, (size_t)n);
          const bool fmaA = (rrA == 4);
          const int swA = n >= 3500 ? 4 : 0;
          ada::launchFlash8hAdaV2(tr, rrA, fmaA, qgA, k8A, vt8A, biasA, strideA, g16A,
                                  n, nkA, heads, (size_t)n, 1.f / sqrtf((float)D), swA, ovfA, STREAM);
          linear<P16, P16>(g16A, reinterpret_cast<P16*>(into(pair)), pairs, Wd, C, pre + ".outputProjection", false, 1.f);
          return;
        }
      }
    }
  }
#endif
  // (...short of room too: it needs no normed copy at all and already takes its rows a chunk, so the chunked LayerNorm and
  // GEMM the short-of-room path ran instead - and the f16 keys and queries flash90 then had to take - were the whole of
  // Protenix-2's fall from 1.52x of main at 2,048 tokens to 1.31x at 3,072 on a GH200. AF3_G256_STREAM=0 for that path)
  static const bool g256Stream = true;
  // Select the producer before sizing the chunks. A different row budget during
  // capture must not send this weight through a new packer for the first time.
#ifndef LF_G256_W90
#define LF_G256_W90 1
#endif
#ifndef LF_G256_4X4
#define LF_G256_4X4 1        // (the 4 x 4 kernel on 256 channels' eight 32-wide heads, Protenix-2's; Chai-1's are 64 wide)
#endif
#ifndef LF_GRID_PACK
#define LF_GRID_PACK 1
#endif
  if constexpr (std::is_same_v<T, half>) {
    const bool packs256 = LF_G256_W90 && C == tri90::CZ && heads * 32 == C && D == 32 && fp8TriHopper() && MASK_ALL_ONES &&
                          (lfmath::allowApprox() || (LF_GRID_PACK && LF_G256_4X4 && fl90::vsmoothWideOn() &&
                           !flashRegStaged() && !FLASH_QHI && !hasW(pre + ".outputProjectionBias"))) &&
                          fl90::gated4x4VScale(n, heads, D) != 1.f && ginw90::use(C, 4 * Wd, pairs, heads);
    g256 = !rawBias && C == tri90::CZ && !packs256 && (!streamNorm || g256Stream) && !mg::splitting(pair) && tri90::gridIn256Use(4 * Wd, pairs, heads);
    gw90 = !rawBias && !g256 && (!streamNorm || g256Stream) && !mg::splitting(pair) && ginw90::use(C, 4 * Wd, pairs, heads);
  }
  const bool gFused = g256 || gw90;
  // (--fp8 on an A100, a bf16 pair of 256 to 512 channels: the LayerNorm, q, k, v, gate and the bias heads on the INT8 tensor cores -
  // gridi8.cuh - read from the pair in the attention's own order: no normed copy written, none gathered for the column direction.
  // Each chunk reads its own rows or columns of the live pair, which only that chunk writes)
#ifndef LF_GRID_I8
#define LF_GRID_I8 1
#endif
  bool g80I8 = false, i8In = false;
  unsigned* ovf80 = nullptr;
  if constexpr (std::is_same_v<T, half>) {
    if (!rawBias && !gFused && !mg::splitting(pair) && !GRID_JOIN.want &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && grid80::canRunI8(C, Wd, heads, pairs)) {
      ovf80 = fl90::pvOvfDev();      // (allocated at the model's load, af3.cu: a graph's capture and a later job choose alike)
      if (grid80::prepareI8(pre, C, Wd, heads, pairs, tr)) {
        g80I8 = true;
        fl90::PV_HACC_USED = true;
      }
    }
    i8In = !g80I8 && LF_GRID_I8 && !rawBias && !gFused && gi8::width(C) && PAIR16 && heads <= 16 && (4 * Wd) % 32 == 0 && !mg::splitting(pair) &&
           !GRID_JOIN.want && int8Asked() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&      // (its half stores report nothing: not in a rerun)
           gi8::byWidth(C, [&](auto c) { constexpr int CW = decltype(c)::value;       // (a pair that fills the card with its blocks)
             return smHolds(gi8::minBlocks<CW>(), gi8::smem<CW>()) && gi8::fills<CW>(pairs); });
  }
  const bool anyI8 = g80I8 || i8In;
  bool g16Fused = false;
  if constexpr (std::is_same_v<T, half>) {
    g16Fused = !rawBias && !gFused && !anyI8 && !mg::splitting(pair) && !GRID_JOIN.want &&
               grid16_80::prepareGrid16(pre, n, C, Wd, heads, pairs);
  }
  const bool anyFused80 = anyI8 || g16Fused;
  const unsigned char* wq8 = nullptr;
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
  bool mx8PairIn = false;
#if LF_MXFP8_GRID_BIAS_SM12
  bool mx8FuseBias = false;
#endif
  if constexpr (std::is_same_v<T, half>) {
    mx8PairIn = !rawBias && !gFused && !anyFused80 && !mg::splitting(pair) && !GRID_JOIN.want &&
                (!tr || !RESIDUAL_UNTRANSPOSED || into(pair) != pair) &&
                mx8g12::canPairIn(pre, pair, n, C, Wd, heads, pairs);
  }
#else
  constexpr bool mx8PairIn = false;
#endif
#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
  bool gridWaFull = false;
  if constexpr (std::is_same_v<T, half>) {
    gridWaFull = !rawBias && !gFused && !anyFused80 && !mx8PairIn && !mg::splitting(pair) && !GRID_JOIN.want &&
                 (!tr || !RESIDUAL_UNTRANSPOSED || into(pair) != pair) &&
                 gridwa::canFull(pre, pair, n, C, Wd, heads, pairs);
  }
#else
  constexpr bool gridWaFull = false;
#endif
  T* norm = streamNorm || gFused || anyFused80 || mx8PairIn || gridWaFull ? nullptr : scratch<T>("grid.norm", pairs * C);
  int stride = gridBiasStride(n);
  constexpr bool fast = std::is_same_v<T, half>;
  T* bias = scratch<T>("grid.bias", (size_t)heads * n * stride);
  float* raw = i8In ? scratch<float>("grid.rawbias", pairs * heads) : nullptr;      // (the forms below that write no bias of their own ask for it)
  bool headMajor = false, normTransposed = false, biasFused = false;
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) {
    if (mx8PairIn) {
#if LF_MXFP8_GRID_BIAS_SM12
      // (not on a card short of room: there the rows a chunk takes, and with them this choice, follow the free memory)
      mx8FuseBias = !shortPair(pairs, C) && (LF_LNH_MOL1 || (C != 320 && C != 448)) && mx8g12::canFuseBias(pre, C, heads, n, stride, bias);
      if (mx8FuseBias) {
        biasFused = true;
      } else
#endif
      {
        biasFused = lnNormHeads(pair, nullptr, nullptr, pairs, C, heads, pre, 0,
                                bias, n, stride, tr && swapBias, LOG2E);
      }
      if (!biasFused) {
        mx8PairIn = false;
        if (!streamNorm) norm = scratch<T>("grid.norm", pairs * C);
      }
    }
  }
  if (mx8PairIn) {
  } else
#endif
  if (gridWaFull) {
    biasFused = true;
  } else if (gFused || g80I8 || g16Fused) {
  } else if (i8In) {
    const std::string qk = qkvgWeight(pre, C, Wd, true), wb = paddedColumns(pre + ".pairBiasProjection", C, heads, 16);
    gi8::byWidth(C, [&](auto c) { constexpr int CW = decltype(c)::value;
      wq8 = i8Packed(pre + ".gi8", gi8::packedBytes<CW>(4 * Wd), [&](unsigned char* d) { gi8::pack<CW>(Wh(qk), 4 * Wd, Wh(wb), d); });
      return 0; });
  } else if (!streamNorm) {
    if constexpr (std::is_same_v<T, half>) {
      normTransposed = tr;
      biasFused = !rawBias && lnNormHeads(pair, norm, nullptr, pairs, C, heads, pre, normTransposed ? n : 0,
                              bias, n, stride, tr && swapBias, LOG2E);
      headMajor = biasFused;
      normTransposed = normTransposed && headMajor;
    }
    if (!headMajor) {
      raw = scratch<float>("grid.rawbias", pairs * heads);
      lnPairRows<T>(pair, 0, norm, pairs, C, pre + ".actNormScale", pre + ".actNormOffset");
      linear<T, float>(norm, raw, pairs, C, heads, pre + ".pairBiasProjection");
    }
  } else {
    if constexpr (std::is_same_v<T, half>) {
      if (LF_GRID_DIRECT && !rawBias)
        biasFused = lnNormHeads(pair, nullptr, nullptr, pairs, C, heads, pre, 0,
                                bias, n, stride, tr && swapBias, LOG2E);
    }
    if (!biasFused) {
      raw = scratch<float>("grid.rawbias", pairs * heads);
      size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / C));
      T* lnc = scratch<T>("grid.normChunk", per * C);
      for (size_t r0 = 0; r0 < pairs; r0 += per) {
        size_t r = std::min(per, pairs - r0);
        if (PAIR16) lnPairRows<T>(pair, r0, lnc, r, C, pre + ".actNormScale", pre + ".actNormOffset");   // (a bf16 pair)
        else layerNorm2<float, T>(pair + r0 * C, lnc, r, C, pre + ".actNormScale", pre + ".actNormOffset");
        linear<T, float>(lnc, raw + r0 * heads, r, C, heads, pre + ".pairBiasProjection");
      }
    }
  }
  // helixfold3 adds its triangle attention's pair bias in bfloat16 whatever the run's precision (colabfold-jax
  // BF16_TRI_ATT_PAIR_BIAS: HelixFold3's Attention casts nonbatched_bias to bf16), so the bias is rounded so first
  if (M.flag("trunk.dialect.bf16TriAttBias")) roundBf16K<<<blocks(pairs * heads), 256, 0, STREAM>>>(raw, pairs * heads);
  auto layBias = [&] {
    if (headMajor)
      biasLayoutHeadMajorK<T><<<blocks((size_t)heads * n * stride), 256, 0, STREAM>>>(
        raw, bias, n, stride, heads, tr && swapBias, fast ? LOG2E : 1.f);
    else
      biasLayoutK<T><<<blocks((size_t)heads * n * stride), 256, 0, STREAM>>>(
        raw, bias, n, stride, heads, tr && swapBias, fast ? LOG2E : 1.f);
  };
  if (!gFused && !anyFused80 && !biasFused) layBias();      // (the INT8 form's raw bias comes with its first chunk's launch)
  bool g80F16 = false;
  if constexpr (std::is_same_v<T, half>)
    g80F16 = !gFused && !anyFused80 && !mx8PairIn && !gridWaFull && !mg::splitting(pair) && grid80::prepareF16(pre, C, Wd, pairs);
  std::string qkvg = (g80I8 || g80F16 || g16Fused || gridWaFull) ? std::string() : qkvgWeight(pre, C, Wd, true);
  const float* gateBias = hasW(pre + ".gatingQueryBias") ? W(pre + ".gatingQueryBias") : nullptr;
  const float* outBias = hasW(pre + ".outputProjectionBias") ? W(pre + ".outputProjectionBias") : nullptr;
  size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * 4 * Wd)));
  // as many rows a chunk (up to max(256, 512K / n)) as what is free allows, as the fused form's: 64M elements is 31 rows
  // at 8,300 tokens, the template stack's attention 1,072 launches a pass, and capping at 256 split n = 261 (5CAJ, Wd 256)
  // into 256 + 5 rows and OpenDDE's n = 522 structural subtokens into 256 + 256 + 10 rows (protenix2 trunk 747.8 -> 704.3 ms,
  // opendde trunk 1288.2 -> 1228.1 ms, intellifold2 trunk 1937.3 -> 1891.9 ms)
  const bool wide8 = std::is_same_v<T, half> && !gFused && !anyFused80 && D == 32 && PAIR16 && !outBias && MASK_ALL_ONES && !GRID_JOIN.want &&
                     !FLASH_QHI && wideE8Attn(n, C);
  // (wide8: k and v in e4m3 and v again transposed, and the output projection's own rows)
  const size_t minDirectRows = (std::is_same_v<T, half> && !wide8 && PAIR16 && !outBias && MASK_ALL_ONES)
    ? flashGrid2RDirectMinRows(n, heads, D) : SIZE_MAX;
  const bool directOut = (size_t)n >= minDirectRows;
  const bool needAct = !mx8PairIn && !gridWaFull && ((streamNorm && !gFused && !anyFused80) || (tr && !streamNorm && !normTransposed && !gFused && !anyFused80));
  const size_t perRowFull = (size_t)n * (5 * Wd * sizeof(T) + C * (sizeof(T) + 8) + (wide8 ? 3 * Wd + 2 * C : 0));
  const size_t perRowDirect = (size_t)n * (5 * Wd * sizeof(T) + (needAct ? C * sizeof(T) : 0));
  size_t perRow = (LF_GRID_DIRECT && directOut) ? perRowDirect : perRowFull;
  size_t spWidePerRow = 0, spWideFixed = 0;
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && defined(LF_AF3_MAIN_TU)
  const bool spWide = std::is_same_v<T, half> && lfmath::allowApprox() && !wide8 && PAIR16 && !outBias &&
                      (!tr || RESIDUAL_UNTRANSPOSED || LF_GRID_DIRECT) &&
                      MASK_ALL_ONES && !GRID_JOIN.want && !mg::splitting(pair) &&
                      !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
                      sparsegrid80::eligibleWide(ccOf(), n, heads, D, n, pre.c_str());
  if (spWide) {
    spWidePerRow = sparsegrid80::bytesPerRowWide(n, heads);
    perRow += spWidePerRow;
    spWideFixed = sparsegrid80::fixedBytesWide(n, heads);
  }
#endif
  // (a tail chunk below minDirectRows falls back from flashGrid2RDirect to grid.out16 while the prior chunk's larger
  // qkvg/gathered buffers stay in scratch; reserve that worst-case tail out16 buffer up front)
  const size_t tailOutReserve = (LF_GRID_DIRECT && directOut && minDirectRows > 1)
    ? (minDirectRows - 1) * (size_t)n * C * sizeof(T) : 0;
  // (the joined pair of attentions writes both halves of one gathered tensor, so it wants every row in one chunk: under the
  // cap below that ended at 724 tokens, 2^19 pairs)
  size_t maxR = GRID_JOIN.want ? (size_t)n : shortPair(pairs, C) ? 256 : std::max<size_t>(256, ((size_t)1 << 19) / std::max(n, 1));
#if !defined(LF_GRID_WHOLE) || LF_GRID_WHOLE
  if (LF_GRID_DIRECT && directOut && PAIR16 && !outBias && MASK_ALL_ONES && !shortPair(pairs, C) && perRow * n <= cardBytes() / 5) maxR = n;
#endif
  // (a Hopper card's fused form: a column direction with every row in one chunk writes its output where the pair wants it,
  // for the one GEMM into the pair, where a part of the rows took an f16 output, its own GEMM and a scatter - OpenDDE and Mol-1
  // above 724 tokens. Held to a fifth of the card, about 1,440 tokens at 384 channels on 80 GB)
#ifndef LF_GRID_WHOLE
#define LF_GRID_WHOLE 1
#endif
  constexpr bool gridWhole = LF_GRID_WHOLE;
  if (gridWhole && gFused && PAIR16 && !outBias && MASK_ALL_ONES && !shortPair(pairs, C) && perRow * n <= cardBytes() / 5) maxR = n;
  // (the INT8 form holds no normed copy: the whole pair a chunk where it fits, so the column direction keeps its direct output)
  // (when streamNorm is set, grid80::runI8 still holds no grid.norm/rawbias/act — allow up to n rows when
  // leverRows and <= cardBytes()/4 permit, releasing grid.qkvg/grid.gathered right after gridAttention so
  // triangle/pairTransition retain full VRAM headroom)
  if (anyFused80 && !streamNorm) maxR = n;
#ifndef LF_GRID80_STREAM_WHOLE
#define LF_GRID80_STREAM_WHOLE 1
#endif
  const bool g80StreamWhole = LF_GRID80_STREAM_WHOLE && g80I8 && streamNorm && !GRID_JOIN.want && !capturingNow() &&
                              perRow * (size_t)n <= cardBytes() / 4;
  const bool g16StreamWhole = LF_GRIDIN16_STREAM_WHOLE && g16Fused && streamNorm && !GRID_JOIN.want && !capturingNow() &&
                              perRow * (size_t)n <= cardBytes() / 4;
  const bool anyStreamWhole = g80StreamWhole || g16StreamWhole;
  // (asked once for the two: the second reuses the buffers the first took, which the free memory no longer shows)
  const size_t baseSpare = spareKept(cardBytes(), 16) + spWideFixed;
  if (GRID_JOIN.want && GRID_JOIN.rows) R = GRID_JOIN.rows;
  else {
    // (anyStreamWhole: every row in one chunk or the chunks there were without it - a size between the two left a last chunk
    // of a few rows, which another kernel computes)
    if (anyStreamWhole && leverRows("grid.rows", perRow, n, baseSpare + tailOutReserve) >= (size_t)n) maxR = n;
    R = std::max<size_t>(R, std::min<size_t>(n, leverRows("grid.rows", perRow, maxR, baseSpare + tailOutReserve)));
    // (small-R fallback: if every chunk is below minDirectRows, every chunk allocates grid.out16; re-budget with out16)
    if (LF_GRID_DIRECT && directOut && R < minDirectRows) {
      const size_t perRowFb = perRowDirect + (size_t)n * C * sizeof(T) + spWidePerRow;
      R = std::min<size_t>(R, std::max<size_t>(1, leverRows("grid.rows", perRowFb, maxR, baseSpare)));
    }
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && defined(LF_AF3_MAIN_TU)
    if (spWide && R < (size_t)n && R > (size_t)sparsegrid80::WIDE_RB) R -= R % sparsegrid80::WIDE_RB;
#endif
  }
  if (GRID_JOIN.want) GRID_JOIN.rows = R;
  float scale = 1.f / sqrtf((float)D);
  int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);            // (multi-GPU: this rank's rows or columns)
#if LF_MXFP8_GRID_SM12 && LF_MXFP8_GRID_BIAS_SM12 && defined(LF_AF3_MAIN_TU)
  auto emitFallbackBias = [&] {
    if constexpr (std::is_same_v<T, half>) {
      if (!lnNormHeads(pair, nullptr, nullptr, pairs, C, heads, pre, 0, bias, n, stride, tr && swapBias, LOG2E)) {
        float* fbRaw = scratch<float>("grid.rawbias", pairs * heads);
        size_t per = std::max<size_t>(1, std::min(pairs, CHUNK / C));
        T* lnc = scratch<T>("grid.normChunk", per * C);
        for (size_t k0 = 0; k0 < pairs; k0 += per) {
          size_t kr = std::min(per, pairs - k0);
          if (PAIR16) lnPairRows<T>(pair, k0, lnc, kr, C, pre + ".actNormScale", pre + ".actNormOffset");
          else layerNorm2<float, T>(pair + k0 * C, lnc, kr, C, pre + ".actNormScale", pre + ".actNormOffset");
          linear<T, float>(lnc, fbRaw + k0 * heads, kr, C, heads, pre + ".pairBiasProjection");
        }
        biasLayoutK<T><<<blocks((size_t)heads * n * stride), 256, 0, STREAM>>>(
          fbRaw, bias, n, stride, heads, tr && swapBias, LOG2E);
      }
    }
  };
  if constexpr (std::is_same_v<T, half>) {
    if (mx8FuseBias && (glo != 0 || ghi != n || R < (size_t)n)) {
      emitFallbackBias();
      mx8FuseBias = false;
    }
  }
#endif
  // (a Hopper card's chunks: a multiple of 16 rows each and a last one of 64 + total % 16, whatever R is. R follows the free memory
  // to the row, and a last chunk under fl90::use's 64 rows, or a chunk off the 16, takes another kernel: OpenDDE at 400 tokens held
  // to 10 GB gave other bytes after another job than alone. CODEX found the cause)
  const size_t gridTotal = (size_t)(ghi - glo), lastRows = 64 + gridTotal % 16, evenR = R / 16 * 16;
  const size_t gridBody = gridTotal > lastRows ? gridTotal - lastRows : 0, bodyChunks = evenR ? (gridBody + evenR - 1) / evenR : 0;
  const bool evenChunks = LF_GRID_EVEN_CHUNKS && hopperKernels() && !GRID_JOIN.want && evenR >= 80 && gridTotal > R && gridBody >= 64 &&
                          gridBody >= 64 * bodyChunks + (lastRows > 64 ? 16 : 0);      // (else a middle one falls under 64)
  // 64-wide Hopper heads with contiguous 16-bit output need 64 rows for flash90, but no multiple of 16.
  // At R=71, 1109 rows used to finish with 44 on another kernel. Reserve 64 for each later chunk
  // when they all fit, keeping the same cap and chunk count even before the scratch buffers exist.
  const bool keep64 = LF_GRID_EVEN_CHUNKS && D == 64 && R >= 64 && R < 80 && gridTotal > R &&
                      gridTotal >= 64 * ((gridTotal - 1) / R + 1) && !GRID_JOIN.want && (!tr || RESIDUAL_UNTRANSPOSED) &&
                      minDirectRows <= 64 && !fp8TriHopper() && fl90::use(n, R);
  // Ada's 64-wide heads switch from 32-key tiles to 64 below 16 rows. Keep row pairs together and the
  // first chunk largest. With an odd total the last needs at least 17 rows, so the first needs 18.
  const bool ada64 = LF_GRID_EVEN_CHUNKS && std::is_same_v<T, half> && D == 64 && gridTotal > R && R >= 16 &&
                     !GRID_JOIN.want && (MASK_ALL_ONES || !mask) && !FLASH_QHI && ccOf() == 89 && !flashRegStaged();
  // On Ada, changing the row limit by one moved a two-row tail between Mol-1 blocks and changed the output.
  // Keep chunks aligned and borrow 16 rows for a short tail. directOut already requires MASK_ALL_ONES.
  const bool adaWide = LF_GRID_EVEN_CHUNKS && std::is_same_v<T, half> && D == 32 && C >= 256 && gridTotal > R && evenR >= 32 &&
                       !GRID_JOIN.want && PAIR16 && directOut && ccOf() == 89;
  const size_t pairR = R / 2 * 2;
  const bool paired = ada64 && gridTotal >= 16 * ((gridTotal - 1) / pairR + 1) + 3 * (gridTotal & 1);
  auto chunkRows = [&](size_t left) -> size_t {
    if (keep64) return std::min(R, left - 64 * ((left - 1) / R));
    if (adaWide) {
      if (left <= evenR) return left;
      return left - evenR < 16 ? evenR - 16 : evenR;
    }
    if (ada64) {
      const size_t cap = paired ? pairR : R;
      if (left <= cap) return left;
      const size_t reserve = 16 * ((left - 1) / cap);    // (leave at least 16 for each later chunk if possible)
      if (left < reserve + 16) return cap;
      const size_t take = std::min(cap, left - reserve);
      return paired ? take / 2 * 2 : take;
    }
    if (!evenChunks || left <= lastRows) return std::min(R, left);
    const size_t body = left - lastRows;                      // (a multiple of 16; the first chunk is the largest)
    return std::min(evenR, body - 64 * ((body + evenR - 1) / evenR - 1));
  };
  for (size_t r0 = glo, rows; r0 < (size_t)ghi; r0 += rows) {
    rows = chunkRows((size_t)ghi - r0);
    const size_t prs = rows * n;
    const T* act = streamNorm || gFused || anyFused80 || mx8PairIn || gridWaFull ? nullptr : norm + r0 * n * C;
    if (streamNorm && !gFused && !anyFused80 && !mx8PairIn && !gridWaFull) {
      T* g = scratch<T>("grid.act", prs * C);
      // (a bf16 pair's rows, or the column direction's gathered in the pair's own element - 2 bytes or 4 - and
      // normed by the kernel that reads that element)
      if (LF_GRID_DIRECT && tr) {
        lnPairRowsTransposed<T>(pair, g, n, C, r0, rows, pre + ".actNormScale", pre + ".actNormOffset");
      } else {
        const int elem = PAIR16 ? 2 : 4;
        const float* src = PAIR16 ? nullptr : pair + r0 * n * C;
        size_t srcRow = r0 * n;
        if (tr) {
          float* g32 = scratch<float>("grid.act32", prs * C);
          if (C * elem % 16) { fprintf(stderr, "grid attention: %d channels are not 16-byte rows\n", C); lfExit(1); }
          gatherTransposedK<<<blocks(prs * C * elem / 16), 256, 0, STREAM>>>(pair, g32, n, C, r0, rows, elem);
          src = g32; srcRow = 0;
        }
        if (PAIR16) lnPairRows<T>(tr ? src : pair, srcRow, g, prs, C, pre + ".actNormScale", pre + ".actNormOffset");
        else layerNorm2<float, T>(src, g, prs, C, pre + ".actNormScale", pre + ".actNormOffset");
      }
      act = g;
    }
    T* qkvgOut = scratch<T>("grid.qkvg", (prs + 128) * 4 * Wd);   // padding: the last query block
    if (tr && !streamNorm && !normTransposed && !gFused && !anyFused80 && !mx8PairIn && !gridWaFull) {
      // (read transposed in place by a strided-batched GEMM instead: 41.6 against 35 ms for the gather and
      // one GEMM, Chai-1 at 255 tokens - not taken)
      T* g = scratch<T>("grid.act", prs * C);
      if (C * sizeof(T) % 16) { fprintf(stderr, "grid attention: %d channels are not 16-byte rows\n", C); lfExit(1); }
      gatherTransposedK<<<blocks(prs * C * sizeof(T) / 16), 256, 0, STREAM>>>(norm, g, n, C, r0, rows, sizeof(T));
      act = g;
    }
    const bool trOutWhole = tr && !RESIDUAL_UNTRANSPOSED && r0 == 0 && rows == (size_t)n;
    const bool trOutChunk = LF_GRID_DIRECT && tr && !RESIDUAL_UNTRANSPOSED && !trOutWhole && !GRID_JOIN.want;
    const bool trOut8Ok = trOutWhole || (trOutChunk && (rows % 16) == 0);
    bool made = false, g256K8 = false, ginPacked = false;
    if constexpr (std::is_same_v<T, half>) {
      if (gFused) {                // (the first chunk's launch makes every pair's bias; the window is the chunk's rows)
        static const bool g256Q8On = true;
        static const bool gw90Q8On = true;
        const bool q8On = g256 ? g256Q8On : gw90Q8On;
        g256K8 = fp8TriHopper() && q8On && (D == 32 || D == 64) && MASK_ALL_ONES && !flashRegStaged() && !FLASH_QHI && fl90::use(n, rows);
        fl90::GATE_OUT = fl90::GateOut{};
#if LF_FL_SP_PASSES != 0
        fl90::GATE_OUT.sparseOk = fl90::pairformerSparseEligible(pre.c_str()) && lfmath::allowApprox() &&
                                  !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
#endif
        if (g256K8) { fl90::GATE_OUT.qs = scale * LOG2E; fl90::GATE_OUT.k8 = true; fl90::GATE_OUT.q8 = true; }
        // (V at 2^-5 for the 4 x 4 kernel's 16-bit sums: only where runGated8 below, or the bf16 output's flash90, is what reads it)
        const bool gated8 = PAIR16 && !outBias && (!tr || RESIDUAL_UNTRANSPOSED || trOut8Ok) && C % 16 == 0 && Wd % 16 == 0 &&
                            prs <= (size_t)INT_MAX;
        const bool gated16 = PAIR16 && !outBias && (!tr || RESIDUAL_UNTRANSPOSED || trOutWhole || trOutChunk) && C % 16 == 0 && Wd % 16 == 0 &&
                             prs <= (size_t)INT_MAX && !fp8TriHopper() && (g256 || ginw90::mode16() >= 2) && MASK_ALL_ONES && !flashRegStaged() && !FLASH_QHI && fl90::use(n, rows);
        // (not under --fp8 --approx: there FoldBench put its mean DockQ at -0.99 x 100, [-3.67, +1.15], where the bound is -2)
        const bool g4x4 = !g256 || (LF_G256_4X4 && !(fp8TriHopper() && lfmath::allowApprox()));
        const float vs = g4x4 && ((g256K8 && gated8) || gated16) ? (D == 64 ? (gated16 ? fl90::d64f16VScale(n, heads) : 1.f) : fl90::gated4x4VScale(n, heads, D)) : 1.f;
        fl90::GATE_OUT.vScale = vs;
        // Only a whole pass can store packed keys and values in the remaining QKVG space.
        uint8_t* kvPack = nullptr;
        if (LF_GRID_PACK && !g256 && g256K8 && vs != 1.f && (lfmath::allowApprox() || fl90::vsmoothWideOn()) && D == 32 && r0 == 0 && rows == (size_t)n) {
          const size_t qg = (prs * 2 * Wd + 1023) & ~(size_t)1023, kv = (((size_t)n + 3) / 4) * (((size_t)n + 63) / 64) * heads * 16384;
          if (qg + kv <= (prs + 128) * 4 * Wd * sizeof(T)) kvPack = reinterpret_cast<uint8_t*>(qkvgOut) + qg;
        }
        if (g256 && g256K8 && gated8 && D == 64 && r0 == 0 && rows == (size_t)n && fl90::d64v8Takes(n, heads)) {
          const size_t qg = (prs * 2 * Wd + 1023) & ~(size_t)1023, kv = (((size_t)n + 1) / 2) * (((size_t)n + 63) / 64) * heads * 16384;
          if (qg + kv <= (prs + 128) * 4 * Wd * sizeof(T)) kvPack = reinterpret_cast<uint8_t*>(qkvgOut) + qg;
        }
        fl90::GATE_OUT.kvPack = kvPack;
        ginPacked = kvPack && !g256 && (C <= 384 || n >= 700);      // (ginw90ManyK's packing form reads this pass, and will read the column pass)
        const bool first = r0 == 0;
        const std::string bp = pre + ".pairBiasProjection";
        const float q8s = LF_Q16_BYTES && bytes16::MODEL && (LF_Q16_BYTES_256 || !g256) && gated16 && !g256K8 && vs != 1.f && D == 32 && lfmath::allowApprox() ? scale * LOG2E : 0.f;
        if (g256) {
          const std::string wbn = heads == 16 ? bp : concatColumns(bp + "~pad16", C, {{bp, heads, false}, {"", 16 - heads, false}});
          made = tri90::gridIn256(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg), 4 * Wd, gateBias, qkvgOut, n,
                                  first ? 0 : r0 * n, first ? pairs : prs, tr, Wh(wbn), first ? bias : nullptr, heads, stride,
                                  tr && swapBias, first ? prs : SIZE_MAX, g256K8 || (D == 64 && vs != 1.f) ? (scale * LOG2E) : 0.f, vs, kvPack, q8s);
#if LF_Q16_BYTES
          if (q8s != 0.f && tri90::Q8_WRITTEN) fl90::Q_BYTES = true;
#endif
          if (!made) { fprintf(stderr, "grid attention: gin256 refused a chunk it had taken\n"); lfExit(1); }
        } else {
          const float* vBias16 = nullptr;
          if (kvPack && fl90::vsmoothWideOn() && Wd == C) {
            auto vc = wideVCorr(Wh(qkvg), W(pre + ".actNormOffset"), C, Wd);
            vBias16 = vc.second;
            fl90::V_CORR = vc.first;
          }
          made = ginw90::run(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(qkvg), C, 4 * Wd, gateBias, qkvgOut, n,
                             first ? 0 : r0 * n, first ? pairs : prs, tr, Wh(bp), first ? bias : nullptr, heads, stride,
                             tr && swapBias, first ? prs : SIZE_MAX, g256K8 ? (scale * LOG2E) : 0.f, vs, kvPack, q8s, vBias16);
          if (q8s != 0.f) fl90::Q_BYTES = true;      // (q16bytes.h, the wide form: no KV16_BUF)
          if (!made) { fprintf(stderr, "grid attention: ginw90 refused a chunk it had taken\n"); lfExit(1); }
        }
      }
    }
    auto endG256K8 = [&]() {
      if (g256K8 && !fl90::GATE_OUT.att) { fprintf(stderr, "grid attention: gin256 wrote K8/Q8 but flash90 did not consume it\n"); lfExit(1); }
      if (fl90::GATE_OUT.vScale != 1.f && !fl90::GATE_OUT.att) { fprintf(stderr, "grid attention: scaled V was not read by the kernel it was scaled for\n"); lfExit(1); }
      if (g256K8 || fl90::GATE_OUT.vScale != 1.f) fl90::GATE_OUT = fl90::GateOut{};
    };
    if (!made) {
#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
      if constexpr (std::is_same_v<T, half>) {
        if (gridWaFull) {
          made = gridwa::runFull(pre, C, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                 Wh(pre + ".pairBiasProjection"), gateBias, qkvgOut,
                                 r0 == 0 ? bias : nullptr, n, heads, stride, (int)r0, (int)rows, tr, tr && swapBias);
          if (!made) { fprintf(stderr, "grid attention: gridwa::runFull refused a chunk it had taken\n"); lfExit(1); }
        }
      }
#endif
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
      if constexpr (std::is_same_v<T, half>) {
        if (!made && mx8PairIn) {
#if LF_MXFP8_GRID_BIAS_SM12
          if (mx8FuseBias && r0 == 0) {
            made = mx8g12::runGridInPairBias(pre, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                             Wh(qkvg), gateBias, qkvgOut, Wh(pre + ".pairBiasProjection"), bias,
                                             heads, stride, tr && swapBias, LOG2E, n, rows, C, Wd, tr);
            if (!made) {
              emitFallbackBias();
              mx8FuseBias = false;
            }
          } else
#endif
          {
            made = mx8g12::runGridInPair(pre, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                                         Wh(qkvg), gateBias, qkvgOut, n, r0, rows, C, Wd, tr);
          }
          if (!made) {
            T* g = scratch<T>("grid.act", prs * C);
            if (tr) lnPairRowsTransposed<T>(pair, g, n, C, r0, rows, pre + ".actNormScale", pre + ".actNormOffset");
            else lnPairRows<T>(pair, r0 * n, g, prs, C, pre + ".actNormScale", pre + ".actNormOffset");
            act = g;
          }
        }
      }
#endif
#if (LF_MXFP8_GRID_SM12 || (LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16)) && defined(LF_AF3_MAIN_TU)
      if (!made) {
#endif
      if (g80I8) {
        if constexpr (std::is_same_v<T, half>) {
          const bool first = r0 == 0;
          grid80::runI8(pair, pre, gateBias, qkvgOut, first ? bias : nullptr, n, C, stride, heads, Wd,
                        tr, tr && swapBias, first ? 0 : r0 * n, first ? pairs : prs, r0 * n, r0 * n + prs, ovf80);
        }
      } else if (i8In) {
        if constexpr (std::is_same_v<T, half>)
          gi8::byWidth(C, [&](auto c) { constexpr int CW = decltype(c)::value;
            const bool first = r0 == 0;      // (the first chunk's launch reads every pair for the bias)
            gi8::run<P16, CW>(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), wq8, qkvgOut, first ? raw : nullptr, heads, n, tr,
                                        r0 * n, first ? pairs : prs, r0 * n, r0 * n + prs, 4 * Wd);
            if (first) layBias();
            return 0; });
        if (gateBias) launchAddGateBias<T>(qkvgOut, gateBias, prs, Wd);
      } else if (g16Fused) {
        if constexpr (std::is_same_v<T, half>) {
          const bool first = r0 == 0;
          grid16_80::runGrid16(pair, pre, gateBias, qkvgOut, first ? bias : nullptr, n, C, stride, heads, Wd,
                               tr, tr && swapBias, first ? 0 : r0 * n, first ? pairs : prs, r0 * n, r0 * n + prs);
        }
      } else if (g80F16) {
        if constexpr (std::is_same_v<T, half>)
          grid80::runF16(act, pre, gateBias, qkvgOut, prs, C, Wd);
      } else {
        bool didGridH16 = false;
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
        bool didMx8Act = false;
        if constexpr (std::is_same_v<T, half>) {
          if (!mx8PairIn && lenW(qkvg) == (size_t)C * (size_t)(4 * Wd))
            didMx8Act = mx8g12::runGridInAct(pre, act, Wh(qkvg), gateBias, qkvgOut, prs, C, Wd);
        }
        if (!didMx8Act) {
#endif
#if LF_WIDEGEMM80 && LF_GRIDIN_H16_SM12 && defined(LF_AF3_MAIN_TU)
        if constexpr (std::is_same_v<T, half>) {
          if (lenW(qkvg) == (size_t)C * (size_t)(4 * Wd))
            didGridH16 = widegemm80::tryGridInH16(act, qkvgOut, prs, C, 4 * Wd, Wh(qkvg));
        }
#endif
        if (!didGridH16) linear<T, T>(act, qkvgOut, prs, C, 4 * Wd, qkvg);
        if (gateBias) launchAddGateBias<T>(qkvgOut, gateBias, prs, Wd);
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
        }
#endif
      }
#if (LF_MXFP8_GRID_SM12 || (LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16)) && defined(LF_AF3_MAIN_TU)
      }
#endif
    }
    if constexpr (std::is_same_v<T, half>) {
      const float* m = MASK_ALL_ONES ? nullptr : mask;
      const bool trOut = trOutWhole || trOutChunk;
      if (!wide8 && PAIR16 && !outBias && (!tr || RESIDUAL_UNTRANSPOSED || trOut)) {
        static const bool gridOut8 = fp8Asked90();
        if (gridOut8 && g256K8 && !m && (D == 32 || D == 64) && (C % 16) == 0 && (Wd % 16) == 0 && prs <= (size_t)INT_MAX &&
            (!tr || RESIDUAL_UNTRANSPOSED || trOut8Ok)) {
          // Chai-1 reaches the E4M3 ceiling at 8 above ~500 tokens (H100A 8a82e3a); use 4 for Chai-1, 8 elsewhere.
          const float gridOut8Sc = (M.flag("trunk.dialect.chaiMsaFeatures") ? 4.f : 8.f);
          if (GRID_JOIN.want && GRID_JOIN.g8 && r0 == 0 && rows == (size_t)n && !trOut) {
            const float sc = GRID_JOIN.sc8;
            const size_t jors = (size_t)n * 2 * Wd, jops = (size_t)2 * Wd;
            if (D == 64) fl90::runGated8<64>(qkvgOut, bias, stride, GRID_JOIN.g8 + GRID_JOIN.colOff, n, heads, rows, scale, jors, jops, sc);
            else fl90::runGated8<32>(qkvgOut, bias, stride, GRID_JOIN.g8 + GRID_JOIN.colOff, n, heads, rows, scale, jors, jops, sc);
            endG256K8();
            GRID_JOIN.done8 = true;
            continue;
          }
          uint8_t* g8 = scratch<uint8_t>("grid.gathered8", prs * Wd);
          const size_t ors = trOut ? (size_t)Wd : (size_t)n * Wd;
          const size_t ops = trOut ? rows * (size_t)Wd : (size_t)Wd;
          if (D == 64) fl90::runGated8<64>(qkvgOut, bias, stride, g8, n, heads, rows, scale, ors, ops, gridOut8Sc);
          else fl90::runGated8<32>(qkvgOut, bias, stride, g8, n, heads, rows, scale, ors, ops, gridOut8Sc);
          e8Sat("trunk: grid attention output (gridOut8Sc)", g8, prs * Wd);
          endG256K8();
          static LF_TLS std::map<const half*, std::pair<uint8_t*, float>> outW8;
          static LF_TLS bool outW8Hook = false;
          if (!outW8Hook) {
            FORGET_HOOKS.push_back([] {
              for (auto& kv : outW8) { if (kv.second.first) CK(cudaFreeAsync(kv.second.first, STREAM)); }
              outW8.clear();
            });
            outW8Hook = true;
          }
          const half* wo = Wh(pre + ".outputProjection");
          auto& w8 = outW8[wo];
          if (!w8.first) {
            const size_t e = (size_t)Wd * C;
            const float mx = tri90::absMaxH(wo, e);
            w8.second = mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
            w8.first = poolAllocT<uint8_t>(e);
            glu90::packW2e4K<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(wo, w8.first, w8.second, Wd, C);
          }
          // GENIE: the width-generic form of gout90K (goutw90.cuh). One kernel reads the gathered
          // rows and the pair block, does the output projection on wgmma and adds the residual in
          // place, replacing the cuBLAS e4m3 GEMM below.
          //
          // Shipped ONLY where it is measured to win a whole fold (issue #5, comment 8074031259):
          //   C == 256 && heads == 8 && D == 32   Protenix-2. Chai-1 also has Wd == 256 but as
          //     4 heads x 64 with a different output scale, and it is not timed, so it keeps cuBLAS.
          //   n >= 600   The weight block is resident per CTA and amortizes over the row tiles that
          //     CTA takes, so the win grows with n and saturates by 800. ABBA, one binary, arms
          //     A B B A, fresh process per arm, warm = mean of folds 2-3, H100 SXM 132 SMs:
          //         n=600   -0.86%   n=800   -1.14%   n=1200   -1.10%   (whole fold)
          //     At 400 it measured -0.27% with only a 2.0x margin over the within-arm spread: a
          //     win, but not one to switch on by default.
          //   8-bit only: tu_launchGoutwE8 instantiates the e4m3 kernel and nothing else.
          // Not byte-identical and cannot be - it replaces an e4m3 cuBLAS product with another
          // e4m3 product at the same scales. Accuracy against stock at n=800: pLDDT 90.04 -> 90.02,
          // pTM 0.5161 -> 0.5172.
          //
          // With --approx only: its accuracy was scored there (goutw90.cuh).
          // A card of 132 SMs or more, where it was timed, and launches of 360,000 rows and up (n = 600 whole): a chunk of a few
          // rows would pay for the resident weight over few tiles (KITE).
#if LF_GOUTW90 && defined(LF_AF3_MAIN_TU)
          static const int gsms = [] { int d, s; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, d)); return s; }();
          // The width condition is structural, not a model name. Wd == heads * D, so Wd == C with
          // D == 32 already forces heads == C / 32 - at C == 256 that IS heads == 8, which is why
          // the explicit head count below was redundant. Checked, not asserted: Protenix-2 at
          // n=1000 (--fp8 --approx, H100 SXM) folds to md5 d1066f8613a4 both before and after.
          // Same substitution as #311, one level up. Spelling it this way means adding a width is
          // a change to the width list and nothing else.
          //
          // 320 joins 256 on the measured result below, not on symmetry: with the shared weight
          // block it is -2.89% / -5.17% / -5.23% against cuBLAS at n = 600 / 800 / 1000 and
          // -0.192% whole fold at 1000 (warm ABBA, 0.172% null floor, no overlap between arms).
          // The prs >= 360,000 row gate already excludes n = 400, the only length that loses.
          // 448 is NOT here: it measures +8.43% / +5.40% at n = 800 / 1000, because RG=4 does
          // not fit at that width (TILE 49,152 against 320's 40,960) so it caps at twelve
          // warps per SM instead of sixteen.
          // (448: LF_GOUTW448. 512 and heads of 64, Chai-1's: LF_GOUTW_MORE. Nothing below reads the head width, runGated8 writes g8
          // for both; they wait for an accuracy score of their own. goutw90.cuh)
          const bool gwMore = (C == 512 || D == 64) && LF_GOUTW_MORE;
          if (haccAllowed() && !trOutChunk && Wd == C && (C == 256 || C == 320 || C == 512 || (LF_GOUTW448 && C == 448) || (LF_GOUTW384 && C == 384)) &&
              ((D == 32 && C != 512) || gwMore) && gsms >= 132 && prs >= (size_t)LF_GOUTW_MINPRS) {
            goutw90::Params gp{};
            gp.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, g8, { (uint64_t)Wd, prs, 1 }, { (uint64_t)Wd, prs * Wd }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            gp.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, into(pair), { (uint64_t)C, (uint64_t)n, (uint64_t)n }, { (uint64_t)C * 2, (uint64_t)n * C * 2 },
                               std::array<uint32_t, 3>{ 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            gp.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w8.first, { (uint64_t)Wd, (uint64_t)C, 1 }, { (uint64_t)Wd, (uint64_t)C * Wd },
                               { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
            gp.ob = nullptr;
            gp.n = n; gp.a0 = (int)r0; gp.tilesRow = (n + 63) / 64;
            gp.tiles = (int)(prs / n) * gp.tilesRow; gp.tr = false;
            gp.rowPass = !tr;   // the direction, as against gp.tr, which is the layout
            // The moment sink comes from the named scratch arena, asked for on every armed pass
            // and FATAL if it cannot be served (PLUMB, issue 5 #8111870104). The old form grew a
            // private cudaMalloc and left the reader off when it failed, which changed the order
            // the sums come in - so the last digits of a fold depended on how much memory was
            // free. It is also released and counted like every other scratch buffer now.
            //
            // Asked for ONLY on a pass that can actually publish (KITE, issue 5 #8113966027).
            // The launcher's own wholePlane test is reproduced here because the request happens
            // first: gp.tiles == gp.n * gp.tilesRow is the unchunked plane, and the row direction
            // is the one a consumer reads. Gating on at(C) alone reserved the whole n x n plane
            // for chunked passes that write nothing -- a synthetic eligible row pass at n=4096
            // with 256 rows a chunk clears the prs floor on every chunk and publishes on none,
            // so 128 MiB of named capacity was held with zero writers. No OOM was observed; it
            // is capacity that was never going to be filled.
            // !RESIDUAL_INTO: the producer does not even arm where the two passes would be
            // normalising different tensors (PLUMB, issue 5 #8114137399). gridAttention refuses
            // at the reader as well; this keeps the plane from being reserved at all.
            const bool gpWhole = gp.tiles == gp.n * gp.tilesRow;
            // ...and only where the column pass will be read by the packing form of ginw90ManyK, the one that takes them (CODEX's finding)
            if (ginmoments::at(C) && gpWhole && ginPacked && !RESIDUAL_INTO && (LF_GIN_MOMENTS_BOTH || gp.rowPass))
              gp.stats = scratch<float2>("gout.moments", (size_t)n * (size_t)n);
            gp.alpha = 1.f / (gridOut8Sc * w8.second);
            if (goutw90::tu_launchGoutwE8(gp, C, Wd, gsms, STREAM)) continue;
          }
#endif
          if (trOutChunk)
            fp8GemmTN(C, (int)rows, Wd, 1.f / (gridOut8Sc * w8.second), w8.first, Wd, 0, g8, Wd, (long long)rows * Wd,
                      pairRow(into(pair), r0, C), C, (long long)n * C, n, CUDA_R_16BF, 1.f);
          else
            fp8GemmTN(C, (int)prs, Wd, 1.f / (gridOut8Sc * w8.second), w8.first, Wd, 0, g8, Wd, 0,
                      pairRow(into(pair), r0 * n, C), C, 0, 1, CUDA_R_16BF, 1.f);
          continue;
        }
        using B16 = __nv_bfloat16;
        if (GRID_JOIN.want && GRID_JOIN.g16 && r0 == 0 && rows == (size_t)n && !trOut && !m && !flashRegStaged() && !FLASH_QHI &&
            D == 64 && rows >= 64 && fl90::use(n, rows)) {
          fl90::run<B16, 64>(qkvgOut, bias, stride, GRID_JOIN.g16 + GRID_JOIN.colOff, n, heads, rows, scale, nullptr,
                             (size_t)n * 2 * Wd, (size_t)2 * Wd);
          endG256K8();
          GRID_JOIN.done16 = true;
          continue;
        }
        P16* g16 = scratch<P16>("grid.gathered", prs * Wd);
        bool directDone = false;
#if LF_SPARSE_GRID80 && LF_SPARSE_GRID80_WIDE_SM80 && defined(LF_AF3_MAIN_TU)
        if (spWide && !m && (R >= (size_t)n || R % sparsegrid80::WIDE_RB == 0) &&
            (r0 % sparsegrid80::WIDE_RB == 0) && (rows % sparsegrid80::WIDE_RB == 0 || r0 + rows == (size_t)ghi) &&
            sparsegrid80::eligibleWide(ccOf(), n, heads, D, rows, pre.c_str())) {
          char* spMeta = scratch<char>("grid.sp.meta", sparsegrid80::metaBytesWide(n, rows, heads));
          if (sparsegrid80::launchWide<P16>(qkvgOut, bias, stride, g16, n, heads, rows, scale, trOut,
                                            spMeta, fl90::pvOvfDev(), STREAM)) {
            fl90::PV_HACC_USED = true;
            CK(cudaGetLastError());
            directDone = true;
          }
        }
#endif
        if (!directDone)
          directDone = flashGrid2RDirect<P16>(qkvgOut, bias, stride, m, g16, n, heads, D, rows, scale, trOut);
        if (directDone) {
          endG256K8();
          if (trOutChunk) {
            bool didOut = false;
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
            didOut = mx8g12::runGridOutTrChunk(pre, g16, Wh(pre + ".outputProjection"),
                                               into(pair), C, Wd, n, r0, rows);
#endif
            if (!didOut)
              didOut = gridout80::tryRun<gridout80::LAYOUT_TR_CHUNK, false>(
                  pre, g16, nullptr, into(pair), Wd, C, n, r0, rows, prs);
            if (!didOut)
              linearStrided<P16, P16>(g16, Wd, rows * Wd, reinterpret_cast<P16*>(pairRow(into(pair), r0, C)), C,
                                      (size_t)n * C, (int)rows, n, Wd, C, pre + ".outputProjection", 1.f);
          } else {
            bool didOutC = false;
#if LF_MXFP8_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
            didOutC = mx8go12::runContig(pre, g16,
                                         reinterpret_cast<P16*>(pairRow(into(pair), r0 * n, C)), prs, Wd, C);
#endif
            if (!didOutC)
              didOutC = gridout80::tryRun<gridout80::LAYOUT_CONTIG, false>(
                  pre, g16, nullptr, into(pair), Wd, C, n, r0, rows, prs);
            if (!didOutC)
              linear<P16, P16>(g16, reinterpret_cast<P16*>(pairRow(into(pair), r0 * n, C)), prs, Wd, C, pre + ".outputProjection", false, 1.f);
          }
          continue;
        }
      }
      if (!PAIR16 && !outBias && trOut) {
        half* gh = scratch<half>("grid.gathered", prs * Wd);
        if (flashGrid2RDirect<half>(qkvgOut, bias, stride, m, gh, n, heads, D, rows, scale, true)) {
          endG256K8();
          if (trOutChunk)
            linearStrided<half, float>(gh, Wd, rows * Wd, into(pair) + r0 * C, C, (size_t)n * C, (int)rows, n, Wd, C,
                                       pre + ".outputProjection", 1.f);
          else
            linear<half, float>(gh, into(pair), prs, Wd, C, pre + ".outputProjection", false, 1.f);
          continue;
        }
      }
    }
    T* gathered = scratch<T>("grid.gathered", prs * Wd);
    bool wideDone = false;
    if constexpr (std::is_same_v<T, half>) if (wide8) {
      uint8_t* kv8 = scratch<uint8_t>("grid.kv8", prs * 2 * Wd);
      packKv8K<<<blocks(prs * Wd / 8), 256, 0, STREAM>>>(qkvgOut, kv8, kv8 + prs * Wd, prs, Wd);
      flash8Run(qkvgOut, kv8, kv8 + prs * Wd, bias, stride, gathered, n, heads, rows, scale, nullptr);
      wideDone = true;
    }
    if (!wideDone)
      flashGrid<T>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D,
                   r0, rows, tr, scale);       // (no mask when every token is real: the unmasked kernel)
    endG256K8();
    if (!tr && !outBias) {
      if constexpr (std::is_same_v<T, half>)
        if (PAIR16 && gridout80::tryRun<gridout80::LAYOUT_CONTIG, true>(pre, gathered, nullptr, into(pair), Wd, C, n, r0, rows, prs)) continue;
      linearIntoPairRows<T>(gathered, into(pair), r0 * n, prs, Wd, C, pre + ".outputProjection");
      continue;
    }
    if (tr && !outBias && RESIDUAL_UNTRANSPOSED) {
      // the residual kept untransposed (the parallel pair block's): added at the rows' own positions
      if constexpr (std::is_same_v<T, half>)
        if (PAIR16 && gridout80::tryRun<gridout80::LAYOUT_CONTIG, true>(pre, gathered, nullptr, into(pair), Wd, C, n, r0, rows, prs)) continue;
      linearIntoPairRows<T>(gathered, into(pair), r0 * n, prs, Wd, C, pre + ".outputProjection");
      continue;
    }
    if constexpr (std::is_same_v<T, half>) {
      if (tr && !outBias && !PAIR16) {
        // the output projection added into the pair where it belongs, (j, r), by the GEMM itself (the unfused column
        // direction's two GEMMs strided in place; the gathered-and-scattered arm removed in 40aeaf6)
        linearStrided<T, float>(gathered, Wd, (size_t)n * Wd, into(pair) + r0 * C, (size_t)n * C, C, n, (int)rows, Wd, C,
                                pre + ".outputProjection", 1.f);
        continue;
      }
    }
    if constexpr (std::is_same_v<T, half>) {
      if (PAIR16 && !outBias) {     // (a bf16 pair: the product in f16, added where it belongs)
        if (tr && !RESIDUAL_UNTRANSPOSED &&
            gridout80::tryRun<gridout80::LAYOUT_TR_SCATTER, true>(pre, gathered, nullptr, into(pair), Wd, C, n, r0, rows, prs)) continue;
        T* o16 = scratch<T>("grid.out16", prs * C);
        linear<T, T>(gathered, o16, prs, Wd, C, pre + ".outputProjection");
        addGridK<P16, T><<<blocks((C & 7) == 0 ? prs * C / 8 : prs * C / 4), 256, 0, STREAM>>>(into(pair), o16, n, C, r0, rows, tr);
        continue;
      }
      if (PAIR16 && outBias) {
        if ((!tr || RESIDUAL_UNTRANSPOSED) &&
            gridout80::tryRun<gridout80::LAYOUT_CONTIG, true>(pre, gathered, outBias, into(pair), Wd, C, n, r0, rows, prs)) continue;
        if (tr && !RESIDUAL_UNTRANSPOSED &&
            gridout80::tryRun<gridout80::LAYOUT_TR_SCATTER, true>(pre, gathered, outBias, into(pair), Wd, C, n, r0, rows, prs)) continue;
      }
    }
    float* o = scratch<float>("grid.out", prs * C);
    linear<T, float>(gathered, o, prs, Wd, C, pre + ".outputProjection");
    if (outBias) addBiasK<<<blocks(prs * C), 256, 0, STREAM>>>(o, outBias, prs, C);
    WITH_PAIR_T(addGridK<PT, float><<<blocks(prs * C / 4), 256, 0, STREAM>>>(into(pair), o, n, C, r0, rows, tr && !RESIDUAL_UNTRANSPOSED));
  }
  if (anyStreamWhole && R >= (size_t)n && !capturingNow()) {
    releaseScratchStream({ "grid.qkvg", "grid.gathered", "grid.out16", "grid.out" });
    if (LF_SPARSE_GRID80_WIDE_SM80) releaseScratchStream({ "grid.sp.meta" });
  }
  if (mg::splitting(pair)) mg::exchange(tr && !RESIDUAL_UNTRANSPOSED, n, C, PAIR16 ? 2 : 4, n, 1);
}

// Run parallel gridRow + gridCol and fuse both output projections into ONE K=2*Wd GEMM into dst.
inline bool gridAttentionJoined256(float* src, float* dst, const float* mask, int n, int C,
                                   const std::string& preRow, const std::string& preCol, bool swapBias) {
  static const bool joinOn = true;
  if (!joinOn || !PAIR16 || !MASK_ALL_ONES || TIGHT_STACK || mg::splitting(src) || C != 256) return false;
  const int heads = (int)M.meta(preRow + ".heads"), D = (int)M.meta(preRow + ".dimension"), Wd = heads * D;
  if (D != 64 || Wd != 256 || heads != 4 || !fl90::use(n, n) || flashRegStaged() || FLASH_QHI) return false;
  if (hasW(preRow + ".outputProjectionBias") || hasW(preCol + ".outputProjectionBias")) return false;
  const size_t pairs = (size_t)n * n;
  if (pairs > (size_t)INT_MAX || pairs * 4 * Wd * 2 > (size_t)4 * 1024 * 1024 * 1024ULL) return false;
  const bool f8 = fp8TriHopper() && true &&
                  true;
  if (f8) {
    const float baseSc = (M.flag("trunk.dialect.chaiMsaFeatures") ? 4.f : 8.f);
    static LF_TLS std::map<std::pair<const half*, const half*>, std::tuple<uint8_t*, float, float, float>> joinW8;
    static LF_TLS bool hook8 = false;
    if (!hook8) {
      FORGET_HOOKS.push_back([] {
        for (auto& kv : joinW8) { if (std::get<0>(kv.second)) CK(cudaFreeAsync(std::get<0>(kv.second), STREAM)); }
        joinW8.clear();
      });
      hook8 = true;
    }
    const half *wo1 = Wh(preRow + ".outputProjection"), *wo2 = Wh(preCol + ".outputProjection");
    auto& entry = joinW8[{wo1, wo2}];
    if (!std::get<0>(entry)) {
      const size_t e = (size_t)Wd * C;
      const float mx1 = tri90::absMaxH(wo1, e), mx2 = tri90::absMaxH(wo2, e);
      const float s1 = mx1 > 0.f ? exp2f(floorf(log2f(448.f / mx1))) : 1.f;
      const float s2 = mx2 > 0.f ? exp2f(floorf(log2f(448.f / mx2))) : 1.f;
      // Keep both weight matrices at full e4m3 scale; match products by scaling the higher-s half's activations down (<= baseSc, zero saturation).
      const float sMin = std::min(s1, s2);
      const float sc1 = baseSc * (sMin / s1), sc2 = baseSc * (sMin / s2);
      uint8_t* w8 = poolAllocT<uint8_t>(2 * e);
      packJoinW2e4K<<<(unsigned)((2 * e + 255) / 256), 256, 0, STREAM>>>(wo1, wo2, w8, s1, s2, Wd, C);
      entry = {w8, 1.f / (baseSc * sMin), sc1, sc2};
    }
    uint8_t* g8 = scratch<uint8_t>("grid.joined8", pairs * 2 * Wd);
    GRID_JOIN = GridJoinState{true, false, false, g8, nullptr, 0, std::get<2>(entry)};
    RESIDUAL_UNTRANSPOSED = false;
    gridAttention<half>(src, mask, n, C, heads, D, preRow, false, swapBias);
    const bool ok1 = GRID_JOIN.done8;
    GRID_JOIN = GridJoinState{true, false, false, g8, nullptr, (size_t)Wd, std::get<3>(entry), GRID_JOIN.rows};
    RESIDUAL_UNTRANSPOSED = true;
    gridAttention<half>(src, mask, n, C, heads, D, preCol, true, swapBias);
    const bool ok2 = GRID_JOIN.done8;
    GRID_JOIN = GridJoinState{};
    RESIDUAL_UNTRANSPOSED = false;
    // (no room for every row in one chunk: each call has then added its own chunks into the residual, and nothing is left to do)
    if (!ok1 && !ok2) return true;
    if (!ok1 || !ok2) { fprintf(stderr, "gridAttentionJoined256: only one half took the 8-bit path\n"); lfExit(1); }
    e8Sat("trunk: grid attention output (joined)", g8, pairs * 2 * Wd);
    fp8GemmTN(C, (int)pairs, 2 * Wd, std::get<1>(entry), std::get<0>(entry), 2 * Wd, 0, g8, 2 * Wd, 0,
              dst, C, 0, 1, CUDA_R_16BF, 1.f);
    return true;
  }
  using B16 = __nv_bfloat16;
  static LF_TLS std::map<std::pair<const B16*, const B16*>, B16*> joinW16;
  static LF_TLS bool hook16 = false;
  if (!hook16) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : joinW16) { if (kv.second) CK(cudaFreeAsync(kv.second, STREAM)); }
      joinW16.clear();
    });
    hook16 = true;
  }
  const B16 *w1 = Wbf(preRow + ".outputProjection"), *w2 = Wbf(preCol + ".outputProjection");
  B16*& wBoth = joinW16[{w1, w2}];
  if (!wBoth) {
    const size_t bytes = (size_t)Wd * C * sizeof(B16);
    wBoth = poolAllocT<B16>(2 * (size_t)Wd * C);
    CK(cudaMemcpyAsync(wBoth, w1, bytes, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemcpyAsync(wBoth + (size_t)Wd * C, w2, bytes, cudaMemcpyDeviceToDevice, STREAM));
  }
  B16* g16 = scratch<B16>("grid.joined16", pairs * 2 * Wd);
  GRID_JOIN = GridJoinState{true, false, false, nullptr, g16, 0, 0.f};
  RESIDUAL_UNTRANSPOSED = false;
  gridAttention<half>(src, mask, n, C, heads, D, preRow, false, swapBias);
  const bool ok1 = GRID_JOIN.done16;
  GRID_JOIN = GridJoinState{true, false, false, nullptr, g16, (size_t)Wd, 0.f, GRID_JOIN.rows};
  RESIDUAL_UNTRANSPOSED = true;
  gridAttention<half>(src, mask, n, C, heads, D, preCol, true, swapBias);
  const bool ok2 = GRID_JOIN.done16;
  GRID_JOIN = GridJoinState{};
  RESIDUAL_UNTRANSPOSED = false;
  // (no room for every row in one chunk: each call has then added its own chunks into the residual, and nothing is left to do)
  if (!ok1 && !ok2) return true;
  if (!ok1 || !ok2) { fprintf(stderr, "gridAttentionJoined256: only one half took the 16-bit path\n"); lfExit(1); }
  const float one = 1.f;
  CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)pairs, 2 * Wd, &one,
                  wBoth, CUDA_R_16BF, C, g16, CUDA_R_16BF, 2 * Wd, &one,
                  dst, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  return true;
}

// Whether a pairformer stack can hold its pair in bf16 (PAIR16): every update it would run has a bf16 form - the
// 128-channel fused triangle (or, where that does not fit, the streaming one from FUSED_WIDE_MIN_TOKENS), the fused
// grid attention and the fused transition - and nothing takes the big-input or parallel paths (the f32 pair's arm on
// the fast path removed in 40aeaf6: --f32 is the float32 path)
inline bool pairBf16Ok(int n, int C, const std::string& B0) {
  // the wider tracks (256, 384, 512): their streaming triangle, the unfused one, the 256-channel and unfused
  // transitions and the unfused grid attention all take a bf16 pair - their big-input forms too (the blocked
  // triangle, the grid attention's streamed norm, the single track's chunked pair logits), which held a wide
  // model's pair in f32 past the line: IntelliFold-2 at 960 tokens 36.6 s there against 34.1 on the ordinary paths
  // (Ampere on: on a Colab T4, which has no f32 -> bf16 conversion instruction, it was level or slower - protenix2's
  // trunk 5654/6045/6589 -> 5725/6102/6602 ms, OpenDDE's 14811/14693 -> 14603/14694 - where the 128-channel track's
  // was 2.7% faster)
  // (any width a multiple of 64 since glu80.cuh: Mol-1's 448 took its pair in f32 for being none of 256, 384 or 512, though every
  // update there - the unfused triangle and grid attention, the generic transition - takes a bf16 pair. Mol-1 at 512 tokens:
  // A100 6.08 -> 5.79 s, GH200 2.69 -> 2.47, RTX PRO 6000 4.63 -> 4.24; its 5CAJ fold 0.118 A from the f32 pair's)
  if (C != 128) return C % 64 == 0 && bf16Tensor();
  bool narrow = triFusedFits<__nv_bfloat16>();
  bool wide = n >= FUSED_WIDE_MIN_TOKENS && fitsSmem(wideTriFitsSmem(128));
  std::string A = B0 + ".pairAttention1";
  // Biased grid attention supports a bf16 pair too: the output bias is added in
  // f32 before the residual and bf16 rounding (addGridK, or the Hopper chain).
  const bool biased = hasW(A + ".gatingQueryBias") || hasW(A + ".outputProjectionBias");
  bool grid = biased || (gridFusedFits() &&
              (int)M.meta(A + ".heads") * (int)M.meta(A + ".dimension") == 128 && (int)M.meta(A + ".heads") <= 16);
  int I = (int)(lenW(B0 + ".pairTransition.transition1") / (2 * (size_t)C));
  bool tr = fitsSmem((size_t)16 * 4 * 2 * (128 + 8) * 2 + 2 * ftStage<128, 16>()) && I % 16 == 0;
  return (narrow || wide) && grid && tr;
}
#include "ada384.cuh"
// The five pair updates of a pairformer/MSA/template block, in AF3's order.
// releaseBetween: each update's scratch given back before the next (the template stack on a card short of room,
// where the triangle's whole-form buffers - 1.8 GB at 1530 tokens - otherwise sat beside the grid attention's) -
// cheap since the scratch pool hands the triangle's pages to the grid attention (common.cuh, scratchPool)
template <class T>
#if LF_GT3_TIN8
void pairUpdates(float* pair, const float* mask, int n, int C, const std::string& pre, bool swap,
                 bool divide, int transitionFactor, bool releaseBetween = false,
                 const std::string& nextOutPre = "", const std::function<void(gout90::FuseTin8&)>& armLnh = nullptr) {
#else
void pairUpdates(float* pair, const float* mask, int n, int C, const std::string& pre, bool swap,
                 bool divide, int transitionFactor, bool releaseBetween = false) {
#endif
#if LF_ADA384_ON
  if constexpr (std::is_same_v<T, half>)
    if (ada384::block(into(pair), mask, n, C, pre, swap, divide, releaseBetween)) { stage("pair block"); return; }
#endif
  if constexpr (std::is_same_v<T, half>) {
    static const bool toutTin16On = true &&
                                    true;
    const size_t pairs = (size_t)n * n;
    const int np8Tri = trianglePlaneSize(n, C);
    auto triWholeOk = [&]() {
      if (triangleBiased(pre + ".triangleMultiplicationOutgoing")) return false;     // (helixfold3: no fused form reads its biases)
      if (!shortPair(pairs, C)) return true;
      // triangle checks HW == C before asking. Do the same before fusion.
      return lenW(pre + ".triangleMultiplicationOutgoing.projection") == (size_t)2 * C * C &&
             lenW(pre + ".triangleMultiplicationIncoming.projection") == (size_t)2 * C * C &&
             triangleWhole<T>(pair, n, C, np8Tri);
    };
    if (toutTin16On && hopperKernels() && PAIR16 && bf16Tensor() && !fp8TriHopper() && !fp8Tensor() &&
        !isDeadTriangle(pre + ".triangleMultiplicationOutgoing") && !isDeadTriangle(pre + ".triangleMultiplicationIncoming") &&
        C == 128 && !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED &&
        !TIGHT_STACK && n >= h90TriMin() && n >= FUSED_WIDE_MIN_TOKENS && triWholeOk()) {
      const std::string inPre = pre + ".triangleMultiplicationIncoming";
      const int np8 = np8Tri;
      if ((np8 % 16) == 0 && lenW(inPre + ".projection") == (size_t)2 * C * C) {
#if !defined(AF3_TOUTG_FAST) || AF3_TOUTG_FAST
        static const bool toutFold = true;
#else
        constexpr bool toutFold = false;
#endif
#if defined(LF_AF3_MAIN_TU)
        const bool three = toutFold && tout90::tt16ThreeWg(n, np8);
#else
        constexpr bool three = false;
#endif
        const half* win = three
            ? tin90::packed4iFolded64<true>(Wh(inPre + ".projection"), Wh(inPre + ".gate"), W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"))
            : toutFold
            ? tin90::packed4iFolded(Wh(inPre + ".projection"), Wh(inPre + ".gate"), W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"))
            : tin90::packed4<true>(Wh(inPre + ".projection"), Wh(inPre + ".gate"));
        tout90::FUSE_TIN16 = { true, false, W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"),
                               MASK_ALL_ONES ? nullptr : mask, win, nullptr, nullptr, n, np8 };
        tout90::FUSE_TIN16.use3wg = three;
      }
    }
    static const bool toutTin8On = true;
    if (toutTin8On && hopperKernels() && PAIR16 && bf16Tensor() && fp8TriHopper() && !hasW("trunk.embedder.helicoContact") &&
        !isDeadTriangle(pre + ".triangleMultiplicationOutgoing") && !isDeadTriangle(pre + ".triangleMultiplicationIncoming") &&
        C == 128 && !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED &&
        !TIGHT_STACK && n >= h90TriMin() && n >= FUSED_WIDE_MIN_TOKENS && triWholeOk()) {
      const std::string inPre = pre + ".triangleMultiplicationIncoming";
      const int np8 = np8Tri;
      if ((np8 % 16) == 0 && lenW(inPre + ".projection") == (size_t)2 * C * C) {
        tout90::FUSE_TIN8 = { true, false, W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"),
                              MASK_ALL_ONES ? nullptr : mask, Wh(inPre + ".projection"), Wh(inPre + ".gate"),
                              nullptr, nullptr, n, np8 };
#if defined(LF_AF3_MAIN_TU)
        static const bool f16Sums = LF_TT8H && haccAllowed();
        if (f16Sums && n >= LF_TT8H_MIN)
          tout90::FUSE_TIN8.win8 = tout90::tinE8Weight(tin90::packed4iFolded64<true>(tout90::FUSE_TIN8.Wp, tout90::FUSE_TIN8.Wgate,
                                                                                     tout90::FUSE_TIN8.g_in, tout90::FUSE_TIN8.b_in));
#endif
      }
    }
    if (pairfuse80::onAmpere() && !((ccOf() == 120 || ccOf() == 121) && LF_TRICONTRACT_H16_SM12 && lfmath::allowApprox() && haccAllowed() && n >= 256) &&
        PAIR16 && !fp8Tensor() && !fp8TriHopper() && C == 128 &&
        !isDeadTriangle(pre + ".triangleMultiplicationOutgoing") && !isDeadTriangle(pre + ".triangleMultiplicationIncoming") &&
        !triangleBiased(pre + ".triangleMultiplicationIncoming") &&
        !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !TIGHT_STACK &&
        n >= FUSED_WIDE_MIN_TOKENS && triWholeOk() &&
        (!smallSetsCard() || ((size_t)np8Tri * np8Tri + 63) / 64 > (size_t)pairfuse80::smCount())) {
      const std::string inPre = pre + ".triangleMultiplicationIncoming";
      if (lenW(inPre + ".projection") == (size_t)2 * C * C) {
        const half* wtIn = triInTiles(Wh(inPre + ".projection"), Wh(inPre + ".gate"), Wh(inPre + ".gatingLinear"), C, 16);
        pairfuse80::FUSE_TIN = { true, false, MASK_ALL_ONES ? nullptr : mask,
                                 W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"), wtIn,
                                 nullptr, nullptr, nullptr, n, 0, live::planes(inPre, C) / 8, 0 };
      }
    }
    if (LF_TOUT_TIN_G8 && f8a::toutTinG8SizeOk(n) && f8a::toutTinG8Ready() &&
        f8a::triOutG8Takes(pair, pair, np8Tri, C) &&
        !isDeadTriangle(pre + ".triangleMultiplicationOutgoing") && !isDeadTriangle(pre + ".triangleMultiplicationIncoming") &&
        !triangleBiased(pre + ".triangleMultiplicationIncoming") &&
        !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !TIGHT_STACK &&
        n >= FUSED_WIDE_MIN_TOKENS && f8a::toutTinG8Ready() && triWholeOk() &&
        live::planes(pre + ".triangleMultiplicationOutgoing", C) == C &&
        live::planes(pre + ".triangleMultiplicationIncoming", C) == C) {
      const std::string inPre = pre + ".triangleMultiplicationIncoming";
      if (lenW(inPre + ".projection") == (size_t)2 * C * C) {
        const half* wtIn = triInTiles(Wh(inPre + ".projection"), Wh(inPre + ".gate"), Wh(inPre + ".gatingLinear"), C, 16);
        const f8a::E4& wIn = f8a::triTiles8(inPre + ".triIn#8", wtIn, C);
        f8a::FUSE_TIN_G8 = { true, false, MASK_ALL_ONES ? nullptr : mask,
                             W(inPre + ".leftNormInputScale"), W(inPre + ".leftNormInputOffset"),
                             wIn.wt, wIn.inv / f8a::XN_SCALE, nullptr, nullptr, n, np8Tri };
      }
    }
  }
  triangle<T>(pair, mask, n, C, pre + ".triangleMultiplicationOutgoing", true, divide); stage("tri.out");
  if (tin90::LNH.deferMode == 1) tin90::lnhFlushDeferred();
  if (!tout90::FUSE_TIN16.done) tout90::FUSE_TIN16 = {};
  if (!tout90::FUSE_TIN8.done) tout90::FUSE_TIN8 = {};
  if (!pairfuse80::FUSE_TIN.done) pairfuse80::FUSE_TIN = {};
  if (!f8a::FUSE_TIN_G8.done) f8a::FUSE_TIN_G8 = {};
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
  if constexpr (std::is_same_v<T, half>) {
    pair_mla::maybeSolve(pair, n, C, pre, !(MASK_ALL_ONES || !mask),
                         M.flag("trunk.dialect.bf16TriAttBias"), mg::splitting(pair), RESIDUAL_INTO != nullptr);
  }
#endif
  if constexpr (std::is_same_v<T, half>) {
    static const bool toutGinOn = true;
    const size_t pairs = (size_t)n * n;
    if (toutGinOn && !triangleBiased(pre + ".triangleMultiplicationIncoming") && !M.flag("trunk.dialect.bf16TriAttBias") &&
        hopperKernels() && PAIR16 && C == 128 && !mg::splitting(pair) && !RESIDUAL_INTO &&
        !isDeadTriangle(pre + ".triangleMultiplicationIncoming") && !isDeadGridAttention(pre + ".pairAttention1") &&
        !RESIDUAL_UNTRANSPOSED && !releaseBetween && !TIGHT_STACK && !shortPair(pairs, C) && gridFusedFits() &&
        MASK_ALL_ONES && n >= h90TriMin() && n >= h90Min() && M.has(pre + ".pairAttention1.heads")) {
      const int heads = (int)M.meta(pre + ".pairAttention1.heads"), D = (int)M.meta(pre + ".pairAttention1.dimension");
      const int Wd = heads * D;
      const bool f8 = D == 32 && fp8Attn();
      if (Wd == 128 && D == 32 && !f8) {
        size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * 4 * Wd)));
        const size_t perRow = (size_t)n * (5 * Wd * 2);
        const size_t maxR = std::max<size_t>(256, ((size_t)1 << 19) / std::max(n, 1));
        R = std::max<size_t>(R, std::min<size_t>(n, leverRows("grid.rows", perRow, maxR, spareKept(cardBytes(), 16))));
        const bool k8 = fp8TriHopper();
        static const bool q8on = true;
        const bool q8 = k8 && q8on;
        // H100A a19a7e2 / OPUS 4b2385b: keep a single projection grid across incoming triangle,
        // row attention and column attention when both fusions fit in memory.
        static const bool chain = true;
        static const int chainMax = 2048;
        const bool extend = k8 ? (q8 && n <= chainMax) : (n <= chainMax);
        if (chain && extend && R == maxR && R < (size_t)n) {
          const size_t last = n % R ? n % R : R;
          const size_t bytes = (size_t)n * perRow + 128 * 4 * Wd * sizeof(half) +
                               (size_t)heads * n * (size_t)gridBiasStride(n) * sizeof(half);
          static const bool chainAll = true;
          if ((chainAll || (last >= 64 && last * n >= (size_t)h90Min() * h90Min())) &&
              (gridbias90::enabled() ||
               (!hasW(pre + ".pairAttention1.gatingQueryBias") && !hasW(pre + ".pairAttention1.outputProjectionBias") &&
                !hasW(pre + ".pairAttention2.gatingQueryBias"))) &&
              lever("grid.chain", bytes, {"tg.qkvg", "tg.bias", "grid.gathered"}))
            R = n;
        }
        static const int tgMin8 = 80;
        if (R == (size_t)n && (!k8 || (q8 && n >= tgMin8))) {
          const int stride = gridBiasStride(n);
          const std::string gPre = pre + ".pairAttention1";
          const std::string qkvg = qkvgWeight(gPre, C, Wd, true);
          const std::string wb = paddedColumns(gPre + ".pairBiasProjection", C, heads, 16);
          half* tgBias = scratch<half>("tg.bias", (size_t)heads * n * stride);
          half* tgQkvg = scratch<half>("tg.qkvg", (pairs + 128) * 4 * Wd);
          const float qs = (q8 || (!k8 && fl90::q16PreWant(n, heads, D, false))) ? (1.f / sqrtf((float)D) * LOG2E) : 0.f;
          tout90::FUSE_GIN = { true, false, k8, q8, false, W(gPre + ".actNormScale"), W(gPre + ".actNormOffset"),
                               Wh(qkvg), Wh(wb), tgQkvg, tgBias, heads, stride, qs };
          // Only Q/K/V are produced here. The gate bias is handed to gout90 by
          // gridAttention; it must not be added to these projections.
        }
      }
    }
    if (pairfuse80::onAmpere() && ccOf() != 120 && ccOf() != 121 && !(LF_GRID128_I8_SM80 && int8Asked()) && PAIR16 && !fp8Tensor() && C == 128 && !mg::splitting(pair) && !RESIDUAL_INTO &&
        !RESIDUAL_UNTRANSPOSED && !releaseBetween && !TIGHT_STACK && !shortPair(pairs, C) && gridFusedFits() &&
        !triangleBiased(pre + ".triangleMultiplicationIncoming") && !M.flag("trunk.dialect.bf16TriAttBias") &&
        !isDeadTriangle(pre + ".triangleMultiplicationIncoming") && !isDeadGridAttention(pre + ".pairAttention1") &&
        n >= FUSED_WIDE_MIN_TOKENS && M.has(pre + ".pairAttention1.heads") &&
        (!smallSetsCard() || (pairs + 63) / 64 > (size_t)pairfuse80::smCount())) {
      const std::string gPre = pre + ".pairAttention1";
      const int heads = (int)M.meta(gPre + ".heads"), D = (int)M.meta(gPre + ".dimension"), Wd = heads * D;
      const bool f8 = D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn();
      if (heads <= 16 && Wd == 128 && !f8) {
        size_t perRow = (size_t)n * (5 * Wd * 2), spFixed = 0;
#if LF_SPARSE_GRID80 && defined(LF_AF3_MAIN_TU)
        // (the row attention this arms runs every row at once: its sparse form's two buffers are in the plan too - CODEX's finding)
        if (LF_SPARSE_GRID80_WIDE_SM80 && lfmath::allowApprox() && (MASK_ALL_ONES || !mask) &&
            !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
            sparsegrid80::eligibleWide(ccOf(), n, heads, D, n, gPre.c_str())) {
          perRow += sparsegrid80::bytesPerRowWide(n, heads); spFixed = sparsegrid80::fixedBytesWide(n, heads);
        } else if (lfmath::allowApprox() && (MASK_ALL_ONES || !mask) &&
                   !(LF_SPARSE_GRID80_QB16 && (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD)) &&
                   sparsegrid80::eligible(ccOf(), n, heads, D, n, gPre.c_str())) {
          perRow += sparsegrid80::bytesPerRow(n); spFixed = sparsegrid80::fixedBytes(n);
        }
#endif
        const size_t maxR = std::max<size_t>(256, ((size_t)1 << 19) / std::max(n, 1));
        size_t R = std::max<size_t>(1, std::min<size_t>(n, CHUNK / ((size_t)n * 4 * Wd)));
        R = std::max<size_t>(R, std::min<size_t>(n, leverRows("grid.rows", perRow, maxR, spareKept(cardBytes(), 16) + spFixed)));
        const int stride = gridBiasStride(n);
        if (n <= 2048 && R == maxR && R < (size_t)n) {
          const size_t bytes = (size_t)n * perRow + spFixed + 128 * 4 * Wd * sizeof(half) +
                               (size_t)heads * n * (size_t)stride * sizeof(half);
          if (((!hasW(gPre + ".outputProjectionBias") && !hasW(gPre + ".gatingQueryBias")) || pairfuse80::allowBiasChain()) &&
              lever("grid.chain", bytes, {"tg.qkvg", "tg.bias", "grid.gathered", "grid.sp.meta", "grid.sp.pbsel"}))
            R = n;
        }
        const size_t tgBytes = (pairs + 128) * 4 * Wd * sizeof(half) + (size_t)heads * n * (size_t)stride * sizeof(half);
        if (R == (size_t)n && lever("tg.fuse80", tgBytes, {"tg.qkvg", "tg.bias"})) {
          const std::string qkvg = qkvgWeight(gPre, C, Wd, true);
          const std::string wb = paddedColumns(gPre + ".pairBiasProjection", C, heads, 16);
          const float* qb = hasW(gPre + ".gatingQueryBias") ? W(gPre + ".gatingQueryBias") : nullptr;
          // Private "tg.*" buffers (matching tout90::FUSE_GIN): "grid.*" shares SHARED_SLOT with "tri.*".
          half* tgBias = scratch<half>("tg.bias", (size_t)heads * n * stride);
          half* tgQkvg = scratch<half>("tg.qkvg", (pairs + 128) * 4 * Wd);
          pairfuse80::FUSE_GIN = { true, false, W(gPre + ".actNormScale"), W(gPre + ".actNormOffset"),
                                   Wh(qkvg), Wh(wb), qb, tgQkvg, tgBias, n, heads, stride };
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
          if (pair_mla::active16(n) && !qb && heads == 4 && D == 32 && (stride & 7) == 0) {
            pairfuse80::FUSE_GIN.Wq = pair_mla::wFor(false);
            pairfuse80::FUSE_GIN.mla = true;
          }
#endif
        }
      }
    }
    if (LF_TOUT_GIN_P16 && LF_TRIOUT_G8_SM89 && LF_GRID_IN_P12 && LF_GRID_IN_P12_Q16 && LF_GRID_IN_P12_GATED_SM89 &&
        LF_GRID_Q8_SM89 && LF_GRID_VT16 && f8a::toutGinP16SizeOk(n) &&
#if LF_PAIR_MLA && defined(LF_AF3_MAIN_TU)
        !pair_mla::active8(n) &&
#endif
        ccOf() == 89 && gemm16Sms() < 150 && !tc5a::ready() && PAIR16 && !LF_PAIR_FP16 && C == 128 &&
        !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !releaseBetween && !TIGHT_STACK &&
        !shortPair(pairs, C) && gridFusedFits() &&
        !triangleBiased(pre + ".triangleMultiplicationIncoming") && !M.flag("trunk.dialect.bf16TriAttBias") &&
        !isDeadTriangle(pre + ".triangleMultiplicationIncoming") && !isDeadGridAttention(pre + ".pairAttention1") &&
        n >= gp12::minTokens() && n >= FUSED_WIDE_MIN_TOKENS && M.has(pre + ".pairAttention1.heads") &&
        f8a::triOutG8Takes(pair, pair, trianglePlaneSize(n, C), C) &&
        live::planes(pre + ".triangleMultiplicationIncoming", C) == C &&
        lenW(pre + ".triangleMultiplicationIncoming.projection") == (size_t)2 * C * C) {
      const std::string gPre = pre + ".pairAttention1";
      const int heads = (int)M.meta(gPre + ".heads"), D = (int)M.meta(gPre + ".dimension"), Wd = heads * D;
      const bool f8 = D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn();
      const bool q8Ok = lfmath::allowApprox() ? gridQ8hBuilt() : gridQ8Built();
      const int stride = gridBiasStride(n);
      const float* gateBias = hasW(gPre + ".gatingQueryBias") ? W(gPre + ".gatingQueryBias") : nullptr;
      const float* qb = gateBias ? gateBias - 3 * C : nullptr;
      const bool extended = LF_GRID_IN_P12_ADA_EXT && gemm16Sms() >= LF_GRID_IN_P12_ADA_EXT_SMS;
      const bool qbOk = !qb || (extended && ((uintptr_t)qb & 7) == 0);
      const bool wantOvf = LF_GRID_IN_H16 && LF_GRID_IN_H16_SM89 && lfmath::allowApprox() && haccAllowed() &&
                           !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
      const bool useH = wantOvf && LF_GRID_IN_P12_GATED_H16_SM89 && (extended || n <= 448);
      if (f8 && q8Ok && heads <= 8 && Wd == 128 && (stride % 8) == 0 && qbOk && (!wantOvf || useH) &&
          f8a::toutGinP16Ready(useH)) {
        unsigned* ovf = nullptr;
#if LF_GRID_IN_H16
        if (useH) ovf = gridInOvf();
#endif
        if (!useH || ovf) {
          const std::string qkvg = qkvgWeight(gPre, C, Wd, true);
          const std::string wb = paddedColumns(gPre + ".pairBiasProjection", C, heads, 16);
          f8a::FUSE_GIN_G8 = { true, false, useH, W(gPre + ".actNormScale"), W(gPre + ".actNormOffset"),
                               Wh(qkvg), Wh(wb), qb, nullptr, nullptr, nullptr, nullptr, ovf,
                               (1.f / sqrtf((float)D)) * LOG2E, n, heads, stride };
        }
      }
    }
  }
  triangle<T>(pair, mask, n, C, pre + ".triangleMultiplicationIncoming", false, divide); stage("tri.in");
  if (tin90::LNH.deferMode == 2) tin90::lnhFlushDeferred();
  tout90::FUSE_TIN16 = {};
  tout90::FUSE_TIN8 = {};
  pairfuse80::FUSE_TIN = {};
  f8a::FUSE_TIN_G8 = {};
  if (!tout90::FUSE_GIN.done) tout90::FUSE_GIN = {};
  if (!pairfuse80::FUSE_GIN.done) pairfuse80::FUSE_GIN = {};
  if (!f8a::FUSE_GIN_G8.done) {
    // Only this fusion's failed attempt. Other paths also own tg.qkvg and tg.bias.
#if LF_GRID_QG_PACK
    if (f8a::FUSE_GIN_G8.want && (f8a::FUSE_GIN_G8.out || f8a::FUSE_GIN_G8.bias || f8a::FUSE_GIN_G8.kv8))
      releaseScratchStream({ "tg." });
#else
    if (f8a::FUSE_GIN_G8.want) releaseScratchStream({ "tg." });
#endif
    f8a::FUSE_GIN_G8 = {};
  }
  if (releaseBetween) releaseScratch({ "tri.", "trib." });
  // (Mol-1's PairMixer blocks carry no triangle attention, and run without it)
  bool transDone = false;
  if (M.has(pre + ".pairAttention1.heads")) {
    int heads = (int)M.meta(pre + ".pairAttention1.heads"), D = (int)M.meta(pre + ".pairAttention1.dimension");
    if constexpr (std::is_same_v<T, half>) {
      const std::string colPre = pre + ".pairAttention2";
      if (hopperKernels() && !isDeadGridAttention(pre + ".pairAttention1") && !isDeadGridAttention(colPre) &&
          !M.flag("trunk.dialect.bf16TriAttBias") &&
          !mg::splitting(pair) && PAIR16 && C == 128 && heads * D == 128 && D == 32 && !RESIDUAL_INTO && MASK_ALL_ONES &&
          (gridbias90::enabled() ||
           (!hasW(colPre + ".gatingQueryBias") && !hasW(pre + ".pairAttention1.outputProjectionBias")))) {
        std::string colQkvg = qkvgWeight(colPre, C, heads * D, true);
        std::string colWb = paddedColumns(colPre + ".pairBiasProjection", C, heads, 16);
        gout90::FUSE_GIN = {};
        gout90::FUSE_GIN.want = true;
        gout90::FUSE_GIN.biasChain = gridbias90::enabled() &&
            (hasW(pre + ".pairAttention1.gatingQueryBias") || hasW(pre + ".pairAttention1.outputProjectionBias") ||
             hasW(colPre + ".gatingQueryBias") || hasW(colPre + ".outputProjectionBias"));
        gout90::FUSE_GIN.swapBias = swap;
        gout90::FUSE_GIN.gmQ = W(colPre + ".actNormScale");
        gout90::FUSE_GIN.btQ = W(colPre + ".actNormOffset");
        gout90::FUSE_GIN.WqCol = Wh(colQkvg);
        gout90::FUSE_GIN.WbCol = Wh(colWb);
        gout90::FUSE_GIN.qs = 1.f / sqrtf((float)D) * LOG2E;
      }
      if (pairfuse80::onAmpere() && ccOf() != 89 && ccOf() != 120 && ccOf() != 121 && !(LF_GRID128_I8_SM80 && int8Asked()) && PAIR16 && C == 128 && heads <= 16 && heads * D == 128 &&
          !isDeadGridAttention(pre + ".pairAttention1") && !isDeadGridAttention(colPre) &&
          !M.flag("trunk.dialect.bf16TriAttBias") && !mg::splitting(pair) && !RESIDUAL_INTO &&
          !RESIDUAL_UNTRANSPOSED && !TIGHT_STACK && !shortPair((size_t)n * n, C) && gridFusedFits() &&
          (!smallSetsCard() || ((size_t)n * n + 63) / 64 > (size_t)pairfuse80::smCount())) {
        const bool f8 = D == 32 && (MASK_ALL_ONES || !mask) && fp8Attn();
        if (!f8) {
          std::string colQkvg = qkvgWeight(colPre, C, heads * D, true);
          std::string colWb = paddedColumns(colPre + ".pairBiasProjection", C, heads, 16);
          const float* colQb = hasW(colPre + ".gatingQueryBias") ? W(colPre + ".gatingQueryBias") : nullptr;
          pairfuse80::FUSE_GOUT_GIN = { true, false, swap, W(colPre + ".actNormScale"), W(colPre + ".actNormOffset"),
                                        Wh(colQkvg), Wh(colWb), colQb, nullptr, nullptr, n, heads, 0 };
        }
      }
    }
    gridAttention<T>(pair, mask, n, C, heads, D, pre + ".pairAttention1", false, swap); stage("grid.row");
    if (tin90::LNH.deferMode >= 3) tin90::lnhFlushDeferred();
    tout90::FUSE_GIN = {};
    pairfuse80::FUSE_GIN = {};
    f8a::FUSE_GIN_G8 = {};
    gout90::FUSE_GIN.want = false;
    pairfuse80::FUSE_GOUT_GIN.want = false;
    if (!pairfuse80::FUSE_GOUT_GIN.done) pairfuse80::FUSE_GOUT_GIN = {};
    if constexpr (std::is_same_v<T, half>) {
      const std::string trP = pre + ".pairTransition";
      if (!isDeadGridAttention(pre + ".pairAttention2") && !isDeadTransition(trP) &&
          !mg::splitting(pair) && PAIR16 && C == 128 && !RESIDUAL_INTO && hasW(trP + ".transition1") &&
          !(fp8Asked90() && lastTrunkTransition(trP)) &&      // (in 16-bit, on its own)
          lenW(trP + ".transition1") == (size_t)2 * 128 * 512) {
        gout90::FUSE_TRANS = { true, false, false, 0, W(trP + ".inputLayerNormScale"), W(trP + ".inputLayerNormOffset"),
                               nullptr, nullptr, Wh(trP + ".transition1"), Wh(trP + ".transition2") };
      }
      if (pairfuse80::onAmpere() && ccOf() != 120 && ccOf() != 121 && !((LF_GRID128_I8_SM80 || LF_TRANS128_I8_SM80) && int8Asked()) &&
          !(ccOf() == 89 && (n < 256 || (fp8Tensor() && haccAllowed()))) && PAIR16 && C == 128 && heads * D == 128 &&
          !isDeadGridAttention(pre + ".pairAttention2") && !isDeadTransition(trP) &&
          !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && hasW(trP + ".transition1") &&
          (!smallSetsCard() || ((size_t)n * n + 63) / 64 > (size_t)pairfuse80::smCount())) {
        const size_t w1Len = lenW(trP + ".transition1");
        const int I = (w1Len % (2 * (size_t)C) == 0) ? (int)(w1Len / (2 * (size_t)C)) : 0;
        if (I > 0 && (I % 16 == 0)) {
          pairfuse80::FUSE_TRANS = { true, 0, W(trP + ".inputLayerNormScale"), W(trP + ".inputLayerNormOffset"),
                                     Wh(trP + ".transition1"), Wh(trP + ".transition2"), I };
          pairfuse80::FUSE_TRANS.keep16 = lastTrunkTransition(trP);
        }
      }
#if LF_GOUT_TRANS8H_ADA && LF_PTRANS8H_SM12 && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
      if (!pairfuse80::FUSE_TRANS.want && ccOf() == 89 && gemm16Sms() >= LF_GOUT_TRANS8H_ADA_SMS && PAIR16 && C == 128 && heads * D == 128 &&
          lfmath::allowApprox() && LF_HACC_SM89 && f8a::on() && haccAllowed() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
          !isDeadGridAttention(pre + ".pairAttention2") && !isDeadTransition(trP) && !lastTrunkTransition(trP) &&
          !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && hasW(trP + ".transition1") &&
          fitsSmem(gout_trans8h_ada::SMEM) &&
          (!smallSetsCard() || ((size_t)n * n + 63) / 64 > (size_t)pairfuse80::smCount())) {
        static LF_TLS int readyGta = -1;
        if (readyGta < 0 && !capturingNow()) readyGta = gout_trans8h_ada::ready() ? 1 : 0;
        const size_t w1Len = lenW(trP + ".transition1");
        const int I = (w1Len % (2 * (size_t)C) == 0) ? (int)(w1Len / (2 * (size_t)C)) : 0;
        const std::string w1Key = trP + ".transition1#8";
        if (readyGta == 1 && I > 0 && (I % 32 == 0) && !(capturingNow() && f8a::cache().find(w1Key) == f8a::cache().end())) {
          if (unsigned* ovf = f8a::pvHaccAcquire()) {
            const f8a::E4& w1 = f8a::weight(w1Key, Wh(trP + ".transition1"), C, 2 * I);
            gout_trans8h_ada::FUSE = { true, 0, W(trP + ".inputLayerNormScale"), W(trP + ".inputLayerNormOffset"),
                                       w1.wt, Wh(trP + ".transition2"), I, w1.inv / f8a::XN_SCALE_H, ovf };
          }
        }
      }
#endif
    }
#if LF_GT3_TIN8
    if constexpr (std::is_same_v<T, half>) {
      auto gtTinAuto = [&](int L) -> bool {
        if (gout90::gtTinEdgeOn(L)) return true;
        if (L < LF_GT3_TIN8_MIN) return false;
        const int sms = tri90::smCount();
        const int rem = L & 63;
        const int tilesT = L * ((L + 63) / 64);
        const int wT = (tilesT + 3 * sms - 1) / (3 * sms);
        int tilesE = tilesT;
        if (rem > 0 && rem <= 16) tilesE = L * (L / 64) + (L + 3) / 4;
        else if (rem > 16 && rem <= 32) tilesE = L * (L / 64) + (L + 1) / 2;
        else if (rem > 32 && rem <= 48) tilesE = L * (L / 64) + 3 * ((L + 3) / 4);
        const int wE = (tilesE + 3 * sms - 1) / (3 * sms);
        return L >= 960 ? (wT - wE) <= 1 : (tilesT == tilesE);
      };
      if (gtTinAuto(n) && gout90::FUSE_GIN.done && !nextOutPre.empty() &&
          !isDeadTriangle(nextOutPre) && !triangleBiased(nextOutPre) &&
          gout90::FUSE_TRANS.want && gout90::canFuseTin8(n) &&
          !hasW(pre + ".pairAttention2.gatingQueryBias") && !hasW(pre + ".pairAttention2.outputProjectionBias") &&
          hopperKernels() && PAIR16 && bf16Tensor() && fp8TriHopper() && !hasW("trunk.embedder.helicoContact") &&
          C == 128 && !mg::splitting(pair) && !RESIDUAL_INTO && !RESIDUAL_UNTRANSPOSED && !releaseBetween &&
          !TIGHT_STACK && !shortPair((size_t)n * n, C) && n >= h90TriMin() && n >= FUSED_WIDE_MIN_TOKENS &&
          lenW(nextOutPre + ".projection") == (size_t)2 * C * C) {
        const int np8 = trianglePlaneSize(n, C);
        const bool useEdge8 = tri90::smCount() >= 114 && n < np8 && np8 <= (n / 64) * 64 + 32 &&
            ((n >= 193 && n <= 207) || (n >= 257 && n <= 268) || (n >= 513 && n <= 528));
        if (!useEdge8 && (np8 % 16) == 0) {
          const uint8_t* win8 = tout90::tinE8Weight(tin90::packed4iFolded64<true>(
              Wh(nextOutPre + ".projection"), Wh(nextOutPre + ".gate"),
              W(nextOutPre + ".leftNormInputScale"), W(nextOutPre + ".leftNormInputOffset")));
          const size_t cs8 = (size_t)np8 * np8;
          if (win8 && lever("gt.tin8", 2 * cs8 * C, {"gt.a8", "gt.b8"})) {
            uint8_t* gtA8 = scratch<uint8_t>("gt.a8", cs8 * C);
            uint8_t* gtB8 = scratch<uint8_t>("gt.b8", cs8 * C);
            static LF_TLS std::map<std::pair<const void*, const void*>, std::tuple<uint64_t, int, int>> zeroedGt;
            static LF_TLS const bool hookGt = (FORGET_HOOKS.push_back([] { zeroedGt.clear(); }), true);
            (void)hookGt;
            const auto gtKey = std::make_pair((const void*)gtA8, (const void*)gtB8);
            const auto gtShape = std::make_tuple((uint64_t)SCRATCH_RELEASES, n, np8);
            if (n < np8) {
              auto zit = zeroedGt.find(gtKey);
              if (zit == zeroedGt.end() || zit->second != gtShape) {
                CK(cudaMemsetAsync(gtA8, 0, cs8 * C, STREAM));
                CK(cudaMemsetAsync(gtB8, 0, cs8 * C, STREAM));
                zeroedGt[gtKey] = gtShape;
              }
            } else {
              zeroedGt.erase(gtKey);
            }
            gout90::FuseTin8 ft{};
            ft.want = true;
            ft.mask = MASK_ALL_ONES ? nullptr : mask;
            ft.win8 = win8;
            ft.a8 = gtA8;
            ft.b8 = gtB8;
            ft.L = n;
            ft.Lp = np8;
            if (armLnh) armLnh(ft);
            gout90::FUSE_TIN8 = ft;
          }
        }
      }
    }
#endif
    gridAttention<T>(pair, mask, n, C, heads, D, pre + ".pairAttention2", true, swap); stage("grid.col");
#if LF_GT3_TIN8
    gout90::FUSE_TIN8.beforeLaunch = nullptr;
    if (!gout90::FUSE_TIN8.done) gout90::FUSE_TIN8 = {};
#endif
    gout90::FUSE_GIN = {};
    pairfuse80::FUSE_GOUT_GIN = {};
    transDone = gout90::FUSE_TRANS.doneRows == (size_t)n * n;
    if (gout90::FUSE_TRANS.doneRows && !transDone) { fprintf(stderr, "pairUpdates: partial goutTrans90 fusion\n"); lfExit(1); }
    gout90::FUSE_TRANS = {};
    const bool transDone80 = pairfuse80::FUSE_TRANS.doneRows == (size_t)n * n;
    if (pairfuse80::FUSE_TRANS.doneRows && !transDone80) { fprintf(stderr, "pairUpdates: partial goutTrans80 fusion\n"); lfExit(1); }
    if (transDone80 && pairfuse80::FUSE_TRANS.hOut) TRANS_HEADS.made = true;
    transDone = transDone || transDone80;
    pairfuse80::FUSE_TRANS = {};
#if LF_GOUT_TRANS8H_ADA && defined(LF_AF3_MAIN_TU)
    const bool transDoneAda8h = gout_trans8h_ada::FUSE.doneRows == (size_t)n * n;
    if (gout_trans8h_ada::FUSE.doneRows && !transDoneAda8h) { fprintf(stderr, "pairUpdates: partial goutTrans8hAda fusion\n"); lfExit(1); }
    transDone = transDone || transDoneAda8h;
    gout_trans8h_ada::FUSE = {};
#endif
    if (releaseBetween) releaseScratch({ "grid." });
  }
  if (!transDone) {
    if (mg::splitting(pair)) {       // (multi-GPU: this rank's rows, then the others')
      int lo, hi; mg::myShare(pair, n, 1, lo, hi);
      transition<T>(pairRow(pair, (size_t)lo * n, C), (size_t)(hi - lo) * n, C, transitionFactor, pre + ".pairTransition");
      mg::exchange(false, n, C, PAIR16 ? 2 : 4, n, 1);
    } else transition<T>(pair, (size_t)n * n, C, transitionFactor, pre + ".pairTransition");
  }
  stage("transition");
  tin90::lnhFlushDeferred();
  if (releaseBetween) releaseScratch({ "tr." });
}
