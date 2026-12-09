// glu80.cuh - the pair transition's widening at ANY width a multiple of 64, from a bf16 pair, on mma.sync (sm_80 on; Hopper takes
// glu90.cuh, the same algorithm on wgmma): gated = silu(LN(x) W1a) * (LN(x) W1b), [rows, I].
//
// The LayerNorm is FOLDED: LN(x) W = rstd (x (gamma W) - mean colsum(gamma W)) + beta W. The widening is then a GEMM of the raw pair
// against gamma W (bf16, made once a weight), the rows' statistics from a pass of their own, the correction, silu and the product in
// the epilogue - and nothing holds a row whole, so the K loop is a runtime count of 32-channel chunks and one kernel takes every width
// (where fused256.cuh's transitionUpK is instantiated per width: 256, 384, 512 - and stays there, measured 6-7% faster than this on an
// A100 and 2-14% on an RTX PRO 6000 at its widths; this takes the widths between). The pair is bf16 already, so folding rounds nothing
// the GEMM would not (from an f32 pair rounded to bf16 it cost Mol-1's 5CAJ pLDDT 0.3; that form is not taken).
//
// A block is 8 warps over a 128-row x 128-column tile, a warp 32 rows x 64 columns: 32 columns of W1a and the matching 32 of W1b (the
// folded weight's column order), so a thread holds a and b for the same hidden element. Both operands by cp.async through a ring of
// STAGES in shared memory, mma.sync m16n8k16 bf16.
#pragma once
#include <cuda_bf16.h>

namespace glu80 {
constexpr int BM = 128, BN = 128, BK = 32, LDS = BK + 8, NTHR = 256, STAGES = 4;
constexpr int STAGE_ELEMS = (BM + BN) * LDS;
constexpr int SMEM = STAGES * STAGE_ELEMS * 2;          // the [rows][k] and [columns][k] tiles a stage, bf16: 80 KB

#define G80_DEVI __device__ __forceinline__
G80_DEVI uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// 🔴 cp.async IS sm_80's: the helpers are guarded like flash.cuh's, or every build that includes this file for a T4
// (sm_75 - the wheel, Colab's T4) dies in ptxas. glu80::use() never launches this kernel below cc 8, so the T4 branch
// traps rather than emulating.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
G80_DEVI void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
G80_DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> G80_DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
#else
G80_DEVI void cp16(uint32_t, const void*, bool) { __trap(); }
G80_DEVI void cp_commit() {}
template <int N> G80_DEVI void cp_wait() {}
#endif
G80_DEVI void ldsm4(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#endif
}
G80_DEVI void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();     // (launched only from compute capability 8.0: use())
#endif
}
G80_DEVI float sigm(float g) { return 1.f / (1.f + __expf(-g)); }
template <class OT> G80_DEVI uint32_t pack2(float lo, float hi);
template <> G80_DEVI uint32_t pack2<__nv_bfloat16>(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v);
}
template <> G80_DEVI uint32_t pack2<half>(float lo, float hi) { __half2 v = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v); }

// x [rows][C] the bf16 pair, wt [2I][C] gamma W1 bf16 in the kernel's column order, st [rows] (mean, rstd), cs/bs [2I] the columns'
// sums (of the bf16 values the GEMM reads) and beta W1; out [rows][I]
template <class OT>
__global__ void __launch_bounds__(NTHR, 2) upK(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ wt,
                                               const float2* __restrict__ st, const float* __restrict__ cs, const float* __restrict__ bs,
                                               OT* __restrict__ out, long long rows, int C, int I) {
  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sm = reinterpret_cast<__nv_bfloat16*>(smem);        // [STAGES][(BM + BN) rows][LDS]: the pair's rows, then W's
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, wm = warp % 4, wn = warp / 4;
  const long long m0 = (long long)blockIdx.y * BM;
  const int n0 = blockIdx.x * BN, kc = C / BK;
  // a stage: (BM + BN) rows of BK channels in 16-byte pieces, four a row - a thread's pieces tid + NTHR p
  auto issue = [&](int k) {
    __nv_bfloat16* s = sm + (k % STAGES) * STAGE_ELEMS;
#pragma unroll
    for (int p = 0; p < (BM + BN) * 4 / NTHR; ++p) {
      const int piece = tid + NTHR * p, row = piece / 4, c8 = 8 * (piece % 4);
      const uint32_t dst = su32(s + row * LDS + c8);
      if (row < BM) {
        const long long r = m0 + row;
        cp16(dst, x + (r < rows ? r : 0) * C + k * BK + c8, r < rows);
      } else {
        cp16(dst, wt + (size_t)(n0 + row - BM) * C + k * BK + c8, true);
      }
    }
  };
  float acc[2][8][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) { if (s < kc) issue(s); cp_commit(); }
  for (int k = 0; k < kc; ++k) {
    cp_wait<STAGES - 2>();
    __syncthreads();                                   // stage k landed for every thread; stage k - 1 read by every warp
    if (k + STAGES - 1 < kc) issue(k + STAGES - 1);
    cp_commit();
    const __nv_bfloat16* sA = sm + (k % STAGES) * STAGE_ELEMS;
    const __nv_bfloat16* sB = sA + BM * LDS;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t a[2][4];
#pragma unroll
      for (int i = 0; i < 2; ++i) ldsm4(a[i], su32(sA + (wm * 32 + i * 16 + (lane % 16)) * LDS + kk + (lane / 16) * 8));
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {                // two n8 tiles a ldmatrix: rows (lane % 8) + 8 (lane / 16), k half (lane / 8) % 2
        uint32_t b[4];
        ldsm4(b, su32(sB + (wn * 64 + jj * 16 + (lane % 8) + 8 * (lane / 16)) * LDS + kk + ((lane / 8) % 2) * 8));
#pragma unroll
        for (int i = 0; i < 2; ++i) { mma(acc[i][2 * jj], a[i], b[0], b[1]); mma(acc[i][2 * jj + 1], a[i], b[2], b[3]); }
      }
    }
  }
  cp_wait<0>();
  // the epilogue: n8 tiles 0-3 the a columns, 4-7 their b; rows g and g + 8 of each m16, columns 2 (lane % 4) and + 1
  const int g = lane / 4, q = 2 * (lane % 4);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const long long r0 = m0 + wm * 32 + i * 16 + g;
    const float2 s0 = r0 < rows ? st[r0] : make_float2(0.f, 0.f), s1 = r0 + 8 < rows ? st[r0 + 8] : make_float2(0.f, 0.f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int na = n0 + wn * 64 + j * 8 + q, nb = na + 32;
      const float2 ca = *reinterpret_cast<const float2*>(cs + na), cb = *reinterpret_cast<const float2*>(cs + nb);
      const float2 ba = *reinterpret_cast<const float2*>(bs + na), bb = *reinterpret_cast<const float2*>(bs + nb);
      float h[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 s = e < 2 ? s0 : s1;
        const float ya = fmaf(s.y, acc[i][j][e] - s.x * ((e & 1) ? ca.y : ca.x), (e & 1) ? ba.y : ba.x);
        const float yb = fmaf(s.y, acc[i][j + 4][e] - s.x * ((e & 1) ? cb.y : cb.x), (e & 1) ? bb.y : bb.x);
        h[e] = ya * sigm(ya) * yb;
      }
      const int hc = blockIdx.x * (BN / 2) + wn * 32 + j * 8 + q;
      if (r0 < rows) *reinterpret_cast<uint32_t*>(out + r0 * I + hc) = pack2<OT>(h[0], h[1]);
      if (r0 + 8 < rows) *reinterpret_cast<uint32_t*>(out + (r0 + 8) * I + hc) = pack2<OT>(h[2], h[3]);
    }
  }
}

// the rows' LayerNorm statistics, (mean, rstd): a warp a row, 8 channels a load, any C a multiple of 8 (the second pass from L1)
__global__ void rowStatsK(const __nv_bfloat16* __restrict__ x, float2* __restrict__ st, long long rows, int C, float eps) {
  const long long row = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int l = threadIdx.x % 32;
  if (row >= rows) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + row * C);
  auto sum8 = [](uint4 u, float m, bool sq) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float lo = __uint_as_float(w[i] << 16) - m, hi = __uint_as_float(w[i] & 0xffff0000u) - m;
      s += sq ? lo * lo + hi * hi : lo + hi;
    }
    return s;
  };
  float s = 0.f;
  for (int c = l; c < C / 8; c += 32) s += sum8(xr[c], 0.f, false);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float mean = s / C;
  float q = 0.f;
  for (int c = l; c < C / 8; c += 32) q += sum8(xr[c], mean, true);
  for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  if (l == 0) st[row] = make_float2(mean, rsqrtf(q / C + eps));
}

// gamma W1 bf16 in the kernel's column order, its columns' sums (of those bf16 values) and beta W1: a thread an output column. Column
// n: tile n / 128, warp column (n % 128) / 64, then 32 of W1a and the matching 32 of W1b
__global__ void foldK(const half* __restrict__ W1, const float* __restrict__ gamma, const float* __restrict__ beta, int C, int I,
                      __nv_bfloat16* __restrict__ wt, float* __restrict__ cs, float* __restrict__ bs) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= 2 * I) return;
  const int tile = n / BN, wcol = (n % BN) / 64, r = n % 64;
  const int h = tile * (BN / 2) + wcol * 32 + (r % 32);
  const int col = r < 32 ? h : I + h;            // W1 [C][2I]: the a (silu) half, then b
  float sc = 0.f, sb = 0.f;
  for (int k = 0; k < C; ++k) {
    const float wv = __half2float(W1[(size_t)k * 2 * I + col]);
    const __nv_bfloat16 v = __float2bfloat16(gamma[k] * wv);
    wt[(size_t)n * C + k] = v;
    sc += __bfloat162float(v);
    sb += beta[k] * wv;
  }
  cs[n] = sc; bs[n] = sb;
}

// Where it runs: a bf16 pair on compute capability 8.0 on other than 9.0 (Hopper's wgmma: glu90.cuh), the 32-channel K chunks and
// 64-column hidden halves whole
inline bool use(int C, int I) {
  static const int cc = ccMajor();
  return bf16Kernels() && cc != 9 && C % 64 == 0 && I % 64 == 0;
}

struct Folded { __nv_bfloat16* w; float* cs; float* bs; };
inline Folded folded(const std::string& pre, int C, int I) {
  static LF_TLS std::map<std::string, Folded> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) { CK(cudaFreeAsync(kv.second.w, STREAM)); CK(cudaFreeAsync(kv.second.cs, STREAM)); CK(cudaFreeAsync(kv.second.bs, STREAM)); }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(pre);
  if (it != cache.end()) return it->second;
  Folded f{poolAllocT<__nv_bfloat16>((size_t)2 * I * C), poolAllocT<float>((size_t)2 * I), poolAllocT<float>((size_t)2 * I)};
  foldK<<<(unsigned)((2 * I + 127) / 128), 128, 0, STREAM>>>(Wh(pre + ".transition1"), W(pre + ".inputLayerNormScale"),
                                                               W(pre + ".inputLayerNormOffset"), C, I, f.w, f.cs, f.bs);
  return cache[pre] = f;
}

// gated [rows][I] (OT) = silu(LN(x) W1a) * (LN(x) W1b), x the bf16 pair's rows [rows][C]
template <class OT>
inline void up(const __nv_bfloat16* x, size_t rows, int C, int I, const std::string& pre, OT* gated) {
  const Folded f = folded(pre, C, I);
  float2* st = scratch<float2>("glu80.stats", rows);
  rowStatsK<<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(x, st, (long long)rows, C, 1e-5f);
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(upK<OT>, (size_t)SMEM, "glu80::upK"); attr = true; }
  upK<OT><<<dim3((unsigned)(2 * I / BN), (unsigned)((rows + BM - 1) / BM)), NTHR, SMEM, STREAM>>>(x, f.w, st, f.cs, f.bs, gated,
                                                                                                  (long long)rows, C, I);
}
}  // namespace glu80
