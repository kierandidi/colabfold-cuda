// AF3's EDM sampler around the denoiser, and the PDB the fold writes.
// Transcribed from cpu/af3/diffusion/diffusion-sampler.js.
#pragma once
#include "confidence_output.cuh"
#include "../../cpp/featurise/run_flags.h"   // lf::doubleFlag
#include <cctype>    // (isdigit, std::isfinite, strtod, strlen: diffusionFlag below, which
#include <cmath>     // tests/af3_sampler_validation_test.cpp compiles alone under LF_SAMPLER_OPTIONS_ONLY)
#include <cstdlib>
#include <cstring>
#ifndef LF_SAMPLER_OPTIONS_ONLY
#include <charconv>
#include "matrixjson.cuh"
#include "diffusion.cuh"
#include "../../cpp/af3/src/rigid.cuh"
#include "rigidpolar.cuh"   // rigidAlignPolarK: the same alignment without the float64 per-atom sums and the serial Jacobi (Hopper)
#include "../../cpp/structure.h"   // (chainLabel: the job's chain ids)
#include "frames.cuh"
#include "../../cpp/featurise/constraints.h"   // (LF_BOLTZ2_FORCE, LF_PHYS_GUIDE)
#if LF_BOLTZ2_FORCE || LF_PHYS_GUIDE
#include "forceguide.cuh"   // the guidance step: boltz2's forced contacts, and the inter-chain bonds both models hold
#endif
#include <random>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

struct Normal {                 // seeded Gaussian deviates
  std::mt19937_64 gen; std::normal_distribution<double> dist{0.0, 1.0};
  explicit Normal(uint64_t seed) : gen(seed) {}
  double operator()() { return dist(gen); }
};

inline double noiseSchedule(double t, double sigmaData = 16, double sigmaMin = 0.0004, double sigmaMax = 160,
                            double rho = 7) {
  double lo = std::pow(sigmaMin, 1 / rho), hi = std::pow(sigmaMax, 1 / rho);
  return sigmaData * std::pow(hi + t * (lo - hi), rho);
}

// AF3's sampler, every step on the device: each step centres the real atoms, rotates by a random
// rotation, translates by a unit normal, injects noise and takes the Euler step. The per-atom
// Gaussians (the start and every step's injected noise) are a counter-based hash of (seed, step,
// element) evaluated where they are used - drawing them on the host was 7.5 million deviates and
// ~200 ms a fold at 522 tokens - and the augmentation's twelve per step come from the host's
// seeded stream. Nothing synchronises until the end. The samples run as one batch (NS), each with
// its own seed: sample k of seed s draws from sampleSeed(s, k) = s + k 2^32 - sample 0 is what a
// single-sample run with that seed draws, and no two (seed, sample) pairs of distinct seeds below
// 2^32 share a stream (AF3's seeds are small integers, and five samples of seeds 1 and 2 would
// overlap under s + k).
__device__ __forceinline__ uint64_t mix64(uint64_t z) {        // splitmix64's finaliser
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
// a standard normal from (seed, step, index): Box-Muller on two 32-bit uniforms
__device__ __forceinline__ float gaussian(uint64_t seed, uint32_t step, uint64_t index) {
  uint64_t h = mix64(seed * 0x2545f4914f6cdd1dull ^ mix64(((uint64_t)step << 40) ^ index));
  float u1 = ((uint32_t)h + 1.f) * 2.3283064e-10f, u2 = (uint32_t)(h >> 32) * 2.3283064e-10f;
  return sqrtf(-2.f * logf(u1)) * cospif(2.f * u2);
}
inline uint64_t sampleSeed(uint64_t seed, int k) { return seed + ((uint64_t)k << 32); }
__global__ void initialNoiseK(float* x, size_t n3, const uint64_t* seeds, float scale, size_t total) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) x[i] = scale * gaussian(seeds[i / n3], 0, i % n3);
}
// one block of 1024 a sample (256 left a 1044-token fold's 25k atoms at 85 us a step), a fixed
// reduction order so the centre is the same every run
__global__ void __launch_bounds__(1024) centroidK(const float* x, const float* mask, size_t atoms, float* c) {
  __shared__ float s[4][32];
  const float* xs = x + (size_t)blockIdx.x * atoms * 3;         // one block a sample
  float a[4] = {0, 0, 0, 0};
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x)
    if (mask[i]) { a[0] += xs[i * 3]; a[1] += xs[i * 3 + 1]; a[2] += xs[i * 3 + 2]; a[3] += 1; }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int k = 0; k < 4; ++k) {
    for (int o = 16; o; o >>= 1) a[k] += __shfl_xor_sync(~0u, a[k], o);
    if (lane == 0) s[k][warp] = a[k];
  }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    for (int k = 0; k < 4; ++k) {
      float v = lane < nw ? s[k][lane] : 0.f;
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
      a[k] = v;
    }
    if (lane < 3) c[blockIdx.x * 3 + lane] = (lane == 0 ? a[0] : lane == 1 ? a[1] : a[2]) / (a[3] + 1e-6f);
  }
}
__global__ void __launch_bounds__(1024) centroidAugmentNoiseK(float* __restrict__ x, float* __restrict__ noisy,
                                                              const float* __restrict__ mask, float* __restrict__ c,
                                                              const float* __restrict__ rot, const uint64_t* __restrict__ seeds,
                                                              uint32_t step, float injected, size_t atoms,
                                                              float* __restrict__ noisyKeep = nullptr,
                                                              const float* __restrict__ denoised = nullptr, float scale = 0.f) {
  __shared__ float s[4][32];
  __shared__ float ck[3];
  size_t k = blockIdx.x;
  float* xs = x + k * atoms * 3;
  float* ns = noisy + k * atoms * 3;
  float* nk = noisyKeep ? noisyKeep + k * atoms * 3 : nullptr;
  // (denoised: the step before's Euler update first, x = noisy + scale (noisy - D), eulerK's expression - each thread writes
  // the atoms it reads again below, so no other thread's write is waited on; merge review R06)
  if (denoised) {
    const float* ds = denoised + k * atoms * 3;
    for (size_t i = threadIdx.x; i < atoms * 3; i += blockDim.x) xs[i] = ns[i] + scale * (ns[i] - ds[i]);
    __syncthreads();
  }
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x)
    if (__ldg(mask + i)) { a0 += xs[i * 3]; a1 += xs[i * 3 + 1]; a2 += xs[i * 3 + 2]; a3 += 1; }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(~0u, a0, o);
    a1 += __shfl_xor_sync(~0u, a1, o);
    a2 += __shfl_xor_sync(~0u, a2, o);
    a3 += __shfl_xor_sync(~0u, a3, o);
  }
  if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    float v0 = lane < nw ? s[0][lane] : 0.f;
    float v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f;
    float v3 = lane < nw ? s[3][lane] : 0.f;
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(~0u, v0, o);
      v1 += __shfl_xor_sync(~0u, v1, o);
      v2 += __shfl_xor_sync(~0u, v2, o);
      v3 += __shfl_xor_sync(~0u, v3, o);
    }
    if (lane < 3) {
      float cv = (lane == 0 ? v0 : lane == 1 ? v1 : v2) / (v3 + 1e-6f);
      c[k * 3 + lane] = cv;
      ck[lane] = cv;
    }
  }
  __syncthreads();
  const float* r = rot + k * 12;
  float r0 = __ldg(r), r1 = __ldg(r + 1), r2 = __ldg(r + 2);
  float r3 = __ldg(r + 3), r4 = __ldg(r + 4), r5 = __ldg(r + 5);
  float r6 = __ldg(r + 6), r7 = __ldg(r + 7), r8 = __ldg(r + 8);
  float r9 = __ldg(r + 9), r10 = __ldg(r + 10), r11 = __ldg(r + 11);
  float c0 = ck[0], c1 = ck[1], c2 = ck[2];
  uint64_t seed = __ldg(seeds + k);
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x) {
    bool live = __ldg(mask + i) != 0;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f;
    if (live) {
      float p0 = xs[i * 3] - c0, p1 = xs[i * 3 + 1] - c1, p2 = xs[i * 3 + 2] - c2;
      v0 = p0 * r0 + p1 * r3 + p2 * r6 + r9;
      v1 = p0 * r1 + p1 * r4 + p2 * r7 + r10;
      v2 = p0 * r2 + p1 * r5 + p2 * r8 + r11;
    }
    xs[i * 3]     = v0;
    xs[i * 3 + 1] = v1;
    xs[i * 3 + 2] = v2;
    float nv0 = v0 + injected * gaussian(seed, step, i * 3);
    float nv1 = v1 + injected * gaussian(seed, step, i * 3 + 1);
    float nv2 = v2 + injected * gaussian(seed, step, i * 3 + 2);
    ns[i * 3]     = nv0;
    ns[i * 3 + 1] = nv1;
    ns[i * 3 + 2] = nv2;
    if (nk) { nk[i * 3] = nv0; nk[i * 3 + 1] = nv1; nk[i * 3 + 2] = nv2; }
  }
}
// The same step as two launches, for a sample of many atoms (the kernel above is ONE block a sample: 8,000 atoms' Gaussians on 1,024
// threads): the centroid by that block's reduction (the same sums in the same order: the same bits), then the augmentation and the
// noise an atom a thread over as many blocks as the atoms ask for.
__global__ void __launch_bounds__(1024) centroidStepK(const float* __restrict__ x, const float* __restrict__ mask, float* __restrict__ c, size_t atoms) {
  __shared__ float s[4][32];
  size_t k = blockIdx.x;
  const float* xs = x + k * atoms * 3;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x)
    if (__ldg(mask + i)) { a0 += xs[i * 3]; a1 += xs[i * 3 + 1]; a2 += xs[i * 3 + 2]; a3 += 1; }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(~0u, a0, o);
    a1 += __shfl_xor_sync(~0u, a1, o);
    a2 += __shfl_xor_sync(~0u, a2, o);
    a3 += __shfl_xor_sync(~0u, a3, o);
  }
  if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    float v0 = lane < nw ? s[0][lane] : 0.f;
    float v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f;
    float v3 = lane < nw ? s[3][lane] : 0.f;
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(~0u, v0, o);
      v1 += __shfl_xor_sync(~0u, v1, o);
      v2 += __shfl_xor_sync(~0u, v2, o);
      v3 += __shfl_xor_sync(~0u, v3, o);
    }
    if (lane < 3) {
      float cv = (lane == 0 ? v0 : lane == 1 ? v1 : v2) / (v3 + 1e-6f);
      c[k * 3 + lane] = cv;
    }
  }
}
__global__ void __launch_bounds__(256) augmentNoiseK(float* __restrict__ x, float* __restrict__ noisy, const float* __restrict__ mask,
                                                     const float* __restrict__ c, const float* __restrict__ rot,
                                                     const uint64_t* __restrict__ seeds, uint32_t step, float injected, size_t atoms,
                                                     float* __restrict__ noisyKeep = nullptr) {
  const size_t k = blockIdx.y;
  float* xs = x + k * atoms * 3;
  float* ns = noisy + k * atoms * 3;
  float* nk = noisyKeep ? noisyKeep + k * atoms * 3 : nullptr;
  const float* r = rot + k * 12;
  float r0 = __ldg(r), r1 = __ldg(r + 1), r2 = __ldg(r + 2);
  float r3 = __ldg(r + 3), r4 = __ldg(r + 4), r5 = __ldg(r + 5);
  float r6 = __ldg(r + 6), r7 = __ldg(r + 7), r8 = __ldg(r + 8);
  float r9 = __ldg(r + 9), r10 = __ldg(r + 10), r11 = __ldg(r + 11);
  float c0 = __ldg(c + k * 3), c1 = __ldg(c + k * 3 + 1), c2 = __ldg(c + k * 3 + 2);
  uint64_t seed = __ldg(seeds + k);
  {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= atoms) return;
    bool live = __ldg(mask + i) != 0;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f;
    if (live) {
      float p0 = xs[i * 3] - c0, p1 = xs[i * 3 + 1] - c1, p2 = xs[i * 3 + 2] - c2;
      v0 = p0 * r0 + p1 * r3 + p2 * r6 + r9;
      v1 = p0 * r1 + p1 * r4 + p2 * r7 + r10;
      v2 = p0 * r2 + p1 * r5 + p2 * r8 + r11;
    }
    xs[i * 3]     = v0;
    xs[i * 3 + 1] = v1;
    xs[i * 3 + 2] = v2;
    float nv0 = v0 + injected * gaussian(seed, step, i * 3);
    float nv1 = v1 + injected * gaussian(seed, step, i * 3 + 1);
    float nv2 = v2 + injected * gaussian(seed, step, i * 3 + 2);
    ns[i * 3]     = nv0;
    ns[i * 3 + 1] = nv1;
    ns[i * 3 + 2] = nv2;
    if (nk) { nk[i * 3] = nv0; nk[i * 3 + 1] = nv1; nk[i * 3 + 2] = nv2; }
  }
}
inline void centroidAugmentNoise(float* x, float* noisy, const float* mask, float* c, const float* rot, const uint64_t* seeds,
                                 int ns, uint32_t step, float injected, size_t atoms, float* noisyKeep = nullptr) {
  // (a GH200, the diffusion's 200 steps: 211.6 -> 210.7 ms at 256 tokens / ~2,000 atoms, 285.4 -> 281.5 at 512, 439.5 -> 431.7 at
  // 1,024 / ~8,000 atoms; the structures the same to the bit)
  if (atoms >= 1536) {
    centroidStepK<<<ns, 1024, 0, STREAM>>>(x, mask, c, atoms);
    augmentNoiseK<<<dim3((unsigned)((atoms + 255) / 256), ns), 256, 0, STREAM>>>(x, noisy, mask, c, rot, seeds, step, injected, atoms, noisyKeep);
  } else centroidAugmentNoiseK<<<ns, 1024, 0, STREAM>>>(x, noisy, mask, c, rot, seeds, step, injected, atoms, noisyKeep);
}
__global__ void eulerK(float* x, const float* noisy, const float* denoised, float scale, size_t n3) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n3) x[i] = noisy[i] + scale * (noisy[i] - denoised[i]);
}
struct StepScalar { float injected; float coef; };
// Fused Euler update + next-step centroid (identical summation order to centroidStepK: bit-exact, OPUS 3da1d31).
// With WITH_COND, the last block increments dStepIdx and updates the CUDA conditional while handle.
template <bool WITH_COND>
__global__ void __launch_bounds__(1024)
eulerCentroidStepK(float* __restrict__ x, const float* __restrict__ noisy, const float* __restrict__ denoised,
                   const float* __restrict__ mask, float* __restrict__ c, const StepScalar* __restrict__ stepTab,
                   int* __restrict__ dStepIdx, int* __restrict__ dDone, int steps, size_t atoms, float fixedCoef,
#if CUDART_VERSION >= 12040
                   cudaGraphConditionalHandle condH
#else
                   unsigned long long condH
#endif
) {
  __shared__ float s[4][32];
  const int sIdx = WITH_COND ? *dStepIdx : 0;
  const float scale = WITH_COND ? stepTab[sIdx].coef : fixedCoef;
  const size_t k = blockIdx.x;
  float* xs = x + k * atoms * 3;
  const float* ns = noisy + k * atoms * 3;
  const float* ds = denoised + k * atoms * 3;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x) {
    const float n0 = ns[i * 3], n1 = ns[i * 3 + 1], n2 = ns[i * 3 + 2];
    const float x0 = n0 + scale * (n0 - ds[i * 3]);
    const float x1 = n1 + scale * (n1 - ds[i * 3 + 1]);
    const float x2 = n2 + scale * (n2 - ds[i * 3 + 2]);
    xs[i * 3] = x0; xs[i * 3 + 1] = x1; xs[i * 3 + 2] = x2;
    if (__ldg(mask + i)) { a0 += x0; a1 += x1; a2 += x2; a3 += 1.f; }
  }
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(~0u, a0, o);
    a1 += __shfl_xor_sync(~0u, a1, o);
    a2 += __shfl_xor_sync(~0u, a2, o);
    a3 += __shfl_xor_sync(~0u, a3, o);
  }
  if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
  __syncthreads();
  if (warp == 0) {
    int nw = blockDim.x >> 5;
    float v0 = lane < nw ? s[0][lane] : 0.f;
    float v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f;
    float v3 = lane < nw ? s[3][lane] : 0.f;
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(~0u, v0, o);
      v1 += __shfl_xor_sync(~0u, v1, o);
      v2 += __shfl_xor_sync(~0u, v2, o);
      v3 += __shfl_xor_sync(~0u, v3, o);
    }
    if (lane < 3) c[k * 3 + lane] = (lane == 0 ? v0 : lane == 1 ? v1 : v2) / (v3 + 1e-6f);
  }
  if constexpr (WITH_COND) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      if (atomicAdd(dDone, 1) == (int)gridDim.x - 1) {
        *dDone = 0;
        const int next = sIdx + 1;
        *dStepIdx = next;
#if CUDART_VERSION >= 12040
        cudaGraphSetConditional(condH, next < steps ? 1u : 0u);
#endif
      }
    }
  }
}
// Multi-CTA-per-sample PDL kernel fusing maskLnProject3K + convertK + denoiseOutK + eulerCentroidStepK (AF3_DIFF_BND=1):
// 128 dense atom slots/CTA, 256 threads (8 warps):
//   - Pre-PDL: loads step-invariant lnScale/lnOffset/Wp + compacts active (q2tMask!=0) slots in SMEM (~42/128 active).
//   - Post-PDL: 8 warps process ONLY active slots (~5 iters/warp, 128B coalesced float4 loads of act) -> sU[128][3],
//     then warps 0..3 execute Euler update + centroid at 1 thread/slot (0 loops), followed by warp-parallel __ldcg reduction.
template <bool BRIDGE = false>
__global__ void __launch_bounds__(256, 4)
eulerMaskLnStepK(float* __restrict__ x, const float* __restrict__ noisy,
                 const float* __restrict__ act, const float* __restrict__ qMask,
                 const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const float* __restrict__ Wp,
                 const int* __restrict__ q2tIdx, const float* __restrict__ q2tMask,
                 const float* __restrict__ predMask, const float* __restrict__ cMask,
                 float* __restrict__ c, float4* __restrict__ partial,
                 const float* __restrict__ noiseParams, const StepScalar* __restrict__ stepTab,
                 int* __restrict__ dStepIdx, int* __restrict__ dDone, int* __restrict__ dDoneSample,
                 int steps, size_t atoms, size_t q1,
#if CUDART_VERSION >= 12040
                 cudaGraphConditionalHandle condH
#else
                 unsigned long long condH
#endif
) {
  __shared__ uint8_t sActSlot[128];
  __shared__ int sActQi[128];
  __shared__ float sU[128][3];
  __shared__ int sWarpCnt[4];
  __shared__ int sNAct;
  __shared__ float sRed[4][4];
  __shared__ int sIsLast;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int c0 = lane * 4;
  const float sc0 = __ldg(lnScale + c0),     sc1 = __ldg(lnScale + c0 + 1),
              sc2 = __ldg(lnScale + c0 + 2), sc3 = __ldg(lnScale + c0 + 3);
  const float of0 = lnOffset ? __ldg(lnOffset + c0)     : 0.f,
              of1 = lnOffset ? __ldg(lnOffset + c0 + 1) : 0.f,
              of2 = lnOffset ? __ldg(lnOffset + c0 + 2) : 0.f,
              of3 = lnOffset ? __ldg(lnOffset + c0 + 3) : 0.f;
  float wp0[4], wp1[4], wp2[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int ch = c0 + j;
    wp0[j] = __ldg(Wp + ch * 3);
    wp1[j] = __ldg(Wp + ch * 3 + 1);
    wp2[j] = __ldg(Wp + ch * 3 + 2);
  }
  const int sIdx = BRIDGE ? dStepIdx[2] : *dStepIdx;
  const float scale = stepTab[sIdx].coef;
  float skip, outS, inS;
  scalings(noiseParams, skip, outS, inS);
  (void)inS;
  const unsigned b = blockIdx.x, k = blockIdx.y;
  const size_t aBeg = (size_t)b * 128;
  const int nSlots = aBeg < atoms ? (int)(aBeg + 128 <= atoms ? 128 : (atoms - aBeg)) : 0;

  // Compact active (q2tMask != 0) slots among this CTA's 128 dense slots BEFORE PDL_WAIT() (step-invariant!).
  bool actSlot = false;
  int myQi = 0;
  unsigned bm = 0u;
  if (warp < 4) {
    sU[tid][0] = 0.f; sU[tid][1] = 0.f; sU[tid][2] = 0.f;
    if (tid < nSlots) {
      const size_t idxSlot = aBeg + (size_t)tid;
      if (__ldg(q2tMask + idxSlot) != 0.f) {
        actSlot = true;
        myQi = __ldg(q2tIdx + idxSlot);
      }
    }
    bm = __ballot_sync(0xffffffffu, actSlot);
    if (lane == 0) sWarpCnt[warp] = __popc(bm);
  }
  __syncthreads();
  if (warp < 4 && actSlot) {
    int base = 0;
#pragma unroll
    for (int pw = 0; pw < 4; ++pw) if (pw < warp) base += sWarpCnt[pw];
    const int pos = base + __popc(bm & ((1u << lane) - 1u));
    sActSlot[pos] = (uint8_t)tid;
    sActQi[pos] = myQi;
  }
  if (tid == 0) sNAct = sWarpCnt[0] + sWarpCnt[1] + sWarpCnt[2] + sWarpCnt[3];
  __syncthreads();

  float* xs = x + (size_t)k * atoms * 3;
  const float* nsPtr = noisy + (size_t)k * atoms * 3;
  const float* actS = act + (size_t)k * q1 * 128;

  PDL_WAIT();

  const int nAct = sNAct;
  for (int a = warp; a < nAct; a += 8) {
    const int qi = sActQi[a];
    const float qm = __ldg(qMask + qi);
    float4 xv = __ldg(reinterpret_cast<const float4*>(actS + (size_t)qi * 128) + lane);
    xv.x *= qm; xv.y *= qm; xv.z *= qm; xv.w *= qm;
    float s = (xv.x + xv.y) + (xv.z + xv.w);
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s * (1.f / 128.f);
    const float d0 = xv.x - mean, d1 = xv.y - mean, d2 = xv.z - mean, d3 = xv.w - mean;
    float v = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const float inv = rsqrtf(v * (1.f / 128.f) + 1e-5f);
    const float l0 = fmaf(d0 * inv, sc0, of0);
    const float l1 = fmaf(d1 * inv, sc1, of1);
    const float l2 = fmaf(d2 * inv, sc2, of2);
    const float l3 = fmaf(d3 * inv, sc3, of3);
    float u0 = fmaf(l0, wp0[0], fmaf(l1, wp0[1], fmaf(l2, wp0[2], l3 * wp0[3])));
    float u1 = fmaf(l0, wp1[0], fmaf(l1, wp1[1], fmaf(l2, wp1[2], l3 * wp1[3])));
    float u2 = fmaf(l0, wp2[0], fmaf(l1, wp2[1], fmaf(l2, wp2[2], l3 * wp2[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      u0 += __shfl_xor_sync(0xffffffffu, u0, o);
      u1 += __shfl_xor_sync(0xffffffffu, u1, o);
      u2 += __shfl_xor_sync(0xffffffffu, u2, o);
    }
    if (lane == 0) {
      const int sl = (int)sActSlot[a];
      sU[sl][0] = u0; sU[sl][1] = u1; sU[sl][2] = u2;
    }
  }
  __syncthreads();

  if (warp < 4) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    if (tid < nSlots) {
      const size_t i = aBeg + (size_t)tid;
      const float u0 = sU[tid][0], u1 = sU[tid][1], u2 = sU[tid][2];
      const float am = __ldg(predMask + i);
      const float n0 = __ldg(nsPtr + i * 3), n1 = __ldg(nsPtr + i * 3 + 1), n2 = __ldg(nsPtr + i * 3 + 2);
      const float d0 = (skip * n0 + outS * u0) * am;
      const float d1 = (skip * n1 + outS * u1) * am;
      const float d2 = (skip * n2 + outS * u2) * am;
      const float x0 = n0 + scale * (n0 - d0);
      const float x1 = n1 + scale * (n1 - d1);
      const float x2 = n2 + scale * (n2 - d2);
      xs[i * 3] = x0; xs[i * 3 + 1] = x1; xs[i * 3 + 2] = x2;
      if (__ldg(cMask + i) != 0.f) { a0 = x0; a1 = x1; a2 = x2; a3 = 1.f; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      a0 += __shfl_xor_sync(0xffffffffu, a0, o);
      a1 += __shfl_xor_sync(0xffffffffu, a1, o);
      a2 += __shfl_xor_sync(0xffffffffu, a2, o);
      a3 += __shfl_xor_sync(0xffffffffu, a3, o);
    }
    if (lane == 0) { sRed[warp][0] = a0; sRed[warp][1] = a1; sRed[warp][2] = a2; sRed[warp][3] = a3; }
  }
  __syncthreads();
  if (tid == 0) {
    const float p0 = sRed[0][0] + sRed[1][0] + sRed[2][0] + sRed[3][0];
    const float p1 = sRed[0][1] + sRed[1][1] + sRed[2][1] + sRed[3][1];
    const float p2 = sRed[0][2] + sRed[1][2] + sRed[2][2] + sRed[3][2];
    const float p3 = sRed[0][3] + sRed[1][3] + sRed[2][3] + sRed[3][3];
    partial[(size_t)k * gridDim.x + b] = make_float4(p0, p1, p2, p3);
    if constexpr (BRIDGE) {
      if (b == 0 && k == 0) {
        const int next = sIdx + 1;
        dStepIdx[0] = next;
        dStepIdx[3] = 1;
#if CUDART_VERSION >= 12040
        cudaGraphSetConditional(condH, next < steps ? 1u : 0u);
#endif
      }
    } else {
      __threadfence();
      sIsLast = (atomicAdd(dDoneSample + k, 1) == (int)gridDim.x - 1) ? 1 : 0;
    }
  }
  if constexpr (!BRIDGE) {
    __syncthreads();
    if (sIsLast && warp == 0) {
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      for (unsigned j = (unsigned)lane; j < gridDim.x; j += 32u) {
        const float4 pv = __ldcg(partial + (size_t)k * gridDim.x + j);
        s0 += pv.x; s1 += pv.y; s2 += pv.z; s3 += pv.w;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        s2 += __shfl_xor_sync(0xffffffffu, s2, o);
        s3 += __shfl_xor_sync(0xffffffffu, s3, o);
      }
      if (lane == 0) {
        dDoneSample[k] = 0;
        const float invC = 1.f / (s3 + 1e-6f);
        c[k * 3] = s0 * invC; c[k * 3 + 1] = s1 * invC; c[k * 3 + 2] = s2 * invC;
        if (atomicAdd(dDone, 1) == (int)gridDim.y - 1) {
          *dDone = 0;
          const int next = sIdx + 1;
          *dStepIdx = next;
#if CUDART_VERSION >= 12040
          cudaGraphSetConditional(condH, next < steps ? 1u : 0u);
#endif
        }
      }
    }
  }
}

// Single-CTA-per-sample fused convertK + denoiseOutK + eulerCentroidStepK (AF3_STEP_FUSE=1):
// replaces 3 serial kernels (convertK + denoiseOutK + eulerCentroidStepK) with ns CTAs x 1024 threads,
// eliminating dec.out & dn.out round-trips while keeping exact bit-identical centroid reduction order.
__global__ void __launch_bounds__(1024)
eulerConvertDenoiseStepK(float* __restrict__ x, const float* __restrict__ noisy,
                         const float* __restrict__ decUpd, const int* __restrict__ q2tIdx, const float* __restrict__ q2tMask,
                         const float* __restrict__ predMask, const float* __restrict__ cMask,
                         float* __restrict__ c,
                         const float* __restrict__ noiseParams, const StepScalar* __restrict__ stepTab,
                         int* __restrict__ dStepIdx, int* __restrict__ dDone,
                         int steps, size_t atoms, size_t q1,
#if CUDART_VERSION >= 12040
                         cudaGraphConditionalHandle condH
#else
                         unsigned long long condH
#endif
) {
  __shared__ float s[4][32];
  const int sIdx = *dStepIdx;
  const float scale = stepTab[sIdx].coef;
  float skip, outS, inS;
  scalings(noiseParams, skip, outS, inS);
  (void)inS;
  const size_t k = blockIdx.x;
  float* xs = x + k * atoms * 3;
  const float* nsPtr = noisy + k * atoms * 3;
  const float* updBase = decUpd + k * q1 * 3;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (size_t i = threadIdx.x; i < atoms; i += blockDim.x) {
    float u0 = 0.f, u1 = 0.f, u2 = 0.f;
    if (__ldg(q2tMask + i) != 0.f) {
      const size_t qi = (size_t)__ldg(q2tIdx + i) * 3;
      u0 = __ldg(updBase + qi);
      u1 = __ldg(updBase + qi + 1);
      u2 = __ldg(updBase + qi + 2);
    }
    const float am = __ldg(predMask + i);
    const float n0 = __ldg(nsPtr + i * 3), n1 = __ldg(nsPtr + i * 3 + 1), n2 = __ldg(nsPtr + i * 3 + 2);
    const float d0 = (skip * n0 + outS * u0) * am;
    const float d1 = (skip * n1 + outS * u1) * am;
    const float d2 = (skip * n2 + outS * u2) * am;
    const float x0 = n0 + scale * (n0 - d0);
    const float x1 = n1 + scale * (n1 - d1);
    const float x2 = n2 + scale * (n2 - d2);
    xs[i * 3] = x0; xs[i * 3 + 1] = x1; xs[i * 3 + 2] = x2;
    if (__ldg(cMask + i)) { a0 += x0; a1 += x1; a2 += x2; a3 += 1.f; }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) {
    a0 += __shfl_xor_sync(~0u, a0, o);
    a1 += __shfl_xor_sync(~0u, a1, o);
    a2 += __shfl_xor_sync(~0u, a2, o);
    a3 += __shfl_xor_sync(~0u, a3, o);
  }
  if (lane == 0) { s[0][warp] = a0; s[1][warp] = a1; s[2][warp] = a2; s[3][warp] = a3; }
  __syncthreads();
  if (warp == 0) {
    const int nw = blockDim.x >> 5;
    float v0 = lane < nw ? s[0][lane] : 0.f;
    float v1 = lane < nw ? s[1][lane] : 0.f;
    float v2 = lane < nw ? s[2][lane] : 0.f;
    float v3 = lane < nw ? s[3][lane] : 0.f;
    for (int o = 16; o; o >>= 1) {
      v0 += __shfl_xor_sync(~0u, v0, o);
      v1 += __shfl_xor_sync(~0u, v1, o);
      v2 += __shfl_xor_sync(~0u, v2, o);
      v3 += __shfl_xor_sync(~0u, v3, o);
    }
    if (lane < 3) c[k * 3 + lane] = (lane == 0 ? v0 : lane == 1 ? v1 : v2) / (v3 + 1e-6f);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (atomicAdd(dDone, 1) == (int)gridDim.x - 1) {
      *dDone = 0;
      const int next = sIdx + 1;
      *dStepIdx = next;
#if CUDART_VERSION >= 12040
      cudaGraphSetConditional(condH, next < steps ? 1u : 0u);
#endif
    }
  }
}
// Fused augmentNoiseK + stepPreCopyK (+ optional scalePositionsK) reading the current step index from device memory.
__global__ void __launch_bounds__(256)
augmentAndPreCopyStepK(const float* __restrict__ x, float* __restrict__ noisy, const float* __restrict__ mask,
                       const float* __restrict__ c, const float* __restrict__ rotBase,
                       const uint64_t* __restrict__ seeds, const StepScalar* __restrict__ stepTab,
                       int* __restrict__ dStepIdx, int ns, size_t atoms,
                       unsigned augPerSample, unsigned augBlocks,
                       float* __restrict__ dstNoise, const float* __restrict__ srcLevels,
                       float4* __restrict__ dstSingle, const float4* __restrict__ preSingleBase, size_t nSingle4,
                       float4* __restrict__ dstSnProj, const float4* __restrict__ preSnProjBase, size_t nSnProj4,
                       unsigned long long stepOffN, unsigned long long stepOffR,
                       float* __restrict__ scaled = nullptr, const float* __restrict__ predMask = nullptr,
                       const float4* __restrict__ partial = nullptr, unsigned ctasPerSample = 0, int preSlot = -1) {
  PDL_WAIT();   // (in a body of several steps this kernel follows the step before's last kernel, which writes the step index)
  const int s = dStepIdx[0];
  if (partial && blockIdx.x == 0 && threadIdx.x == 0) dStepIdx[2] = s;
  PDL_TRIGGER();
  if (blockIdx.x >= augBlocks) {
    const size_t t = (size_t)(blockIdx.x - augBlocks) * blockDim.x + threadIdx.x;
    if (t == 0 && srcLevels) *dstNoise = srcLevels[s];
    // (preSlot >= 0: the conditioning products are a window the body refilled - this step's slot in it, not its level)
    if (t == 0) { const unsigned long long g = preSlot >= 0 ? preSlot : s; LF_DT_OFF[0] = g * stepOffN; LF_DT_OFF[1] = g * stepOffR; }
    if (t < nSingle4) dstSingle[t] = preSingleBase[(size_t)s * nSingle4 + t];
    if (t < nSnProj4) dstSnProj[t] = preSnProjBase[(size_t)s * nSnProj4 + t];
    return;
  }
  const size_t k = blockIdx.x / augPerSample;
  const size_t i = (size_t)(blockIdx.x - k * augPerSample) * blockDim.x + threadIdx.x;
  __shared__ float sC[3];
  if (partial && dStepIdx[3]) {
    if (threadIdx.x < 32) {
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      for (unsigned j = threadIdx.x; j < ctasPerSample; j += 32u) {
        const float4 pv = __ldg(partial + (size_t)k * ctasPerSample + j);
        s0 += pv.x; s1 += pv.y; s2 += pv.z; s3 += pv.w;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        s2 += __shfl_xor_sync(0xffffffffu, s2, o);
        s3 += __shfl_xor_sync(0xffffffffu, s3, o);
      }
      if (threadIdx.x == 0) {
        const float invC = 1.f / (s3 + 1e-6f);
        sC[0] = s0 * invC; sC[1] = s1 * invC; sC[2] = s2 * invC;
      }
    }
  } else if (threadIdx.x == 0) {
    sC[0] = __ldg(c + k * 3); sC[1] = __ldg(c + k * 3 + 1); sC[2] = __ldg(c + k * 3 + 2);
  }
  __syncthreads();
  if (i >= atoms) return;
  const float* xs = x + k * atoms * 3;
  float* nsPtr = noisy + k * atoms * 3;
  const float* r = rotBase + ((size_t)s * ns + k) * 12;
  const float r0 = __ldg(r), r1 = __ldg(r + 1), r2 = __ldg(r + 2);
  const float r3 = __ldg(r + 3), r4 = __ldg(r + 4), r5 = __ldg(r + 5);
  const float r6 = __ldg(r + 6), r7 = __ldg(r + 7), r8 = __ldg(r + 8);
  const float r9 = __ldg(r + 9), r10 = __ldg(r + 10), r11 = __ldg(r + 11);
  const float c0 = sC[0], c1 = sC[1], c2 = sC[2];
  const uint64_t seed = __ldg(seeds + k);
  const float injected = stepTab[s].injected;
  const uint32_t step = (uint32_t)(s + 1);
  const bool live = __ldg(mask + i) != 0;
  float v0 = 0.f, v1 = 0.f, v2 = 0.f;
  if (live) {
    const float p0 = xs[i * 3] - c0, p1 = xs[i * 3 + 1] - c1, p2 = xs[i * 3 + 2] - c2;
    v0 = p0 * r0 + p1 * r3 + p2 * r6 + r9;
    v1 = p0 * r1 + p1 * r4 + p2 * r7 + r10;
    v2 = p0 * r2 + p1 * r5 + p2 * r8 + r11;
  }
  const float n0 = v0 + injected * gaussian(seed, step, i * 3);
  const float n1 = v1 + injected * gaussian(seed, step, i * 3 + 1);
  const float n2 = v2 + injected * gaussian(seed, step, i * 3 + 2);
  nsPtr[i * 3]     = n0;
  nsPtr[i * 3 + 1] = n1;
  nsPtr[i * 3 + 2] = n2;
  if (scaled) {
    const float sv = srcLevels[s], inS = rsqrtf(sv * sv + 256.f);
    const float am = __ldg(predMask + i);
    float* scPtr = scaled + k * atoms * 3;
    scPtr[i * 3]     = n0 * am * inS;
    scPtr[i * 3 + 1] = n1 * am * inS;
    scPtr[i * 3 + 2] = n2 * am * inS;
  }
}
// the multistep update: the previous prediction moved into this step's frame (the rotation and shift augmentNoiseK
// gave x, about x's centroid), extrapolated with this one, x' = noisy + scale (noisy - D) for
// D = (1 + w) d - w previous; then this prediction kept as the next step's previous
__global__ void multistepK(float* x, const float* noisy, const float* denoised, float* previous, const float* mask,
                           const float* c, const float* rot, float scale, float w, size_t atoms, size_t total) {
  size_t a = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= total) return;
  size_t k = a / atoms; const float* r = rot + k * 12; const float* ck = c + k * 3;
  float p[3] = {previous[a * 3] - ck[0], previous[a * 3 + 1] - ck[1], previous[a * 3 + 2] - ck[2]};
  bool live = mask[a % atoms] != 0;
  for (int d = 0; d < 3; ++d) {
    float moved = live ? p[0] * r[d] + p[1] * r[3 + d] + p[2] * r[6 + d] + r[9 + d] : 0.f;
    float now = denoised[a * 3 + d], blend = (1 + w) * now - w * moved;
    x[a * 3 + d] = noisy[a * 3 + d] + scale * (noisy[a * 3 + d] - blend);
    previous[a * 3 + d] = now;
  }
}
// --sigma-max=X: where the diffusion schedule starts, in sigma_data units (AF3's own is 160); 0 is the model's
// own. A probe's knob - the page's short schedule that used it is gone (docs/AF3.md, "The default sampler").
inline LF_TLS double SAMPLER_SIGMA_MAX = 0;
// what a sampler step's prediction is handed to (FrameStreamer, below): the denoised positions on the device
// and the step, called on the host between steps - it must not wait on the GPU
inline std::function<void(const float*, int, int)> FRAME_HOOK;
// x' = noisy + dt g1 (g1 = (noisy - D1) / tHat, kept), and the second call's input is x'
__global__ void chaiEulerK(float* x, float* g1, const float* noisy, const float* d1, float tHat, float dt, size_t n3) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n3) return;
  float g = (noisy[i] - d1[i]) / tHat;
  g1[i] = g; x[i] = noisy[i] + dt * g;
}
// x += dt ((x - D2) / level + g1) / 2 - the averaged correction ADDED to the Euler-updated point
__global__ void chaiCorrectK(float* x, const float* d2, const float* g1, float level, float dt, size_t n3) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n3) x[i] += dt * ((x[i] - d2[i]) / level + g1[i]) * 0.5f;
}
// the exponential Heun step (chai-1's --chai-second-order on its default update): x' = noisy + (r - 1) (noisy - D1) - a point
// at the step's own level, where the second call evaluates it (S 1, as chai-lab's first stage is plain Euler) - D1 kept, and
// after the second call x = noisy + c (noisy - (D1 + D2) / 2), c = r^S - 1: with D2 = D1 the one-call exponential step
__global__ void expHeun1K(float* x, float* keep, const float* noisy, const float* d1, float c, size_t n3) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n3) return;
  keep[i] = d1[i]; x[i] = noisy[i] + c * (noisy[i] - d1[i]);
}
__global__ void expHeun2K(float* x, const float* noisy, const float* d1, const float* d2, float c, size_t n3) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n3) x[i] = noisy[i] + c * (noisy[i] - 0.5f * (d1[i] + d2[i]));
}
// chai-1's sampler (af3-any-model diffusion_head.py, chai1.py's): its schedule (sigma_max 80, rho 7, sigma_min 4e-4)
// at the N MIDPOINTS t = (2k + 1) / 2N; per transition the augmentation, churn min(80 / N, sqrt 2 - 1) only
// where 4e-4 <= sigma_prev <= 80 (the scaled sigma against chai's raw thresholds - the weights were sampled so),
// noise 1.003 sqrt(max(1e-6, tHat^2 - sigma_prev^2)), and its second-order step:
//   x' = noisy + dt g1;  x = x' + dt ((x' - D(x', sigma)) / sigma + g1) / 2      (dt = sigma - tHat)
// (two denoiser calls a step, both on one input buffer so one captured graph serves them), the correction
// ADDED to the Euler point rather than replacing it - so the walk overshoots, as AF3's step scale 1.5 does.
// 🔴 BY DEFAULT IT IS ONE CALL A STEP: taking the second call's denoised structure as the first's,
// D(x', sigma) = D(noisy, tHat), makes its slope EXACTLY g1 (x' - D is (noisy - D) sigma / tHat), so the step is
// x = noisy + 2 dt g1. Same seed, same steps, the two land 0.02-0.07 A apart at 200 steps (6MRR, 5CAJ) with
// the same bond geometry on protein, glycerol, ATP, a phosphoserine and DNA - for half the diffusion
// (5CAJ, 5 x 200: 1805 -> 917 ms) - and at equal calls one-call 50 beats two-call 25 (backbone bonds 0.042
// against 0.054 A). --chai-second-order is chai-lab's sampler as written.
inline LF_TLS bool CHAI_SECOND_ORDER = false;
// 🔴 AND ITS DEFAULT STEP IS THE EXPONENTIAL ONE (2026-10-17): x' = r^S noisy + (1 - r^S) D, r = sigma / tHat, S = 2 - its
// one-call step above is Euler at that scale (x = noisy + 2 dt g1) - on its own schedule. Measured with the AF3 lineage's
// decision run (seven systems x two seeds of bonds, six crystal targets x three seeds) at the page's 25 steps: mainchain
// 0.063 -> 0.034 A, peptide 0.052 -> 0.019, side chain 0.075 -> 0.052, nucleic 0.075 -> 0.048, ligand mean 0.092 -> 0.058
// (1/6 torn -> 0/6) - its own 200 steps' bonds - crystals level (1.294 -> 1.285 A), clashes as before. The geometric
// schedule bought the same bonds and one to three more clashes a fold (docs/AF3.md, "chai-1's sampler").
//   --update=euler         its own step (the sampler before), --step-scale= another S
//   --schedule=geometric   its endpoints (80, 4e-4) at the same midpoints, evenly spaced in log sigma
//   --no-churn             its churn off
//   --chai-second-order    two calls a step: on the exponential update the exponential Heun step (expHeun1K/2K), with
//                          --update=euler chai-lab's sampler as written
inline std::vector<float> sampleChai(int steps, const std::vector<uint64_t>& seeds, const std::vector<float>& mask,
                                     const std::function<const float*(const float*, float, const float*)>& denoiseFn,
                                     const std::function<void(const std::vector<float>&)>& onLevels,
                                     bool geometric = false, bool exponential = true, bool churnOn = true,
                                     double stepScale = 0) {
  int ns = (int)seeds.size(), N = steps;
  size_t atoms = mask.size(), n3 = atoms * 3, all3 = n3 * ns;
  std::vector<double> levels(N);
  for (int k = 0; k < N; ++k) {
    const double t = (2.0 * k + 1) / (2.0 * N);
    levels[k] = geometric ? 16 * std::exp(std::log(80.0) + t * (std::log(0.0004) - std::log(80.0)))
                          : noiseSchedule(t, 16, 0.0004, 80, 7);
  }
  const double churn = churnOn ? std::min(80.0 / N, std::sqrt(2.0) - 1.0) : 0.0;
  const double S = stepScale > 0 ? stepScale : 2.0;
  int T = N - 1;                       // transitions
  std::vector<float> rot((size_t)std::max(T, 1) * ns * 12), at;     // [tHat, sigma] a transition
  for (int k = 0; k < ns; ++k) {
    Normal normal(seeds[k]);
    for (int s = 0; s < T; ++s) {
      double v0[3] = {normal(), normal(), normal()}, v1[3] = {normal(), normal(), normal()};
      auto norm = [](const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
      double e0[3], e1[3], e2[3], s0 = 1 / std::max(1e-10, norm(v0));
      for (int d = 0; d < 3; ++d) e0[d] = v0[d] * s0;
      double dot = v1[0] * e0[0] + v1[1] * e0[1] + v1[2] * e0[2], w[3];
      for (int d = 0; d < 3; ++d) w[d] = v1[d] - e0[d] * dot;
      double s1 = 1 / std::max(1e-10, norm(w));
      for (int d = 0; d < 3; ++d) e1[d] = w[d] * s1;
      e2[0] = e0[1] * e1[2] - e0[2] * e1[1]; e2[1] = e0[2] * e1[0] - e0[0] * e1[2]; e2[2] = e0[0] * e1[1] - e0[1] * e1[0];
      float* r = &rot[((size_t)s * ns + k) * 12];
      for (int d = 0; d < 3; ++d) { r[d] = (float)e0[d]; r[3 + d] = (float)e1[d]; r[6 + d] = (float)e2[d]; }
      for (int d = 0; d < 3; ++d) r[9 + d] = (float)normal();
    }
  }
  std::vector<double> tHats(T);
  for (int s = 0; s < T; ++s) {
    double prev = levels[s];
    tHats[s] = prev * (1 + (prev >= 4e-4 && prev <= 80 ? churn : 0));
    at.push_back((float)tHats[s]); at.push_back((float)levels[s + 1]);
  }
  if (onLevels) onLevels(at);
  float* dX = scratch<float>("sample.x", all3);
  uint64_t* dSeeds = scratch<uint64_t>("sample.seeds", ns);
  CK(cudaMemcpyAsync(dSeeds, seeds.data(), ns * 8, cudaMemcpyHostToDevice, STREAM));
  initialNoiseK<<<blocks(all3), 256, 0, STREAM>>>(dX, n3, dSeeds, (float)levels[0], all3);
  float* dRot = scratch<float>("sample.rot", rot.size());
  CK(cudaMemcpyAsync(dRot, rot.data(), rot.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dMask = scratch<float>("sample.mask", atoms);
  CK(cudaMemcpyAsync(dMask, mask.data(), atoms * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dIn = scratch<float>("sample.noisy", all3); float* dC = scratch<float>("sample.centroid", 3 * ns);
  float* dG = scratch<float>("sample.grad", all3); float* dNoisy = scratch<float>("sample.noisyKeep", all3);
  float* dLevels = scratch<float>("sample.levels", at.size());
  CK(cudaMemcpyAsync(dLevels, at.data(), at.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  for (int s = 1; s <= T; ++s) {
    double prev = levels[s - 1], level = levels[s], tHat = tHats[s - 1], dt = level - tHat;
    double injected = 1.003 * std::sqrt(std::max(1e-6, tHat * tHat - prev * prev));
    centroidAugmentNoise(dX, dIn, dMask, dC, dRot + (size_t)(s - 1) * ns * 12, dSeeds, ns, (uint32_t)s, (float)injected, atoms, dNoisy);
    const float* d1 = denoiseFn(dIn, (float)tHat, dLevels + 2 * (s - 1));
    if (s == 1 && STAGES) { CK(cudaStreamSynchronize(STREAM)); STAGE_MS.clear(); }
    if (FRAME_HOOK) FRAME_HOOK(d1, s, T);
    if (!CHAI_SECOND_ORDER) {                    // one call: the correction's D taken as this step's (see above)
      if (exponential) eulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, d1, (float)(std::pow(level / tHat, S) - 1), all3);
      else chaiEulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dG, dNoisy, d1, (float)tHat, (float)(S * dt), all3);
      continue;
    }
    if (exponential) {                         // the exponential Heun step (dG keeps D1 across the second call)
      const float c = (float)(std::pow(level / tHat, S) - 1);
      expHeun1K<<<blocks(all3), 256, 0, STREAM>>>(dX, dG, dNoisy, d1, (float)(level / tHat - 1), all3);
      CK(cudaMemcpyAsync(dIn, dX, all3 * 4, cudaMemcpyDeviceToDevice, STREAM));
      const float* d2 = denoiseFn(dIn, (float)level, dLevels + 2 * (s - 1) + 1);
      expHeun2K<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, dG, d2, c, all3);
      continue;
    }
    chaiEulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dG, dNoisy, d1, (float)tHat, (float)dt, all3);
    CK(cudaMemcpyAsync(dIn, dX, all3 * 4, cudaMemcpyDeviceToDevice, STREAM));
    const float* d2 = denoiseFn(dIn, (float)level, dLevels + 2 * (s - 1) + 1);
    chaiCorrectK<<<blocks(all3), 256, 0, STREAM>>>(dX, d2, dG, (float)level, (float)dt, all3);
  }
  return download(dX, all3);
}
// The diffusion's discretisation, after Blitz (Blitz: accelerating the diffusion modules of AlphaFold3 and Boltz-2,
// under review at ICLR 2027) - none of it trained, all of it the teacher's own denoiser:
//   geometric:   the noise levels evenly spaced in log sigma (rho -> infinity in Karras's schedule), the same endpoints
//   exponential: x' = r^S x + (1 - r^S) D, r = sigma' / sigma, where the Euler step is x' = x + S (r - 1) (x - D) -
//                at a large step (r < 1/3 with S 1.5) Euler's coefficient on x goes negative and the walk overshoots
//   churn:       AlphaFold 3's noise injection (gamma0); off, the walk is deterministic past its first draw
//   multistep:   the exponential step on DPM-Solver++ 2M's extrapolation from the previous prediction; with
//                --multistep-below=<A> only at steps under that noise level. Measured, NOT a default: everywhere it
//                moves chains (af3's crystals 1.106 -> 1.344 A at 12 steps), below 4 A it keeps them and helps
//                ligands a little (docs/AF3.md, "A multistep update")
//   --schedule-split=<A>:<K>: the geometric schedule in two segments, K steps down to that level and the rest
//                below - measured, NOT a default: steps above ~4 A place assemblies and steps below settle ligands,
//                and every reallocation of the default's 25 cost one or the other (docs/AF3.md)
#endif
// The defaults are the exponential update on the geometric schedule with churn - every fold's, the page's too
// (webgpu/af3/fold.js DIFFUSION_DEFAULTS): 200 Euler steps' ligand geometry at 25, level elsewhere (docs/AF3.md).
// --update=euler --schedule=karras is AlphaFold 3's own sampler, for an oracle comparison.
struct DiffusionOptions {
  bool geometric = true, exponential = true, churn = true;
  bool multistep = false;      // exponential with DPM-Solver++ 2M's extrapolation from the previous prediction
  double multistepBelow = 1e30;  // ...only at steps whose noise level (A) is below this; plain exponential above
  double splitAt = 0; int splitAbove = 0;  // geometric in two segments: splitAbove steps down to splitAt (A), the rest below
  double stepScale = 0;        // --step-scale=S: the step's scale (0: the model's own - AF3's 1.5, chai-1's 2)
  bool scheduleGiven = false;  // --schedule= said (chai-1's default schedule is its own, not the geometric one)
  bool given = false;          // a flag set one
  // 🔴 MOTIF INPAINTING ON THE ANSWER (--motif=<file>, 2026-10-30): each step's denoised estimate has the listed atoms
  // replaced by their target coordinates, the target rigidly fitted onto the estimate's own atoms first (so the motif
  // keeps its internal geometry and the fold chooses where it sits); the noisy walk then steps toward that. Lines of
  // the file are "<token> <atom name> <x> <y> <z>", resolved to dense slots by the caller (motifSlots/motifXyz).
  // --motif-until=<A>: only while the step's noise level is above A, so the last steps are the model's own
  std::string motifFile; double motifUntil = 0;
  std::vector<int> motifSlots; std::vector<float> motifXyz;
};
// a DiffusionOptions flag, read into `o`: 1 taken, 0 not one of these, -1 refused (its value named on stderr) - the
// caller fails the fold, or on a server the job, never the process
inline int diffusionFlag(const char* f, DiffusionOptions& o) {
  bool bad = false;
  auto value = [&](const char* name, const char* a, const char* b, bool& set) {
    const size_t n = strlen(name);
    if (strncmp(f, name, n)) return false;
    if (!strcmp(f + n, a)) set = false; else if (!strcmp(f + n, b)) set = true;
    else { fprintf(stderr, "%s takes %s or %s, not %s\n", name, a, b, f + n); bad = true; }
    return true;
  };
  if (!strcmp(f, "--update=multistep")) { o.exponential = o.multistep = true; o.given = true; return 1; }
  if (value("--schedule=", "karras", "geometric", o.geometric)) { o.scheduleGiven = o.given = true; return bad ? -1 : 1; }
  if (value("--update=", "euler", "exponential", o.exponential)) { o.multistep = false; o.given = true; return bad ? -1 : 1; }
  if (!strcmp(f, "--no-churn")) { o.churn = false; o.given = true; return 1; }
  if (!strncmp(f, "--step-scale=", 13)) {
    if (!lf::doubleFlag("--step-scale", f + 13, o.stepScale, 0)) return -1;
    if (o.stepScale <= 0) { fprintf(stderr, "--step-scale takes a positive number, not %s\n", f + 13); return -1; }
    o.given = true; return 1;
  }
  if (!strncmp(f, "--motif=", 8)) { o.motifFile = f + 8; return 1; }
  if (!strncmp(f, "--motif-until=", 14)) { if (!lf::doubleFlag("--motif-until", f + 14, o.motifUntil, 0)) return -1; return 1; }
  if (!strncmp(f, "--multistep-below=", 18)) { if (!lf::doubleFlag("--multistep-below", f + 18, o.multistepBelow, 0)) return -1; o.given = true; return 1; }
  if (!strncmp(f, "--schedule-split=", 17)) {
    const char* colon = strchr(f + 17, ':');
    if (!colon) { fprintf(stderr, "--schedule-split=<A>:<steps above>, not %s\n", f + 17); return -1; }
    // sscanf took whatever its conversions would swallow: "nan:5" and "inf:5" passed the splitAt <= 0
    // test (no comparison with a NaN is true, and inf is positive), "0x10:5" became 16, and "3:1e2"
    // became 1 step above rather than 100, since %d stops at the 'e' and still counts as converted
    const std::string at(f + 17, (size_t)(colon - (f + 17)));
    if (!lf::doubleFlag("--schedule-split", at.c_str(), o.splitAt, 0)) { o.splitAt = 0; return -1; }
    if (o.splitAt <= 0) {
      fprintf(stderr, "--schedule-split takes a level above 0, not %s\n", at.c_str());
      o.splitAt = 0; return -1;
    }
    if (!lf::intFlag("--schedule-split", colon + 1, o.splitAbove, 1)) { o.splitAt = 0; return -1; }
    o.geometric = true; o.given = true; return 1;
  }
  return 0;
}
// Check per-job sampler options against the loaded model's dialect; prints to stderr and returns false on error
// so a resident server (--serve) fails the job instead of terminating the process.
inline bool validateDiffusionOptions(const DiffusionOptions& opt, int steps) {
  if (M.flag("trunk.dialect.chaiSampler")) {
    if (opt.multistep || opt.splitAt > 0) {
      fprintf(stderr, "chai-1's sampler takes --schedule, --update, --no-churn and --step-scale, not --update=multistep or --schedule-split\n");
      return false;
    }
    return true;
  }
  const int tail = M.has("trunk.dialect.sampler.scheduleTail") ? (int)M.meta("trunk.dialect.sampler.scheduleTail") : 0;
  if (opt.splitAt > 0) {
    if (opt.splitAbove >= steps) {
      fprintf(stderr, "--schedule-split: %d steps above, of %d\n", opt.splitAbove, steps);
      return false;
    }
    if (tail != 0) {
      fprintf(stderr, "this model's schedule ends its own way (scheduleTail %d): --schedule-split counts AlphaFold 3's "
                      "endpoints\n", tail);
      return false;
    }
  }
  return true;
}
#ifndef LF_SAMPLER_OPTIONS_ONLY
// The denoised estimate with the motif's atoms replaced (DiffusionOptions::motifFile): per sample, the target fitted
// onto the estimate's own motif atoms (Kabsch, rigid.cuh) and written over them. A copy - `d` is the denoiser's.
inline const float* inpaintMotif(const float* d, const DiffusionOptions& opt, size_t atoms) {
  const size_t k = opt.motifSlots.size(), all3 = atoms * 3 * NS;
  float* g = scratch<float>("sample.inpainted", all3);
  CK(cudaMemcpyAsync(g, d, all3 * 4, cudaMemcpyDeviceToDevice, STREAM));
  std::vector<float> host(all3);
  CK(cudaMemcpyAsync(host.data(), g, all3 * 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  std::vector<float> pred(k * 3), fit(k * 3), w(k, 1.f);
  for (int s = 0; s < NS; ++s) {
    float* x = host.data() + (size_t)s * atoms * 3;
    for (size_t a = 0; a < k; ++a) for (int c = 0; c < 3; ++c) pred[a * 3 + c] = x[(size_t)opt.motifSlots[a] * 3 + c];
    fit = opt.motifXyz;
    rigidAlign(fit.data(), pred.data(), w.data(), (int)k);
    for (size_t a = 0; a < k; ++a) for (int c = 0; c < 3; ++c) x[(size_t)opt.motifSlots[a] * 3 + c] = fit[a * 3 + c];
  }
  CK(cudaMemcpyAsync(g, host.data(), all3 * 4, cudaMemcpyHostToDevice, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  return g;
}
// Returns every sample's positions, sample-major [ns][atoms][3].
inline std::vector<float> sample(int steps, const std::vector<uint64_t>& seeds, const std::vector<float>& mask,
                                 const std::function<const float*(const float*, float, const float*)>& denoiseFn,
                                 double gamma0 = 0.8, double gammaMin = 1.0, double noiseScale = 1.003,
                                 double stepScale = 1.5,
                                 const std::function<void(const std::vector<float>&)>& onLevels = {},
                                 const DiffusionOptions& opt = {},
                                 DiffusionFold* dfOpt = nullptr) {
  if (!validateDiffusionOptions(opt, steps)) return {};
  int ns = (int)seeds.size();
  size_t atoms = mask.size(), n3 = atoms * 3, all3 = n3 * ns;
  // a model's own EDM constants where its dialect carries them (boltz2)
  double sigmaMin = 0.0004, sigmaMax = 160, rho = 7;
  const std::string S = "trunk.dialect.sampler.";
  if (M.has(S + "gamma0")) {
    gamma0 = M.meta(S + "gamma0"); gammaMin = M.meta(S + "gammaMin"); noiseScale = M.meta(S + "noiseScale");
    stepScale = M.meta(S + "stepScale"); rho = M.meta(S + "rho"); sigmaMin = M.meta(S + "sigmaMin"); sigmaMax = M.meta(S + "sigmaMax");
  }
  // how the schedule ends (cpu/af3/diffusion/diffusion-sampler.js noiseLevels): 0 AF3's N + 1 endpoints, 1 N points
  // then a 0 (boltz), 2 AF3's with the last 0 (protenix, OpenDDE), 3 AF3's then a 0 (IntelliFold, one more step)
  const int tail = M.has(S + "scheduleTail") ? (int)M.meta(S + "scheduleTail") : 0;
  const bool realign = M.flag("trunk.dialect.realignSampler");
  std::vector<double> levels(steps + 1);
  if (SAMPLER_SIGMA_MAX > 0) sigmaMax = SAMPLER_SIGMA_MAX;
  if (M.flag("trunk.dialect.chaiSampler")) {
    auto inpainted = [&](const float* noisy, float tHat, const float* level) {
      const float* d = denoiseFn(noisy, tHat, level);
      return !opt.motifSlots.empty() && tHat > opt.motifUntil ? inpaintMotif(d, opt, atoms) : d;
    };
    // (its own schedule unless --schedule said otherwise - DiffusionOptions' default schedule is the AF3 lineage's)
    return sampleChai(steps, seeds, mask, inpainted, onLevels, opt.scheduleGiven && opt.geometric, opt.exponential, opt.churn,
                      opt.stepScale);
  }
  if (opt.stepScale > 0) stepScale = opt.stepScale;
  for (int k = 0; k <= steps; ++k)
    levels[k] = opt.geometric ? 16 * std::exp(std::log(sigmaMax) + (double)k / steps * (std::log(sigmaMin) - std::log(sigmaMax)))
                              : noiseSchedule((double)k / steps, 16, sigmaMin, sigmaMax, rho);
  if (opt.splitAt > 0) {      // two geometric segments, in A: 16 sigmaMax -> splitAt in splitAbove steps, then -> 16 sigmaMin
    const double top = std::log(16 * sigmaMax), mid = std::log(opt.splitAt), bottom = std::log(16 * sigmaMin);
    for (int k = 0; k <= steps; ++k)
      levels[k] = std::exp(k <= opt.splitAbove ? top + (double)k / opt.splitAbove * (mid - top)
                                               : mid + (double)(k - opt.splitAbove) / (steps - opt.splitAbove) * (bottom - mid));
  }
  if (tail != 0) {
    // (its points on whichever schedule the fold runs - Karras, or the geometric default - then its own ending)
    const int points = tail == 1 ? steps : steps + 1;
    levels.assign(points + (tail == 1 || tail == 3 ? 1 : 0), 0.0);
    for (int k = 0; k < points; ++k) {
      const double t = points == 1 ? 0.0 : (double)k / (points - 1);
      levels[k] = opt.geometric ? 16 * std::exp(std::log(sigmaMax) + t * (std::log(sigmaMin) - std::log(sigmaMax)))
                                : noiseSchedule(t, 16, sigmaMin, sigmaMax, rho);
    }
    if (tail == 2) levels[points - 1] = 0;
    steps = (int)levels.size() - 1;
  }
  if (!opt.churn) gamma0 = 0;
  // helixfold3 samples without churn above 1400 real tokens (colabfold-jax SAMPLER_GAMMA_TOKEN_CUTOFF)
  if (M.has("trunk.dialect.samplerGammaTokenCutoff")) {
    const float* sm = M.f("batch.seqMask"); size_t real = 0;
    for (size_t i = 0; i < M.len("batch.seqMask"); ++i) real += sm[i] > 0;
    if ((double)real > M.meta("trunk.dialect.samplerGammaTokenCutoff")) gamma0 = 0;
  }
  std::vector<float> rot((size_t)steps * ns * 12), tHats(steps);
  for (int k = 0; k < ns; ++k) {
    Normal normal(seeds[k]);
    for (int s = 0; s < steps; ++s) {
      double v0[3] = {normal(), normal(), normal()}, v1[3] = {normal(), normal(), normal()};
      auto norm = [](const double* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); };
      double e0[3], e1[3], e2[3], s0 = 1 / std::max(1e-10, norm(v0));
      for (int d = 0; d < 3; ++d) e0[d] = v0[d] * s0;
      double dot = v1[0] * e0[0] + v1[1] * e0[1] + v1[2] * e0[2], w[3];
      for (int d = 0; d < 3; ++d) w[d] = v1[d] - e0[d] * dot;
      double s1 = 1 / std::max(1e-10, norm(w));
      for (int d = 0; d < 3; ++d) e1[d] = w[d] * s1;
      e2[0] = e0[1] * e1[2] - e0[2] * e1[1]; e2[1] = e0[2] * e1[0] - e0[0] * e1[2]; e2[2] = e0[0] * e1[1] - e0[1] * e1[0];
      float* r = &rot[((size_t)s * ns + k) * 12];
      for (int d = 0; d < 3; ++d) { r[d] = (float)e0[d]; r[3 + d] = (float)e1[d]; r[6 + d] = (float)e2[d]; }
      for (int d = 0; d < 3; ++d) r[9 + d] = (float)normal();
    }
  }
  float* dX = scratch<float>("sample.x", all3);
  uint64_t* dSeeds = scratch<uint64_t>("sample.seeds", ns);
  CK(cudaMemcpyAsync(dSeeds, seeds.data(), ns * 8, cudaMemcpyHostToDevice, STREAM));
  initialNoiseK<<<blocks(all3), 256, 0, STREAM>>>(dX, n3, dSeeds, (float)levels[0], all3);
  float* dRot = scratch<float>("sample.rot", rot.size());
  CK(cudaMemcpyAsync(dRot, rot.data(), rot.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dMask = scratch<float>("sample.mask", atoms);
  CK(cudaMemcpyAsync(dMask, mask.data(), atoms * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  float* dNoisy = scratch<float>("sample.noisy", all3); float* dC = scratch<float>("sample.centroid", 3 * ns);
  float* dPrev = opt.multistep ? scratch<float>("sample.prev", all3) : nullptr;
  if (dPrev) CK(cudaMemsetAsync(dPrev, 0, all3 * 4, STREAM));
  for (int s = 0; s < steps; ++s) {
    double previous = levels[s], level = levels[s + 1];
    tHats[s] = (float)(previous * (1 + (level > gammaMin ? gamma0 : 0)));
  }
#if CUDART_VERSION >= 12040
  // (the steps as a CUDA while loop, on a Hopper card: the host launches one graph for the whole diffusion)
  // CUDA 12.4+ conditional graph while-loops are supported on sm_80+ (Ampere and newer).
  // (a Hopper card alone: on a B200, RTX PRO 6000, L40S and A100 the loop's steps take 0-2% longer than the graphs launched one
  //  by one, and its centroid, summed 128 atoms at a time, moves the last digits - 100 cases, eight models, 200-1,000 tokens)
  const bool loopPath = hopperKernels() && dfOpt && GRAPHS && !STAGES && !FRAME_HOOK && opt.motifSlots.empty() &&
#if LF_BOLTZ2_FORCE || LF_PHYS_GUIDE
                        // (the forced contacts step on the host between the denoiser and the update, which a
                        //  captured loop cannot do - as the motif path above cannot. boltz2 also sets `realign`)
                        !lf::force::guided() &&
#endif
                        !realign && !opt.multistep && steps >= 2;
  // (a body of the loop takes `unroll` steps; the conditioning products are made a body's levels at a time - preGFill -
  // so the precompute, which onLevels can start, is told before it)
  static const int unrollAsked = 4;
  const int loopSteps = steps - 1;
  const int unroll = unrollAsked <= loopSteps / 4 ? unrollAsked : 1;      // (at least four bodies' worth of steps)
  if (dfOpt) dfOpt->preWinWant = loopPath ? unroll : 0;
#else
  if (dfOpt) dfOpt->preWinWant = 0;
#endif
  if (onLevels) onLevels(tHats);       // every step's noise level, before the first step
  float* dLevels = scratch<float>("sample.levels", steps);
  CK(cudaMemcpyAsync(dLevels, tHats.data(), steps * sizeof(float), cudaMemcpyHostToDevice, STREAM));
#if CUDART_VERSION >= 12040
  if (loopPath) {
    std::vector<StepScalar> stepTab(steps);
    for (int step = 1; step <= steps; ++step) {
      double previous = levels[step - 1], level = levels[step], tHat = tHats[step - 1];
      double injected = (level > gammaMin && gamma0 != 0)
          ? noiseScale * std::sqrt(std::max(0.0, tHat * tHat - previous * previous)) : 0.0;
      double coef = opt.exponential ? std::pow(level / tHat, stepScale) - 1 : stepScale * (level - tHat) / tHat;
      stepTab[step - 1] = { (float)injected, (float)coef };
    }
    // Step 1 eagerly (allocates every denoiser buffer).
    centroidAugmentNoise(dX, dNoisy, dMask, dC, dRot, dSeeds, ns, 1u, stepTab[0].injected, atoms);
    const float* d1 = denoiseFn(dNoisy, tHats[0], dLevels);
    if (!dfOpt->preWanted.empty() && dfOpt->calls >= 1) {
      std::vector<float> l; l.swap(dfOpt->preWanted); precomputeNow(*dfOpt, l);
    }
    const size_t fn = (size_t)dfOpt->n;
    const size_t nSingle = fn * (size_t)M.meta("diffusion.conditioning.seqChannels");
    const size_t nSnProj = fn * (size_t)M.meta("diffusion.perTokenChannels");
    if (dfOpt->usePre && dfOpt->preLevels.size() == (size_t)steps && ((nSingle | nSnProj) & 3) == 0) {
      if (!noiseParams) setNoise(tHats[1]);
      float* dcSingle = scratch<float>("dc.single", nSingle);
      float* dnSnProj = scratch<float>("dn.snProj", nSnProj);
      StepScalar* dStepTab = scratch<StepScalar>("sample.stepTab", steps);
      CK(cudaMemcpyAsync(dStepTab, stepTab.data(), (size_t)steps * sizeof(StepScalar), cudaMemcpyHostToDevice, STREAM));
      int* dLoopState = scratch<int>("sample.loopState", 4 + (size_t)ns);
      std::vector<int> initState(4 + (size_t)ns, 0);
      initState[0] = 1;
      CK(cudaMemcpyAsync(dLoopState, initState.data(), initState.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));
      // Finish step 1 Euler update + compute step 2 centroid in one fused pass.
      eulerCentroidStepK<false><<<ns, 1024, 0, STREAM>>>(
          dX, dNoisy, d1, dMask, dC, nullptr, nullptr, nullptr, steps, atoms, stepTab[0].coef,
          cudaGraphConditionalHandle{});
      // Capture steps 2..steps into CUDA conditional while-loop graphs.
      // A turn of the while loop costs ~3.5 us more than an edge between two kernels of one graph (GH200, globaltimer from
      // the step's last kernel setting the condition to the next step's first block: 7.7-9.7 us at 200-600 tokens against
      // 2.2 inside a body). So the body holds AF3_LOOP_UNROLL steps (default 4; 1 = one step a turn, the form before):
      // three of four step boundaries are then ordinary edges. The steps that do not fill a body, and two bodies' worth more,
      // run first through a one-step loop that is launched before the long body is captured, so the capture of the long
      // body (~2.3 ms of host time at 4 steps) hides behind them as the one-step capture hides behind step 1.
      if (dfOpt->graph) { CK(cudaGraphExecDestroy(dfOpt->graph)); dfOpt->graph = nullptr; }
      const int headSteps = unroll > 1 ? loopSteps % unroll + 2 * unroll : 0;   // (the rest is a multiple of unroll, >= unroll)
      auto buildLoop = [&](int stopAt, int bodySteps) -> cudaGraphExec_t {
      cudaGraph_t outer = nullptr;
      struct GraphGuard {
        cudaGraph_t& g;
        ~GraphGuard() { if (g) (void)cudaGraphDestroy(g); }
      } outerGuard{outer};
      CK(cudaGraphCreate(&outer, 0));
      cudaGraphConditionalHandle condH{};
      CK(cudaGraphConditionalHandleCreate(&condH, outer, 1, cudaGraphCondAssignDefault));
      cudaGraphNodeParams np{};
      np.type = cudaGraphNodeTypeConditional;
      np.conditional.handle = condH;
      np.conditional.type = cudaGraphCondTypeWhile;
      np.conditional.size = 1;
      cudaGraphNode_t condNode = nullptr;
#if CUDART_VERSION >= 13000
      CK(cudaGraphAddNode(&condNode, outer, nullptr, nullptr, 0, &np));
#else
      CK(cudaGraphAddNode(&condNode, outer, nullptr, 0, &np));
#endif
      cudaGraph_t bodyGraph = np.conditional.phGraph_out[0];
      const size_t nS4 = nSingle >> 2, nP4 = nSnProj >> 2, mx4 = std::max(nS4, nP4);
      const unsigned augPerSample = (unsigned)((atoms + 255) / 256);
      const unsigned augBlocks = augPerSample * (unsigned)ns;
      const unsigned preBlocks = (unsigned)((mx4 + 255) / 256);
      const unsigned long long stepOffN = dfOpt->preG ? (unsigned long long)fn * dfOpt->preLdn : 0ull;
      const unsigned long long stepOffR = dfOpt->preG ? (unsigned long long)fn * dfOpt->preLdr : 0ull;
      static const bool stepFuse = true;
      static const bool diffBndOn = true;
      const Gather q2t = gatherOf("batch.queriesToTokenAtoms");
      const bool fuseStep = stepFuse && !splitTokens() && !STAGES && noiseParams != nullptr &&
                            !M.has("oracle.stages.stages.decoder.update") &&
                            !M.has("oracle.stages.stages.encoder.tokenAct") &&
                            !M.has("oracle.stages.stages.transformer.out") &&
                            (size_t)q2t.count == atoms;
      const float* predMask = fuseStep ? Fdev("batch.predDenseAtomMask") : nullptr;
      float* dnScaled = fuseStep ? scratch<float>("dn.scaled", (size_t)ns * atoms * 3) : nullptr;
      const unsigned ctasPerSample = std::max<unsigned>(1u, (unsigned)((atoms + 127) / 128));
      float4* dPartial = (fuseStep && diffBndOn) ? scratch<float4>("sample.partial", (size_t)ns * ctasPerSample) : nullptr;
      const size_t q1 = (size_t)atomShape().subsets * atomShape().queries;
      DT_PRE_ON = dfOpt->usePre && dfOpt->preG;
      pdlClearPack();
      CK(cudaStreamBeginCaptureToGraph(STREAM, bodyGraph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
      try {
      for (int bodyStep = 0; bodyStep < bodySteps; ++bodyStep) {
      static const bool bridgeOn = true;
      const float4* bridgePartial = (bridgeOn && fuseStep && diffBndOn) ? dPartial : nullptr;
      const int preSlot = (dfOpt->preG && dfOpt->preWin) ? bodyStep : -1;
      if (preSlot == 0) preGFill(*dfOpt, dLoopState, 0, bodySteps);     // (the body's levels, before its first step)
      if (diffBndOn) {
        pdlLaunch(augmentAndPreCopyStepK, dim3(augBlocks + preBlocks), dim3(256), 0,
            (const float*)dX, dNoisy, dMask, dC, dRot, dSeeds, dStepTab, dLoopState, ns, atoms, augPerSample, augBlocks,
            noiseParams, dLevels,
            reinterpret_cast<float4*>(dcSingle), reinterpret_cast<const float4*>(dfOpt->preSingle), nS4,
            reinterpret_cast<float4*>(dnSnProj), reinterpret_cast<const float4*>(dfOpt->preSnProj), nP4,
            stepOffN, stepOffR, dnScaled, predMask, bridgePartial, ctasPerSample, preSlot);
      } else {
        augmentAndPreCopyStepK<<<augBlocks + preBlocks, 256, 0, STREAM>>>(
            dX, dNoisy, dMask, dC, dRot, dSeeds, dStepTab, dLoopState, ns, atoms, augPerSample, augBlocks,
            noiseParams, dLevels,
            reinterpret_cast<float4*>(dcSingle), reinterpret_cast<const float4*>(dfOpt->preSingle), nS4,
            reinterpret_cast<float4*>(dnSnProj), reinterpret_cast<const float4*>(dfOpt->preSnProj), nP4,
            stepOffN, stepOffR, dnScaled, predMask, nullptr, 0u, preSlot);
      }
      DEC_FUSE_LN = DecFuseLnInfo{};
      if (fuseStep) { DN_SCALED_GIVEN = dnScaled; DEC_RAW_UPD = true; DEC_FUSE_LN.request = diffBndOn; }
      const float* dOut = denoiseCore(*dfOpt, dNoisy, tHats[1]);
      DN_SCALED_GIVEN = nullptr; DEC_RAW_UPD = false;
      const DecFuseLnInfo fuseLn = DEC_FUSE_LN;
      DEC_FUSE_LN = DecFuseLnInfo{};
      if (fuseStep && fuseLn.fused) {
        if (bridgeOn) {
          pdlLaunch(eulerMaskLnStepK<true>, dim3(ctasPerSample, (unsigned)ns), dim3(256), 0,
              dX, dNoisy, dOut, fuseLn.qMask, fuseLn.lnScale, fuseLn.lnOffset, fuseLn.Wp,
              q2t.idx, q2t.mask, predMask, dMask, dC, dPartial,
              noiseParams, dStepTab, dLoopState, dLoopState + 1, dLoopState + 4, stopAt, atoms, q1, condH);
        } else {
          pdlLaunch(eulerMaskLnStepK<false>, dim3(ctasPerSample, (unsigned)ns), dim3(256), 0,
              dX, dNoisy, dOut, fuseLn.qMask, fuseLn.lnScale, fuseLn.lnOffset, fuseLn.Wp,
              q2t.idx, q2t.mask, predMask, dMask, dC, dPartial,
              noiseParams, dStepTab, dLoopState, dLoopState + 1, dLoopState + 4, stopAt, atoms, q1, condH);
        }
      } else if (fuseStep) {
        eulerConvertDenoiseStepK<<<ns, 1024, 0, STREAM>>>(
            dX, dNoisy, dOut, q2t.idx, q2t.mask, predMask, dMask, dC,
            noiseParams, dStepTab, dLoopState, dLoopState + 1, stopAt, atoms, q1, condH);
      } else {
        eulerCentroidStepK<true><<<ns, 1024, 0, STREAM>>>(
            dX, dNoisy, dOut, dMask, dC, dStepTab, dLoopState, dLoopState + 1, stopAt, atoms, 0.f, condH);
      }
      }
      } catch (...) {
        cudaGraph_t ended = nullptr;
        const cudaError_t rc = cudaStreamEndCapture(STREAM, &ended);
        if (rc == cudaErrorStreamCaptureInvalidated || rc == cudaErrorStreamCaptureUnjoined) {
          (void)cudaGetLastError();
        } else if (rc != cudaSuccess) CK(rc);
        throw;
      }
      CK(cudaStreamEndCapture(STREAM, &bodyGraph));
      cudaGraphExec_t exec = nullptr;
      CK(cudaGraphInstantiate(&exec, outer, 0));
      CK(cudaGraphDestroy(outer));
      outer = nullptr;
      return exec;
      };
      // (each step's last kernel sets the condition to "step index < stopAt": the head loop stops after headSteps steps and
      // leaves the index where the long loop takes over; within a long body only the last step can reach `steps`)
      cudaGraphExec_t headExec = nullptr;
      struct HeadExecGuard {
        cudaGraphExec_t& e;
        ~HeadExecGuard() { if (e) (void)cudaGraphExecDestroy(e); }
      } headExecGuard{headExec};
      if (headSteps) { headExec = buildLoop(1 + headSteps, 1); CK(cudaGraphLaunch(headExec, STREAM)); }
      dfOpt->graph = buildLoop(steps, unroll);
      dfOpt->graphInput = nullptr;
      CK(cudaGraphLaunch(dfOpt->graph, STREAM));
      std::vector<float> positions = download(dX, all3);
      // (freed here, with the stream idle: destroying it at the next fold's build made the host wait for the stream to drain)
      if (headExec) { CK(cudaGraphExecDestroy(headExec)); headExec = nullptr; }
      return positions;
    }
    // Fallback if precompute did not fit: finish step 1 and run steps 2..steps via normal loop.
    eulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, d1, stepTab[0].coef, all3);
    for (int step = 2; step <= steps; ++step) {
      centroidAugmentNoise(dX, dNoisy, dMask, dC, dRot + (size_t)(step - 1) * ns * 12, dSeeds, ns, (uint32_t)step, stepTab[step - 1].injected, atoms);
      const float* d = denoiseFn(dNoisy, tHats[step - 1], dLevels + step - 1);
      eulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, d, stepTab[step - 1].coef, all3);
    }
    return download(dX, all3);
  }
#endif
#if LF_PHYS_GUIDE
  const auto pairwise = lf::force::readPairwise(atoms);
#endif
  const float* pendingD = nullptr; float pendingCoef = 0.f;     // (the step before's Euler update, not yet applied)
  for (int step = 1; step <= steps; ++step) {
    double previous = levels[step - 1], level = levels[step], tHat = tHats[step - 1];
    // Zero nominal churn stays zero after tHat is rounded to float32.
    double injected = (level > gammaMin && gamma0 != 0)
        ? noiseScale * std::sqrt(std::max(0.0, tHat * tHat - previous * previous)) : 0.0;
    centroidAugmentNoiseK<<<ns, 1024, 0, STREAM>>>(dX, dNoisy, dMask, dC, dRot + (size_t)(step - 1) * ns * 12,
                                                   dSeeds, (uint32_t)step, (float)injected, atoms, nullptr, pendingD, pendingCoef);
    pendingD = nullptr;
    const float* d = denoiseFn(dNoisy, (float)tHat, dLevels + step - 1);
    if (step == 1 && STAGES) { CK(cudaStreamSynchronize(STREAM)); STAGE_MS.clear(); }
    if (!opt.motifSlots.empty() && tHat > opt.motifUntil) d = inpaintMotif(d, opt, atoms);
#if LF_PHYS_GUIDE
    d = lf::force::guideContacts(d, atoms, step, steps, ns, pairwise.get());
#elif LF_BOLTZ2_FORCE
    // (boltz2's forced contacts, where the job has any: on the estimate, before the step, as Boltz steers them)
    d = lf::force::guideContacts(d, atoms, step, steps, ns);
#endif
    if (FRAME_HOOK) FRAME_HOOK(d, step, steps);
    // (boltz2: the noisy copy rigid-aligned onto the answer, each sample, before the step - rigid.cuh)
    if (realign && hopperKernels()) rigidAlignPolarK<<<ns, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
    else if (realign) rigidAlignK<<<ns, 256, 0, STREAM>>>(dNoisy, d, dMask, (int)atoms);
    const double coef = opt.exponential ? std::pow(level / tHat, stepScale) - 1 : stepScale * (level - tHat) / tHat;
    // the multistep weight w = 1 / (2 rho), rho the previous gap between evaluated levels over this step's, both in
    // log sigma; the first step, and any whose levels do not fall, is the plain exponential step (w 0)
    double w = 0;
    if (opt.multistep && step > 1 && tHat < opt.multistepBelow) {
      const double h = std::log(tHat / level), hPrev = std::log(tHats[step - 2] / tHat);
      // (so is any whose w would reach 1: churn makes it 5 at 200 steps, which diverges, and a last step to 0 infinite)
      if (h > 0 && h < 2 * hPrev) w = h / (2 * hPrev);
    }
    if (opt.multistep)
      multistepK<<<blocks(atoms * ns), 256, 0, STREAM>>>(dX, dNoisy, d, dPrev, dMask, dC,
                                                          dRot + (size_t)(step - 1) * ns * 12, (float)coef, (float)w,
                                                          atoms, atoms * ns);
    else if (step < steps) { pendingD = d; pendingCoef = (float)coef; }     // (taken by the next step's centroid pass)
    else
      eulerK<<<blocks(all3), 256, 0, STREAM>>>(dX, dNoisy, d, (float)coef, all3);
  }
  return download(dX, all3);
}


// The PDB: through the exporter's template.pdb when there is one (the page's own records, the
// slot in the x column), else one residue per token named here. `bfactors` per atom slot.
inline LF_TLS std::string DATA_DIR;
// how far a template record's slot (its x column) runs past the column's 8 characters: past 99,999 - 4,167 tokens at
// 24 slots a token - the slot is wider and pushes the rest of the record right, so its tail is read that far along
inline size_t templateSpill(const std::string& line) {
  size_t at = 30; while (at < line.size() && line[at] == ' ') ++at;
  while (at < line.size() && (isdigit((unsigned char)line[at]) || line[at] == '.')) ++at;
  return at > 38 ? at - 38 : 0;
}
// Returns the dense slot of every ATOM/HETATM record, in file order.
inline std::vector<size_t> writePdb(const std::string& path, const std::vector<float>& x, const float* bfactors = nullptr) {
  std::vector<size_t> order;
  std::ifstream tf(heldPath(DATA_DIR + "/template.pdb"));
  if (tf) {
    const size_t slots = std::min(x.size() / 3, (size_t)M.meta("batch.tokens") * (size_t)M.meta("batch.dense"));
    // (one buffer, one write: a snprintf of five numbers and a fprintf a line was 10 ms of a 1,000-token sample's clock.
    // appendFixed3/2 give "%.3f" and "%.2f"'s bytes)
    std::string line, out, num;
    auto field = [&](size_t width) { if (num.size() < width) out.append(width - num.size(), ' '); out += num; num.clear(); };
    while (std::getline(tf, line)) {
      if (line.size() >= 66 && (!line.compare(0, 4, "ATOM") || !line.compare(0, 6, "HETATM"))) {
        const size_t spill = templateSpill(line);
        size_t slot = 0, at = 30;
        const size_t end = 38 + spill;
        while (at < end && line[at] == ' ') ++at;
        const size_t first = at;
        while (at < end && line[at] >= '0' && line[at] <= '9') slot = slot * 10 + (line[at++] - '0');
        bool plain = at > first && at - first < 16;
        if (at < end && line[at] == '.') { ++at; while (at < end && line[at] == '0') ++at; }
        plain &= at == end;
        if (!plain) slot = (size_t)std::lround(std::stod(line.substr(30, 8 + spill)));
        if (slot >= slots) throw std::runtime_error("template.pdb slot " + std::to_string(slot) + " is outside the batch");
        order.push_back(slot);
        out.append(line, 0, 30);
        for (int d = 0; d < 3; ++d) { structure_detail::appendFixed3(num, x[slot * 3 + d]); field(8); }
        out += "  1.00";
        structure_detail::appendFixed2(num, bfactors ? bfactors[slot] : 0.f); field(6);
        if (line.size() > 66 + spill) out.append(line, 66 + spill, std::string::npos);
      } else {
        out += line;
      }
      out += '\n';
    }
    FILE* f = openOut(path, "w");
    fwrite(out.data(), 1, out.size(), f);
    closeOut(f, path);
    return order;
  }
  static const char* RES[20] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  static const char* ELEM[] = {"X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
                               "P", "S", "Cl"};
  int n = (int)M.meta("batch.tokens"), dense = (int)M.meta("batch.dense");
  const int* aatype = M.i("batch.aatype"); const int* names = M.i("batch.refAtomNameChars");
  const int* elem = M.i("batch.refElement"); const float* mask = M.f("batch.predDenseAtomMask");
  // (the chains as written: rf3's batch.asymId numbers its units by their ids as text, so asym N is not the Nth
  // chain of the job when its ids are out of order - batch.outputAsymId is)
  const int* chain = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId"); const int* resIdx = M.i("batch.residueIndex");
  // (as the featuriser's pdb.h writes template.pdb: the job's ids when every one is a single letter, else the
  // positional letters - pdb.js's, not A again at 27)
  bool ownIds = !chainNames().empty();
  for (auto& id : chainNames()) ownIds &= id.size() == 1;
  auto chainChar = [&](int asym) {
    return ownIds && asym >= 1 && asym <= (int)chainNames().size() ? chainNames()[asym - 1][0]
      : "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"[(asym - 1) % 62];
  };
  FILE* f = openOut(path, "w");
  int serial = 1;
  // (PDB's fields: a serial of five digits and a chain of one letter - past 99,999 atoms the serial wraps, as the
  // chain letter already does past 26 chains, so the columns stay where every reader looks; mmCIF holds either)
  size_t live = 0; int chains = 0;
  for (size_t i = 0; i < (size_t)n * dense; ++i) live += mask[i] != 0;
  for (int t = 0; t < n; ++t) chains = std::max(chains, chain[t]);
  if (live > 99999 || chains > 26)
    fprintf(stderr, "%s: %zu atoms in %d chains is past PDB's serials or chain letters (they wrap) - --out=<name>.cif keeps them\n",
            path.c_str(), live, chains);
  for (int t = 0; t < n; ++t) for (int a = 0; a < dense; ++a) {
    size_t i = (size_t)t * dense + a;
    if (!mask[i]) continue;
    order.push_back(i);
    char name[5] = {0};
    for (int k = 0; k < 4; ++k) { int c = names[i * 4 + k]; name[k] = c > 0 ? (char)(c + 32) : 0; }
    int z = elem[i]; const char* el = z >= 0 && z < 18 ? ELEM[z] : "X";
    const char* res = aatype[t] >= 0 && aatype[t] < 20 ? RES[aatype[t]] : "UNK";
    fprintf(f, "ATOM  %5d %-4s %3s %c%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s\n", serial++ % 100000,
            strlen(name) < 4 ? (std::string(" ") + name).c_str() : name, res,
            chainChar(chain[t]),     // (pdb.js's: not A again at 27)
            resIdx[t], x[i * 3], x[i * 3 + 1], x[i * 3 + 2], 1.0, bfactors ? bfactors[i] : 0.0, el);
  }
  fprintf(f, "END\n");
  closeOut(f, path);
  return order;
}

// --frames=DIR: each sampler step's prediction (the denoised positions, the picture the page draws) written to
// DIR/frame-NNNN.pdb WITHOUT the fold waiting for it. The compute stream only snapshots the positions into a
// free slot of a small device ring (a device-to-device copy of a few hundred KB at most) and records an
// event; a second stream - the copy engine - waits on that event and copies the slot to pinned host memory;
// a host thread waits for THAT copy, writes the PDB through the input's template and frees the slot. When
// no slot is free (the writer has fallen behind) the frame is DROPPED: a frame is a picture, and the fold
// never waits for one. Frames are written whole (a temporary file renamed into place).
struct FrameStreamer {
  // 🔴 THE FRAMES ARE PLANNED, NOT CAUGHT: the host queues a fold's steps far ahead of the GPU (a 25-step
  // diffusion is enqueued in a few ms and runs for 50), so a slot cannot free before the next step is
  // offered - a ring of three caught 4 frames of 25. So at most MAX frames, evenly spaced and always the
  // last step, each with its own slot of the tap (common.cuh's AsyncTap, reserved before the fold).
  static constexpr int MAX = 25;
  std::string dir; size_t n3 = 0; int stride = 1, steps = 0, written = 0;
  std::vector<std::string> lines; std::vector<size_t> slots;     // the input's template.pdb, read once
  // OpenDDE: a residue slot's structural atom (residueAtomGather, host; -1 none) - its sampler walks the structural atoms
  // and its PDB gathers the residues' from them, so each frame must too, or every frame is scrambled (metal/af3's 4d26277)
  const int* gather = nullptr;
  std::vector<double> reference; double refCentre[3] = {};
  bool active = false;
  ~FrameStreamer() { if (active) finish(false); }   // (left early: the first error is on its way out already)
  static bool isAtom(const std::string& l) { return l.size() >= 66 && (!l.compare(0, 4, "ATOM") || !l.compare(0, 6, "HETATM")); }
  static int planned(int steps) { return std::min(steps, MAX) + 1; }
  bool start(const std::string& d, size_t atoms3, int totalSteps, const int* residueAtomGather = nullptr, size_t gatherCount = 0) {
    gather = residueAtomGather;
    // The template always names residue slots, even when the sampled coordinates are in structural order.
    const size_t count = gather ? gatherCount : atoms3 / 3;
    std::ifstream tf(heldPath(DATA_DIR + "/template.pdb"));
    if (!tf) { fprintf(stderr, "frames: no %s/template.pdb, none written\n", DATA_DIR.c_str()); return false; }
    for (std::string l; std::getline(tf, l);) {
      lines.push_back(l);
      if (isAtom(l)) {
        size_t slot;
        try { slot = (size_t)std::lround(std::stod(l.substr(30, 8 + templateSpill(l)))); }
        catch (const std::exception&) { lfFailJob("invalid atom slot in template.pdb"); }
        if (slot >= count) lfFailJob("template.pdb slot " + std::to_string(slot) + " is outside the batch");
        slots.push_back(slot);
      }
    }
    dir = d; n3 = atoms3; steps = totalSteps;
    stride = std::max(1, (steps + MAX - 1) / MAX);
    FRAME_HOOK = [this](const float* p, int step, int) {
      if (step % stride == 0 || step == steps)
        TAP().offer({{p, n3 * 4}}, [this, step](const char* host, const std::vector<size_t>&) { write((const float*)host, step); });
    };
    active = true;
    return true;
  }
  // (the tap's thread) the template's atoms, superposed onto the first frame's - the page draws its own
  // sampler frames fitted to the first: the prediction moves as it settles, not as the walk rotates it
  void write(const float* x, int step) {
    std::vector<double> pts(slots.size() * 3);
    double c[3] = {};
    for (size_t a = 0; a < slots.size(); ++a) {
      const long at = gather ? gather[slots[a]] : (long)slots[a];
      for (int d = 0; d < 3; ++d) { pts[a * 3 + d] = at < 0 ? 0 : x[(size_t)at * 3 + d]; c[d] += pts[a * 3 + d] / slots.size(); }
    }
    for (size_t a = 0; a < slots.size(); ++a) for (int d = 0; d < 3; ++d) pts[a * 3 + d] -= c[d];
    if (reference.empty()) { reference = pts; for (int d = 0; d < 3; ++d) refCentre[d] = c[d]; }
    double R[9]; bestRotation(pts, reference, R);
    std::string out; out.reserve(lines.size() * 82);
    size_t a = 0; char buf[32];
    for (auto& line : lines) {
      if (a < slots.size() && isAtom(line)) {
        const double* p = &pts[a * 3];
        out += line.substr(0, 30);
        for (int d = 0; d < 3; ++d) {
          snprintf(buf, sizeof buf, "%8.3f", R[d * 3] * p[0] + R[d * 3 + 1] * p[1] + R[d * 3 + 2] * p[2] + refCentre[d]);
          out += buf;
        }
        out += line.substr(54 + templateSpill(line)); out += '\n'; ++a;
      } else { out += line; out += '\n'; }
    }
    char name[64]; snprintf(name, sizeof name, "/frame-%04d.pdb", step);
    if (writeWhole(dir + name, out.data(), out.size())) ++written;
  }
  void finish(bool rethrow = true) {
    if (active) { FRAME_HOOK = nullptr; active = false; }
    if (rethrow) TAP().drain();
    else TAP().drainNoThrow();
  }
};

// AlphaFold 3's confidence files beside a structure: <stem>_confidences.json (atom_plddts in the
// PDB's atom order, pae, token_chain_ids, token_res_ids) and <stem>_summary_confidences.json
// (ptm, iptm, ranking_score with AF3's disorder and clash terms - src/scores.cuh).
// <stem>_confidences.json and <stem>_summary_confidences.json, as the page's archive writes them
// (web/fold-archive.js): the per-atom pLDDTs in the PDB's atom order, the distogram's contact
// probabilities, the PAE; and the scalar scores with their per-chain and per-chain-pair forms, the
// TM ones reduced from the head's per-pair TM term (shared/heads/tm-score.js)
inline std::string confidencesStem(const std::string& pdbPath) {
  return pdbPath.size() > 4 && (pdbPath.substr(pdbPath.size() - 4) == ".pdb" || pdbPath.substr(pdbPath.size() - 4) == ".cif")
    ? pdbPath.substr(0, pdbPath.size() - 4) : pdbPath;
}
// A confidences file whose pages exist before its bytes do. A file's first write costs two to three times one onto pages
// that are there, and the last sample's file is the end of the fold's clock. Half of it - the contact matrix's text - is the
// trunk's, known before a sample's head has run, and what precedes it is the atoms' chain ids and their pLDDT, which prints as
// five characters unless it is below 10 or 100. So while the head runs, and where no file of that name exists: a temporary beside
// it (created exclusively, this sample's own) gets the contact text where it will stand if every pLDDT is of five, and zeros
// over what the PAE's text may take. When the head is in, its text goes onto those pages (the contact text again only if the
// head came out another length), the temporary is cut to its length and renamed. Any failure, and any name that exists
// already: the plain way. The bytes are the same (opus-55-opt-h100's fable #711)
struct ConfidencesAhead {
  int fd = -1;
  std::string path, temp;
  size_t ctAt = 0, ctSize = 0;               // where the contact text stands in it, and how long it is
  ConfidencesAhead() = default;
  ConfidencesAhead(const ConfidencesAhead&) = delete;
  ConfidencesAhead& operator=(const ConfidencesAhead&) = delete;
  ~ConfidencesAhead() { drop(); }
  void drop() {
    if (fd >= 0) { ::close(fd); fd = -1; }
    if (!temp.empty()) { ::unlink(temp.c_str()); temp.clear(); }       // (only ever this sample's temporary)
    ctSize = 0;
  }
  bool put(const char* p, size_t len, size_t at) {
    while (len) {
      const ssize_t w = ::pwrite(fd, p, len, (off_t)at);
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) return false;
      p += w; at += (size_t)w; len -= (size_t)w;
    }
    return true;
  }
};
// how long the file's head is if every pLDDT prints as five characters (slots: the structure's atoms, in any order)
inline size_t confidencesHeadGuess(const std::vector<ScoreAtom>& atoms, int n, int dense, bool contacts) {
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  std::vector<size_t> idLen(n);
  for (int i = 0; i < n; ++i) idLen[i] = i > 0 && asym[i] == asym[i - 1] ? idLen[i - 1] : chainLabel(asym[i]).size() + 2;
  size_t len = strlen("{\"atom_chain_ids\": [") + strlen("],\n \"atom_plddts\": [") + strlen("],\n");
  for (size_t k = 0; k < atoms.size(); ++k) if (atoms[k].slot / dense < (size_t)n) len += (k ? 4 : 0) + idLen[atoms[k].slot / dense] + 5;
  if (contacts) len += strlen(" \"contact_probs\": ");
  return len;
}
inline void confidencesAhead(ConfidencesAhead& a, const std::string& pdbPath, size_t head, int n, const std::vector<std::string>* contactText) {
  try {
    a.path = confidencesStem(pdbPath) + "_confidences.json";
    struct stat st;
    if (::lstat(a.path.c_str(), &st) == 0 || errno != ENOENT) return;       // (a name that exists: the plain way)
    size_t ct = 0;
    if (contactText) for (auto& p : *contactText) ct += p.size();
    const size_t rest = (size_t)n * n * 7 + (size_t)n * 16 + 256;           // (the PAE's text and the tail, at most or nearly)
    // (the zeros reach past the file's end by a little, and a write over a file-size limit is a signal, not an error)
    struct rlimit lim;
    if (::getrlimit(RLIMIT_FSIZE, &lim) != 0 || (lim.rlim_cur != RLIM_INFINITY && (rlim_t)(head + ct + rest) > lim.rlim_cur)) return;
    static std::atomic<unsigned> serial{0};
    a.temp = a.path + ".part" + std::to_string((long)getpid()) + "-" + std::to_string(serial.fetch_add(1));
    a.fd = ::open(a.temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (a.fd < 0) { a.temp.clear(); return; }
    static const std::vector<char> zeros((size_t)1 << 20, 0);
    size_t at = 0;
    bool ok = true;
    auto fill = [&](size_t len) {
      for (; ok && len; ) { const size_t w = std::min(len, zeros.size()); ok = a.put(zeros.data(), w, at); at += w; len -= w; }
    };
    fill(head);
    if (contactText) {
      a.ctAt = at; a.ctSize = ct;
      for (auto& p : *contactText) { ok = ok && a.put(p.data(), p.size(), at); at += p.size(); }
    }
    fill(rest);
    if (!ok) a.drop();
  } catch (...) { a.drop(); }
}
// <stem>_confidences.json. paeText(): the PAE's text in pieces, asked for once the rest is ready
template <class PaeText>
inline void writeConfidencesFile(const std::string& pdbPath, const std::vector<size_t>& order, int n, int dense,
                                 const std::vector<float>& plddt, const std::vector<float>& contact,
                                 const std::vector<std::string>* contactText, PaeText&& paeText, bool detailContacts,
                                 ConfidencesAhead* ahead = nullptr) {
  const std::string stem = confidencesStem(pdbPath);
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  const int* res = M.i("batch.residueIndex");
  // into buffers and out in one pass: a fprintf a number was 27 ms of every sample's file (two 261 x 261 matrices)
  // (a matrix's rows formatted in ordered ranges on threads of their own, each range its own buffer, and the buffers
  // written in order - the bytes one thread wrote: one thread was 10.5 s for two 8,000 x 8,000 matrices)
  std::vector<std::string> id(n);
  for (int i = 0; i < n; ++i) { if (i > 0 && asym[i] == asym[i - 1]) id[i] = id[i - 1]; else { id[i] = "\""; id[i] += chainLabel(asym[i]); id[i] += "\""; } }
  std::string j;
  j.reserve(order.size() * 16 + 4096);
  j += "{\"atom_chain_ids\": [";
  for (size_t k = 0; k < order.size(); ++k) { if (k) j += ", "; j += id[order[k] / dense]; }
  j += "],\n \"atom_plddts\": [";
  for (size_t k = 0; k < order.size(); ++k) { if (k) j += ", "; structure_detail::appendFixed2(j, plddt[order[k]]); }
  j += "],\n";
  std::vector<std::string> own;
  const std::vector<std::string>* ct = nullptr;
  if (detailContacts && !contact.empty()) {
    j += " \"contact_probs\": ";
    if (contactText) ct = contactText;
    else { own = matrixText2(contact.data(), n); ct = &own; }
  }
  const std::string mid = ct ? ",\n \"pae\": " : " \"pae\": ";
  std::string tail = ",\n \"token_chain_ids\": [";
  for (int i = 0; i < n; ++i) { if (i) tail += ", "; tail += id[i]; }
  tail += "],\n \"token_res_ids\": [";
  for (int i = 0; i < n; ++i) { if (i) tail += ", "; tail += std::to_string(res[i]); }
  tail += "]}\n";
  const std::vector<std::string> pae = paeText();
  if (ahead && ahead->fd >= 0) {
    size_t at = 0, ctLen = 0;
    bool ok = true;
    auto put = [&](const std::string& t) { ok = ok && ahead->put(t.data(), t.size(), at); at += t.size(); };
    put(j);
    if (ct) {
      for (auto& p : *ct) ctLen += p.size();
      if (ahead->ctSize && ahead->ctAt == at && ahead->ctSize == ctLen) at += ctLen;
      else for (auto& p : *ct) put(p);
    }
    put(mid);
    for (auto& p : pae) put(p);
    put(tail);
    ok = ok && ::ftruncate(ahead->fd, (off_t)at) == 0;
    const int fd = ahead->fd;
    ahead->fd = -1;
    ok = ::close(fd) == 0 && ok;
    if (ok && ::rename(ahead->temp.c_str(), ahead->path.c_str()) == 0) { ahead->temp.clear(); return; }
    ahead->drop();                             // (and the file the plain way, which names what is wrong)
  }
  FILE* f = openOut(stem + "_confidences.json", "w");
  auto put = [&](const std::string& t) { fwrite(t.data(), 1, t.size(), f); };
  put(j);
  if (ct) for (auto& p : *ct) put(p);
  put(mid);
  for (auto& p : pae) put(p);
  put(tail);
  closeOut(f, stem + "_confidences.json");
}
// the strongest predicted contact within and between chains, sequence neighbours out ([nc][nc], -1 where a pair has none):
// the trunk's, so the same in every sample's summary
inline std::vector<double> confidencesMaxContact(const std::vector<float>& contact, int n) {
  if (contact.empty()) return {};
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  const int* res = M.i("batch.residueIndex");
  const ptm::Layout L = ptm::layout(asym, M.f("batch.seqMask"), n);
  const int nc = L.nc();
  std::vector<double> mx((size_t)nc * nc, -1);
  for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) {
    int a = L.of[i], b = L.of[j];
    if (a < 0 || b < 0 || (a == b && std::abs(res[i] - res[j]) <= 6)) continue;
    double v = contact[(size_t)i * n + j];
    if (v > mx[(size_t)a * nc + b]) mx[(size_t)a * nc + b] = mx[(size_t)b * nc + a] = v;
  }
  return mx;
}
// the minimum PAE over ordered pairs, row in one chain and column in the other; only a token with a frame has a row
inline std::vector<double> confidencesPaeMin(const float* pae, int n) {
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  const ptm::Layout L = ptm::layout(asym, M.f("batch.seqMask"), n);
  const int nc = L.nc();
  const std::vector<char> frame = tokenFrameMask(n);
  std::vector<int> at(n), cut;                  // (each token's chain by its id, and the ends of the runs of one chain)
  for (int i = 0; i < n; ++i) at[i] = (int)(std::find(L.ids.begin(), L.ids.end(), asym[i]) - L.ids.begin());
  for (int i = 1; i <= n; ++i) if (i == n || at[i] != at[i - 1]) cut.push_back(i);
  const int parts = matrixjson::hostThreads((size_t)n, 256);
  std::vector<std::vector<float>> part(parts, std::vector<float>((size_t)nc * nc, INFINITY));
  matrixjson::forRanges(n, parts, [&](int k, int i0, int i1) {
    for (int i = i0; i < i1; ++i) {
      if (!frame[i] || at[i] >= nc) continue;
      const float* row = pae + (size_t)i * n;
      for (size_t r = 0; r < cut.size(); ++r) {
        const int j0 = r ? cut[r - 1] : 0, b = at[j0];
        if (b >= nc) continue;
        float& to = part[k][(size_t)at[i] * nc + b];
        float m = to;
        for (int j = j0; j < cut[r]; ++j) m = row[j] < m ? row[j] : m;
        to = m;
      }
    }
  });
  std::vector<double> mn((size_t)nc * nc, INFINITY);
  for (auto& p : part) for (size_t q = 0; q < mn.size(); ++q) mn[q] = std::min(mn[q], (double)p[q]);
  return mn;
}
// <stem>_summary_confidences.json (maxContact: confidencesMaxContact's, or null: made here)
inline void writeConfidencesSummary(const std::string& pdbPath, const std::vector<size_t>& order, int n, int dense,
                                    const std::vector<float>& plddt, const std::vector<float>& pae,
                                    const std::vector<float>& tmTerm, const std::vector<float>& contact,
                                    double ptm, double iptm, double ranking, double meanPlddt,
                                    bool hasClash, double fractionDisordered, double ptmRna = NAN,
                                    const std::vector<double>* maxContact = nullptr) {
  const std::string stem = confidencesStem(pdbPath);
  const int* asym = M.i(M.has("batch.outputAsymId") ? "batch.outputAsymId" : "batch.asymId");
  const float* seq = M.f("batch.seqMask");
  auto chainId = [](int a) { return chainLabel(a); };   // (the job's own ids: structure.h)
  // the chains, by asym id; chain_pair_iptm, chain_ptm and chain_iptm as AlphaFold 3 defines them (cpp/featurise/ptm.h,
  // every port's): tmTerm the INTERFACE term (confidence.cuh's tmChainK), anchored on the tokens with frames
  const ptm::Layout L = ptm::layout(asym, seq, n);
  const std::vector<int>& chains = L.ids;
  const int nc = L.nc();
  const std::vector<char> frame = tokenFrameMask(n);
  ptm::Chains cs;
  std::vector<double> mn;
  auto paeMin = matrixjson::spawn([&] { mn = confidencesPaeMin(pae.data(), n); });
  if (!tmTerm.empty()) {
    // (ptm::chainScores: its row sums - each anchor's row summed per chain in j order, no row touching another's - by row
    // ranges, then the same reduction)
    std::vector<double> rows((size_t)n * nc, 0.0);
    matrixjson::forRanges(n, matrixjson::hostThreads((size_t)n, 256), [&](int, int i0, int i1) {
      for (int i = i0; i < i1; ++i) {
        if (L.of[i] < 0) continue;
        double* r = rows.data() + (size_t)i * nc;
        for (int j = 0; j < n; ++j) if (L.of[j] >= 0) r[L.of[j]] += tmTerm[(size_t)i * n + j];
      }
    });
    cs = ptm::reduceRows(rows.data(), n, L, frame.data());
  }
  else { cs.pair.assign((size_t)nc * nc, NAN); cs.ptm.assign(nc, NAN); cs.iptm.assign(nc, NAN); }
  const std::vector<double>& chainPtm = cs.ptm; const std::vector<double>& chainIptm = cs.iptm; const std::vector<double>& pairIptm = cs.pair;
  auto num = [](FILE* f, double v) { if (std::isfinite(v)) fprintf(f, "%.2f", v); else fprintf(f, "null"); };
  FILE* f = openOut(stem + "_summary_confidences.json", "w");
  // chain_ids: one entry per CHAIN, in the order of chain_pair_iptm and chain_ptm (AlphaFold 3 since
  // google-deepmind/alphafold3 97de3b2; one per token before it) - token_chain_ids is the per-token list
  fprintf(f, "{\n  \"chain_ids\": [");
  for (int a = 0; a < nc; ++a) fprintf(f, "%s\"%s\"", a ? ", " : "", chainId(chains[a]).c_str());
  fprintf(f, "],\n");
  if (!tmTerm.empty()) {
    fprintf(f, "  \"chain_pair_iptm\": [");
    for (int a = 0; a < nc; ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) {
        if (b) fprintf(f, ", ");
        num(f, pairIptm[(size_t)a * nc + b]);
      }
      fprintf(f, "]");
    }
    fprintf(f, "],\n");
  }
  if (!contact.empty()) {
    std::vector<double> mxOwn;
    if (!maxContact) mxOwn = confidencesMaxContact(contact, n);
    const std::vector<double>& mx = maxContact ? *maxContact : mxOwn;
    fprintf(f, "  \"chain_pair_max_contact\": [");
    for (int a = 0; a < nc; ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) { if (b) fprintf(f, ", "); num(f, mx[(size_t)a * nc + b] < 0 ? NAN : mx[(size_t)a * nc + b]); }
      fprintf(f, "]");
    }
    fprintf(f, "],\n");
  }
  {   // mean atom pLDDT per chain, over the structure's atoms
    std::vector<double> sum(nc, 0), cnt(nc, 0);
    for (size_t k = 0; k < order.size(); ++k) {
      int a = (int)(std::find(chains.begin(), chains.end(), asym[order[k] / dense]) - chains.begin());
      float v = plddt[order[k]];
      if (a < nc) { sum[a] += v; cnt[a] += 1; }
    }
    fprintf(f, "  \"chain_plddt\": [");
    for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(f, cnt[a] ? sum[a] / cnt[a] : NAN); }
    fprintf(f, "],\n");
    if (!tmTerm.empty()) {
      fprintf(f, "  \"chain_ptm\": [");
      for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(f, chainPtm[a]); }
      fprintf(f, "],\n");
      if (nc > 1) {
        fprintf(f, "  \"chain_iptm\": [");
        for (int a = 0; a < nc; ++a) { if (a) fprintf(f, ", "); num(f, chainIptm[a]); }
        fprintf(f, "],\n");
      }
    }
    paeMin.get();
    fprintf(f, "  \"chain_pair_pae_min\": [");
    for (int a = 0; a < nc; ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) { if (b) fprintf(f, ", "); num(f, mn[(size_t)a * nc + b]); }
      fprintf(f, "]");
    }
    fprintf(f, "],\n");
    if (std::isfinite(iptm)) fprintf(f, "  \"iptm\": %.2f,\n", iptm);
    fprintf(f, "  \"ptm\": "); num(f, ptm); fprintf(f, ",\n  \"ranking_score\": "); num(f, ranking); fprintf(f, ",\n");
    if (std::isfinite(ptmRna)) fprintf(f, "  \"ptm_rna\": %.2f,\n", ptmRna);   // (Nucleo's: pTM over the RNA tokens)
    fprintf(f, "  \"fraction_disordered\": %.2f,\n  \"has_clash\": %.1f,\n  \"mean_plddt\": %.2f\n}\n",
            fractionDisordered, hasClash ? 1.0 : 0.0, meanPlddt);
  }
  closeOut(f, stem + "_summary_confidences.json");
}
// both files
inline void writeConfidences(const std::string& pdbPath, const std::vector<size_t>& order, int n, int dense,
                             const std::vector<float>& plddt, const std::vector<float>& pae,
                             const std::vector<float>& tmTerm, const std::vector<float>& contact,
                             double ptm, double iptm, double ranking, double meanPlddt,
                             bool hasClash, double fractionDisordered,
                             const std::vector<std::string>* contactText = nullptr, std::vector<std::string> paeText = {},
                             double ptmRna = NAN, bool detail = true, bool detailContacts = true) {
  matrixjson::Task<void> writing;
  if (detail)
    writing = matrixjson::spawn([&, ids = chainNames(), failThrows = lfdone::failThrows] {
      struct Set { bool prev; ~Set() { lfdone::failThrows = prev; } } set{lfdone::failThrows};
      lfdone::failThrows = failThrows;
      chainNames() = ids;
      writeConfidencesFile(pdbPath, order, n, dense, plddt, contact, contactText,
                           [&] { return paeText.empty() ? matrixText2(pae.data(), n) : std::move(paeText); }, detailContacts);
    });
  writeConfidencesSummary(pdbPath, order, n, dense, plddt, pae, tmTerm, contact, ptm, iptm, ranking, meanPlddt, hasClash,
                          fractionDisordered, ptmRna);
  if (writing.valid()) writing.get();
}
#endif
