// ESMFold2's EDM sampler (biohub's DiffusionStructureHead.sample, cpu/esmfold2/sampler.js):
//   schedule: sigma_data (sMax^(1/p) + k/(n-1) (sMin^(1/p) - sMax^(1/p)))^p, k < n, then 0; the levels
//             above max_sigma dropped and max_sigma prepended (the released checkpoint, rho 7: 200 scheduled -> 134
//             steps run, 14 -> 10)
//   x = schedule[0] N(0, 1)
//   each step (sigma -> sigma'): centre, rotate at random, translate by N(0, 1);
//     t = sigma (1 + gamma), gamma = gamma0 where the NEXT level exceeds gammaMin;
//     x_noisy = x + noiseScale sqrt(t^2 - sigma^2) N(0, 1);  d = D(x_noisy, t);
//     x_noisy = Kabsch(x_noisy onto d);  x = x_noisy + stepScale (sigma' - t) (x_noisy - d) / t
// The draws are this port's own (a seeded mt19937), so a fold is a different sample from the
// reference's; the denoiser is held to the reference's own recorded inputs instead.
#pragma once
#include <random>
#include "diffusion.cuh"

// geometric, exponential, churn: the discretisation options af3/src/sampler.cuh's DiffusionOptions has (after
// Blitz) - the levels evenly spaced in log sigma (the zero and max_sigma's cap kept), the step
// x = r^S x_noisy + (1 - r^S) d with r = sigma' / t in place of Euler's, and the noise injection off. The defaults
// are biohub's own sampler. 200 scheduled steps is what biohub's own fold() runs (esm 3.5.0's
// ESMFold2Processor.fold: num_sampling_steps=200, the 256 cap kept - 134 run); the checkpoint's
// inference_num_steps (14, 10 run) is only model.forward's default when called bare
struct SamplerSettings { int steps = 200; double sMax = 160, sMin = 4e-4, p = 8, maxSigma = 256, gamma0 = 0.605,
                         gammaMin = 1.107, noiseScale = 0.901, stepScale = 1.638;
                         bool geometric = false, exponential = false, churn = true; };
// a discretisation flag read into s (--schedule=karras|geometric, --update=euler|exponential, --no-churn): 1 taken, 0
// not one of these, -1 refused (its value named on stderr) - the caller fails the fold, or on a server the job
inline int samplerFlag(const char* f, SamplerSettings& s) {
  bool bad = false;
  auto value = [&](const char* name, const char* a, const char* b, bool& set) {
    const size_t n = strlen(name);
    if (strncmp(f, name, n)) return false;
    if (!strcmp(f + n, a)) set = false; else if (!strcmp(f + n, b)) set = true;
    else { fprintf(stderr, "%s takes %s or %s, not %s\n", name, a, b, f + n); bad = true; }
    return true;
  };
  if (value("--schedule=", "karras", "geometric", s.geometric) || value("--update=", "euler", "exponential", s.exponential)) return bad ? -1 : 1;
  if (!strcmp(f, "--no-churn")) { s.churn = false; return 1; }
  return 0;
}

inline std::vector<double> noiseSchedule(const SamplerSettings& s, double sigmaData) {
  std::vector<double> v;
  if (s.steps == 1) v = {s.sMax * sigmaData, 0};
  else {
    double hi = pow(s.sMax, 1 / s.p), lo = pow(s.sMin, 1 / s.p);
    for (int k = 0; k < s.steps; ++k)
      v.push_back(s.geometric ? sigmaData * exp(log(s.sMax) + (double)k / (s.steps - 1) * (log(s.sMin) - log(s.sMax)))
                              : sigmaData * pow(hi + (double)k / (s.steps - 1) * (lo - hi), s.p));
    v.push_back(0);
  }
  if (s.maxSigma <= 0) return v;
  std::vector<double> out{s.maxSigma};
  for (double x : v) if (x <= s.maxSigma) out.push_back(x);
  return out;
}

#include "../../cpp/af3/src/rigid.cuh"   // rigidAlign, shared with boltz2's sampler
#include "../../af3/src/rigidpolar.cuh"   // rigidAlignPolarK: a sample a block

// A sampler step's update on the device (the host's arithmetic, float64): the masked centroid out, the step's rotation, shift and noise in
struct StepFrame { double R[9], sh[3]; };
__global__ void __launch_bounds__(256) samplerPreBatchK(float* __restrict__ xAll, const float* __restrict__ mask,
                                                        const float* __restrict__ noiseAll, const StepFrame* __restrict__ frames, int A) {
  __shared__ double red[8][4];
  __shared__ double cen[3];
  const int s = (int)blockIdx.x;
  float* x = xAll + (size_t)s * A * 3;
  const float* noise = noiseAll + (size_t)s * A * 3;
  const StepFrame f = frames[s];
  const int tx = threadIdx.x, warp = tx >> 5, lane = tx & 31;
  double tot = 0, c0 = 0, c1 = 0, c2 = 0;
  for (int a = tx; a < A; a += 256) { const double m = mask[a]; tot += m; c0 += m * x[a * 3]; c1 += m * x[a * 3 + 1]; c2 += m * x[a * 3 + 2]; }
  for (int o = 16; o; o >>= 1) {
    tot += __shfl_xor_sync(~0u, tot, o); c0 += __shfl_xor_sync(~0u, c0, o); c1 += __shfl_xor_sync(~0u, c1, o); c2 += __shfl_xor_sync(~0u, c2, o);
  }
  if (lane == 0) { red[warp][0] = tot; red[warp][1] = c0; red[warp][2] = c1; red[warp][3] = c2; }
  __syncthreads();
  if (tx == 0) {
    double t = 0, s0 = 0, s1 = 0, s2 = 0;
    for (int k = 0; k < 8; ++k) { t += red[k][0]; s0 += red[k][1]; s1 += red[k][2]; s2 += red[k][3]; }
    if (t < 1.0) t = 1.0;
    cen[0] = s0 / t; cen[1] = s1 / t; cen[2] = s2 / t;
  }
  __syncthreads();
  const double c[3] = {cen[0], cen[1], cen[2]};
  for (int a = tx; a < A; a += 256) {
    const double p0 = x[a * 3] - c[0], p1 = x[a * 3 + 1] - c[1], p2 = x[a * 3 + 2] - c[2];
#pragma unroll
    for (int k = 0; k < 3; ++k) x[a * 3 + k] = (float)(p0 * f.R[k] + p1 * f.R[3 + k] + p2 * f.R[6 + k] + f.sh[k]) + noise[a * 3 + k];
  }
}
// x += f (x - d)
__global__ void samplerEulerK(float* __restrict__ x, const float* __restrict__ d, double f, int n) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n) x[k] = (float)(x[k] + f * (x[k] - d[k]));
}

// the whole sampler; returns the final coordinates [A, 3] on the host
// what a sampler step's prediction is handed to (ef2.cu's --frames): the denoised positions on the device
// On a failed sample, drain its copies while the host vectors are still alive.
// Successful samples already synchronized and retain the checked destroy.
struct SampleGraphGuard {
  cudaGraphExec_t& graph;
  cudaStream_t stream;
  bool finished = false;
  void finish() {
    if (graph) CK(cudaGraphExecDestroy(graph));
    finished = true;
  }
  ~SampleGraphGuard() noexcept {
    if (!finished) {
      (void)cudaStreamSynchronize(stream);
      if (graph) (void)cudaGraphExecDestroy(graph);
    }
  }
};

inline std::function<void(const float*, int, int)> FRAME_HOOK;
inline std::vector<float> sample(const Denoiser& d, const SamplerSettings& s, uint64_t seed, int* stepsRun = nullptr) {
  int A = d.A;
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0, 1);
  std::vector<double> sched = noiseSchedule(s, d.sigma);
  std::vector<float> mask = download(d.atoms.ctx.mask, A);
  std::vector<float> x(A * 3), xd(A * 3), noise(A * 3), nextNoise(A * 3);
  for (auto& v : x) v = (float)(sched[0] * N(rng));
  float* dx = scratch<float>("samp.dx", (size_t)A * 3);
  float* dd = scratch<float>("samp.dd", (size_t)A * 3);
  int steps = (int)sched.size() - 1;
  cudaGraphExec_t graph = nullptr;
  SampleGraphGuard graphGuard{graph, STREAM};
  double R[9], sh[3], nextR[9], nextSh[3];
  auto drawStep = [&](int idx, double* rot, double* shift, std::vector<float>& ns) {
    double sig = sched[idx], nxt = sched[idx + 1], gam = s.churn && nxt > s.gammaMin ? s.gamma0 : 0;
    double q[4]; for (auto& v : q) v = N(rng);
    double qn = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    double qr = q[0] / qn, qi = q[1] / qn, qj = q[2] / qn, qk = q[3] / qn;
    rot[0] = 1 - 2 * (qj * qj + qk * qk); rot[1] = 2 * (qi * qj - qk * qr); rot[2] = 2 * (qi * qk + qj * qr);
    rot[3] = 2 * (qi * qj + qk * qr); rot[4] = 1 - 2 * (qi * qi + qk * qk); rot[5] = 2 * (qj * qk - qi * qr);
    rot[6] = 2 * (qi * qk - qj * qr); rot[7] = 2 * (qj * qk + qi * qr); rot[8] = 1 - 2 * (qi * qi + qj * qj);
    shift[0] = N(rng); shift[1] = N(rng); shift[2] = N(rng);
    double t = sig * (1 + gam);
    double eps = s.noiseScale * sqrt(std::max(t * t - sig * sig, 0.0));
    for (int k = 0; k < A * 3; ++k) ns[k] = (float)(eps * N(rng));
  };
  if (steps > 0) drawStep(0, R, sh, noise);
  for (int i = 0; i < steps; ++i) {
    double sigma = sched[i], next = sched[i + 1], gamma = s.churn && next > s.gammaMin ? s.gamma0 : 0;
    // centre, a uniform random rotation (a normalised Gaussian quaternion), a N(0, 1) translation
    double tot = 0, c[3] = {0, 0, 0};
    for (int a = 0; a < A; ++a) { tot += mask[a]; for (int k = 0; k < 3; ++k) c[k] += mask[a] * x[a * 3 + k]; }
    for (int k = 0; k < 3; ++k) c[k] /= std::max(tot, 1.0);
    for (int a = 0; a < A; ++a) {
      double p[3] = {x[a * 3] - c[0], x[a * 3 + 1] - c[1], x[a * 3 + 2] - c[2]};
      for (int k = 0; k < 3; ++k)
        x[a * 3 + k] = (float)(p[0] * R[0 * 3 + k] + p[1] * R[1 * 3 + k] + p[2] * R[2 * 3 + k] + sh[k]) + noise[a * 3 + k];
    }
    double t = sigma * (1 + gamma);
    CK(cudaMemcpyAsync(dx, x.data(), (size_t)A * 12, cudaMemcpyHostToDevice, STREAM));
    setLevel(d, (float)t);
    // the first step runs as it is (every scratch buffer and cuBLAS plan made), the second is captured
    // and every later one replays it: ~350 launches a step become one (one GPU: on several a fence cannot be in a graph)
    if (i == 0 || EF2_SPLIT) denoiseAtLevel(d, dx, dd);
    else {
      if (!graph) {
        cudaGraph_t g = lfCaptureJobGraph(STREAM, [&] { denoiseAtLevel(d, dx, dd); });
        CK(cudaGraphInstantiate(&graph, g, 0));
        CK(cudaGraphDestroy(g));
      }
      CK(cudaGraphLaunch(graph, STREAM));
    }
    if (FRAME_HOOK) FRAME_HOOK(dd, i + 1, steps);
    CK(cudaMemcpyAsync(xd.data(), dd, (size_t)A * 12, cudaMemcpyDeviceToHost, STREAM));
    if (i + 1 < steps) {
      drawStep(i + 1, nextR, nextSh, nextNoise);
      memcpy(R, nextR, sizeof(R));
      memcpy(sh, nextSh, sizeof(sh));
      noise.swap(nextNoise);
    }
    CK(cudaStreamSynchronize(STREAM));
    rigidAlign(x, xd, mask, A);
    // (Euler's x + f (x - d) is the exponential step's r^S x + (1 - r^S) d at f = r^S - 1)
    double f = s.exponential ? pow(next / t, s.stepScale) - 1 : s.stepScale * (next - t) / t;
    for (int k = 0; k < A * 3; ++k) x[k] = (float)(x[k] + f * (x[k] - xd[k]));
  }
  graphGuard.finish();
  if (stepsRun) *stepsRun = steps;
  return x;
}

// K samples of one trunk, walked together (the A100 branch's 8da4e456): a step's conditioning once (it reads the noise
// level alone), then each sample's own denoiser body on a stream of its own (its own cuBLAS handle, its scratch named
// apart and private - SCRATCH_NS), so the K bodies - small kernels, a few SMs each - overlap on the card, and each
// sample's host work (its draws, alignment and update) overlaps the others' bodies. Every sample's every step is
// computed by the same kernels on the same numbers as sample() one after another, its draws from its own generator in
// the same order: the coordinates are the same bytes. One after another where a step's frames are tapped, the trunk is
// sharded; and as many at once as the card has room for (each further body's scratch beside the first's, a twentieth of
// the card to spare, measured on the first step): the rest in waves of that many, one after another on a card with room
// for no second (the extra scratch is given back when the samples are done, before the confidence head). Eight at most.
// The control build: build.sh ef2 --define=LF_EF2_SAMPLES_TOGETHER=0
#ifndef LF_EF2_SAMPLES_TOGETHER
#define LF_EF2_SAMPLES_TOGETHER 1
#endif
struct SampleLane { cudaStream_t s = nullptr; cublasHandle_t h = nullptr; cudaEvent_t body = nullptr, back = nullptr; };
inline SampleLane& sampleLane(int k) {
  static std::vector<SampleLane> lanes;
  while ((int)lanes.size() <= k) {
    SampleLane x;
    if (lanes.empty()) { x.s = STREAM; x.h = H; }
    else {
      CK(cudaStreamCreateWithFlags(&x.s, cudaStreamNonBlocking)); CB(cublasCreate(&x.h)); CB(cublasSetStream(x.h, x.s));
    }
    CK(cudaEventCreateWithFlags(&x.body, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&x.back, cudaEventDisableTiming));
    lanes.push_back(x);
  }
  if (k == 0) { lanes[0].s = STREAM; lanes[0].h = H; }
  return lanes[k];
}
inline std::vector<std::vector<float>> sampleMany(const Denoiser& d, const SamplerSettings& s, const std::vector<uint64_t>& seeds,
                                                  int* stepsRun = nullptr) {
  const int K = (int)seeds.size(), A = d.A;
  std::vector<double> sched = noiseSchedule(s, d.sigma);
  const int steps = (int)sched.size() - 1;
  auto inTurn = [&] {
    std::vector<std::vector<float>> out;
    for (int k = 0; k < K; ++k) out.push_back(sample(d, s, seeds[k], k == 0 ? stepsRun : nullptr));
    return out;
  };
  static const char* NS[8] = {nullptr, "@s1", "@s2", "@s3", "@s4", "@s5", "@s6", "@s7"};
  if (!LF_EF2_SAMPLES_TOGETHER || K == 1 || FRAME_HOOK || EF2_SPLIT || steps <= 0) return inTurn();
  // in waves of at most `lanes` samples (each sample's every step is its own arithmetic, whichever wave it walks in: the
  // same bytes), the first wave reporting the steps run
  auto inWaves = [&](int lanes) {
    std::vector<std::vector<float>> out;
    for (int k0 = 0; k0 < K; k0 += lanes) {
      std::vector<uint64_t> wave(seeds.begin() + k0, seeds.begin() + std::min(K, k0 + lanes));
      for (auto& x : sampleMany(d, s, wave, k0 == 0 ? stepsRun : nullptr)) out.push_back(std::move(x));
    }
    return out;
  };
  if (K > 8) return inWaves(8);     // (eight lanes at most)
  const cudaStream_t mainS = STREAM; const cublasHandle_t mainH = H;
  struct Walk {
    std::mt19937_64 rng; std::normal_distribution<double> N{0, 1};
    std::vector<float> x, xd, noise; double R[9], sh[3];
    float *dx = nullptr, *dd = nullptr, *back = nullptr;     // (back: pinned, the denoised positions' way home)
  };
  std::vector<Walk> w(K);
  std::vector<float> mask = download(d.atoms.ctx.mask, A);
  // (sample()'s own draws, each sample from its own generator)
  auto drawStep = [&](Walk& v, int idx) {
    double sig = sched[idx], nxt = sched[idx + 1], gam = s.churn && nxt > s.gammaMin ? s.gamma0 : 0;
    double q[4]; for (auto& e : q) e = v.N(v.rng);
    double qn = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    double qr = q[0] / qn, qi = q[1] / qn, qj = q[2] / qn, qk = q[3] / qn;
    double* rot = v.R;
    rot[0] = 1 - 2 * (qj * qj + qk * qk); rot[1] = 2 * (qi * qj - qk * qr); rot[2] = 2 * (qi * qk + qj * qr);
    rot[3] = 2 * (qi * qj + qk * qr); rot[4] = 1 - 2 * (qi * qi + qk * qk); rot[5] = 2 * (qj * qk - qi * qr);
    rot[6] = 2 * (qi * qk - qj * qr); rot[7] = 2 * (qj * qk + qi * qr); rot[8] = 1 - 2 * (qi * qi + qj * qj);
    v.sh[0] = v.N(v.rng); v.sh[1] = v.N(v.rng); v.sh[2] = v.N(v.rng);
    double t = sig * (1 + gam);
    double eps = s.noiseScale * sqrt(std::max(t * t - sig * sig, 0.0));
    for (int k = 0; k < A * 3; ++k) v.noise[k] = (float)(eps * v.N(v.rng));
  };
  for (int k = 0; k < K; ++k) {
    Walk& v = w[k];
    v.rng.seed(seeds[k]);
    v.x.resize(A * 3); v.xd.resize(A * 3); v.noise.resize(A * 3);
    for (auto& e : v.x) e = (float)(sched[0] * v.N(v.rng));
    drawStep(v, 0);
  }
  static float* pinned = nullptr; static size_t pinnedN = 0;
  if ((size_t)K * A * 3 > pinnedN) {
    if (pinned) CK(cudaFreeHost(pinned));
    pinnedN = (size_t)K * A * 3; CK(cudaMallocHost(&pinned, pinnedN * 4));
  }
  for (int k = 0; k < K; ++k) w[k].back = pinned + (size_t)k * A * 3;
  static cudaEvent_t evC = nullptr;
  if (!evC) CK(cudaEventCreateWithFlags(&evC, cudaEventDisableTiming));
  cudaGraphExec_t gC = nullptr, gB[8] = {};
  auto captured = [&](cudaGraphExec_t& g, int part, const float* x, float* y) {
    if (!g) {
      cudaGraph_t cg = lfCaptureJobGraph(STREAM, [&] {
        DN_PART = part; denoiseAtLevel(d, x, y); DN_PART = 0;
      });
      CK(cudaGraphInstantiate(&g, cg, 0));
      CK(cudaGraphDestroy(cg));
    }
    CK(cudaGraphLaunch(g, STREAM));
  };
  std::map<std::string, size_t> tally;     // first sample's eager scratch sizes
  const char* const mainNs = SCRATCH_NS;
  auto* const mainTally = SCRATCH_TALLY;
  const int mainPart = DN_PART;
  bool closed = false;
  auto closeLanes = [&] {
    if (closed) return;
    closed = true;
    STREAM = mainS; H = mainH; SCRATCH_NS = mainNs; SCRATCH_TALLY = mainTally; DN_PART = mainPart;
    CK(lfDeviceSynchronize());
    if (gC) CK(cudaGraphExecDestroy(gC));
    for (auto g : gB) if (g) CK(cudaGraphExecDestroy(g));
  };
  // Close before entering a smaller wave. On a throw close while w and tally
  // are alive, leaving scratch release to the failed job's outer cleanup.
  struct LaneGuard {
    decltype(closeLanes)& close;
    ~LaneGuard() noexcept { close(); }
  } laneGuard{closeLanes};
  auto done = [&] {
    closeLanes();
    bool freed = false;     // (the other samples' scratch given back: the stages after the sampler have the card main gave them)
    for (auto& [name, slot] : SCRATCH)
      if (slot.first && name.find("@s") != std::string::npos) { scratchFree(slot.first); slot = {nullptr, 0}; freed = true; }
    if (freed) { ++SCRATCH_RELEASES; ++MEM_GEN; CK(lfDeviceSynchronize()); pages::keepCardFree(); }
  };

  for (int i = 0; i < steps; ++i) {
    const double sigma = sched[i], next = sched[i + 1], gamma = s.churn && next > s.gammaMin ? s.gamma0 : 0;
    const double t = sigma * (1 + gamma);
    // the conditioning, once every sample's last body is behind it (they read what it writes, and the level)
    if (i > 0) for (int k = 1; k < K; ++k) CK(cudaStreamWaitEvent(mainS, sampleLane(k).body, 0));
    setLevel(d, (float)t);
    if (i == 0) { DN_PART = 1; denoiseAtLevel(d, nullptr, nullptr); DN_PART = 0; } else captured(gC, 1, nullptr, nullptr);
    CK(cudaEventRecord(evC, mainS));
    for (int k = 0; k < K; ++k) {
      Walk& v = w[k];
      SampleLane& L = sampleLane(k);
      STREAM = L.s; H = L.h; SCRATCH_NS = NS[k];
      if (k > 0) CK(cudaStreamWaitEvent(L.s, evC, 0));
      if (i == 0 && k > 0) CK(cudaStreamWaitEvent(L.s, sampleLane(k - 1).body, 0));   // (the eager first step: in turn)
      if (i == 0) {
        v.dx = scratch<float>("samp.dx", (size_t)A * 3); v.dd = scratch<float>("samp.dd", (size_t)A * 3);
        if (k > 0) {     // (graph capture needs it; the size cuBLAS chooses its kernels by, as H's)
          void* ws = scratch<char>("samp.cublas", (size_t)64 << 20);
          CB(cublasSetWorkspace(L.h, ws, (size_t)64 << 20));
          cublasMath_t mode; CB(cublasGetMathMode(mainH, &mode)); CB(cublasSetMathMode(L.h, mode));
        }
      }
      // centre, a uniform random rotation (a normalised Gaussian quaternion), a N(0, 1) translation - sample()'s
      double tot = 0, c[3] = {0, 0, 0};
      for (int a = 0; a < A; ++a) { tot += mask[a]; for (int e = 0; e < 3; ++e) c[e] += mask[a] * v.x[a * 3 + e]; }
      for (int e = 0; e < 3; ++e) c[e] /= std::max(tot, 1.0);
      for (int a = 0; a < A; ++a) {
        double p[3] = {v.x[a * 3] - c[0], v.x[a * 3 + 1] - c[1], v.x[a * 3 + 2] - c[2]};
        for (int e = 0; e < 3; ++e)
          v.x[a * 3 + e] = (float)(p[0] * v.R[0 * 3 + e] + p[1] * v.R[1 * 3 + e] + p[2] * v.R[2 * 3 + e] + v.sh[e]) + v.noise[a * 3 + e];
      }
      CK(cudaMemcpyAsync(v.dx, v.x.data(), (size_t)A * 12, cudaMemcpyHostToDevice, STREAM));
      if (i == 0) {
        if (k == 0) SCRATCH_TALLY = &tally;
        DN_PART = 2; denoiseAtLevel(d, v.dx, v.dd); DN_PART = 0;
        SCRATCH_TALLY = nullptr;
      } else captured(gB[k], 2, v.dx, v.dd);
      CK(cudaEventRecord(L.body, STREAM));
      CK(cudaMemcpyAsync(v.back, v.dd, (size_t)A * 12, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaEventRecord(L.back, STREAM));
      if (i == 0 && k == 0) {
        // room for the other samples' bodies' scratch (private: never a shared slot) beside this one's? If not, in turn
        size_t one = (size_t)64 << 20, freeB = 0, totalB = 0;
        for (auto& [name, bytes] : tally) one += bytes;
        deviceMemInfo(&freeB, &totalB);
        // as many lanes as the card holds beside this one, a twentieth of it to spare; fewer than K: the samples in waves
        // of that many (a card with room for no second lane: one after another)
        const size_t spare = totalB / 20;
        int lanes = 1 + (int)std::min<size_t>(K - 1, freeB > spare ? (freeB - spare) / one : 0);
#ifdef LF_EF2_TEST_LANES
        lanes = std::min(lanes, LF_EF2_TEST_LANES);     // (a test build's small card: build.sh ef2 --define=LF_EF2_TEST_LANES=2)
#endif
        if (lanes < K) { done(); return lanes > 1 ? inWaves(lanes) : inTurn(); }
      }
    }
    STREAM = mainS; H = mainH; SCRATCH_NS = nullptr;
    // each sample's next draws, alignment and update (sample()'s) while the later samples' bodies run
    for (int k = 0; k < K; ++k) {
      Walk& v = w[k];
      if (i + 1 < steps) drawStep(v, i + 1);
      CK(cudaEventSynchronize(sampleLane(k).back));
      memcpy(v.xd.data(), v.back, (size_t)A * 12);
      rigidAlign(v.x, v.xd, mask, A);
      // (Euler's x + f (x - d) is the exponential step's r^S x + (1 - r^S) d at f = r^S - 1)
      double f = s.exponential ? pow(next / t, s.stepScale) - 1 : s.stepScale * (next - t) / t;
      for (int e = 0; e < A * 3; ++e) v.x[e] = (float)(v.x[e] + f * (v.x[e] - v.xd[e]));
    }
  }
  done();
  if (stepsRun) *stepsRun = steps;
  std::vector<std::vector<float>> out;
  for (auto& v : w) out.push_back(std::move(v.x));
  return out;
}



// The samples of one trunk as ONE BATCH, one sample included (WARP's sampleBatch, opus-55-opt-h100 21e9e65c): a step's conditioning
// once, then every kernel over all the samples' atoms and tokens - where sampleMany launches each kernel once a sample. Each sample
// draws what it would alone, from its own generator. The centring, the alignment and the step run on the device (sample()'s on the
// host, in float64, a round trip a step), so the atoms are sampleMany's to rounding, and across batch sizes to cuBLAS's choice of
// kernel by row count. On an A100, ESMFold2-Fast at 200 / 400 / 600 / 1,000 tokens: one sample 219 -> 176, 340 -> 254, 472 -> 322,
// 693 -> 471 ms; five 549 -> 342, 970 -> 643, 1,471 -> 863, 2,479 -> 1,510. A card without room for the batch, --f32, --frames and
// a split fold walk them with sampleMany.
#ifndef LF_EF2_SAMPLES_BATCHED
#define LF_EF2_SAMPLES_BATCHED 1       // (build.sh ef2 --define=LF_EF2_SAMPLES_BATCHED=0: sampleMany alone)
#endif
inline std::vector<std::vector<float>> sampleBatch(const Denoiser& d, const SamplerSettings& s, const std::vector<uint64_t>& seeds, int* stepsRun = nullptr) {
  const int S = (int)seeds.size();
  if (S > 5) {            // (the attention kernels take five rows of samples at most)
    std::vector<std::vector<float>> out;
    for (int k0 = 0; k0 < S; k0 += 5) {
      std::vector<uint64_t> wave(seeds.begin() + k0, seeds.begin() + std::min(S, k0 + 5));
      for (auto& x : sampleBatch(d, s, wave, k0 == 0 ? stepsRun : nullptr)) out.push_back(std::move(x));
    }
    return out;
  }
  const int A = d.A;
  std::vector<double> sched = noiseSchedule(s, d.sigma);
  const int steps = (int)sched.size() - 1;
  // Estimate extra device scratch for S samples before allocating the batch.
  const size_t estBytes = (size_t)S * ((size_t)A * 192 + (size_t)d.T * 64 * 1024);
  if (!LF_EF2_SAMPLES_BATCHED || !FAST || !d.flashBias || FRAME_HOOK || EF2_SPLIT || steps <= 0 || !roomFor(estBytes))
    return sampleMany(d, s, seeds, stepsRun);
  static LF_TLS float* pinned = nullptr; static LF_TLS size_t pinnedN = 0;
  static LF_TLS StepFrame* pinnedFr = nullptr; static LF_TLS size_t pinnedFrN = 0;
  const size_t need = (size_t)(steps + 1) * S * A * 3;  // slot 0..steps-1 = step noise; slot steps = initial x
  if (need > pinnedN) { if (pinned) CK(cudaFreeHost(pinned)); CK(cudaMallocHost(&pinned, need * 4)); pinnedN = need; }
  const size_t needFr = (size_t)steps * S;
  if (needFr > pinnedFrN) { if (pinnedFr) CK(cudaFreeHost(pinnedFr)); CK(cudaMallocHost(&pinnedFr, needFr * sizeof(StepFrame))); pinnedFrN = needFr; }

  // Parallel per-sample RNG workers produce each step's frame + noise ahead of the GPU queue
  std::vector<std::atomic<int>> ready(S);
  for (int k = 0; k < S; ++k) ready[k].store(0, std::memory_order_relaxed);
  std::vector<std::thread> workers;
  workers.reserve(S);
  float* initX = pinned + (size_t)steps * S * A * 3;
  // (joined on the way out too: a thread that cannot be started, or a step that throws, must not end the server)
  struct Join { std::vector<std::thread>& w; ~Join() { for (auto& th : w) if (th.joinable()) th.join(); } } joinWorkers{workers};
  for (int k = 0; k < S; ++k) {
    workers.emplace_back([&, k, noise = pinned, frames = pinnedFr] {
      std::mt19937_64 rng(seeds[k]);
      std::normal_distribution<double> N(0, 1);
      float* x0 = initX + (size_t)k * A * 3;
      for (int a = 0; a < A * 3; ++a) x0[a] = (float)(sched[0] * N(rng));
      ready[k].store(1, std::memory_order_release);
      for (int i = 0; i < steps; ++i) {
        double sig = sched[i], nxt = sched[i + 1], gam = s.churn && nxt > s.gammaMin ? s.gamma0 : 0;
        double q[4]; for (auto& v : q) v = N(rng);
        double qn = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        double qr = q[0] / qn, qi = q[1] / qn, qj = q[2] / qn, qk = q[3] / qn;
        StepFrame& fr = frames[(size_t)i * S + k];
        fr.R[0] = 1 - 2 * (qj * qj + qk * qk); fr.R[1] = 2 * (qi * qj - qk * qr); fr.R[2] = 2 * (qi * qk + qj * qr);
        fr.R[3] = 2 * (qi * qj + qk * qr);     fr.R[4] = 1 - 2 * (qi * qi + qk * qk); fr.R[5] = 2 * (qj * qk - qi * qr);
        fr.R[6] = 2 * (qi * qk - qj * qr);     fr.R[7] = 2 * (qj * qk + qi * qr);     fr.R[8] = 1 - 2 * (qi * qi + qj * qj);
        fr.sh[0] = N(rng); fr.sh[1] = N(rng); fr.sh[2] = N(rng);
        double t = sig * (1 + gam);
        double eps = s.noiseScale * sqrt(std::max(t * t - sig * sig, 0.0));
        float* ns = noise + ((size_t)i * S + k) * A * 3;
        for (int a = 0; a < A * 3; ++a) ns[a] = (float)(eps * N(rng));
        ready[k].store(i + 2, std::memory_order_release);
      }
    });
  }
  auto waitReady = [&](int target) {
    for (int k = 0; k < S; ++k)
      while (ready[k].load(std::memory_order_acquire) < target) std::this_thread::yield();
  };

  float* dx = scratch<float>("samp.dx", (size_t)S * A * 3);
  float* dd = scratch<float>("samp.dd", (size_t)S * A * 3);
  float* dn = scratch<float>("samp.noise", (size_t)S * A * 3);
  StepFrame* dfr = scratch<StepFrame>("samp.frames", (size_t)S);
  waitReady(1);
  CK(cudaMemcpyAsync(dx, initX, (size_t)S * A * 12, cudaMemcpyHostToDevice, STREAM));
  cudaGraphExec_t graph = nullptr;
  SampleGraphGuard graphGuard{graph, STREAM};
  for (int i = 0; i < steps; ++i) {
    double sigma = sched[i], next = sched[i + 1], gamma = s.churn && next > s.gammaMin ? s.gamma0 : 0;
    waitReady(i + 2);
    CK(cudaMemcpyAsync(dn, pinned + (size_t)i * S * A * 3, (size_t)S * A * 12, cudaMemcpyHostToDevice, STREAM));
    CK(cudaMemcpyAsync(dfr, pinnedFr + (size_t)i * S, (size_t)S * sizeof(StepFrame), cudaMemcpyHostToDevice, STREAM));
    samplerPreBatchK<<<(unsigned)S, 256, 0, STREAM>>>(dx, d.atoms.ctx.mask, dn, dfr, A);
    double t = sigma * (1 + gamma);
    setLevel(d, (float)t);
    if (i == 0) denoiseAtLevel(d, dx, dd, false, S);
    else {
      if (!graph) {
        cudaGraph_t g = lfCaptureJobGraph(STREAM, [&] { denoiseAtLevel(d, dx, dd, false, S); });
        CK(cudaGraphInstantiate(&graph, g, 0));
        CK(cudaGraphDestroy(g));
      }
      CK(cudaGraphLaunch(graph, STREAM));
    }
    rigidAlignPolarK<float, float><<<(unsigned)S, 256, 0, STREAM>>>(dx, dd, d.atoms.ctx.mask, A);
    double f = s.exponential ? pow(next / t, s.stepScale) - 1 : s.stepScale * (next - t) / t;
    samplerEulerK<<<(unsigned)(((size_t)S * A * 3 + 255) / 256), 256, 0, STREAM>>>(dx, dd, f, S * A * 3);
  }
  for (auto& th : workers) th.join();
  std::vector<float> flat((size_t)S * A * 3);
  CK(cudaMemcpyAsync(flat.data(), dx, (size_t)S * A * 12, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  graphGuard.finish();
  if (stepsRun) *stepsRun = steps;
  std::vector<std::vector<float>> out(S);
  for (int k = 0; k < S; ++k)
    out[k].assign(flat.begin() + (size_t)k * A * 3, flat.begin() + (size_t)(k + 1) * A * 3);
  return out;
}
// the template's records (pdb.template, from ef2-featurise / export_input.mjs) with these coordinates
inline std::string formatPdbFromTemplate(const std::string& templatePath, const std::vector<float>& x,
                                         const std::vector<float>* bfactor = nullptr) {
  std::ifstream in(templatePath);
  if (!in) lfFailJob("no " + templatePath + " (cpp/featurise/ef2-featurise writes it)");
  std::string out, line;
  while (std::getline(in, line)) {
    if ((line.rfind("ATOM", 0) == 0 || line.rfind("HETATM", 0) == 0) && line.size() >= 66) {
      int atom = (int)lround(atof(line.substr(30, 8).c_str())) * 1000 + (int)lround(atof(line.substr(38, 8).c_str()));
      if (atom < 0 || (size_t)atom * 3 + 2 >= x.size() || (bfactor && (size_t)atom >= bfactor->size())) {
        lfFailJob("pdb.template atom index " + std::to_string(atom) + " out of range (" + std::to_string(x.size() / 3) + ")");
      }
      char coords[64];
      snprintf(coords, sizeof coords, "%8.3f%8.3f%8.3f  1.00%6.2f", x[(size_t)atom * 3], x[(size_t)atom * 3 + 1],
               x[(size_t)atom * 3 + 2], bfactor ? (*bfactor)[(size_t)atom] : 0.0);
      line = line.substr(0, 30) + coords + line.substr(66);
    }
    out += line;
    out += '\n';
  }
  return out;
}

inline void writePdb(const std::string& templatePath, const std::string& out, const std::vector<float>& x,
                     const std::vector<float>* bfactor = nullptr) {
  const std::string text = formatPdbFromTemplate(templatePath, x, bfactor);
  FILE* f = openOut(out, "w");
  if (!text.empty() && fwrite(text.data(), 1, text.size(), f) != text.size()) {
    int err = errno;
    fclose(f);
    lfFailJob("cannot write " + out + ": " + strerror(err));
  }
  closeOut(f, out);
}


#include "../../cpp/structure.h"

// Use full chain and component identities for mmCIF; PDB keeps its legacy layout.
// The features the output files are written from, read off the device once a fold: the writers then run on any thread
struct OutputFeatures {
  std::vector<int> asym, res, mol, a2t; std::vector<float> refPos;
  OutputFeatures(int T, int A) : asym(T), res(T), mol(T), a2t(A), refPos((size_t)A * 3) {
    CK(cudaMemcpy(asym.data(), Idev("asym_id"), T * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(res.data(), Idev("residue_index"), T * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(mol.data(), Idev("mol_type"), T * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(a2t.data(), Idev("atom_to_token"), (size_t)A * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(refPos.data(), W("ref_pos"), (size_t)A * 12, cudaMemcpyDeviceToHost));
  }
};
inline std::vector<ScoreAtom> structureAtoms(const std::string& dir, const OutputFeatures& ft) {
  std::ifstream in(dir + "/pdb.template");
  if (!in) throw std::runtime_error("Missing " + dir + "/pdb.template");
  std::vector<float> slots;
  auto atoms = pdbAtoms(in, &slots);
  std::ifstream cf(dir + "/components.txt");
  std::map<int, std::string> components;
  for (int from, count; cf >> from >> count;) {
    std::string code; cf >> code;
    for (int k = 0; k < count; ++k) components[from + k] = code;
  }
  for (size_t i = 0; i < atoms.size(); ++i) {
    auto& a = atoms[i];
    a.slot = (size_t)std::lround(slots[i * 3]) * 1000 + (size_t)std::lround(slots[i * 3 + 1]);
    int token = ft.a2t.at(a.slot);
    a.chain = chainLabel(ft.asym.at(token) + 1);
    // pdb.template already carries authored residue IDs. Positional features
    // may use a separate topology-derived map and must not rename output atoms.
    a.molecule = ft.mol.at(token) + 1;
    if (components.count(token)) a.comp = components.at(token);
  }
  return atoms;
}
inline void writeStructure(const std::string& dir, const std::string& out, const std::vector<float>& x,
                           const std::vector<float>& bfactor, const OutputFeatures& ft) {
  if (!cifPath(out)) { writePdb(dir + "/pdb.template", out, x, &bfactor); return; }
  auto atoms = structureAtoms(dir, ft);
  try { writeCif(out, x, bfactor.data(), atoms, pdbLinks(dir + "/pdb.template")); }   // (a file it cannot write: named, and the job ends - #6)
  catch (const JobFailure&) { throw; }
  catch (const std::exception& e) { lfFailJob(std::string("Error: ") + e.what()); }
}
