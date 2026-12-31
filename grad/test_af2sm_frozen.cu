// Frozen-parameter backward check for AlphaFold 2's structure module (grad/af2sm.cuh):
//   - freezeParams() and allocParamFrozen() set every Param::g to nullptr (including pointWeights.g)
//   - smBackward() must skip parameter-gradient writes when Param::g is null while producing identical
//     input gradients (dsingle, dpair) to the full backward (both stopRotGradient=false and true,
//     with and without dropout), and handle partial freezing (pointWeights frozen alone) and null dsingle/dpair.
// Build (float32 or -DGRAD_F64, standalone):
//   nvcc -O2 -std=c++17 -arch=sm_86 -o grad/test-af2sm-frozen grad/test_af2sm_frozen.cu -lcublas -lcublasLt -ldl
//   nvcc -O2 -std=c++17 -arch=sm_86 -DGRAD_F64 -o grad/test-af2sm-frozen-f64 grad/test_af2sm_frozen.cu -lcublas -lcublasLt -ldl
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include "af2sm.cuh"
#include "af2train_tables.inc"

namespace g = grad;

static g::real* devReal(const std::vector<double>& h) {
  std::vector<g::real> r(h.begin(), h.end());
  g::real* d = nullptr;
  GK(cudaMalloc(&d, r.size() * sizeof(g::real)));
  GK(cudaMemcpy(d, r.data(), r.size() * sizeof(g::real), cudaMemcpyHostToDevice));
  return d;
}

static int* devInt(const std::vector<int>& h) {
  int* d = nullptr;
  GK(cudaMalloc(&d, h.size() * sizeof(int)));
  GK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
  return d;
}

static std::vector<double> gauss(size_t n, unsigned seed, double sd) {
  std::vector<double> v(n);
  unsigned long long x = seed * 2654435761ull + 1;
  for (auto& e : v) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    double u1 = ((x >> 11) + 0.5) / 9007199254740992.0;
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    double u2 = ((x >> 11) + 0.5) / 9007199254740992.0;
    e = sd * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
  return v;
}

static std::vector<double> toDouble(const std::vector<g::real>& v) {
  return std::vector<double>(v.begin(), v.end());
}

static bool allFinite(const std::vector<g::real>& v) {
  for (g::real x : v)
    if (!std::isfinite((double)x)) return false;
  return true;
}

static double l2Norm(const std::vector<g::real>& v) {
  double s = 0;
  for (g::real x : v) s += (double)x * (double)x;
  return std::sqrt(s);
}

static double l2Diff(const std::vector<g::real>& a, const std::vector<g::real>& b) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = (double)a[i] - (double)b[i];
    s += d * d;
  }
  return std::sqrt(s);
}

struct OwnedTables {
  g::af2::ResidueTables T{};
  g::real *defaultFrames = nullptr, *litPos = nullptr, *atom14Mask = nullptr, *atom37Mask = nullptr;
  int *atom14Group = nullptr, *atom37To14 = nullptr, *aatype = nullptr;

  explicit OwnedTables(const std::vector<int>& aa) {
    std::vector<double> df(21 * 8 * 16, 0.0);
    for (int r = 0; r < 21; ++r) {
      for (int gr = 0; gr < 8; ++gr) {
        size_t o = ((size_t)r * 8 + gr) * 16;
        // Deterministic proper rotation (about z) + non-zero translation so sidechain frames carry signal.
        double th = 0.13 * (r + 1) + 0.29 * gr;
        double c = std::cos(th), s = std::sin(th);
        df[o + 0] = c;   df[o + 1] = -s;  df[o + 3] = 0.1 * (gr + 1);
        df[o + 4] = s;   df[o + 5] = c;   df[o + 7] = -0.05 * (r % 5);
        df[o + 10] = 1;  df[o + 11] = 0.07 * ((r + gr) % 3);
        df[o + 15] = 1;
      }
    }
    std::vector<double> lp = gauss(21 * 14 * 3, 101, 0.4);
    std::vector<double> m14(AF2T_ATOM14_MASK, AF2T_ATOM14_MASK + 294);
    std::vector<double> m37(AF2T_ATOM37_MASK, AF2T_ATOM37_MASK + 777);
    std::vector<int> g14(21 * 14, 0);
    for (int r = 0; r < 21; ++r)
      for (int a = 5; a < 14; ++a) g14[r * 14 + a] = ((a - 4) + (r % 3)) % 8;
    std::vector<int> a37to14(AF2T_ATOM37_TO_14, AF2T_ATOM37_TO_14 + 777);

    defaultFrames = devReal(df);
    litPos = devReal(lp);
    atom14Mask = devReal(m14);
    atom37Mask = devReal(m37);
    atom14Group = devInt(g14);
    atom37To14 = devInt(a37to14);
    aatype = devInt(aa);

    T.defaultFrames = defaultFrames;
    T.litPos = litPos;
    T.atom14Mask = atom14Mask;
    T.atom37Mask = atom37Mask;
    T.atom14Group = atom14Group;
    T.atom37To14 = atom37To14;
    T.aatype = aatype;
  }

  ~OwnedTables() {
    cudaFree(defaultFrames);
    cudaFree(litPos);
    cudaFree(atom14Mask);
    cudaFree(atom37Mask);
    cudaFree(atom14Group);
    cudaFree(atom37To14);
    cudaFree(aatype);
  }
};

static g::af2::StructureModule makeSmallModule(bool stopRot, float dropRate) {
  g::af2::StructureModule m;
  m.C = 24;
  m.C2 = 8;
  m.H = 2;
  m.Cs = 4;
  m.Pq = 2;
  m.Pv = 3;
  m.iterations = 3;
  m.Csc = 8;
  m.stopRotGradient = stopRot;
  m.dropRate = dropRate;
  m.dropSeed = 11;
  return m;
}

static void initWeights(g::Params& ps) {
  unsigned k = 7;
  for (auto* p : ps.all) {
    bool scale = p->name.find("/scale") != std::string::npos;
    auto v = gauss(p->n, ++k, scale ? 0.1 : 0.3);
    if (scale)
      for (auto& x : v) x += 1.0;
    std::vector<g::real> rr(v.begin(), v.end());
    GK(cudaMemcpy(p->w, rr.data(), p->n * sizeof(g::real), cudaMemcpyHostToDevice));
  }
}

static void freeParams(g::Params& ps) {
  for (auto* p : ps.all) {
    if (p->w) cudaFree(p->w);
    if (p->g) cudaFree(p->g);
    p->w = nullptr;
    p->g = nullptr;
  }
}

int main() {
  g::DETERMINISTIC = true;
  g::init();

  const int L = 7, pad = 1;
  const size_t pairs = (size_t)L * L;
  const double tol = sizeof(g::real) == 8 ? 1e-12 : 1e-5;
  int failed = 0;

  std::vector<int> aa = {0, 4, 7, 11, 19, 13, 2};
  OwnedTables tables(aa);
  std::vector<double> mk(L, 1.0);
  for (int i = L - pad; i < L; ++i) mk[i] = 0.0;

  auto zeroPad = [&](std::vector<double> v, size_t per, size_t lead) {
    for (size_t a = 0; a < lead; ++a)
      for (int i = L - pad; i < L; ++i)
        for (size_t c = 0; c < per; ++c) v[(a * L + i) * per + c] = 0.0;
    return v;
  };

  auto m0 = makeSmallModule(false, 0.0f);
  const size_t nSingle = (size_t)L * m0.C;
  const size_t nPair = pairs * m0.C2;
  const size_t nTraj = (size_t)m0.iterations * L * 12;
  const size_t nAng = (size_t)m0.iterations * L * 14;

  g::real* single = devReal(gauss(nSingle, 21, 1.0));
  g::real* pair = devReal(gauss(nPair, 22, 1.0));
  g::real* mask = devReal(mk);
  g::real* ctTraj = devReal(zeroPad(gauss(nTraj, 31, 1.0), 12, m0.iterations));
  g::real* ctAct = devReal(zeroPad(gauss(nSingle, 32, 1.0), m0.C, 1));
  g::real* ctUn = devReal(zeroPad(gauss(nAng, 33, 1.0), 14, m0.iterations));
  g::real* ctAng = devReal(zeroPad(gauss(nAng, 34, 1.0), 14, m0.iterations));
  g::real* ct14 = devReal(zeroPad(gauss((size_t)L * 42, 35, 1.0), 42, 1));
  g::real* ct37 = devReal(zeroPad(gauss((size_t)L * 111, 36, 1.0), 111, 1));
  g::real* ctFr = devReal(zeroPad(gauss((size_t)L * 96, 37, 1.0), 96, 1));

  g::real *ds = nullptr, *dz = nullptr;
  GK(cudaMalloc(&ds, nSingle * sizeof(g::real)));
  GK(cudaMalloc(&dz, nPair * sizeof(g::real)));

  auto runOnce = [&](g::af2::StructureModule& m, g::Params& ps, bool writeInputs,
                     std::vector<g::real>& outDs, std::vector<g::real>& outDz) {
    ps.zeroGrad();
    GK(cudaMemset(ds, 0, nSingle * sizeof(g::real)));
    GK(cudaMemset(dz, 0, nPair * sizeof(g::real)));
    g::ARENA.reset();
    g::af2::SmRun r;
    g::af2::smForward(m, r, single, pair, mask, tables.T, L);
    g::af2::smBackward(m, r, mask, tables.T, ctTraj, ctAct, ctUn, ctAng, ct14, ct37, ctFr,
                       writeInputs ? ds : nullptr, writeInputs ? dz : nullptr);
    GK(cudaStreamSynchronize(g::STREAM));
    GK(cudaGetLastError());
    if (writeInputs) {
      outDs = g::host(ds, nSingle);
      outDz = g::host(dz, nPair);
    }
  };

  auto checkRel = [&](const char* label, const std::vector<g::real>& got, const std::vector<g::real>& ref) {
    bool fin = allFinite(got) && allFinite(ref);
    double refNorm = l2Norm(ref);
    double err = g::relRms(toDouble(got), toDouble(ref));
    bool ok = fin && refNorm > 0.0 && err <= tol;
    printf("  %-52s relRms=%.3e (refNorm=%.3e) %s\n", label, err, refNorm, ok ? "ok" : "FAIL");
    if (!ok) ++failed;
  };

  // Arm 1: freezeParams() on stopRotGradient=false, dropRate=0
  {
    g::af2::StructureModule m = makeSmallModule(false, 0.0f);
    g::Params ps;
    g::af2::forEachParam(m, [&](const std::string& nm, g::Param& p, size_t len) {
      g::allocParam(p, nm, len);
      ps.add(p);
    });
    initWeights(ps);

    std::vector<g::real> dsRef, dzRef, dsFrozen, dzFrozen;
    runOnce(m, ps, true, dsRef, dzRef);
    auto pwGrad = g::host(m.pointWeights.g, m.pointWeights.n);
    bool pwNonZero = allFinite(pwGrad) && l2Norm(pwGrad) > 0.0;
    printf("  %-52s |d pointWeights|=%.3e %s\n", "unfrozen pointWeights grad non-zero",
           l2Norm(pwGrad), pwNonZero ? "ok" : "FAIL");
    if (!pwNonZero) ++failed;

    g::freezeParams(ps);
    runOnce(m, ps, true, dsFrozen, dzFrozen);
    checkRel("freezeParams (stopRot=0, drop=0) dsingle", dsFrozen, dsRef);
    checkRel("freezeParams (stopRot=0, drop=0) dpair", dzFrozen, dzRef);

    // Also verify null dsingle/dpair with all parameters frozen.
    std::vector<g::real> dummyS, dummyZ;
    runOnce(m, ps, false, dummyS, dummyZ);
    printf("  %-52s ok\n", "freezeParams null dsingle/dpair");
    freeParams(ps);
  }

  // Arm 2: allocParamFrozen() on stopRotGradient=true, dropRate=0.2
  {
    g::af2::StructureModule mFull = makeSmallModule(true, 0.2f);
    g::Params psFull;
    g::af2::forEachParam(mFull, [&](const std::string& nm, g::Param& p, size_t len) {
      g::allocParam(p, nm, len);
      psFull.add(p);
    });
    initWeights(psFull);

    g::af2::StructureModule mFrozen = makeSmallModule(true, 0.2f);
    g::Params psFrozen;
    g::af2::forEachParam(mFrozen, [&](const std::string& nm, g::Param& p, size_t len) {
      g::allocParamFrozen(p, nm, len);
      psFrozen.add(p);
    });
    initWeights(psFrozen);

    std::vector<g::real> dsRef, dzRef, dsFrozen, dzFrozen;
    runOnce(mFull, psFull, true, dsRef, dzRef);
    runOnce(mFrozen, psFrozen, true, dsFrozen, dzFrozen);
    checkRel("allocParamFrozen (stopRot=1, drop=0.2) dsingle", dsFrozen, dsRef);
    checkRel("allocParamFrozen (stopRot=1, drop=0.2) dpair", dzFrozen, dzRef);

    freeParams(psFull);
    freeParams(psFrozen);
  }

  // Arm 3: partial freeze (only pointWeights frozen; all other param grads must match full backward)
  {
    g::af2::StructureModule m = makeSmallModule(false, 0.0f);
    g::Params ps;
    g::af2::forEachParam(m, [&](const std::string& nm, g::Param& p, size_t len) {
      g::allocParam(p, nm, len);
      ps.add(p);
    });
    initWeights(ps);

    std::vector<g::real> dsRef, dzRef, dsPart, dzPart;
    runOnce(m, ps, true, dsRef, dzRef);
    std::vector<std::vector<g::real>> otherGradsRef;
    for (auto* p : ps.all) {
      if (p == &m.pointWeights) continue;
      otherGradsRef.push_back(g::host(p->g, p->n));
    }
    const double ksWNorm = l2Norm(g::host(m.ks.w.g, m.ks.w.n));
    const double b2dWNorm = l2Norm(g::host(m.b2d.w.g, m.b2d.w.n));

    GK(cudaFree(m.pointWeights.g));
    m.pointWeights.g = nullptr;
    runOnce(m, ps, true, dsPart, dzPart);
    checkRel("partial freeze (pointWeights only) dsingle", dsPart, dsRef);
    checkRel("partial freeze (pointWeights only) dpair", dzPart, dzRef);

    // Two biases are identically zero in exact arithmetic due to softmax row-shift invariance
    // (k_scalar_projection/bias and attention_2d/bias; see af2sm_oracle.py); hold them against
    // their paired projection's weight-gradient norm so ULP atomicAdd noise cannot blow up 0/0.
    double worstOther = 0.0;
    std::string worstName;
    size_t idx = 0;
    bool allOk = true;
    for (auto* p : ps.all) {
      if (p == &m.pointWeights) continue;
      const auto& ref = otherGradsRef[idx++];
      auto got = g::host(p->g, p->n);
      double err = 0.0;
      bool ok = allFinite(got) && allFinite(ref);
      if (p == &m.ks.b || p == &m.b2d.b) {
        double wNorm = (p == &m.ks.b) ? ksWNorm : b2dWNorm;
        double eGot = wNorm > 0.0 ? l2Norm(got) / wNorm : 1e30;
        double eDiff = wNorm > 0.0 ? l2Diff(got, ref) / wNorm : 1e30;
        err = std::max(eGot, eDiff);
        ok = ok && wNorm > 0.0 && err <= tol;
      } else {
        double refNorm = l2Norm(ref);
        err = g::relRms(toDouble(got), toDouble(ref));
        ok = ok && refNorm > 0.0 && err <= tol;
      }
      if (!ok) allOk = false;
      if (err > worstOther || worstName.empty()) {
        worstOther = err;
        worstName = p->name;
      }
    }
    printf("  %-52s maxRelRms=%.3e (%s) %s\n", "partial freeze other param grads", worstOther,
           worstName.c_str(), allOk ? "ok" : "FAIL");
    if (!allOk) ++failed;

    freeParams(ps);
  }

  cudaFree(ds);
  cudaFree(dz);
  cudaFree(single);
  cudaFree(pair);
  cudaFree(mask);
  cudaFree(ctTraj);
  cudaFree(ctAct);
  cudaFree(ctUn);
  cudaFree(ctAng);
  cudaFree(ct14);
  cudaFree(ct37);
  cudaFree(ctFr);
  g::ARENA.release();
  if (g::BLAS) {
    GB(cublasDestroy(g::BLAS));
    g::BLAS = nullptr;
  }

  printf("test_af2sm_frozen: %s\n", failed ? "FAIL" : "PASS");
  return failed ? 1 : 0;
}
