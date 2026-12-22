// CPU-runnable C++17 regression tests for CUDA backend kernel safety & parity fixes.
// Exercises host-equivalent logic and IEEE-754 fp16 bit-level saturation for all 11 fixes:
//   1.1 af3/src/structural.cuh swapBatch() multi-seed bondMatrix round-trip
//   1.2 af3/src/structural.cuh ddeConfidence() residueTokens parent guard
//   1.3 af3/src/diffusion.cuh  addExtraBiasHalfK/addExtraBiasHalf saturation & multi-GPU sharding
//   2.1 bioemu2/src/trunk.cuh  zInitTermsK k in [2, 4] bounds check
//   2.5 bioemu2/src/denoise_call.cuh & net.cuh 64-bit indexing (storeVec4, readoutTailK)
//   4.1 af3/src/trunk.cuh      fillMsaRows empty MSA (t.S == 0 / chosen.empty())
//   4.2 af3/src/pairtrack.cuh  addGridK 64-bit transposed pair indexing
//   4.4 af3/src/diffusion.cuh  zeroOnce resident-server invalidation & live-span tracking
//   4.5 af2/af3 attention      0/0 and (-Inf) - (-Inf) NaN guards
//   4.6 af2/src/evoformer.cuh  biasFromProj*K lower + upper fp16 clamp
//   4.8 common.cuh & all ports lfSatHalfF / lfSatHalf / lfSatHalf2 / fromF<T> saturation
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

// Exact IEEE-754 binary32 -> binary16 (round-to-nearest-even) for host verification.
struct HalfBits {
  uint16_t bits;
};

HalfBits floatToHalfRN(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  uint32_t sign = (u >> 16) & 0x8000u;
  uint32_t exp = (u >> 23) & 0xffu;
  uint32_t frac = u & 0x7fffffu;
  if (exp == 0xffu) {
    if (frac == 0) return {static_cast<uint16_t>(sign | 0x7c00u)};
    uint16_t qnan = static_cast<uint16_t>((frac >> 13) | 0x0200u);
    return {static_cast<uint16_t>(sign | 0x7c00u | qnan)};
  }
  int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return {static_cast<uint16_t>(sign | 0x7c00u)};
  if (e <= 0) {
    if (e < -10) return {static_cast<uint16_t>(sign)};
    uint32_t mant = frac | 0x800000u;
    int shift = 14 - e;
    uint32_t half_mant = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half_mant & 1u))) ++half_mant;
    return {static_cast<uint16_t>(sign | half_mant)};
  }
  uint32_t half_frac = frac >> 13;
  uint32_t rem = frac & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (half_frac & 1u))) {
    ++half_frac;
    if (half_frac == 0x400u) {
      half_frac = 0;
      ++e;
      if (e >= 31) return {static_cast<uint16_t>(sign | 0x7c00u)};
    }
  }
  return {static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | half_frac)};
}

float halfToFloat(HalfBits h) {
  uint32_t sign = (static_cast<uint32_t>(h.bits) & 0x8000u) << 16;
  uint32_t exp = (h.bits >> 10) & 0x1fu;
  uint32_t frac = h.bits & 0x3ffu;
  uint32_t out = 0;
  if (exp == 0) {
    if (frac == 0) {
      out = sign;
    } else {
      exp = 1;
      while ((frac & 0x400u) == 0) {
        frac <<= 1;
        --exp;
      }
      frac &= 0x3ffu;
      out = sign | ((exp + 127 - 15) << 23) | (frac << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (frac << 13);
  } else {
    out = sign | ((exp + 127 - 15) << 23) | (frac << 13);
  }
  float f = 0.f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

// Mirror of af3/src/common.cuh lfSatHalfF / lfSatHalf / lfSatHalf2 / fromF<T>.
float lfSatHalfF(float v) {
  return std::isfinite(v) ? std::fmin(std::fmax(v, -65504.f), 65504.f) : v;
}
HalfBits lfSatHalf(float v) { return floatToHalfRN(lfSatHalfF(v)); }
std::pair<HalfBits, HalfBits> lfSatHalf2(float lo, float hi) {
  return {lfSatHalf(lo), lfSatHalf(hi)};
}

struct Bf16Stub {
  float v;
};
struct Fp8Stub {
  explicit Fp8Stub(float x) : v(x) {}
  float v;
};

template <class T> T fromF(float v) {
  if constexpr (std::is_same_v<T, float>) return v;
  else if constexpr (std::is_same_v<T, Bf16Stub>) return Bf16Stub{v};
  else if constexpr (std::is_same_v<T, HalfBits>) return lfSatHalf(v);
  else return static_cast<T>(v);
}

// ---------------------------------------------------------------------------
// 4.8: Saturating float -> fp16 helpers and fromF<T>
// ---------------------------------------------------------------------------
void testSatHalf() {
  // Normal finite values pass through unchanged.
  assert(lfSatHalfF(0.f) == 0.f);
  assert(lfSatHalfF(1.5f) == 1.5f);
  assert(lfSatHalfF(-65504.f) == -65504.f);
  assert(lfSatHalfF(65504.f) == 65504.f);

  // Finite values > 65504 saturate to +/-65504 (0x7bff / 0xfbff), NOT +/-Inf (0x7c00 / 0xfc00).
  const float posOver[] = {65505.f, 65520.f, 1e5f, 127.f * 1000.f, FLT_MAX};
  for (float x : posOver) {
    HalfBits raw = floatToHalfRN(x);
    if (x >= 65520.f) assert(raw.bits == 0x7c00u);  // raw cast overflows to +Inf
    HalfBits sat = lfSatHalf(x);
    assert(sat.bits == 0x7bffu);
    assert(std::isfinite(halfToFloat(sat)) && halfToFloat(sat) == 65504.f);
  }
  const float negOver[] = {-65505.f, -65520.f, -1e5f, -128.f * 1000.f, -FLT_MAX};
  for (float x : negOver) {
    HalfBits sat = lfSatHalf(x);
    assert(sat.bits == 0xfbffu);
    assert(std::isfinite(halfToFloat(sat)) && halfToFloat(sat) == -65504.f);
  }

  // Non-finite inputs (NaN, +Inf, -Inf) must be preserved, not silently masked.
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();
  const float ninf = -std::numeric_limits<float>::infinity();
  assert(std::isnan(lfSatHalfF(qnan)));
  assert(std::isnan(halfToFloat(lfSatHalf(qnan))));
  assert(lfSatHalf(pinf).bits == 0x7c00u);
  assert(lfSatHalf(ninf).bits == 0xfc00u);

  // Paired helper and fromF<T> dispatch (including Fp8Stub for rfd4p).
  auto p = lfSatHalf2(1e6f, -1e6f);
  assert(p.first.bits == 0x7bffu && p.second.bits == 0xfbffu);
  assert(fromF<float>(1e6f) == 1e6f);
  assert(fromF<Bf16Stub>(1e6f).v == 1e6f);
  assert(fromF<HalfBits>(1e6f).bits == 0x7bffu);
  assert(fromF<Fp8Stub>(3.25f).v == 3.25f);
}

// ---------------------------------------------------------------------------
// 1.1: swapBatch() multi-seed bondMatrix round-trip & stale-state safety
// ---------------------------------------------------------------------------
struct MockModel {
  std::map<std::string, int> index;
  std::set<std::string> WF, WH, WLEN, IDEV;
  std::set<std::string> moved;

  void swapBatch() {
    std::set<std::string> back, restored;
    back.swap(moved);
    auto dropCaches = [&](const std::string& a, const std::string& b) {
      for (const auto* key : {&a, &b}) {
        WF.erase(*key);
        WH.erase(*key);
        WLEN.erase(*key);
        IDEV.erase(*key);
      }
    };
    for (const auto& k : back) {
      std::string a = "batch." + k, b = "sbatch." + k;
      auto ia = index.find(a);
      if (ia != index.end() && !index.count(b)) {
        index[b] = ia->second;
        index.erase(ia);
        dropCaches(a, b);
        restored.insert(k);
      }
    }
    std::vector<std::string> keys;
    for (auto& [name, e] : index)
      if (name.rfind("sbatch.", 0) == 0 && !restored.count(name.substr(7))) keys.push_back(name.substr(7));
    for (const auto& k : keys) {
      std::string a = "batch." + k, b = "sbatch." + k;
      if (!index.count(a)) {
        index[a] = index[b];
        index.erase(b);
        moved.insert(k);
      } else {
        std::swap(index[a], index[b]);
      }
      dropCaches(a, b);
    }
  }
};

void testSwapBatch() {
  // Case A: hasBonds == false (no batch.bondMatrix, sbatch.bondMatrix present).
  MockModel m;
  m.index["batch.tokens"] = 100;
  m.index["batch.asymId"] = 101;
  m.index["sbatch.tokens"] = 200;
  m.index["sbatch.asymId"] = 201;
  m.index["sbatch.bondMatrix"] = 202;

  for (int seed = 0; seed < 3; ++seed) {
    assert(!m.index.count("batch.bondMatrix"));
    assert(m.index.at("sbatch.bondMatrix") == 202);
    assert(m.index.at("batch.tokens") == 100);
    m.WF.insert("batch.bondMatrix");
    m.IDEV.insert("batch.tokens");

    // Enter structural diffusion.
    m.swapBatch();
    assert(m.index.at("batch.tokens") == 200);
    assert(m.index.at("batch.bondMatrix") == 202);
    assert(!m.index.count("sbatch.bondMatrix"));
    assert(!m.WF.count("batch.bondMatrix") && !m.IDEV.count("batch.tokens"));

    // Restore residue batch for confidence & next seed.
    m.WF.insert("batch.bondMatrix");
    m.swapBatch();
    assert(m.index.at("batch.tokens") == 100);
    assert(m.index.at("sbatch.tokens") == 200);
    assert(!m.index.count("batch.bondMatrix"));
    assert(m.index.at("sbatch.bondMatrix") == 202);
    assert(!m.WF.count("batch.bondMatrix"));
  }

  // Case B: hasBonds == true (both batch.bondMatrix and sbatch.bondMatrix present).
  m.index["batch.bondMatrix"] = 102;
  m.swapBatch();
  assert(m.index.at("batch.bondMatrix") == 202 && m.index.at("sbatch.bondMatrix") == 102);
  m.swapBatch();
  assert(m.index.at("batch.bondMatrix") == 102 && m.index.at("sbatch.bondMatrix") == 202);

  // Case C: Resident-server recovery after an unmatched swapBatch followed by fresh input load.
  MockModel r;
  r.index["batch.tokens"] = 10;
  r.index["sbatch.tokens"] = 20;
  r.index["sbatch.bondMatrix"] = 22;
  r.swapBatch();  // leaves r.moved = {"bondMatrix"}
  assert(r.moved.count("bondMatrix") == 1);
  // Simulate unloading Job 1 and loading fresh Job 2 without restoring.
  r.index.clear();
  r.index["batch.tokens"] = 30;
  r.index["sbatch.tokens"] = 40;
  r.index["sbatch.bondMatrix"] = 42;
  r.swapBatch();  // must NOT skip sbatch.bondMatrix!
  assert(r.index.at("batch.bondMatrix") == 42 && !r.index.count("sbatch.bondMatrix"));
  r.swapBatch();
  assert(!r.index.count("batch.bondMatrix") && r.index.at("sbatch.bondMatrix") == 42);
}

// ---------------------------------------------------------------------------
// 1.2: ddeConfidence() residueTokens parent guard
// ---------------------------------------------------------------------------
void testDdeConfidenceParentGuard() {
  bool readParent = false;
  auto getParent = [&]() -> const int* {
    readParent = true;
    return nullptr;
  };
  auto mapChains = [&](bool residueTokens, const int* providedParent, int n, const std::vector<int>& resOf) {
    const int nRes = static_cast<int>(resOf.size());
    const int* parent = residueTokens ? nullptr : (providedParent ? providedParent : getParent());
    std::vector<int> of(n);
    for (int i = 0; i < n; ++i) {
      of[i] = residueTokens ? (i < nRes ? resOf[i] : -1)
                            : (parent[i] >= 0 && parent[i] < nRes ? resOf[parent[i]] : -1);
    }
    return of;
  };

  // residueTokens == true must never read structural.parent and must clamp i >= nRes to -1.
  std::vector<int> resOf = {0, 0, 1};
  auto gotRes = mapChains(true, nullptr, 5, resOf);
  assert(!readParent);
  assert((gotRes == std::vector<int>{0, 0, 1, -1, -1}));

  // residueTokens == false uses parent[] with sentinel bounds checks.
  std::vector<int> parent = {0, 2, -1, 3, 1};
  auto gotStruct = mapChains(false, parent.data(), 5, resOf);
  assert((gotStruct == std::vector<int>{0, 1, -1, -1, 0}));
}

// ---------------------------------------------------------------------------
// 1.3: addExtraBiasHalfK saturation & multi-GPU sharding (row0, rows)
// ---------------------------------------------------------------------------
void testAddExtraBiasHalf() {
  constexpr float LOG2E = 1.4426950408889634f;
  const int heads = 2, n = 7, stride = 8;
  std::vector<float> B(static_cast<size_t>(n) * n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      B[static_cast<size_t>(i) * n + j] = (i == 5 && j == 2) ? 1e5f : (i == 4 && j == 6) ? -1e5f : static_cast<float>(i * 10 + j);

  auto runKernel = [&](std::vector<HalfBits>& out, int row0, int rows) {
    if (rows <= 0) return;
    size_t total = static_cast<size_t>(heads) * rows * stride;
    for (size_t t = 0; t < total; ++t) {
      int j = static_cast<int>(t % stride);
      int i = static_cast<int>((t / stride) % rows);
      if (j >= n) continue;
      out[t] = lfSatHalf(halfToFloat(out[t]) + B[static_cast<size_t>(row0 + i) * n + j] * LOG2E);
    }
  };

  // Rank 1 handles rows [3, 7) (row0 = 3, rows = 4).
  const int row0 = 3, rows = 4;
  std::vector<HalfBits> out(static_cast<size_t>(heads) * rows * stride, lfSatHalf(1.f));
  runKernel(out, row0, rows);
  for (int h = 0; h < heads; ++h) {
    for (int i = 0; i < rows; ++i) {
      for (int j = 0; j < stride; ++j) {
        size_t idx = (static_cast<size_t>(h) * rows + i) * stride + j;
        if (j >= n) {
          assert(halfToFloat(out[idx]) == 1.f);  // padding column untouched
        } else {
          float expected = lfSatHalfF(1.f + B[static_cast<size_t>(row0 + i) * n + j] * LOG2E);
          assert(std::isfinite(halfToFloat(out[idx])));
          assert(out[idx].bits == floatToHalfRN(expected).bits);
        }
      }
    }
  }
  // Overflowing bias at global row 5 (local row 2), col 2 saturates to +65504, not +Inf.
  size_t overPos = (0 * rows + 2) * stride + 2;
  assert(out[overPos].bits == 0x7bffu);
  // Negative overflowing bias at global row 4 (local row 1), col 6 saturates to -65504.
  size_t overNeg = (0 * rows + 1) * stride + 6;
  assert(out[overNeg].bits == 0xfbffu);
}

// ---------------------------------------------------------------------------
// 2.1: BioEmu2 zInitTermsK k bounds check
// ---------------------------------------------------------------------------
void testZInitTermsBounds() {
  const int C = 4;
  const int W = 3 + 1 + C;
  // Place canary sentinels right before enc[0] to detect any negative index read.
  std::vector<float> buf(16 + static_cast<size_t>(C) * W, 9999.f);
  const float* enc = buf.data() + 16;
  for (int c = 0; c < C; ++c) {
    for (int w = 0; w < W; ++w) buf[16 + static_cast<size_t>(c) * W + w] = static_cast<float>(c * 10 + w + 1);
  }
  std::vector<float> encB(C, 0.5f), unspec(C, 100.f), unsel(C, 200.f);

  auto eval = [&](int k, int c, float th) {
    float v = 1.f;
    if (k == 0) v += unspec[c];
    else if (k == 1) v += unsel[c];
    else if (k >= 2 && k <= 4) {
      const float* row = enc + static_cast<size_t>(c) * W;
      assert(k - 2 >= 0 && k - 2 < 3);
      v += encB[c] + row[k - 2] + row[3] * th;
    }
    return v;
  };

  assert(eval(0, 0, 2.f) == 101.f);
  assert(eval(1, 0, 2.f) == 201.f);
  assert(eval(2, 0, 2.f) == 1.f + 0.5f + 1.f + 4.f * 2.f);
  assert(eval(4, 0, 2.f) == 1.f + 0.5f + 3.f + 4.f * 2.f);
  // Out-of-range k must not underflow/overflow row[k - 2].
  for (int bad : {-10, -1, 5, 6, 100}) assert(eval(bad, 0, 2.f) == 1.f);
}

// ---------------------------------------------------------------------------
// 2.5 & 4.2: 64-bit indexing in BioEmu2 readoutTailK & AF3 addGridK
// ---------------------------------------------------------------------------
static int hostFfs(int x) { return __builtin_ffs(x); }

void test64BitIndexing() {
  // BioEmu2 readoutTailK: RN > UINT32_MAX.
  {
    const int N = 10000, T = 500, Hd = 128;
    const uint64_t RN = 0x100000100ULL;
    const uint64_t row = 0x100000005ULL;
    size_t s, al;
    if (RN <= UINT32_MAX) {
      unsigned urow = static_cast<unsigned>(row), uN = static_cast<unsigned>(N), us = urow / uN;
      s = us;
      al = urow - us * uN;
    } else {
      s = row / static_cast<size_t>(N);
      al = row - s * static_cast<size_t>(N);
    }
    assert(s == row / N && al == row % N);
    // Old 32-bit code would have truncated row to 5 -> s = 0, al = 5!
    assert(s > 0);
    size_t tokIdx = 17;
    size_t off = (s * static_cast<size_t>(T) + tokIdx) * Hd;
    assert(off == (static_cast<size_t>(row / N) * T + tokIdx) * Hd);
  }

  // AF3 addGridK (tr == true): both power-of-two and non-power-of-two cVec,
  // both <= UINT32_MAX and > UINT32_MAX.
  auto checkAddGrid = [](int n, size_t r0, size_t R, int cVec, size_t t) {
    const size_t total = R * static_cast<size_t>(n) * static_cast<size_t>(cVec);
    assert(t < total);
    size_t rest, c, r_rel, j;
    if (total <= UINT32_MAX) {
      unsigned u = static_cast<unsigned>(t), cu = static_cast<unsigned>(cVec), nu = static_cast<unsigned>(n), urest, uc;
      if ((cu & (cu - 1)) == 0) {
        uc = u & (cu - 1);
        urest = u >> (hostFfs(static_cast<int>(cu)) - 1);
      } else {
        urest = u / cu;
        uc = u - urest * cu;
      }
      unsigned ur = urest / nu;
      r_rel = ur;
      j = urest - ur * nu;
      c = uc;
    } else {
      if ((cVec & (cVec - 1)) == 0) {
        c = t & static_cast<size_t>(cVec - 1);
        rest = t >> (hostFfs(cVec) - 1);
      } else {
        rest = t / static_cast<size_t>(cVec);
        c = t - rest * static_cast<size_t>(cVec);
      }
      r_rel = rest / static_cast<size_t>(n);
      j = rest - r_rel * static_cast<size_t>(n);
    }
    size_t idx = (j * static_cast<size_t>(n) + (r0 + r_rel)) * static_cast<size_t>(cVec) + c;

    // Exact 64-bit reference.
    size_t refC = t % static_cast<size_t>(cVec);
    size_t refRest = t / static_cast<size_t>(cVec);
    size_t refR = refRest / static_cast<size_t>(n);
    size_t refJ = refRest % static_cast<size_t>(n);
    size_t refIdx = (refJ * static_cast<size_t>(n) + (r0 + refR)) * static_cast<size_t>(cVec) + refC;
    assert(idx == refIdx);
  };

  // <= UINT32_MAX, power-of-two and non-power-of-two.
  checkAddGrid(4204, 17, 128, 16, 1234567ULL);
  checkAddGrid(4204, 17, 128, 12, 1234567ULL);
  // > UINT32_MAX (where old `(unsigned)t` wrapped to 7!).
  checkAddGrid(16384, 3, 16384, 32, 0x100000007ULL);
  checkAddGrid(16384, 3, 16384, 25, 0x100000007ULL);
  checkAddGrid(16384, 0, 16384, 16, 0x100000000ULL - 1ULL);
  checkAddGrid(16384, 0, 16385, 16, 0x100000000ULL + 12345ULL);
}

// ---------------------------------------------------------------------------
// 4.1: fillMsaRows empty MSA safety
// ---------------------------------------------------------------------------
void testFillMsaRowsEmpty() {
  int hostQuery = -1;
  int h2dCopies = 0;
  auto fill = [&](const std::vector<int>& chosen, int n) {
    const int S = static_cast<int>(chosen.size());
    hostQuery = (!chosen.empty() && chosen[0] == 0) ? 1 : 0;
    const size_t bytes = static_cast<size_t>(S) * n * 4;
    if (bytes) ++h2dCopies;
  };

  fill({}, 128);
  assert(hostQuery == 0 && h2dCopies == 0);
  fill({3, 7}, 128);
  assert(hostQuery == 0 && h2dCopies == 1);
  fill({0, 7}, 128);
  assert(hostQuery == 1 && h2dCopies == 2);
}

// ---------------------------------------------------------------------------
// 4.4: zeroOnce resident-server stale-padding fix
// ---------------------------------------------------------------------------
void testZeroOnce() {
  struct ZeroSpan {
    size_t lo, hi, bytes;
  };
  std::map<void*, ZeroSpan> seen;
  uint64_t scratchReleases = 0, seenGen = 0;
  std::vector<std::function<void()>> forgetHooks;
  bool hooked = false;
  int memsets = 0;

  auto zeroOnce = [&](void* p, size_t bytes, size_t liveLo = 0, size_t liveHi = 0) {
    if (!hooked) {
      forgetHooks.push_back([&] { seen.clear(); });
      hooked = true;
    }
    if (seenGen != scratchReleases) {
      seen.clear();
      seenGen = scratchReleases;
    }
    auto it = seen.find(p);
    if (it != seen.end() && it->second.lo == liveLo && it->second.hi == liveHi && it->second.bytes == bytes) return;
    ++memsets;
    seen[p] = {liveLo, liveHi, bytes};
  };

  int dummy = 0;
  void* p = &dummy;
  // First sight: zeroes.
  zeroOnce(p, 112 * 64, 0, 100);
  assert(memsets == 1);
  // Same span on next diffusion step: cached.
  zeroOnce(p, 112 * 64, 0, 100);
  assert(memsets == 1);
  // Job 2 on resident server: smaller n=40 reuses same pointer p -> MUST re-zero!
  zeroOnce(p, 48 * 64, 0, 40);
  assert(memsets == 2);
  // Same padded bytes (48) but different liveHi (40 -> 35) -> MUST re-zero!
  zeroOnce(p, 48 * 64, 0, 35);
  assert(memsets == 3);
  // Sharded slice shifts liveLo (0..35 -> 10..45) -> MUST re-zero!
  zeroOnce(p, 48 * 64, 10, 45);
  assert(memsets == 4);
  // releaseScratch bumps SCRATCH_RELEASES -> MUST re-zero even with identical span!
  ++scratchReleases;
  zeroOnce(p, 48 * 64, 10, 45);
  assert(memsets == 5);
  // FORGET_HOOKS clears seen -> MUST re-zero even with identical span!
  for (auto& f : forgetHooks) f();
  zeroOnce(p, 48 * 64, 10, 45);
  assert(memsets == 6);
}

// ---------------------------------------------------------------------------
// 4.5: Attention 0/0 and (-Inf) - (-Inf) NaN guards
// ---------------------------------------------------------------------------
void testAttentionNanGuards() {
  // AF2 globalAttentionK with n == 0 or all -INFINITY logits.
  auto globalAttn = [](const std::vector<float>& logits, const std::vector<float>& vv) {
    float mx = -INFINITY;
    for (float x : logits) mx = std::fmax(mx, x);
    float sum = 0.f;
    std::vector<float> w(logits.size());
    for (size_t s = 0; s < logits.size(); ++s) {
      float e = (mx > -INFINITY) ? std::exp(logits[s] - mx) : 0.f;
      w[s] = e;
      sum += e;
    }
    float a = 0.f;
    for (size_t s = 0; s < logits.size(); ++s) a += w[s] * vv[s];
    return sum > 0.f ? a / sum : 0.f;
  };
  assert(globalAttn({}, {}) == 0.f);
  assert(globalAttn({-INFINITY, -INFINITY}, {5.f, 7.f}) == 0.f);
  assert(std::fabs(globalAttn({0.f, 0.f}, {5.f, 7.f}) - 6.f) < 1e-6f);

  // AF3 flashGridHalf / flashSplitHalf / flashTc online softmax across tiles with -INFINITY tiles.
  auto flashOnline = [](const std::vector<std::vector<float>>& tilesS, const std::vector<std::vector<float>>& tilesV) {
    float m = -INFINITY, lsum = 0.f, o = 0.f;
    for (size_t it = 0; it < tilesS.size(); ++it) {
      float t = -INFINITY;
      for (float s : tilesS[it]) t = std::fmax(t, s);
      float n = (it == 0) ? t : std::fmax(m, t);
      if (it > 0) {
        float c = (n > -INFINITY) ? std::exp2(m - n) : 0.f;
        o *= c;
        lsum *= c;
      }
      m = n;
      float d = (n > -INFINITY) ? n : 0.f;
      for (size_t k = 0; k < tilesS[it].size(); ++k) {
        float p = std::exp2(tilesS[it][k] - d);
        lsum += p;
        o += p * tilesV[it][k];
      }
    }
    float inv = lsum > 0.f ? 1.f / lsum : 0.f;
    return o * inv;
  };

  // All-masked across multiple tiles: finite 0.f, zero NaNs.
  float allMasked = flashOnline({{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}}, {{1.f, 2.f}, {3.f, 4.f}});
  assert(std::isfinite(allMasked) && allMasked == 0.f);

  // First tile all-masked, second tile finite: exact weighted average of second tile.
  float secondLive = flashOnline({{-INFINITY, -INFINITY}, {1.f, 1.f}}, {{100.f, 200.f}, {3.f, 5.f}});
  assert(std::isfinite(secondLive) && std::fabs(secondLive - 4.f) < 1e-6f);
}

// ---------------------------------------------------------------------------
// 4.6: AF2 biasFromProj*K lower + upper fp16 clamp
// ---------------------------------------------------------------------------
void testBiasClamp() {
  constexpr float LOG2E = 1.4426950408889634f;
  auto clampBias = [](float v) {
    return floatToHalfRN(std::fmin(std::fmax(v * LOG2E, -6e4f), 6e4f));
  };
  for (float v : {-1e9f, -1e5f, -6e4f, 0.f, 6e4f, 1e5f, 1e9f}) {
    HalfBits h = clampBias(v);
    float f = halfToFloat(h);
    assert(std::isfinite(f));
    assert(f >= -6e4f && f <= 6e4f);
  }
  // Downstream softmax on two huge positive biases: finite 0.5 weights, NOT NaN (+Inf - +Inf).
  float b0 = halfToFloat(clampBias(1e9f));
  float b1 = halfToFloat(clampBias(2e9f));
  float mx = std::fmax(b0, b1);
  float e0 = std::exp2(b0 - mx), e1 = std::exp2(b1 - mx);
  assert(std::isfinite(e0) && std::isfinite(e1) && (e0 + e1) > 0.f);
}

}  // namespace

int main() {
  testSatHalf();
  testSwapBatch();
  testDdeConfidenceParentGuard();
  testAddExtraBiasHalf();
  testZInitTermsBounds();
  test64BitIndexing();
  testFillMsaRowsEmpty();
  testZeroOnce();
  testAttentionNanGuards();
  testBiasClamp();
  std::printf("test_cuda_safety: ALL 10 C++ regression suites PASSED\n");
  return 0;
}
