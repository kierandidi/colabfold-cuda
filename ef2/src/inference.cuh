// Per-fold overrides. A served request starts with a copy of the server defaults;
// no request changes the loaded checkpoint or the defaults for the next one.
#pragma once
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

struct InferenceOptions {
  double lmMask = 0, lmDropout = -1, msaMask = -1;
  int msaDepth = 0;
  bool distogram = false, distogramProbs = false, scores = false;

  bool overrides() const {
    return lmMask > 0 || lmDropout >= 0 || msaMask >= 0 || msaDepth;
  }

  // Default LM pair dropout when --lm-dropout is unset: released (Parcae) models
  // follow biohub's fold() (0.3 per pass); experimental models (Synthyra 600M/300M)
  // follow their checkpoint config (meta/lmDropout, 0.0) unless overridden.
  double resolvedLmDropout(bool parcae, double checkpointDropout, double foldDefault) const {
    if (lmDropout >= 0) return lmDropout;
    return parcae ? foldDefault : checkpointDropout;
  }

  // Same convention as samplerFlag: consumed, unknown, invalid.
  int flag(const std::string& arg) {
    if (arg == "--distogram-logits") { distogram = true; return 1; }
    // (AlphaFold 3's flag, which every port takes: the head's probabilities as <stem>_distogram.npy)
    if (arg == "--save-distogram") { distogramProbs = true; return 1; }
    if (arg == "--confidence-arrays") { scores = true; return 1; }
    const auto eq = arg.find('=');
    const std::string key = arg.substr(0, eq);
    const std::string value = eq == std::string::npos ? "" : arg.substr(eq + 1);
    if (key == "--msa-max-depth") {
      const char* end = value.data() + value.size();
      auto r = std::from_chars(value.data(), end, msaDepth);
      if (r.ec == std::errc() && r.ptr == end && msaDepth > 0) return 1;
      fprintf(stderr, "--msa-max-depth requires a positive integer\n");
      return -1;
    }
    double* rate = key == "--lm-mask-rate" ? &lmMask : key == "--lm-dropout" ? &lmDropout :
                   key == "--msa-column-mask-rate" ? &msaMask : nullptr;
    if (!rate) return 0;
    char* end = nullptr;
    errno = 0;
    const double p = std::strtod(value.c_str(), &end);
    if (errno || value.empty() || *end || !std::isfinite(p) || p < 0 || p > 1) {
      fprintf(stderr, "%s requires a probability in [0, 1]\n", key.c_str());
      return -1;
    }
    *rate = p;
    return 1;
  }
};

// Default trunk passes under --defaults when --passes is unset:
// biohub's released (Parcae) fold() runs 21 passes (num_loops=20);
// Synthyra's experimental models (600M/300M) run their checkpoint loop count (meta/loops + 1 = 4).
inline int resolvedDefaultPasses(int explicitPasses, bool defaults, bool parcae, int runDefaultPasses) {
  if (explicitPasses > 0) return explicitPasses;
  return defaults && parcae ? runDefaultPasses : 0;
}

inline void inferenceHelp() {
  printf("\nESMFold2 inference options:\n"
         "  --lm-mask-rate=P         mask residue tokens before ESM-C (default 0)\n"
         "  --lm-dropout=P           language-model pair dropout (default 0.3 per pass on released models, 0 on experimental\n"
         "                           ones; explicit value overrides either tier)\n"
         "  --msa-max-depth=N        rows drawn per pass including the query (full models)\n"
         "  --msa-column-mask-rate=P column mask probability (full models)\n"
         "  --distogram-logits       also save raw pair logits as _distogram_logits.npy\n"
         "  --save-distogram         also save the pair probabilities (softmax over the bins) as _distogram.npy, float32,\n"
         "                           as cf-af3 and cf-af2 write it\n"
         "  --confidence-arrays      also save pLDDT, PAE, pTM, ipTM and directional chain scores as .npy\n");
}
