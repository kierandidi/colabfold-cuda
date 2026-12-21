// Synthyra's 600M/300M releases retain the Fast trunk/diffusion layouts but
// remove Parcae/coda/LM-encoder layers and widen the two distance heads.
// Keep the value-verified shared walk; replace only these documented tensors.
#pragma once
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

inline std::vector<std::string> walk_esmfold2_small(
    const std::map<std::string, std::vector<long long>>& shapes, bool lm600m) {
  using Shape = std::vector<long long>;
  struct Replacement { std::string source; Shape shape; };
  const long long width = lm600m ? 1152 : 960, states = lm600m ? 37 : 31;
  const std::map<std::string, Replacement> replacements = {
    {"f/lm/combine", {"lm/combine", {states}}},
    {"f/lm/norm/scale", {"lm/lm_norm.scale", {width}}},
    {"f/lm/norm/offset", {"lm/lm_norm.offset", {width}}},
    {"f/lm/projection/weights", {"lm/lm_projection.weights", {width, 256}}},
    {"f/distogram/weights", {"diffuser/distogram_head/half_logits/weights", {256, 128}}},
    {"f/distogram/bias", {"diffuser/distogram_head/half_logits/bias", {128}}},
    {"f/confidence/distanceEmbedding", {"diffuser/confidence_head/~_boltz2_reembed/distogram_feat_project/weights", {128, 256}}},
    {"f/confidence/boundaries", {"diffuser/confidence_head/distogram_boundaries", {127}}},
  };
  const std::map<std::string, std::string> metadata = {
    {"meta/distogramBins", "128"}, {"meta/codaBlocks", "0"},
    {"meta/lmEncoderBlocks", "0"}, {"meta/msaFeatures", "0"},
    {"meta/lmDropout", "0"},
    {"meta/samplerSteps", "15"}, {"meta/samplerGamma0", "0.605"},
    {"meta/samplerGammaMin", "1.107"}, {"meta/samplerNoiseScale", "0.901"},
    {"meta/samplerStepScale", "1.638"}, {"meta/samplerRho", "8"},
  };
  std::vector<std::string> out;
  for (const auto& line : walk_esmfold2_fast()) {
    std::istringstream in(line); char kind; std::string name; in >> kind >> name;
    std::string tensor = name.substr(0, name.find('#'));
    if (tensor.compare(0, 7, "f/coda/") == 0 || tensor.compare(0, 12, "f/lmEncoder/") == 0 ||
        tensor.compare(0, 21, "f/confidence/paeNorm/") == 0 ||
        tensor == "f/readout" || tensor == "f/recycle/decay" || replacements.count(tensor)) continue;
    auto meta = metadata.find(name);
    out.push_back(meta == metadata.end() ? line : "m " + name + " " + meta->second);
  }
  for (const auto& [target, replacement] : replacements) {
    auto found = shapes.find(replacement.source);
    if (found == shapes.end() || found->second != replacement.shape)
      throw std::runtime_error("unexpected small ESM tensor shape: " + replacement.source);
    const auto& dims = replacement.shape;
    out.push_back("m " + target + "#r " + std::to_string(dims.size()));
    long long n = 1;
    for (size_t k = 0; k < dims.size(); ++k) {
      n *= dims[k]; out.push_back("m " + target + "#" + std::to_string(k) + " " + std::to_string(dims[k]));
    }
    out.push_back("b " + target + " " + replacement.source + " 0 " + std::to_string(n));
  }
  return out;
}

// Biohub's ESMFold2.1 / ESMFold2.1-Fast keep 2.0's exact tensor layout (with a
// retrained confidence head) but ship config.json with num_loops=20 (21 trunk
// passes) and structure_head.inference_num_steps=68. Override only those two
// release metadata lines on top of the value-verified 2.0 walk.
inline std::vector<std::string> walk_esmfold2_1(bool fast) {
  const std::map<std::string, std::string> metadata = {
    {"meta/loops", "20"},
    {"meta/samplerSteps", "68"},
  };
  const auto& base = fast ? walk_esmfold2_fast() : walk_esmfold2();
  std::vector<std::string> out;
  out.reserve(base.size());
  for (const auto& line : base) {
    std::istringstream in(line); char kind; std::string name; in >> kind >> name;
    auto meta = kind == 'm' ? metadata.find(name) : metadata.end();
    out.push_back(meta == metadata.end() ? line : "m " + name + " " + meta->second);
  }
  return out;
}

inline bool is_known_esmfold2_base(const std::string& base) {
  return base == "esmfold2" || base == "esmfold2_fast" ||
         base == "esmfold2_1" || base == "esmfold2_1_fast" ||
         base == "esmfold2_lm600m" || base == "esmfold2_lm300m";
}

inline std::vector<std::string> walk_esmfold2_for_base(
    const std::string& base, const std::map<std::string, std::vector<long long>>& shapes) {
  if (base == "esmfold2") return walk_esmfold2();
  if (base == "esmfold2_fast") return walk_esmfold2_fast();
  if (base == "esmfold2_1") return walk_esmfold2_1(false);
  if (base == "esmfold2_1_fast") return walk_esmfold2_1(true);
  if (base == "esmfold2_lm600m" || base == "esmfold2_lm300m")
    return walk_esmfold2_small(shapes, base == "esmfold2_lm600m");
  throw std::runtime_error("no weight walk for " + base);
}
