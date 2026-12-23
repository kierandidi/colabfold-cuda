// RFD4-Proteina's weights, read natively: af3-any-model's rfd4p/rfd4p.<storage>.bin.zst - NVIDIA's state dict as
// records, read through the weight walk like every other model's blob - and the checkpoint's config.json beside it.
// int8 (what is fetched) is 361 MB against the float32 file's 1.5 GB: the matrices coded per channel and block, the
// rest float16 (converters/quantise.py, as for every model), relative RMS 5.4e-3 against NVIDIA's float32.
//
// 🔴 AND IT USES af3/src/common.cuh's OWN `Json`, not cpp/featurise/json.h's. Both are called
// `Json` at a scope this file can see, and including the second one makes every use ambiguous.
#pragma once
#include "trunk.cuh"
#include <fstream>
#include <map>

namespace rfd4p {

// 🔴 ONE `read`, NOT AN ITERATOR. `std::istreambuf_iterator` walks a file a CHARACTER at a time;
// over 331 MB of shards that alone was most of a cold run, and it looked exactly like the int8
// format being slow to load.
inline std::string readBlob(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }
  const std::streamsize size = in.tellg();
  std::string out((size_t)size, '\0');
  in.seekg(0);
  in.read(out.data(), size);
  return out;
}

/**
 * The architecture scalars, from `dir`/config.json, as `meta/...` entries. Every tensor is
 * registered under `w/<name>` as float32 by loadBlob below - the same names and the same layout
 * the float32 export produces, so nothing downstream can tell which it got.
 */
inline void loadConfigMeta(const std::string& dir) {
  // 🔴 THE ARCHITECTURE SCALARS COME FROM config.json HERE, where the float32 export writes them as
  // `m meta/...` lines. Same keys, same values, so the port sizes itself identically whichever
  // bundle it was given - and no dimension is typed into the CUDA source either way.
  {
    const Json cfgFile = Json::parse(readBlob(dir + "/config.json"));
    const Json* cfg = cfgFile.get("config");
    const Json* nn = cfg ? cfg->get("nn") : nullptr;
    const Json* ae = cfg ? cfg->get("autoencoder_config") : nullptr;
    const Json* nnAe = ae ? ae->get("nn_ae") : nullptr;
    const Json* dec = nnAe ? nnAe->get("decoder") : nullptr;
    const Json* enc = nnAe ? nnAe->get("encoder") : nullptr;
    if (!nn || !dec) { fprintf(stderr, "%s/config.json has no nn/decoder\n", dir.c_str()); lfExit(1); }
    auto num = [](const Json* o, const char* k, double fallback) {
      const Json* v = o ? o->get(k) : nullptr;
      return v && v->t == Json::NUM ? v->num : fallback;
    };
    auto flag = [](const Json* o, const char* k, double fallback) {
      const Json* v = o ? o->get(k) : nullptr;
      return v ? (v->t == Json::BOOL ? (v->num != 0 ? 1.0 : 0.0) : v->num) : fallback;
    };
    auto str = [](const Json* o, const char* k, const char* fallback) -> std::string {
      const Json* v = o ? o->get(k) : nullptr;
      return v && v->t == Json::STR ? v->str : std::string(fallback);
    };
    auto normId = [](const std::string& s) -> double {
      return (s == "layer_norm" || s == "layernorm") ? 1.0 : 0.0;
    };
    auto gateId = [](const std::string& s) -> double {
      return (s == "silu" || s == "swish") ? 1.0 : 0.0;
    };
    auto pairWriteId = [](const std::string& s) -> double {
      return (s == "sum" || s == "outer_sum" || s == "add") ? 1.0 : 0.0;
    };
    const Json* readout = nn->get("sequence_readout");
    const double decLayers = num(dec, "nlayers", 12);
    const double decTokenDim = num(dec, "token_dim", 768);
    const double decHeads = num(dec, "nheads", 12);
    const double decPairDim = num(dec, "pair_repr_dim", 256);
    const double decCondDim = num(dec, "dim_cond", 128);
    const std::pair<const char*, double> meta[] = {
        {"meta/nlayers", num(nn, "nlayers", 14)},
        {"meta/tokenDim", num(nn, "token_dim", 768)},
        {"meta/nheads", num(nn, "nheads", 12)},
        {"meta/pairDim", num(nn, "pair_repr_dim", 384)},
        {"meta/condDim", num(nn, "dim_cond", 256)},
        {"meta/pairCondDim", num(nn, "pair_cond_factory_dim", 256)},
        {"meta/triMultC", num(nn, "tri_mult_c", 256)},
        {"meta/updatePairRepr", flag(nn, "update_pair_repr", 1)},
        {"meta/updatePairEveryN", num(nn, "update_pair_repr_every_n", 2)},
        {"meta/useQkln", flag(nn, "use_qkln", 1)},
        {"meta/useTriMult", flag(nn, "use_tri_mult", 1)},
        {"meta/normType", normId(str(nn, "norm_type", "rmsnorm_torch"))},
        {"meta/triMultGate", gateId(str(nn, "tri_mult_gate", "sigmoid"))},
        {"meta/pairWrite", pairWriteId(str(nn, "pair_write", "hadamard"))},
        {"meta/seqReadoutClasses", num(readout, "num_classes", 147)},
        {"meta/latentDim", num(nnAe, "latent_z_dim", 32)},
        {"meta/decLayers", decLayers},
        {"meta/decTokenDim", decTokenDim},
        {"meta/decHeads", decHeads},
        {"meta/decPairDim", decPairDim},
        {"meta/decCondDim", decCondDim},
        {"meta/decNormType", normId(str(dec, "norm_type", "layer_norm"))},
        {"meta/decoderLayers", decLayers},
        {"meta/decoderTokenDim", decTokenDim},
        {"meta/decoderHeads", decHeads},
        {"meta/decoderPairDim", decPairDim},
        {"meta/decoderCondDim", decCondDim},
        {"meta/nResidueTypes", num(nnAe, "n_residue_types", 147)},
        {"meta/nTokenTypes", num(nnAe, "n_token_types", 7)},
    };
    for (const auto& [key, value] : meta) M.index[key] = Entry{'m', 0, 0, value, 0};
    if (enc) {
      const std::pair<const char*, double> encMeta[] = {
          {"meta/encLayers", num(enc, "nlayers", 12)},
          {"meta/encTokenDim", num(enc, "token_dim", 768)},
          {"meta/encHeads", num(enc, "nheads", 12)},
          {"meta/encPairDim", num(enc, "pair_repr_dim", 0)},
          {"meta/encCondDim", num(enc, "dim_cond", 128)},
          {"meta/encNormType", normId(str(enc, "norm_type", "layer_norm"))},
      };
      for (const auto& [key, value] : encMeta) M.index[key] = Entry{'m', 0, 0, value, 0};
    }
  }
}

/**
 * af3-any-model's rfd4p/rfd4p.<storage>.bin.zst: NVIDIA's state dict as records (`a.b.c` scope `a.b`, name `c`), read
 * through the weight walk - each record whole under `w/a.b.c`, an int8 one decoded on the device - and the scalars
 * from the config.json published beside it. Every tensor, the encoder's included.
 */
inline void loadBlob(const std::string& dir) {
  loadConfigMeta(dir);
  M.loadBundle(dir, "", [&](const std::map<std::string, std::vector<long long>>& shapes) {
    std::vector<std::string> lines;
    for (const auto& [rec, shape] : shapes) {
      const size_t slash = rec.rfind('/');
      if (slash == std::string::npos || !rec.compare(0, 9, "__meta__/")) continue;
      long long n = 1;
      for (long long d : shape) n *= d;
      lines.push_back("b w/" + rec.substr(0, slash) + "." + rec.substr(slash + 1) + " " + rec + " 0 " + std::to_string(n));
    }
    return lines;
  });
}

}  // namespace rfd4p
