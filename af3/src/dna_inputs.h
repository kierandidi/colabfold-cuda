// The 31-class AF3 features share the RNA and DNA unknown. New Protenix,
// Mol-1 and OpenDDE bundles carry the missing rows alongside the old matrices.
// Assemble the exact conditioning order here so the diffusion LayerNorm can
// consume the same features as the trunk, including both DNA unknown columns.
#pragma once
#include "../../cpp/featurise/af3_weights.h"
#include <sstream>

namespace lf::weights {
#ifdef __CUDACC__
__host__ __device__
#endif
inline int inputColumn(int dst, bool dna) {
  // [restype 31, DN, profile 31, DN, deletion mean, atom embedding 384].
  // -1 is an inactive column. The profile may be fractional.
  if (dst == 31 || dst == 63) return dna ? (dst == 31 ? 30 : 61) : -1;
  if (dna && (dst == 30 || dst == 62)) return -1;
  return dst - (dst > 31) - (dst > 63);
}

struct DnaInputs {
  struct Source { std::string extra; bool roles; long long width; };
  std::map<std::string, Source> inputs;

  // Inspect the actual bundle, never infer extra rows from a model name alone.
  explicit DnaInputs(Shapes& shapes) {
    std::set<std::string> px, dde;
    for (auto& entry : shapes.shape) {
      const auto& name = entry.first;
      auto pos = name.rfind('/');
      if (pos == std::string::npos) continue;
      auto leaf = name.substr(pos + 1);
      if (leaf == "protenix_dn") px.insert(name.substr(0, pos));
      else if (leaf == "opendde_dn") dde.insert(name.substr(0, pos));
      else continue;
      bool roles = name == STRUCTURAL_EXPANDER + "/opendde_dn";
      auto key = name.substr(0, pos + 1) + (roles ? "single_input_role_embedding" : "weights");
      auto base = shapes.shape.find(key);
      if (base == shapes.shape.end()) throw std::runtime_error("missing DNA projection " + key);
      const auto& dims = base->second;
      int axis = roles ? 1 : 0;
      const auto& side = entry.second;
      if (dims.size() != 2 || side.size() != 2 || dims[axis] != 447 || side[axis] != 2 ||
          dims[1-axis] != side[1-axis] || dims[1-axis] <= 0)
        throw std::runtime_error("invalid DNA input shape for " + name);
      inputs.emplace(key, Source{name, roles, static_cast<long long>(dims[1-axis])});
    }
    if (inputs.empty()) return;
    // A same-sized set of unrelated projections cannot replace a missing one.
    std::set<std::string> expected{EVO + "/single_activations", EVO + "/extra_msa_target_feat"};
    if (dde.empty()) {
      expected.insert({EVO + "/left_single", EVO + "/right_single",
                       CONFIDENCE + "/~_embed_features/left_target_feat_project",
                       CONFIDENCE + "/~_embed_features/right_target_feat_project"});
    } else {
      expected.insert({CONFIDENCE + "/linear_no_bias_s1", CONFIDENCE + "/linear_no_bias_s2",
                       STRUCTURAL_EXPANDER});
    }
    if ((!px.empty() && !dde.empty()) || (dde.empty() ? px : dde) != expected)
      throw std::runtime_error("incomplete or misplaced DNA input records");
    for (const auto& item : inputs) shapes.shape.at(item.first)[item.second.roles ? 1 : 0] = 449;
  }

  // Use the existing gather operation. OpenDDE adds a learned vector per
  // structural role, where the feature dimension is on the other axis.
  std::vector<std::string> gather(std::vector<std::string> lines) const {
    if (inputs.empty()) return lines;
    std::set<std::string> seen;
    std::vector<std::string> out;
    for (auto& line : lines) {
      std::string kind, dst, src;
      std::istringstream fields(line);
      fields >> kind >> dst >> src;
      auto it = inputs.find(src);
      if (kind != "b" || it == inputs.end()) { out.push_back(std::move(line)); continue; }
      long long offset, total;
      if (!(fields >> offset >> total) || offset || total <= 0 || total % 449 || total / 449 != it->second.width)
        throw std::runtime_error("invalid DNA projection slice for " + src);
      seen.insert(src);
      auto part = [&](int dest, int start, int count, bool extra) {
        long long width = total / 449;
        const auto& name = extra ? it->second.extra : src;
        std::ostringstream s;
        s << "p " << dst << " " << total << " v ";
        if (it->second.roles)
          s << "2 " << width << " " << count << " " << dest << " 449 1 " << name << " " << start
            << (extra ? " 2 1" : " 447 1");
        else
          s << "1 " << count * width << " " << dest * width << " 1 " << name << " " << start * width << " 1";
        out.push_back(s.str());
      };
      part(0, 0, 31, false);
      part(31, 0, 1, true);
      part(32, 31, 31, false);
      part(63, 1, 1, true);
      part(64, 62, 385, false);
    }
    if (seen.size() != inputs.size()) throw std::runtime_error("unused DNA input records");
    return out;
  }
};
}  // namespace lf::weights
