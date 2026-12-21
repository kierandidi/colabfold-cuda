// c++ -std=c++17 -O0 af3/test_dna_inputs.cpp -o /tmp/dna_inputs && /tmp/dna_inputs
#include "src/dna_inputs.h"
#include <cassert>
#include <numeric>

using namespace lf::weights;

// Apply a value gather on the CPU, including its source and destination strides.
// Supplying distinct values for every cell catches accidental role broadcasts.
static void apply(const std::string& line, const std::map<std::string, std::vector<int>>& src,
                  std::vector<int>& values) {
  std::istringstream in(line);
  std::string kind, dst, op, source;
  int total, rank, size[2] = {1, 1}, out, ds[2] = {}, off, ss[2] = {};
  in >> kind >> dst >> total >> op >> rank;
  assert(kind == "p" && op == "v" && (rank == 1 || rank == 2));
  for (int i = 0; i < rank; ++i) in >> size[i];
  in >> out;
  for (int i = 0; i < rank; ++i) in >> ds[i];
  in >> source >> off;
  for (int i = 0; i < rank; ++i) in >> ss[i];
  assert(in && (int)values.size() == total);
  for (int i = 0; i < size[0]; ++i)
    for (int j = 0; j < size[1]; ++j) {
      int& v = values.at(out + i * ds[0] + j * ds[1]);
      assert(v == -1);
      v = src.at(source).at(off + i * ss[0] + j * ss[1]);
    }
}

static void testFamily(bool dde) {
  std::string extra = dde ? "/opendde_dn" : "/protenix_dn";
  std::vector<std::string> scopes = {EVO + "/single_activations", EVO + "/extra_msa_target_feat"};
  if (dde) {
    scopes.insert(scopes.end(), {CONFIDENCE + "/linear_no_bias_s1", CONFIDENCE + "/linear_no_bias_s2",
                                 STRUCTURAL_EXPANDER});
  } else {
    scopes.insert(scopes.end(), {EVO + "/left_single", EVO + "/right_single",
        CONFIDENCE + "/~_embed_features/left_target_feat_project",
        CONFIDENCE + "/~_embed_features/right_target_feat_project"});
  }
  Shapes shapes;
  std::vector<std::string> lines;
  std::map<std::string, std::vector<int>> src;
  for (auto& scope : scopes) {
    bool role = scope == STRUCTURAL_EXPANDER;
    auto key = scope + (role ? "/single_input_role_embedding" : "/weights");
    auto add = [&](std::string name, int width, int base) {
      shapes.shape[name] = {role ? 7 : width, role ? width : 7};
      src[name].resize(7 * width);
      std::iota(src[name].begin(), src[name].end(), base);
    };
    add(key, 447, 0);
    add(scope + extra, 2, 10000);
    lines.push_back("b " + scope + " " + key + " 0 " + std::to_string(449 * 7));
  }
  auto incomplete = shapes;
  incomplete.shape.erase(scopes[0] + extra);
  auto badShape = shapes;
  badShape.shape[scopes[1] + extra][1]++;
  // Same record count and width, but a projection in the wrong scope.
  auto misplaced = incomplete;
  misplaced.shape["unrelated" + extra] = shapes.shape.at(scopes[0] + extra);
  misplaced.shape["unrelated/weights"] = shapes.shape.at(scopes[0] + "/weights");
  auto missingBase = shapes;
  missingBase.shape.erase(scopes[1] + "/weights");
  for (auto malformed : {incomplete, badShape, misplaced, missingBase}) {
    bool rejected = false;
    try { DnaInputs broken(malformed); }
    catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);
  }
  DnaInputs dna(shapes);
  auto wrongWidth = lines;
  wrongWidth[0] = "b wrong " + scopes[0] + "/weights 0 449";
  bool rejected = false;
  try { dna.gather(wrongWidth); } catch (const std::runtime_error&) { rejected = true; }
  assert(rejected);
  auto parts = dna.gather(lines);
  std::map<std::string, std::vector<int>> outputs;
  for (auto& s : scopes) outputs[s].assign(449 * 7, -1);
  for (auto& line : parts) {
    std::istringstream in(line);
    std::string kind, dst;
    in >> kind >> dst;
    apply(line, src, outputs.at(dst));
  }
  for (auto& entry : outputs) {
    bool role = entry.first == STRUCTURAL_EXPANDER;
    for (int i = 0; i < 449; ++i) {
      bool side = i == 31 || i == 63;
      int col = side ? (i == 63) : (i - (i > 31) - (i > 63));
      for (int j = 0; j < 7; ++j) {
        int expect = role ? j * (side ? 2 : 447) + col : col * 7 + j;
        assert(entry.second[role ? j * 449 + i : i * 7 + j] == expect + (side ? 10000 : 0));
      }
    }
  }
}
int main() {
  Shapes legacy;
  legacy.shape[EVO + "/single_activations/weights"] = {447, 384};
  auto prior = legacy.shape;
  const std::vector<std::string> lines = {"m trunk.embedder.targetFeatWidth 447", "b old tensor 0 1"};
  assert(DnaInputs(legacy).gather(lines) == lines && legacy.shape == prior);
  for (bool dna : {true, false}) {
    std::vector<int> seen(447, 0);
    for (int dst = 0; dst < 449; ++dst) {
      int src = inputColumn(dst, dna);
      if (src != -1) ++seen.at(src);
    }
    assert(seen == std::vector<int>(447, 1));
    assert(inputColumn(30, dna) == (dna ? -1 : 30));
    assert(inputColumn(31, dna) == (dna ? 30 : -1));
    assert(inputColumn(62, dna) == (dna ? -1 : 61));
    assert(inputColumn(63, dna) == (dna ? 61 : -1));
    assert(inputColumn(64, dna) == 62 && inputColumn(448, dna) == 446);
    testFamily(dna);
  }
}
