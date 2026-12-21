#pragma once

namespace ef2_policy {

// Biohub's ESMFold2Processor.fold() runs num_loops=20 (range(num_loops + 1) = 21 trunk passes),
// overriding the checkpoint config's model.forward() fallback (num_loops=3 -> 4 passes) on
// released Parcae models. Synthyra's experimental small models (!parcae, 600M/300M) default to
// their checkpoint loop count (meta/loops + 1 = 4).
constexpr int RUN_DEFAULT_PASSES = 21;

// Choose trunk pass count for a fold:
//   - warm-up folds stay bounded at 2 passes so kernel warm-up never wastes time on 21 passes;
//   - explicit --passes=N always wins on real folds and oracle checks;
//   - --oracle checks preserve the bundle's meta/loops + 1 (or 4) seam count when --passes is unset;
//   - normal folds default to RUN_DEFAULT_PASSES (21) on released Parcae models (matching Biohub's
//     processor defaults alongside the port's 200-step sampler and 0.3 lm_dropout defaults), and
//     to meta/loops + 1 (4) on experimental small models (!parcae).
inline int resolveTrunkPasses(int requestedPasses, bool oracleCheck, bool warm,
                              bool hasMetaLoops, int metaLoops, bool parcae = true) {
  if (warm) return 2;
  if (requestedPasses > 0) return requestedPasses;
  if (oracleCheck || !parcae) return hasMetaLoops ? metaLoops + 1 : 4;
  return RUN_DEFAULT_PASSES;
}

}  // namespace ef2_policy
