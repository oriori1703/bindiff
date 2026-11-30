// Copyright 2011-2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "third_party/zynamics/bindiff/match/function_name_hash.h"

#include <cstdint>

#include "third_party/zynamics/bindiff/flow_graph.h"
#include "third_party/zynamics/bindiff/match/call_graph.h"
#include "third_party/zynamics/bindiff/match/context.h"
#include "third_party/zynamics/bindiff/position_independent.h"

namespace security::bindiff {

bool MatchingStepName::FindFixedPoints(
    const FlowGraph* primary_parent, const FlowGraph* secondary_parent,
    FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
    MatchingContext& context, MatchingSteps& matching_steps,
    const MatchingStepsFlowGraph& default_steps) {
  // Match on the demangled name where there is one, as it stays the same
  // across compilers and their mangling schemes. Several symbols can demangle
  // to the same text, and those are told apart by their raw names. A 64-bit
  // hash stands in for the name: a collision would pair two functions with
  // different names.
  return FindFixedPointsInGroups(
      primary_parent, secondary_parent, flow_graphs_1, flow_graphs_2, context,
      matching_steps, default_steps,
      // IsValidCandidate() is left out on purpose: this is one of the few
      // steps that can match functions without a body.
      [](const FlowGraph* graph) {
        return !graph->GetFixedPoint() && graph->HasRealName();
      },
      [](const FlowGraph& graph) { return graph.GetNameKey(); },
      [](const FlowGraph& graph) { return GetStableHash(graph.GetName()); },
      // Functions without a name go on to the steps after this one.
      /*forward_non_candidates=*/true,
      // Copies of a name that differ in the number behind it and in their
      // code: in the order the numbers were given in.
      /*pair_rest_in_order=*/true);
}

}  // namespace security::bindiff
