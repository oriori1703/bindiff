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

#include "third_party/zynamics/bindiff/match/function_hash.h"

#include <cstdint>

#include "third_party/zynamics/bindiff/flow_graph.h"
#include "third_party/zynamics/bindiff/match/call_graph.h"
#include "third_party/zynamics/bindiff/match/context.h"
#include "third_party/zynamics/bindiff/position_independent.h"

namespace security::bindiff {
namespace {

// Raw bytes say little about a function that is a single basic block: a
// relative jump has the same bytes wherever it is, and goes somewhere else
// each time. Position independent bytes do not have that problem.
bool IsHashCandidate(const FlowGraph* graph) {
  return IsValidCandidate(graph) && graph->GetBasicBlockCount() > 0 &&
         (graph->HasPositionIndependentHash() || !graph->IsTrivial());
}

}  // namespace

uint64_t CombineHashWithRealName(const FlowGraph& flow_graph, uint64_t hash) {
  return flow_graph.HasRealName()
             ? CombineStableHash(hash, GetStableHash(flow_graph.GetGoodName()))
             : hash;
}

bool MatchingStepHash::FindFixedPoints(
    const FlowGraph* primary_parent, const FlowGraph* secondary_parent,
    FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
    MatchingContext& context, MatchingSteps& matching_steps,
    const MatchingStepsFlowGraph& default_steps) {
  // Functions with the same bytes may still call different functions. Only
  // those whose callees are the same, as far as the callees are matched or
  // known by now, are taken for each other.
  return FindFixedPointsInGroups(
      primary_parent, secondary_parent, flow_graphs_1, flow_graphs_2, context,
      matching_steps, default_steps, &IsHashCandidate,
      [](const FlowGraph& graph) {
        return CombineHashWithRealName(graph, graph.GetHash());
      },
      [](const FlowGraph& graph) { return graph.GetHashWithMatchedCallees(); });
}

bool MatchingStepHashWithCallees::FindFixedPoints(
    const FlowGraph* primary_parent, const FlowGraph* secondary_parent,
    FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
    MatchingContext& context, MatchingSteps& matching_steps,
    const MatchingStepsFlowGraph& default_steps) {
  return FindFixedPointsInGroups(
      primary_parent, secondary_parent, flow_graphs_1, flow_graphs_2, context,
      matching_steps, default_steps, &IsHashCandidate,
      [](const FlowGraph& graph) {
        return CombineHashWithRealName(graph, graph.GetHashWithCallees());
      },
      [](const FlowGraph&) { return uint64_t{0}; });
}

bool MatchingStepHashWithInlinedCallees::FindFixedPoints(
    const FlowGraph* primary_parent, const FlowGraph* secondary_parent,
    FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
    MatchingContext& context, MatchingSteps& matching_steps,
    const MatchingStepsFlowGraph& default_steps) {
  return FindFixedPointsInGroups(
      primary_parent, secondary_parent, flow_graphs_1, flow_graphs_2, context,
      matching_steps, default_steps,
      [](const FlowGraph* graph) {
        return IsHashCandidate(graph) && graph->HasPositionIndependentHash();
      },
      [](const FlowGraph& graph) {
        return CombineHashWithRealName(graph,
                                       graph.GetHashWithInlinedCallees());
      },
      [](const FlowGraph& graph) { return graph.GetHashWithMatchedCallees(); });
}

}  // namespace security::bindiff
