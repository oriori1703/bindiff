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

#include "third_party/zynamics/bindiff/flow_graph.h"
#include "third_party/zynamics/bindiff/match/call_graph.h"
#include "third_party/zynamics/bindiff/match/context.h"

namespace security::bindiff {
namespace {

// Raw bytes say little about a function that is a single basic block: a
// relative jump has the same bytes wherever it is, and goes somewhere else
// each time. Position independent bytes do not have that problem.
bool IsHashCandidate(const FlowGraph* graph) {
  return IsValidCandidate(graph) && graph->GetBasicBlockCount() > 0 &&
         (graph->HasPositionIndependentHash() || !graph->IsTrivial());
}

template <typename HashT>
bool MatchByHash(const FlowGraph* primary_parent,
                 const FlowGraph* secondary_parent, FlowGraphs& flow_graphs_1,
                 FlowGraphs& flow_graphs_2, MatchingContext& context,
                 MatchingSteps& matching_steps,
                 const MatchingStepsFlowGraph& default_steps, HashT hash) {
  FlowGraphIntMap flow_graphs_map_1, flow_graphs_map_2;
  for (FlowGraph* graph : flow_graphs_1) {
    if (IsHashCandidate(graph)) {
      flow_graphs_map_1.emplace(hash(*graph), graph);
    }
  }
  for (FlowGraph* graph : flow_graphs_2) {
    if (IsHashCandidate(graph)) {
      flow_graphs_map_2.emplace(hash(*graph), graph);
    }
  }
  return ::security::bindiff::FindFixedPoints(
      primary_parent, secondary_parent, flow_graphs_map_1, flow_graphs_map_2,
      &context, matching_steps, default_steps);
}

}  // namespace

bool MatchingStepHash::FindFixedPoints(
    const FlowGraph* primary_parent, const FlowGraph* secondary_parent,
    FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
    MatchingContext& context, MatchingSteps& matching_steps,
    const MatchingStepsFlowGraph& default_steps) {
  return MatchByHash(
      primary_parent, secondary_parent, flow_graphs_1, flow_graphs_2, context,
      matching_steps, default_steps,
      [](const FlowGraph& graph) { return graph.GetHash(); });
}

bool MatchingStepHashWithCallees::FindFixedPoints(
    const FlowGraph* primary_parent, const FlowGraph* secondary_parent,
    FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
    MatchingContext& context, MatchingSteps& matching_steps,
    const MatchingStepsFlowGraph& default_steps) {
  return MatchByHash(
      primary_parent, secondary_parent, flow_graphs_1, flow_graphs_2, context,
      matching_steps, default_steps,
      [](const FlowGraph& graph) { return graph.GetHashWithCallees(); });
}

}  // namespace security::bindiff
