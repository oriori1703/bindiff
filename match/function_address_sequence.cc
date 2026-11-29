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

#include "third_party/zynamics/bindiff/match/function_address_sequence.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include "third_party/zynamics/bindiff/differ.h"
#include "third_party/zynamics/bindiff/fixed_points.h"
#include "third_party/zynamics/bindiff/flow_graph.h"
#include "third_party/zynamics/bindiff/match/call_graph.h"
#include "third_party/zynamics/bindiff/match/context.h"
#include "third_party/zynamics/bindiff/match/flow_graph.h"
#include "third_party/zynamics/bindiff/match/function_hash.h"
#include "third_party/zynamics/bindiff/statistics.h"

namespace security::bindiff {

bool MatchingStepSequence::FindFixedPoints(
    const FlowGraph* primary_parent, const FlowGraph* secondary_parent,
    FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
    MatchingContext& context, MatchingSteps& matching_steps,
    const MatchingStepsFlowGraph& default_steps) {
  // Position is all that is left to go by here, so make sure at least that
  // functions with the same code are taken for each other and not for a
  // neighbor: pair those first, in address order.
  bool discovered = false;
  const MatchingStep* step = matching_steps.front();
  using SameCode = std::map<uint64_t, std::vector<FlowGraph*>>;
  const auto group_by_hash = [](const FlowGraphs& flow_graphs) {
    SameCode same_code;
    for (FlowGraph* flow_graph : flow_graphs) {
      if (flow_graph->GetBasicBlockCount() && IsValidCandidate(flow_graph) &&
          flow_graph->HasPositionIndependentHash()) {
        same_code[CombineHashWithRealName(*flow_graph, flow_graph->GetHash())]
            .push_back(flow_graph);
      }
    }
    return same_code;
  };
  const SameCode same_code_1 = group_by_hash(flow_graphs_1);
  const SameCode same_code_2 = group_by_hash(flow_graphs_2);
  for (const auto& [hash, primary] : same_code_1) {
    const auto found = same_code_2.find(hash);
    if (found == same_code_2.end()) {
      continue;
    }
    const auto& secondary = found->second;
    for (size_t i = 0; i < primary.size() && i < secondary.size(); ++i) {
      if (auto [fixed_point_it, inserted] =
              context.AddFixedPoint(primary[i], secondary[i], step->name());
          inserted) {
        FixedPoint& fixed_point = const_cast<FixedPoint&>(*fixed_point_it);
        FindFixedPointsBasicBlock(&fixed_point, &context, default_steps);
        UpdateFixedPointConfidence(fixed_point);
        discovered = true;
      }
    }
  }

  FlowGraphIntMap flow_graphs_map_1;
  FlowGraphIntMap flow_graphs_map_2;
  GetUnmatchedFlowGraphsByAddress(flow_graphs_1, flow_graphs_map_1);
  GetUnmatchedFlowGraphsByAddress(flow_graphs_2, flow_graphs_map_2);
  return ::security::bindiff::FindFixedPoints(
             primary_parent, secondary_parent, flow_graphs_map_1,
             flow_graphs_map_2, &context, matching_steps, default_steps) ||
         discovered;
}

void MatchingStepSequence::GetUnmatchedFlowGraphsByAddress(
    const FlowGraphs& flow_graphs, FlowGraphIntMap& flow_graphs_map) {
  flow_graphs_map.clear();
  FlowGraphIntMap sorted_by_size;
  uint64_t sequence = 0;
  for (FlowGraph* flow_graph : flow_graphs) {
    // TODO(cblichmann): kLCS for most similar sequence of raw bytes?
    if (flow_graph->GetBasicBlockCount() && IsValidCandidate(flow_graph)) {
      Counts counts;
      Count(*flow_graph, &counts);
      // This should sort by number of instructions first and address second.
      const uint64_t feature =
          1000 * (counts[Counts::kInstructionsLibrary] +
                  counts[Counts::kInstructionsNonLibrary]) +
          sequence;
      sorted_by_size.emplace(feature, flow_graph);
    }
    ++sequence;
  }

  sequence = 0;
  for (auto it = sorted_by_size.rbegin(), end = sorted_by_size.rend();
       it != end; ++it, ++sequence) {
    flow_graphs_map.emplace(sequence, it->second);
  }
}

}  // namespace security::bindiff
