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

#include <map>
#include <string_view>
#include <utility>

#include "third_party/zynamics/bindiff/flow_graph.h"
#include "third_party/zynamics/bindiff/match/call_graph.h"
#include "third_party/zynamics/bindiff/match/context.h"
#include "third_party/zynamics/binexport/util/hash.h"

namespace security::bindiff {
namespace {

// Keep the existing traversal order for distinct hashes. A hash collision
// must not make two different symbols candidates for a name match.
using NameKey = std::pair<uint32_t, std::string_view>;
using NameMap = std::multimap<NameKey, FlowGraph*>;

NameMap IndexNames(const FlowGraphs& graphs) {
  NameMap names;
  for (FlowGraph* graph : graphs) {
    if (!graph->GetFixedPoint() && graph->HasRealName()) {
      const auto& name = graph->GetGoodName();
      names.emplace(NameKey{GetSdbmHash(name), name}, graph);
    }
  }
  return names;
}

}  // namespace

bool MatchingStepName::FindFixedPoints(
    const FlowGraph* primary_parent, const FlowGraph* secondary_parent,
    FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
    MatchingContext& context, MatchingSteps& matching_steps,
    const MatchingStepsFlowGraph& default_steps) {
  auto flow_graphs_map_1 = IndexNames(flow_graphs_1);
  auto flow_graphs_map_2 = IndexNames(flow_graphs_2);
  return ::security::bindiff::FindFixedPoints(
      primary_parent, secondary_parent, flow_graphs_map_1, flow_graphs_map_2,
      &context, matching_steps, default_steps);
}

}  // namespace security::bindiff
