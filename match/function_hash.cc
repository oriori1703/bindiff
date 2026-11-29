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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include "third_party/zynamics/bindiff/flow_graph.h"
#include "third_party/zynamics/bindiff/match/call_graph.h"
#include "third_party/zynamics/bindiff/match/context.h"
#include "third_party/zynamics/bindiff/position_independent.h"

namespace security::bindiff {
namespace {

// Functions of one side that share a hash, in address order.
using Group = std::vector<FlowGraph*>;
using Groups = std::map<uint64_t, Group>;

// Raw bytes say little about a function that is a single basic block: a
// relative jump has the same bytes wherever it is, and goes somewhere else
// each time. Position independent bytes do not have that problem.
bool IsHashCandidate(const FlowGraph* graph) {
  return IsValidCandidate(graph) && graph->GetBasicBlockCount() > 0 &&
         (graph->HasPositionIndependentHash() || !graph->IsTrivial());
}

template <typename HashT>
Groups GroupByHash(const FlowGraphs& flow_graphs, HashT hash) {
  Groups groups;
  for (FlowGraph* graph : flow_graphs) {
    if (IsHashCandidate(graph)) {
      groups[CombineHashWithRealName(*graph, hash(*graph))].push_back(graph);
    }
  }
  return groups;
}

void RemoveMatched(Group* group) {
  group->erase(std::remove_if(group->begin(), group->end(),
                              [](const FlowGraph* graph) {
                                return graph->GetFixedPoint() != nullptr;
                              }),
               group->end());
}

bool AddMatch(FlowGraph* primary, FlowGraph* secondary,
              const MatchingStep& step, MatchingContext& context,
              const MatchingStepsFlowGraph& default_steps) {
  const auto [fixed_point_it, inserted] =
      context.AddFixedPoint(primary, secondary, step.name());
  if (!inserted) {
    return false;
  }
  FixedPoint& fixed_point = const_cast<FixedPoint&>(*fixed_point_it);
  FindFixedPointsBasicBlock(&fixed_point, &context, default_steps);
  UpdateFixedPointConfidence(fixed_point);
  return true;
}

// Pairs the members of two groups in address order.
bool MatchInOrder(const Group& primary, const Group& secondary,
                  const MatchingStep& step, MatchingContext& context,
                  const MatchingStepsFlowGraph& default_steps) {
  bool discovered = false;
  for (size_t i = 0; i < primary.size() && i < secondary.size(); ++i) {
    discovered |=
        AddMatch(primary[i], secondary[i], step, context, default_steps);
  }
  return discovered;
}

// Matches functions that have the same hash on both sides. `hash` is the
// feature. Functions that share it are first handed to the remaining steps,
// which may tell them apart by where they sit in the call graph. What those
// steps leave is split further by `refine`, and functions that still cannot
// be told apart are paired in address order: they are the same code, so the
// worst that happens is that one copy is taken for another.
//
// The edge based steps drop every function that has no call graph edge they
// can use, so without this a group of identical functions mostly stayed
// unmatched here and was paired with unrelated functions further down.
template <typename HashT, typename RefineT>
bool MatchByHash(const FlowGraph* primary_parent,
                 const FlowGraph* secondary_parent, FlowGraphs& flow_graphs_1,
                 FlowGraphs& flow_graphs_2, MatchingContext& context,
                 MatchingSteps& matching_steps,
                 const MatchingStepsFlowGraph& default_steps, HashT hash,
                 RefineT refine) {
  const MatchingStep& step = *matching_steps.front();
  matching_steps.pop_front();

  Groups groups_1 = GroupByHash(flow_graphs_1, hash);
  Groups groups_2 = GroupByHash(flow_graphs_2, hash);
  bool discovered = false;
  for (auto& [key, primary] : groups_1) {
    const auto found = groups_2.find(key);
    if (found == groups_2.end()) {
      continue;
    }
    Group& secondary = found->second;
    if (primary.size() == 1 && secondary.size() == 1) {
      discovered |= AddMatch(primary.front(), secondary.front(), step, context,
                             default_steps);
      continue;
    }

    if (!matching_steps.empty()) {
      MatchingStep* drill_down_step = matching_steps.front();
      FlowGraphs drill_down_1(primary.begin(), primary.end());
      FlowGraphs drill_down_2(secondary.begin(), secondary.end());
      discovered |= drill_down_step->FindFixedPoints(
          primary_parent, secondary_parent, drill_down_1, drill_down_2,
          context, matching_steps, default_steps);
      matching_steps.push_front(drill_down_step);
      RemoveMatched(&primary);
      RemoveMatched(&secondary);
    }

    Groups refined_1, refined_2;
    for (FlowGraph* graph : primary) {
      refined_1[refine(*graph)].push_back(graph);
    }
    for (FlowGraph* graph : secondary) {
      refined_2[refine(*graph)].push_back(graph);
    }
    for (const auto& [refined_key, refined_primary] : refined_1) {
      if (const auto refined_found = refined_2.find(refined_key);
          refined_found != refined_2.end()) {
        discovered |= MatchInOrder(refined_primary, refined_found->second,
                                   step, context, default_steps);
      }
    }
  }
  return discovered;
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
  return MatchByHash(
      primary_parent, secondary_parent, flow_graphs_1, flow_graphs_2, context,
      matching_steps, default_steps,
      [](const FlowGraph& graph) { return graph.GetHash(); },
      [](const FlowGraph& graph) { return graph.GetHashWithMatchedCallees(); });
}

bool MatchingStepHashWithCallees::FindFixedPoints(
    const FlowGraph* primary_parent, const FlowGraph* secondary_parent,
    FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
    MatchingContext& context, MatchingSteps& matching_steps,
    const MatchingStepsFlowGraph& default_steps) {
  return MatchByHash(
      primary_parent, secondary_parent, flow_graphs_1, flow_graphs_2, context,
      matching_steps, default_steps,
      [](const FlowGraph& graph) { return graph.GetHashWithCallees(); },
      [](const FlowGraph&) { return uint64_t{0}; });
}

}  // namespace security::bindiff
