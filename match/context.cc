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

#include "third_party/zynamics/bindiff/match/context.h"

#include <cassert>
#include <string>
#include <utility>

#include "third_party/absl/log/check.h"
#include "third_party/zynamics/bindiff/config.h"
#include "third_party/zynamics/bindiff/differ.h"
#include "third_party/zynamics/bindiff/fixed_points.h"
#include "third_party/zynamics/bindiff/flow_graph.h"
#include "third_party/zynamics/bindiff/match/call_graph.h"
#include "third_party/zynamics/bindiff/position_independent.h"
#include "third_party/zynamics/bindiff/statistics.h"

namespace security::bindiff {

void UpdateFixedPointConfidence(FixedPoint& fixed_point) {
  FlowGraphs flow_graphs1, flow_graphs2;
  CHECK(flow_graphs1.insert(fixed_point.GetPrimary()).second);
  CHECK(flow_graphs2.insert(fixed_point.GetSecondary()).second);
  FixedPoints fixed_points;
  CHECK(fixed_points.insert(fixed_point).second);
  Histogram histogram;
  Counts counts;
  GetCountsAndHistogram(flow_graphs1, flow_graphs2, fixed_points, &histogram,
                        &counts);
  Confidences confidences;
  fixed_point.SetConfidence(GetConfidence(histogram, &confidences));
  fixed_point.SetSimilarity(GetSimilarityScore(*fixed_point.GetPrimary(),
                                               *fixed_point.GetSecondary(),
                                               histogram, counts));
}

MatchingContext::MatchingContext(CallGraph& call_graph1, CallGraph& call_graph2,
                                 FlowGraphs& flow_graphs1,
                                 FlowGraphs& flow_graphs2,
                                 FixedPoints& fixed_points)
    : primary_call_graph_(call_graph1),
      secondary_call_graph_(call_graph2),
      primary_flow_graphs_(flow_graphs1),
      secondary_flow_graphs_(flow_graphs2),
      fixed_points_(fixed_points),
      new_fixed_points_() {}

MatchingContext::~MatchingContext() {
  // Cleanup for all the cached features
  for (int i = 0; i < kMaxFeature; ++i) {
    if (features_[i].destructor) {
      features_[i].destructor(features_[i].features);
    }
  }
}

std::pair<FixedPoints::iterator, bool> MatchingContext::AddFixedPoint(
    FlowGraph* primary, FlowGraph* secondary, const std::string& step_name) {
  if (primary->GetFixedPoint() || secondary->GetFixedPoint()) {
    // already a fixed point
    return std::make_pair(fixed_points_.end(), false);
  }
  if (!unmatched_counted_) {
    CountUnmatched();
  }
  const auto available = [](const Counts& counts, uint64_t key) {
    const auto found = counts.find(key);
    return found != counts.end() && found->second > 0;
  };
  uint64_t primary_name = 0;
  uint64_t secondary_name = 0;
  const bool has_primary_name = NameKey(*primary, &primary_name);
  const bool has_secondary_name = NameKey(*secondary, &secondary_name);
  const bool same_name =
      has_primary_name && has_secondary_name && primary_name == secondary_name;
  uint64_t primary_key = 0;
  uint64_t secondary_key = 0;
  const bool has_primary_key = SameCodeKey(*primary, &primary_key);
  const bool has_secondary_key = SameCodeKey(*secondary, &secondary_key);
  const bool same_code =
      has_primary_key && has_secondary_key && primary_key == secondary_key;
  const bool has_primary_in_place = code_in_place_decides_ && has_primary_key;
  const bool has_secondary_in_place =
      code_in_place_decides_ && has_secondary_key;
  const uint64_t primary_in_place =
      has_primary_in_place ? primary->GetHashWithInlinedCallees() : 0;
  const uint64_t secondary_in_place =
      has_secondary_in_place ? secondary->GetHashWithInlinedCallees() : 0;
  const bool same_in_place = has_primary_in_place && has_secondary_in_place &&
                             primary_in_place == secondary_in_place;
  if (step_name != MatchingStep::kFunctionManualName && !same_name) {
    if (names_decide_ &&
        ((has_primary_name &&
          available(unmatched_name_secondary_, primary_name)) ||
         (has_secondary_name &&
          available(unmatched_name_primary_, secondary_name)))) {
      return std::make_pair(fixed_points_.end(), false);
    }
    // Two functions that are the same with their callees in place are the
    // same code, however it was cut into functions.
    if (code_decides_ && !same_code && !same_in_place &&
        ((has_primary_key &&
          available(unmatched_same_code_secondary_, primary_key)) ||
         (has_secondary_key &&
          available(unmatched_same_code_primary_, secondary_key)))) {
      return std::make_pair(fixed_points_.end(), false);
    }
    if (!same_in_place &&
        ((has_primary_in_place &&
          available(unmatched_code_in_place_secondary_, primary_in_place)) ||
         (has_secondary_in_place &&
          available(unmatched_code_in_place_primary_,
                    secondary_in_place)))) {
      return std::make_pair(fixed_points_.end(), false);
    }
  }
  auto insert_position =
      fixed_points_.insert(FixedPoint(primary, secondary, step_name));
  if (!insert_position.second) {
    // already a fixed point
    assert(false && "inconsistent fixed point data");
    return std::make_pair(fixed_points_.end(), false);
  }
  auto* new_fixed_point = const_cast<FixedPoint*>(&*insert_position.first);
  fixed_points_by_primary_[primary->GetEntryPointAddress()] = new_fixed_point;
  fixed_points_by_secondary_[secondary->GetEntryPointAddress()] =
      new_fixed_point;
  CHECK(new_fixed_points_.insert(new_fixed_point).second);
  primary->SetFixedPoint(new_fixed_point);
  secondary->SetFixedPoint(new_fixed_point);
  if (has_primary_key) {
    --unmatched_same_code_primary_[primary_key];
  }
  if (has_secondary_key) {
    --unmatched_same_code_secondary_[secondary_key];
  }
  if (has_primary_in_place) {
    --unmatched_code_in_place_primary_[primary_in_place];
  }
  if (has_secondary_in_place) {
    --unmatched_code_in_place_secondary_[secondary_in_place];
  }
  if (has_primary_name) {
    --unmatched_name_primary_[primary_name];
  }
  if (has_secondary_name) {
    --unmatched_name_secondary_[secondary_name];
  }
  return insert_position;
}

bool MatchingContext::SameCodeKey(const FlowGraph& flow_graph, uint64_t* key) {
  // Leave out what the hash steps leave out, or a function could wait forever
  // for one that is never matched by its code.
  if (!flow_graph.HasPositionIndependentHash() ||
      flow_graph.GetBasicBlockCount() == 0 ||
      (flow_graph.IsTrivial() && flow_graph.IsLibrary())) {
    return false;
  }
  *key = flow_graph.GetHash();
  return true;
}

bool MatchingContext::NameKey(const FlowGraph& flow_graph, uint64_t* key) {
  if (!flow_graph.HasRealName()) {
    return false;
  }
  *key = flow_graph.GetNameKey();
  return true;
}

void MatchingContext::CountUnmatched() {
  unmatched_counted_ = true;
  // Names and code only come first if there are steps that match by them.
  // Someone who turned those off does not want them to decide.
  for (const auto& step : config::Proto().function_matching()) {
    names_decide_ |= step.name() == "function: name hash matching";
    code_decides_ |= step.name() == "function: hash matching";
    // The step that pairs every two functions with the same code in place,
    // so that none waits for the other forever.
    code_in_place_decides_ |= step.name() == "function: code similarity";
  }
  uint64_t key = 0;
  for (const FlowGraph* flow_graph : primary_flow_graphs_) {
    if (flow_graph->GetFixedPoint()) {
      continue;
    }
    if (SameCodeKey(*flow_graph, &key)) {
      ++unmatched_same_code_primary_[key];
      if (code_in_place_decides_) {
        ++unmatched_code_in_place_primary_[
            flow_graph->GetHashWithInlinedCallees()];
      }
    }
    if (NameKey(*flow_graph, &key)) {
      ++unmatched_name_primary_[key];
    }
  }
  for (const FlowGraph* flow_graph : secondary_flow_graphs_) {
    if (flow_graph->GetFixedPoint()) {
      continue;
    }
    if (SameCodeKey(*flow_graph, &key)) {
      ++unmatched_same_code_secondary_[key];
      if (code_in_place_decides_) {
        ++unmatched_code_in_place_secondary_[
            flow_graph->GetHashWithInlinedCallees()];
      }
    }
    if (NameKey(*flow_graph, &key)) {
      ++unmatched_name_secondary_[key];
    }
  }
}

}  // namespace security::bindiff
