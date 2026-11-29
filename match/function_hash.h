// Copyright 2011-2024 Google LLC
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

#ifndef MATCH_FUNCTION_HASH_H_
#define MATCH_FUNCTION_HASH_H_

#include "third_party/zynamics/bindiff/match/call_graph.h"

namespace security::bindiff {

// Returns `hash` for a function that has no real name, and a value that also
// covers the name for one that has. The steps below match on this, so that
// two functions with different real names are not taken for each other
// because they have the same code. Matching those is up to the name step.
uint64_t CombineHashWithRealName(const FlowGraph& flow_graph, uint64_t hash);

// Matches functions based on a hash of the function bytes, see
// FlowGraph::GetHash(). Two functions matched by this algorithm are identical
// on the byte level, up to the addresses they refer to where the hash is
// position independent.
class MatchingStepHash : public MatchingStep {
 public:
  MatchingStepHash()
      : MatchingStep("function: hash matching", "Function: Hash") {}

  bool FindFixedPoints(const FlowGraph* primary_parent,
                       const FlowGraph* secondary_parent,
                       FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
                       MatchingContext& context, MatchingSteps& matching_steps,
                       const MatchingStepsFlowGraph& default_steps) override;
};

// Like MatchingStepHash, but the hash also covers the functions called, see
// FlowGraph::GetHashWithCallees(). Among functions with the same bytes this
// tells apart the ones that call different functions.
class MatchingStepHashWithCallees : public MatchingStep {
 public:
  MatchingStepHashWithCallees()
      : MatchingStep("function: hash matching (with callees)",
                     "Function: Hash with Callees") {}

  bool FindFixedPoints(const FlowGraph* primary_parent,
                       const FlowGraph* secondary_parent,
                       FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
                       MatchingContext& context, MatchingSteps& matching_steps,
                       const MatchingStepsFlowGraph& default_steps) override;
};

// Like MatchingStepHash, but on the bytes with small callees put in the place
// of the calls to them, see FlowGraph::GetHashWithInlinedCallees(). This
// matches functions that an outliner cut differently in the two binaries.
class MatchingStepHashWithInlinedCallees : public MatchingStep {
 public:
  MatchingStepHashWithInlinedCallees()
      : MatchingStep("function: hash matching (callees inlined)",
                     "Function: Hash with Callees Inlined") {}

  bool FindFixedPoints(const FlowGraph* primary_parent,
                       const FlowGraph* secondary_parent,
                       FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
                       MatchingContext& context, MatchingSteps& matching_steps,
                       const MatchingStepsFlowGraph& default_steps) override;
};

}  // namespace security::bindiff

#endif  // MATCH_FUNCTION_HASH_H_
