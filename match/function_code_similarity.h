// Copyright 2026 Google LLC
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

#ifndef MATCH_FUNCTION_CODE_SIMILARITY_H_
#define MATCH_FUNCTION_CODE_SIMILARITY_H_

#include <cstdint>
#include <vector>

#include "third_party/zynamics/bindiff/match/call_graph.h"

namespace security::bindiff {

// Returns how much two sorted sequences of instruction words have in common:
// twice the number of words they share, counting repeated words as often as
// both have them, over the number of words of both. 1.0 for the same words,
// 0.0 for none in common or two empty sequences.
double GetWordSimilarity(const std::vector<uint32_t>& one,
                         const std::vector<uint32_t>& two);

// Returns GetWordSimilarity() of the position independent instruction words
// of two functions, see FlowGraph::GetInlinedWords(), or a negative value if
// either has none to compare.
double GetCodeSimilarity(const FlowGraph& primary, const FlowGraph& secondary);

// What the steps that go by position alone require of GetCodeSimilarity()
// where it is available, see MatchingStep::requires_similar_code().
inline constexpr double kMinCodeSimilarityForPosition = 0.5;

// Matches the functions that the more specific steps left over by what their
// code has in common, where the hash is position independent. Functions with
// the same code are paired in address order. Of the others, two are matched
// if each is the other's most similar function by a clear margin and they
// share most of their instructions. The steps after this one go by position
// alone and would pair what is left without looking at it.
class MatchingStepCodeSimilarity : public MatchingStep {
 public:
  MatchingStepCodeSimilarity()
      : MatchingStep("function: code similarity",
                     "Function: Code Similarity") {}

  bool FindFixedPoints(const FlowGraph* primary_parent,
                       const FlowGraph* secondary_parent,
                       FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
                       MatchingContext& context, MatchingSteps& matching_steps,
                       const MatchingStepsFlowGraph& default_steps) override;
};

}  // namespace security::bindiff

#endif  // MATCH_FUNCTION_CODE_SIMILARITY_H_
