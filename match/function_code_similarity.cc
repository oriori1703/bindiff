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

#include "third_party/zynamics/bindiff/match/function_code_similarity.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "third_party/zynamics/bindiff/fixed_points.h"
#include "third_party/zynamics/bindiff/flow_graph.h"
#include "third_party/zynamics/bindiff/match/call_graph.h"
#include "third_party/zynamics/bindiff/match/context.h"
#include "third_party/zynamics/bindiff/match/flow_graph.h"

namespace security::bindiff {
namespace {

// Two functions are matched by similarity if they share at least this much,
// have at least this many instructions, and are closer to each other than to
// any other candidate by at least the margin.
constexpr double kMinSimilarity = 0.6;
constexpr size_t kMinWords = 4;
constexpr double kMinMargin = 0.02;

struct Candidate {
  FlowGraph* flow_graph;
  std::vector<uint32_t> words;
  // The most similar candidate of the other side, and the runner-up's score.
  int best = -1;
  double best_similarity = -1.0;
  double second_similarity = -1.0;
};

bool IsCandidate(const FlowGraph* flow_graph) {
  return IsValidCandidate(flow_graph) &&
         flow_graph->HasPositionIndependentHash() &&
         flow_graph->GetBasicBlockCount() > 0;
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

std::vector<Candidate> GetCandidates(const FlowGraphs& flow_graphs) {
  std::vector<Candidate> candidates;
  for (FlowGraph* flow_graph : flow_graphs) {
    if (!IsCandidate(flow_graph)) {
      continue;
    }
    std::vector<uint32_t> words = flow_graph->GetInlinedWords();
    if (words.size() >= kMinWords) {
      candidates.push_back({flow_graph, std::move(words)});
    }
  }
  // By size, so that the ones worth comparing are next to each other. The
  // input is in address order, which decides between equals.
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const Candidate& one, const Candidate& two) {
                     return one.words.size() < two.words.size();
                   });
  return candidates;
}

void Consider(Candidate* candidate, int other, double similarity) {
  if (similarity > candidate->best_similarity) {
    candidate->second_similarity = candidate->best_similarity;
    candidate->best_similarity = similarity;
    candidate->best = other;
  } else if (similarity > candidate->second_similarity) {
    candidate->second_similarity = similarity;
  }
}

}  // namespace

double GetWordSimilarity(const std::vector<uint32_t>& one,
                         const std::vector<uint32_t>& two) {
  if (one.empty() || two.empty()) {
    return 0.0;
  }
  size_t common = 0;
  for (auto it_1 = one.begin(), it_2 = two.begin();
       it_1 != one.end() && it_2 != two.end();) {
    if (*it_1 < *it_2) {
      ++it_1;
    } else if (*it_2 < *it_1) {
      ++it_2;
    } else {
      ++common;
      ++it_1;
      ++it_2;
    }
  }
  return 2.0 * common / (one.size() + two.size());
}

double GetCodeSimilarity(const FlowGraph& primary,
                         const FlowGraph& secondary) {
  const std::vector<uint32_t> words_1 = primary.GetInlinedWords();
  const std::vector<uint32_t> words_2 = secondary.GetInlinedWords();
  if (words_1.empty() || words_2.empty()) {
    return -1.0;
  }
  return GetWordSimilarity(words_1, words_2);
}

bool MatchingStepCodeSimilarity::FindFixedPoints(
    const FlowGraph* primary_parent, const FlowGraph* secondary_parent,
    FlowGraphs& flow_graphs_1, FlowGraphs& flow_graphs_2,
    MatchingContext& context, MatchingSteps& matching_steps,
    const MatchingStepsFlowGraph& default_steps) {
  const MatchingStep& step = *matching_steps.front();
  matching_steps.pop_front();
  bool discovered = false;

  // The same code, in address order. The hash steps do this for the functions
  // they are given, which are not always all of them. First the functions
  // that are the same with their small callees in place: functions that are
  // little more than calls of outlined code have the same instructions of
  // their own whatever they do.
  const auto pair_same_code = [&](bool with_callees_in_place) {
    std::map<uint64_t, std::vector<FlowGraph*>> same_code_1, same_code_2;
    const auto hash = [with_callees_in_place](const FlowGraph* flow_graph) {
      return with_callees_in_place ? flow_graph->GetHashWithInlinedCallees()
                                   : flow_graph->GetHash();
    };
    for (FlowGraph* flow_graph : flow_graphs_1) {
      if (IsCandidate(flow_graph)) {
        same_code_1[hash(flow_graph)].push_back(flow_graph);
      }
    }
    for (FlowGraph* flow_graph : flow_graphs_2) {
      if (IsCandidate(flow_graph)) {
        same_code_2[hash(flow_graph)].push_back(flow_graph);
      }
    }
    for (const auto& [key, primary] : same_code_1) {
      const auto found = same_code_2.find(key);
      if (found == same_code_2.end()) {
        continue;
      }
      // Copies that nothing told apart, see MatchingContext::pair_ties_.
      if (!context.pair_ties_ &&
          (primary.size() > 1 || found->second.size() > 1)) {
        continue;
      }
      const auto& secondary = found->second;
      for (size_t i = 0; i < primary.size() && i < secondary.size(); ++i) {
        discovered |=
            AddMatch(primary[i], secondary[i], step, context, default_steps);
      }
    }
  };
  pair_same_code(/*with_callees_in_place=*/true);
  pair_same_code(/*with_callees_in_place=*/false);

  // The most similar code. Matching two functions frees their runners-up for
  // each other, so go around until nothing is found.
  for (;;) {
    std::vector<Candidate> candidates_1 = GetCandidates(flow_graphs_1);
    std::vector<Candidate> candidates_2 = GetCandidates(flow_graphs_2);
    if (candidates_1.empty() || candidates_2.empty()) {
      break;
    }
    // Two functions that share kMinSimilarity of their words differ in size
    // by a bounded factor, which leaves few of the other side to look at.
    const double min_size_ratio = kMinSimilarity / (2.0 - kMinSimilarity);
    size_t first = 0;
    for (size_t i = 0; i < candidates_1.size(); ++i) {
      Candidate& one = candidates_1[i];
      const size_t size = one.words.size();
      while (first < candidates_2.size() &&
             candidates_2[first].words.size() < min_size_ratio * size) {
        ++first;
      }
      for (size_t j = first; j < candidates_2.size() &&
                             candidates_2[j].words.size() * min_size_ratio <=
                                 size;
           ++j) {
        Candidate& two = candidates_2[j];
        const double similarity = GetWordSimilarity(one.words, two.words);
        Consider(&one, j, similarity);
        Consider(&two, i, similarity);
      }
    }
    bool matched = false;
    for (size_t i = 0; i < candidates_1.size(); ++i) {
      const Candidate& one = candidates_1[i];
      if (one.best < 0 || one.best_similarity < kMinSimilarity ||
          one.best_similarity < one.second_similarity + kMinMargin) {
        continue;
      }
      const Candidate& two = candidates_2[one.best];
      if (two.best != static_cast<int>(i) ||
          two.best_similarity < two.second_similarity + kMinMargin) {
        continue;
      }
      matched |= AddMatch(one.flow_graph, two.flow_graph, step, context,
                          default_steps);
    }
    if (!matched) {
      break;
    }
    discovered = true;
  }

  // Leave what could not be told apart to the remaining steps.
  if (!matching_steps.empty()) {
    FlowGraphs rest_1, rest_2;
    for (FlowGraph* flow_graph : flow_graphs_1) {
      if (!flow_graph->GetFixedPoint()) {
        rest_1.insert(flow_graph);
      }
    }
    for (FlowGraph* flow_graph : flow_graphs_2) {
      if (!flow_graph->GetFixedPoint()) {
        rest_2.insert(flow_graph);
      }
    }
    const bool handed_a_group =
        &flow_graphs_1 != &context.primary_flow_graphs_;
    if (handed_a_group && !rest_1.empty() && !rest_2.empty()) {
      MatchingStep* next_step = matching_steps.front();
      discovered |= next_step->FindFixedPoints(
          primary_parent, secondary_parent, rest_1, rest_2, context,
          matching_steps, default_steps);
      matching_steps.push_front(next_step);
    }
  }
  return discovered;
}

}  // namespace security::bindiff
