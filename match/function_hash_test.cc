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

#include "third_party/zynamics/bindiff/match/function_hash.h"

#include <map>
#include <memory>
#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "third_party/absl/strings/str_cat.h"
#include "third_party/zynamics/bindiff/call_graph.h"
#include "third_party/zynamics/bindiff/fixed_points.h"
#include "third_party/zynamics/bindiff/flow_graph.h"
#include "third_party/zynamics/bindiff/instruction.h"
#include "third_party/zynamics/bindiff/match/call_graph.h"
#include "third_party/zynamics/bindiff/match/context.h"
#include "third_party/zynamics/bindiff/match/flow_graph.h"
#include "third_party/zynamics/bindiff/test_util.h"
#include "third_party/zynamics/binexport/util/types.h"

namespace security::bindiff {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Pair;

// A single basic block that calls `callee`, if given, and returns.
FunctionBuilder MakeFunction(Address entry_point, const char* name,
                             uint32_t hash, const char* callee = nullptr) {
  BasicBlockBuilder entry("entry");
  if (callee) {
    entry.AddInstructions({InstructionBuilder(absl::StrCat("call ", callee))
                               .SetCallsFunction(callee)});
  }
  entry.AddInstructions({InstructionBuilder("ret")});
  return FunctionBuilder(entry_point, name)
      .SetHash(hash)
      .SetPositionIndependentHash()
      .AddBasicBlocks({entry});
}

class FunctionHashTest : public ::testing::Test {
 protected:
  // With `as_group`, the functions are handed to the step the way the callers
  // or callees of a match are, as opposed to the whole binary.
  template <typename StepT>
  std::map<Address, Address> Match(DiffBinary& primary, DiffBinary& secondary,
                                   bool as_group = false) {
    FixedPoints fixed_points;
    MatchingContext context(primary.call_graph, secondary.call_graph,
                            primary.flow_graphs, secondary.flow_graphs,
                            fixed_points);
    StepT step;
    MatchingSteps steps = {&step};
    MatchingStepsFlowGraph basic_block_steps;
    FlowGraphs group_1 = primary.flow_graphs;
    FlowGraphs group_2 = secondary.flow_graphs;
    step.FindFixedPoints(/*primary_parent=*/nullptr,
                         /*secondary_parent=*/nullptr,
                         as_group ? group_1 : primary.flow_graphs,
                         as_group ? group_2 : secondary.flow_graphs, context,
                         steps, basic_block_steps);
    std::map<Address, Address> matches;
    for (const FixedPoint& fixed_point : fixed_points) {
      matches[fixed_point.GetPrimary()->GetEntryPointAddress()] =
          fixed_point.GetSecondary()->GetEntryPointAddress();
    }
    for (FlowGraph* flow_graph : primary.flow_graphs) {
      flow_graph->ResetMatches();
    }
    for (FlowGraph* flow_graph : secondary.flow_graphs) {
      flow_graph->ResetMatches();
    }
    return matches;
  }

  Instruction::Cache cache_;
};

TEST_F(FunctionHashTest, MatchesSingleBasicBlockWhenPositionIndependent) {
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({MakeFunction(0x1000, "a", 11),
                                    MakeFunction(0x2000, "b", 22)})
                     .Build(cache_);
  auto secondary = DiffBinaryBuilder()
                       .AddFunctions({MakeFunction(0x5000, "b", 22),
                                      MakeFunction(0x6000, "a", 11)})
                       .Build(cache_);
  EXPECT_THAT(Match<MatchingStepHash>(*primary, *secondary),
              ElementsAre(Pair(0x1000, 0x6000), Pair(0x2000, 0x5000)));
}

TEST_F(FunctionHashTest, SkipsSingleBasicBlockWithRawBytes) {
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({MakeFunction(0x1000, "a", 11)
                                        .SetPositionIndependentHash(false)})
                     .Build(cache_);
  auto secondary = DiffBinaryBuilder()
                       .AddFunctions({MakeFunction(0x5000, "a", 11)
                                          .SetPositionIndependentHash(false)})
                       .Build(cache_);
  EXPECT_THAT(Match<MatchingStepHash>(*primary, *secondary), IsEmpty());
  EXPECT_THAT(Match<MatchingStepHashWithCallees>(*primary, *secondary),
              IsEmpty());
}

// Two callers with the same bytes are told apart by what they call, whether
// the callee is known by its name or by its own bytes.
TEST_F(FunctionHashTest, CalleesDisambiguateEqualBytes) {
  auto primary =
      DiffBinaryBuilder()
          .AddFunctions({
              MakeFunction(0x1000, "caller_1", 7, "named"),
              MakeFunction(0x2000, "caller_2", 7, "unnamed"),
              MakeFunction(0x3000, "named", 100).SetRealName(),
              MakeFunction(0x4000, "unnamed", 200),
          })
          .Build(cache_);
  auto secondary =
      DiffBinaryBuilder()
          .AddFunctions({
              MakeFunction(0x5000, "caller_2", 7, "unnamed"),
              MakeFunction(0x6000, "caller_1", 7, "named"),
              // Other bytes: the name is what identifies this callee.
              MakeFunction(0x7000, "named", 101).SetRealName(),
              MakeFunction(0x8000, "unnamed", 200),
          })
          .Build(cache_);

  EXPECT_THAT(Match<MatchingStepHashWithCallees>(*primary, *secondary),
              ElementsAre(Pair(0x1000, 0x6000), Pair(0x2000, 0x5000),
                          Pair(0x4000, 0x8000)));
  // The plain hash is the same for both callers. It tells them apart by their
  // callees as well, as far as it knows them.
  EXPECT_THAT(Match<MatchingStepHash>(*primary, *secondary),
              ElementsAre(Pair(0x1000, 0x6000), Pair(0x2000, 0x5000),
                          Pair(0x4000, 0x8000)));
}

// Copies of the same code that nothing tells apart are paired in address
// order, and a copy without a counterpart is left over.
TEST_F(FunctionHashTest, PairsIndistinguishableCopiesInAddressOrder) {
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({MakeFunction(0x1000, "a", 7),
                                    MakeFunction(0x2000, "b", 7),
                                    MakeFunction(0x3000, "c", 7)})
                     .Build(cache_);
  auto secondary = DiffBinaryBuilder()
                       .AddFunctions({MakeFunction(0x5000, "a", 7),
                                      MakeFunction(0x6000, "b", 7)})
                       .Build(cache_);
  EXPECT_THAT(Match<MatchingStepHashWithCallees>(*primary, *secondary),
              ElementsAre(Pair(0x1000, 0x5000), Pair(0x2000, 0x6000)));
  EXPECT_THAT(Match<MatchingStepHash>(*primary, *secondary),
              ElementsAre(Pair(0x1000, 0x5000), Pair(0x2000, 0x6000)));
}

// Copies of the same code are told apart by the strings they refer to before
// their order is. What refers to strings that no copy on the other side
// refers to is paired with what is left.
TEST_F(FunctionHashTest, CopiesArePairedByTheStringsTheyReferTo) {
  auto primary =
      DiffBinaryBuilder()
          .AddFunctions({MakeFunction(0x1000, "a", 7).SetStringReferences(11),
                         MakeFunction(0x2000, "b", 7).SetStringReferences(12),
                         MakeFunction(0x3000, "c", 7).SetStringReferences(13)})
          .Build(cache_);
  auto secondary =
      DiffBinaryBuilder()
          .AddFunctions({MakeFunction(0x5000, "a", 7).SetStringReferences(12),
                         MakeFunction(0x6000, "b", 7).SetStringReferences(13),
                         MakeFunction(0x7000, "c", 7).SetStringReferences(14)})
          .Build(cache_);
  EXPECT_THAT(Match<MatchingStepHash>(*primary, *secondary),
              ElementsAre(Pair(0x1000, 0x7000), Pair(0x2000, 0x5000),
                          Pair(0x3000, 0x6000)));
}

// The only two functions with some code among the callers or callees of a
// match are not taken for each other if they refer to different strings. Each
// may have its like elsewhere in the binary, where the code alone decides.
TEST_F(FunctionHashTest, DifferentStringsKeepTheOnlyTwoOfAGroupApart) {
  auto primary =
      DiffBinaryBuilder()
          .AddFunctions({MakeFunction(0x1000, "a", 7).SetStringReferences(11)})
          .Build(cache_);
  auto secondary =
      DiffBinaryBuilder()
          .AddFunctions({MakeFunction(0x5000, "a", 7).SetStringReferences(12)})
          .Build(cache_);
  EXPECT_THAT(
      Match<MatchingStepHash>(*primary, *secondary, /*as_group=*/true),
      IsEmpty());
  EXPECT_THAT(Match<MatchingStepHash>(*primary, *secondary),
              ElementsAre(Pair(0x1000, 0x5000)));
}

// A function is not matched to a function with another real name while its
// own name is still to be had on the other side. A function whose name is
// gone from the other side was renamed, or the name is only known on one
// side, and its code decides.
TEST_F(FunctionHashTest, RealNamesComeBeforeCode) {
  ScopedConfiguredStep name_step("function: name hash matching");
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({MakeFunction(0x1000, "a", 7).SetRealName(),
                                    MakeFunction(0x2000, "b", 7).SetRealName(),
                                    MakeFunction(0x3000, "d", 8).SetRealName(),
                                    MakeFunction(0x4000, "e", 9).SetRealName()})
                     .Build(cache_);
  auto secondary =
      DiffBinaryBuilder()
          .AddFunctions({MakeFunction(0x5000, "b", 7).SetRealName(),
                         MakeFunction(0x6000, "renamed", 7).SetRealName(),
                         // The name is still there, with other code.
                         MakeFunction(0x7000, "other", 8).SetRealName(),
                         MakeFunction(0x8000, "d", 10).SetRealName(),
                         // No name on this side.
                         MakeFunction(0x9000, "sub_9000", 9)})
          .Build(cache_);
  for (int i = 0; i < 2; ++i) {
    EXPECT_THAT(i == 0 ? Match<MatchingStepHash>(*primary, *secondary)
                       : Match<MatchingStepHashWithCallees>(*primary,
                                                            *secondary),
                ElementsAre(Pair(0x1000, 0x6000), Pair(0x2000, 0x5000),
                            Pair(0x4000, 0x9000)));
  }
}

// The number a disassembler puts behind the name of a copy is not part of the
// name: which copy is `f` and which `f_0` goes by where they are.
TEST_F(FunctionHashTest, CopiesOfANameAreMatchedByTheirCode) {
  ScopedConfiguredStep name_step("function: name hash matching");
  auto primary =
      DiffBinaryBuilder()
          .AddFunctions({MakeFunction(0x1000, "f", 7).SetRealName(),
                         MakeFunction(0x2000, "f_0", 8).SetRealName(),
                         MakeFunction(0x3000, "g_1", 9).SetRealName()})
          .Build(cache_);
  auto secondary =
      DiffBinaryBuilder()
          .AddFunctions({MakeFunction(0x5000, "f", 8).SetRealName(),
                         MakeFunction(0x6000, "f_0", 7).SetRealName(),
                         // There is no `g`, so this is the name of a function
                         // and stays with it.
                         MakeFunction(0x7000, "g_1", 10).SetRealName(),
                         MakeFunction(0x8000, "g_2", 9).SetRealName()})
          .Build(cache_);
  EXPECT_THAT(Match<MatchingStepHash>(*primary, *secondary),
              ElementsAre(Pair(0x1000, 0x6000), Pair(0x2000, 0x5000)));
}

// Where names are not matched on, they do not decide anything.
TEST_F(FunctionHashTest, RealNamesDoNotDecideWithoutTheNameStep) {
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({MakeFunction(0x1000, "a", 7).SetRealName()})
                     .Build(cache_);
  auto secondary =
      DiffBinaryBuilder()
          .AddFunctions({MakeFunction(0x5000, "b", 7).SetRealName(),
                         MakeFunction(0x6000, "a", 8).SetRealName()})
          .Build(cache_);
  EXPECT_THAT(Match<MatchingStepHash>(*primary, *secondary),
              ElementsAre(Pair(0x1000, 0x5000)));
}

// Copies of the same code that call functions with different code are not
// taken for each other.
TEST_F(FunctionHashTest, DoesNotPairCopiesWithDifferentCallees) {
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({MakeFunction(0x1000, "a", 7, "x"),
                                    MakeFunction(0x2000, "b", 7, "x"),
                                    MakeFunction(0x3000, "x", 100)})
                     .Build(cache_);
  auto secondary = DiffBinaryBuilder()
                       .AddFunctions({MakeFunction(0x5000, "a", 7, "y"),
                                      MakeFunction(0x6000, "b", 7, "y"),
                                      MakeFunction(0x7000, "y", 101)})
                       .Build(cache_);
  EXPECT_THAT(Match<MatchingStepHash>(*primary, *secondary), IsEmpty());
}

// A change two calls down is still part of the hash.
TEST_F(FunctionHashTest, CalleeHashCoversIndirectCallees) {
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({
                         MakeFunction(0x1000, "top", 1, "middle"),
                         MakeFunction(0x2000, "middle", 2, "bottom"),
                         MakeFunction(0x3000, "bottom", 3),
                     })
                     .Build(cache_);
  auto secondary = DiffBinaryBuilder()
                       .AddFunctions({
                           MakeFunction(0x5000, "top", 1, "middle"),
                           MakeFunction(0x6000, "middle", 2, "bottom"),
                           MakeFunction(0x7000, "bottom", 4),
                       })
                       .Build(cache_);
  EXPECT_THAT(Match<MatchingStepHashWithCallees>(*primary, *secondary),
              IsEmpty());
  EXPECT_THAT(Match<MatchingStepHash>(*primary, *secondary),
              ElementsAre(Pair(0x1000, 0x5000), Pair(0x2000, 0x6000)));
}

// A function is not matched to different code while the same code is still
// unmatched on the other side.
TEST_F(FunctionHashTest, SameCodeIsNotGivenAwayToDifferentCode) {
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({MakeFunction(0x1000, "a", 7),
                                    MakeFunction(0x2000, "b", 9)})
                     .Build(cache_);
  auto secondary = DiffBinaryBuilder()
                       .AddFunctions({MakeFunction(0x5000, "x", 8),
                                      MakeFunction(0x6000, "a", 7)})
                       .Build(cache_);
  FixedPoints fixed_points;
  MatchingContext context(primary->call_graph, secondary->call_graph,
                          primary->flow_graphs, secondary->flow_graphs,
                          fixed_points);
  const auto flow_graph = [](DiffBinary& binary, Address address) {
    return binary.call_graph.GetFlowGraph(
        binary.call_graph.GetVertex(address));
  };
  const std::string weak_step = "function: address sequence";

  // 0x1000 has its code at 0x6000, and 0x6000 has its code at 0x1000.
  EXPECT_FALSE(context
                   .AddFixedPoint(flow_graph(*primary, 0x1000),
                                  flow_graph(*secondary, 0x5000), weak_step)
                   .second);
  EXPECT_FALSE(context
                   .AddFixedPoint(flow_graph(*primary, 0x2000),
                                  flow_graph(*secondary, 0x6000), weak_step)
                   .second);
  // A match made by hand goes through regardless.
  FixedPoints manual_fixed_points;
  MatchingContext manual_context(primary->call_graph, secondary->call_graph,
                                 primary->flow_graphs, secondary->flow_graphs,
                                 manual_fixed_points);
  EXPECT_TRUE(manual_context
                  .AddFixedPoint(flow_graph(*primary, 0x1000),
                                 flow_graph(*secondary, 0x5000),
                                 MatchingStep::kFunctionManualName)
                  .second);
  flow_graph(*primary, 0x1000)->ResetMatches();
  flow_graph(*secondary, 0x5000)->ResetMatches();

  // Once the same code is matched, what is left can go to different code.
  EXPECT_TRUE(context
                  .AddFixedPoint(flow_graph(*primary, 0x1000),
                                 flow_graph(*secondary, 0x6000), weak_step)
                  .second);
  EXPECT_TRUE(context
                  .AddFixedPoint(flow_graph(*primary, 0x2000),
                                 flow_graph(*secondary, 0x5000), weak_step)
                  .second);
}

// The same code scores 1.0 even where its basic blocks could not be matched to
// each other, here because one side has it in two basic blocks and no basic
// block step is run.
TEST_F(FunctionHashTest, SameCodeIsFullySimilar) {
  auto primary =
      DiffBinaryBuilder()
          .AddFunctions({FunctionBuilder(0x1000, "a")
                             .SetHash(7)
                             .SetPositionIndependentHash()
                             .AddBasicBlocks(
                                 {BasicBlockBuilder("entry").AddInstructions(
                                     {InstructionBuilder("mov eax, 1"),
                                      InstructionBuilder("ret")})})})
          .Build(cache_);
  auto secondary =
      DiffBinaryBuilder()
          .AddFunctions(
              {FunctionBuilder(0x5000, "a")
                   .SetHash(7)
                   .SetPositionIndependentHash()
                   .AddBasicBlocks({BasicBlockBuilder("entry")
                                        .AddInstructions(
                                            {InstructionBuilder("mov eax, 1")})
                                        .SetFlow("exit"),
                                    BasicBlockBuilder("exit").AddInstructions(
                                        {InstructionBuilder("ret")})})})
          .Build(cache_);

  FixedPoints fixed_points;
  MatchingContext context(primary->call_graph, secondary->call_graph,
                          primary->flow_graphs, secondary->flow_graphs,
                          fixed_points);
  MatchingStepHash step;
  MatchingSteps steps = {&step};
  MatchingStepsFlowGraph basic_block_steps;
  ASSERT_TRUE(step.FindFixedPoints(nullptr, nullptr, primary->flow_graphs,
                                   secondary->flow_graphs, context, steps,
                                   basic_block_steps));
  ASSERT_THAT(fixed_points, ::testing::SizeIs(1));
  EXPECT_THAT(fixed_points.begin()->GetBasicBlockFixedPoints(), IsEmpty());
  EXPECT_EQ(fixed_points.begin()->GetSimilarity(), 1.0);
}

}  // namespace
}  // namespace security::bindiff
