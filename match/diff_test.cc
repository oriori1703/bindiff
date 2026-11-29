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

#include <map>
#include <memory>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "third_party/absl/strings/str_cat.h"
#include "third_party/zynamics/bindiff/call_graph.h"
#include "third_party/zynamics/bindiff/change_classifier.h"
#include "third_party/zynamics/bindiff/differ.h"
#include "third_party/zynamics/bindiff/fixed_points.h"
#include "third_party/zynamics/bindiff/flow_graph.h"
#include "third_party/zynamics/bindiff/instruction.h"
#include "third_party/zynamics/bindiff/match/call_graph.h"
#include "third_party/zynamics/bindiff/match/context.h"
#include "third_party/zynamics/bindiff/match/flow_graph.h"
#include "third_party/zynamics/bindiff/match/function_hash.h"
#include "third_party/zynamics/bindiff/match/function_name_hash.h"
#include "third_party/zynamics/bindiff/test_util.h"
#include "third_party/zynamics/binexport/util/types.h"

namespace security::bindiff {
namespace {

using ::testing::ElementsAre;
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

class DiffTest : public ::testing::Test {
 protected:
  // Runs all configured steps and returns the matches by primary address.
  std::map<Address, Address> Diff(DiffBinary& primary, DiffBinary& secondary) {
    MatchingContext context(primary.call_graph, secondary.call_graph,
                            primary.flow_graphs, secondary.flow_graphs,
                            fixed_points_);
    ::security::bindiff::Diff(&context, GetDefaultMatchingSteps(),
                              GetDefaultMatchingStepsBasicBlock());
    std::map<Address, Address> matches;
    for (const FixedPoint& fixed_point : fixed_points_) {
      matches[fixed_point.GetPrimary()->GetEntryPointAddress()] =
          fixed_point.GetSecondary()->GetEntryPointAddress();
    }
    return matches;
  }

  Instruction::Cache cache_;
  FixedPoints fixed_points_;
};

// Two copies of the same code are told apart by who calls them, even where
// they come in the other order.
TEST_F(DiffTest, CallersDecideBetweenCopiesBeforeAddressOrder) {
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({
                         MakeFunction(0x1000, "x", 1, "copy_1"),
                         MakeFunction(0x2000, "y", 2, "copy_2"),
                         MakeFunction(0x3000, "copy_1", 7),
                         MakeFunction(0x4000, "copy_2", 7),
                     })
                     .Build(cache_);
  auto secondary = DiffBinaryBuilder()
                       .AddFunctions({
                           MakeFunction(0x5000, "x", 1, "copy_1"),
                           MakeFunction(0x6000, "y", 2, "copy_2"),
                           MakeFunction(0x7000, "copy_2", 7),
                           MakeFunction(0x8000, "copy_1", 7),
                       })
                       .Build(cache_);
  EXPECT_THAT(Diff(*primary, *secondary),
              ElementsAre(Pair(0x1000, 0x5000), Pair(0x2000, 0x6000),
                          Pair(0x3000, 0x8000), Pair(0x4000, 0x7000)));
}

// A match made through a call does not cross real names: `foo` goes to `foo`
// although the only caller's counterpart calls `bar` in its place.
TEST_F(DiffTest, CallReferencesDoNotCrossRealNames) {
  ScopedConfiguredStep configured("function: name hash matching");
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({
                         MakeFunction(0x1000, "w", 1, "foo"),
                         MakeFunction(0x2000, "foo", 10).SetRealName(),
                     })
                     .Build(cache_);
  auto secondary = DiffBinaryBuilder()
                       .AddFunctions({
                           MakeFunction(0x5000, "w", 1, "bar"),
                           MakeFunction(0x6000, "bar", 10).SetRealName(),
                           MakeFunction(0x7000, "foo", 11).SetRealName(),
                       })
                       .Build(cache_);
  MatchingContext context(primary->call_graph, secondary->call_graph,
                          primary->flow_graphs, secondary->flow_graphs,
                          fixed_points_);
  MatchingStepName name_step;
  MatchingStepHash hash_step;
  ::security::bindiff::Diff(&context, {&name_step, &hash_step},
                            GetDefaultMatchingStepsBasicBlock());
  std::map<Address, Address> matches;
  for (const FixedPoint& fixed_point : fixed_points_) {
    matches[fixed_point.GetPrimary()->GetEntryPointAddress()] =
        fixed_point.GetSecondary()->GetEntryPointAddress();
  }
  EXPECT_THAT(matches,
              ElementsAre(Pair(0x1000, 0x5000), Pair(0x2000, 0x7000)));
}

}  // namespace
}  // namespace security::bindiff
