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

#include "third_party/zynamics/bindiff/match/function_name_hash.h"

#include <memory>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "third_party/zynamics/bindiff/call_graph.h"
#include "third_party/zynamics/bindiff/fixed_points.h"
#include "third_party/zynamics/bindiff/flow_graph.h"
#include "third_party/zynamics/bindiff/instruction.h"
#include "third_party/zynamics/bindiff/match/call_graph.h"
#include "third_party/zynamics/bindiff/match/context.h"
#include "third_party/zynamics/bindiff/match/flow_graph.h"
#include "third_party/zynamics/bindiff/test_util.h"
#include "third_party/zynamics/binexport/util/hash.h"
#include "third_party/zynamics/binexport/util/types.h"

namespace security::bindiff {
namespace {

using ::testing::IsEmpty;
using ::testing::SizeIs;

// Two different names with the same SDBM hash.
constexpr char kCollidingName1[] = "fixture_stcccptfe";
constexpr char kCollidingName2[] = "fixture_hjoaipkla";

FunctionBuilder MakeNamedFunction(Address entry_point, const char* name) {
  return FunctionBuilder(entry_point, name)
      .SetRealName()
      .AddBasicBlocks(
          {BasicBlockBuilder("entry").AddInstructions(
              {InstructionBuilder("ret")})});
}

class FunctionNameHashTest : public ::testing::Test {
 protected:
  bool Match(DiffBinary& primary, DiffBinary& secondary) {
    MatchingContext context(primary.call_graph, secondary.call_graph,
                            primary.flow_graphs, secondary.flow_graphs,
                            fixed_points_);
    MatchingStepName step;
    MatchingSteps steps = {&step};
    MatchingStepsFlowGraph basic_block_steps;
    return step.FindFixedPoints(/*primary_parent=*/nullptr,
                                /*secondary_parent=*/nullptr,
                                primary.flow_graphs, secondary.flow_graphs,
                                context, steps, basic_block_steps);
  }

  Instruction::Cache cache_;
  FixedPoints fixed_points_;
};

TEST_F(FunctionNameHashTest, FixtureNamesCollide) {
  ASSERT_STRNE(kCollidingName1, kCollidingName2);
  ASSERT_EQ(GetSdbmHash(kCollidingName1), GetSdbmHash(kCollidingName2));
}

TEST_F(FunctionNameHashTest, MatchesEqualNames) {
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({MakeNamedFunction(0x10000, kCollidingName1),
                                    MakeNamedFunction(0x20000, "other")})
                     .Build(cache_);
  auto secondary =
      DiffBinaryBuilder()
          .AddFunctions({MakeNamedFunction(0x30000, "unrelated"),
                         MakeNamedFunction(0x40000, kCollidingName1)})
          .Build(cache_);

  EXPECT_TRUE(Match(*primary, *secondary));
  ASSERT_THAT(fixed_points_, SizeIs(1));
  EXPECT_EQ(fixed_points_.begin()->GetPrimary()->GetEntryPointAddress(),
            0x10000);
  EXPECT_EQ(fixed_points_.begin()->GetSecondary()->GetEntryPointAddress(),
            0x40000);
}

TEST_F(FunctionNameHashTest, DoesNotMatchDifferentNamesWithEqualHash) {
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({MakeNamedFunction(0x10000, kCollidingName1)})
                     .Build(cache_);
  auto secondary =
      DiffBinaryBuilder()
          .AddFunctions({MakeNamedFunction(0x20000, kCollidingName2)})
          .Build(cache_);

  EXPECT_FALSE(Match(*primary, *secondary));
  EXPECT_THAT(fixed_points_, IsEmpty());
}

// A colliding name must not turn a unique name into an ambiguous one either.
TEST_F(FunctionNameHashTest, MatchesEqualNamesNextToCollidingName) {
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({MakeNamedFunction(0x10000, kCollidingName1),
                                    MakeNamedFunction(0x20000, kCollidingName2)})
                     .Build(cache_);
  auto secondary =
      DiffBinaryBuilder()
          .AddFunctions({MakeNamedFunction(0x30000, kCollidingName2),
                         MakeNamedFunction(0x40000, kCollidingName1)})
          .Build(cache_);

  EXPECT_TRUE(Match(*primary, *secondary));
  ASSERT_THAT(fixed_points_, SizeIs(2));
  for (const FixedPoint& fixed_point : fixed_points_) {
    EXPECT_EQ(fixed_point.GetPrimary()->GetName(),
              fixed_point.GetSecondary()->GetName());
  }
}

// Several symbols can share a demangled name. They are matched by their raw
// names, wherever they are.
TEST_F(FunctionNameHashTest, RawNamesTellEqualDemangledNamesApart) {
  auto primary = DiffBinaryBuilder()
                     .AddFunctions({MakeNamedFunction(0x10000, "_mangled_a"),
                                    MakeNamedFunction(0x20000, "_mangled_b")})
                     .Build(cache_);
  auto secondary =
      DiffBinaryBuilder()
          .AddFunctions({MakeNamedFunction(0x30000, "_mangled_b"),
                         MakeNamedFunction(0x40000, "_mangled_a")})
          .Build(cache_);
  for (DiffBinary* binary : {primary.get(), secondary.get()}) {
    for (auto [it, end] = boost::vertices(binary->call_graph.GetGraph());
         it != end; ++it) {
      binary->call_graph.SetDemangledName(*it, "the same for both");
    }
  }

  EXPECT_TRUE(Match(*primary, *secondary));
  ASSERT_THAT(fixed_points_, SizeIs(2));
  for (const FixedPoint& fixed_point : fixed_points_) {
    EXPECT_EQ(fixed_point.GetPrimary()->GetName(),
              fixed_point.GetSecondary()->GetName());
  }
}

TEST(AddressDerivedNameTest, RecognizesDisassemblerMadeNames) {
  for (const char* name :
       {"sub_401000", "j_sub_401000", "j_j_sub_401000", "def_102C455C0",
        "j_def_100BCE678_8", "loc_1000", "nullsub_12", "locret_4010AB"}) {
    EXPECT_TRUE(IsAddressDerivedName(name)) << name;
  }
  for (const char* name :
       {"main", "sub_", "sub_routine", "j_memcpy", "def_", "subtract_401000",
        "-[Foo sub_1000]", "sub_401000_x", "_objc_msgSend$version_2", "",
        "sub_add", "loc_bad"}) {
    EXPECT_FALSE(IsAddressDerivedName(name)) << name;
  }
}

TEST(OutlinerNameTest, RecognizesTheNamesOfOutlinedFunctions) {
  for (const char* name :
       {"OUTLINED_FUNCTION_0", "OUTLINED_FUNCTION_1234",
        "OUTLINED_FUNCTION_f74f6fd34288",
        "j_OUTLINED_FUNCTION_f74f6fd34288_0"}) {
    EXPECT_TRUE(IsOutlinerName(name)) << name;
  }
  for (const char* name : {"main", "outlined", "_OUTLINED_FUNCTION_1",
                           "-[Sender outlinedFunction]"}) {
    EXPECT_FALSE(IsOutlinerName(name)) << name;
  }
}

}  // namespace
}  // namespace security::bindiff
