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

#include "third_party/zynamics/bindiff/flow_graph.h"

#include <cstdio>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "third_party/absl/status/status_matchers.h"
#include "third_party/zynamics/bindiff/call_graph.h"
#include "third_party/zynamics/bindiff/config.h"
#include "third_party/zynamics/bindiff/database_writer.h"
#include "third_party/zynamics/bindiff/differ.h"
#include "third_party/zynamics/bindiff/fixed_points.h"
#include "third_party/zynamics/bindiff/instruction.h"
#include "third_party/zynamics/bindiff/match/call_graph.h"
#include "third_party/zynamics/bindiff/match/context.h"
#include "third_party/zynamics/bindiff/match/flow_graph.h"
#include "third_party/zynamics/bindiff/match/function_address_sequence.h"
#include "third_party/zynamics/bindiff/match/function_code_similarity.h"
#include "third_party/zynamics/binexport/binexport2.pb.h"
#include "third_party/zynamics/binexport/testing.h"
#include "third_party/zynamics/binexport/util/types.h"

namespace security::bindiff {
namespace {

using ::absl_testing::IsOk;

TEST(FlowGraphTest, FlowGraphDefaultValues) {
  FlowGraph flow_graph;
  EXPECT_EQ(0.0, flow_graph.GetMdIndex());
  EXPECT_EQ(0.0, flow_graph.GetMdIndexInverted());
  EXPECT_EQ(0, flow_graph.GetBasicBlockCount());
  EXPECT_EQ(0, flow_graph.GetLoopCount());
  EXPECT_EQ(0, flow_graph.GetEntryPointAddress());
  EXPECT_EQ(nullptr, flow_graph.GetFixedPoint());
  EXPECT_EQ(nullptr, flow_graph.GetCallGraph());

  flow_graph.CalculateCallLevels();
  flow_graph.CalculateTopology();

  // TODO(cblichmann): Test the following:
  //  void SetMdIndex(double index);
  //  void SetMdIndexInverted(double index);
  //  void SetFixedPoint(FixedPoint* fixed_point)
  //  void SetCallGraph(CallGraph* graph);
}

constexpr uint32_t kRet = 0xD65F03C0;
constexpr uint32_t kNop = 0xD503201F;
constexpr uint32_t kMovX0X1 = 0xAA0103E0;
constexpr uint32_t kCbzX0 = 0xB4000040;  // CBZ X0, +8
constexpr uint32_t kAdrpX8 = 0x90000008;
constexpr uint32_t kAddX8X8 = 0x91048D08;   // ADD X8, X8, #0x123
constexpr uint32_t kAdrX8 = 0x10000008;
constexpr uint32_t kLdrX0X8 = 0xF9400900;   // LDR X0, [X8, #0x10]
constexpr uint32_t kLdrX0Literal = 0x58000800;

struct TestInstruction {
  const char* mnemonic;
  std::vector<uint32_t> words;
  // The strings that the instruction refers to.
  std::vector<const char*> strings = {};
};
using TestBasicBlock = std::vector<TestInstruction>;
struct TestEdge {
  int source;
  int target;
  BinExport2::FlowGraph::Edge::Type type;
};

// One AArch64 function at 0x1000 with the given basic blocks, laid out one
// after the other with `gap` unused bytes in between.
class LoadedFunction {
 public:
  LoadedFunction(std::initializer_list<TestBasicBlock> basic_blocks,
                 std::initializer_list<TestEdge> edges, int gap = 0,
                 int entry = 0) {
    BinExport2 proto;
    proto.mutable_meta_information()->set_architecture_name("ARM-64");
    std::map<std::string, int> mnemonics;
    Address address = 0x1000;
    auto* proto_flow_graph = proto.add_flow_graph();
    for (const auto& basic_block : basic_blocks) {
      if (proto.basic_block_size() == entry) {
        proto.mutable_call_graph()->add_vertex()->set_address(address);
      }
      auto* proto_basic_block = proto.add_basic_block();
      auto* range = proto_basic_block->add_instruction_index();
      range->set_begin_index(proto.instruction_size());
      for (const auto& instruction : basic_block) {
        auto [it, inserted] =
            mnemonics.emplace(instruction.mnemonic, proto.mnemonic_size());
        if (inserted) {
          proto.add_mnemonic()->set_name(instruction.mnemonic);
        }
        for (const char* string : instruction.strings) {
          auto* reference = proto.add_string_reference();
          reference->set_instruction_index(proto.instruction_size());
          reference->set_string_table_index(proto.string_table_size());
          proto.add_string_table(string);
        }
        auto* proto_instruction = proto.add_instruction();
        proto_instruction->set_address(address);
        proto_instruction->set_mnemonic_index(it->second);
        std::string raw_bytes;
        for (const uint32_t word : instruction.words) {
          for (int shift = 0; shift < 32; shift += 8) {
            raw_bytes.push_back(static_cast<char>(word >> shift));
          }
        }
        address += raw_bytes.size();
        proto_instruction->set_raw_bytes(std::move(raw_bytes));
      }
      range->set_end_index(proto.instruction_size());
      proto_flow_graph->add_basic_block_index(proto.basic_block_size() - 1);
      address += gap;
    }
    proto_flow_graph->set_entry_basic_block_index(entry);
    for (const auto& edge : edges) {
      auto* proto_edge = proto_flow_graph->add_edge();
      proto_edge->set_source_basic_block_index(edge.source);
      proto_edge->set_target_basic_block_index(edge.target);
      proto_edge->set_type(edge.type);
    }

    EXPECT_THAT(call_graph_.Read(proto, "test"), IsOk());
    auto flow_graph =
        FlowGraph::FromProto(proto, proto.flow_graph(0), call_graph_, cache_);
    EXPECT_THAT(flow_graph, IsOk());
    flow_graph_ = std::move(*flow_graph);
  }

  const FlowGraph& operator*() const { return *flow_graph_; }
  FlowGraph& operator*() { return *flow_graph_; }
  const FlowGraph* operator->() const { return flow_graph_.get(); }

 private:
  Instruction::Cache cache_;
  CallGraph call_graph_;
  std::unique_ptr<FlowGraph> flow_graph_;
};

void ExpectSameCode(const FlowGraph& one, const FlowGraph& two) {
  EXPECT_EQ(one.GetBasicBlockCount(), two.GetBasicBlockCount());
  EXPECT_EQ(one.GetInstructionCount(), two.GetInstructionCount());
  EXPECT_EQ(one.GetPrime(), two.GetPrime());
  EXPECT_EQ(one.GetHash(), two.GetHash());
  EXPECT_EQ(one.GetMdIndex(), two.GetMdIndex());
  for (FlowGraph::Vertex vertex = 0;
       vertex < one.GetBasicBlockCount() && vertex < two.GetBasicBlockCount();
       ++vertex) {
    EXPECT_EQ(one.GetPrime(vertex), two.GetPrime(vertex)) << vertex;
    EXPECT_EQ(one.GetHash(vertex), two.GetHash(vertex)) << vertex;
    EXPECT_EQ(one.GetInstructionCount(vertex), two.GetInstructionCount(vertex))
        << vertex;
  }
}

constexpr auto kUnconditional = BinExport2::FlowGraph::Edge::UNCONDITIONAL;
constexpr auto kTrue = BinExport2::FlowGraph::Edge::CONDITION_TRUE;
constexpr auto kFalse = BinExport2::FlowGraph::Edge::CONDITION_FALSE;

TEST(FunctionSimilarityTest, MatchedMnemonicsCanHaveDifferentImmediates) {
  LoadedFunction one({{{"MOVZ", {0xD2800020}}, {"RET", {kRet}}}}, {});
  LoadedFunction two({{{"MOVZ", {0xD2800040}}, {"RET", {kRet}}}}, {});
  Counts counts;
  counts[Counts::kBasicBlockMatchesNonLibrary] =
      counts[Counts::kBasicBlocksPrimaryNonLibrary] =
          counts[Counts::kBasicBlocksSecondaryNonLibrary] = 1;
  counts[Counts::kInstructionMatchesNonLibrary] =
      counts[Counts::kInstructionsPrimaryNonLibrary] =
          counts[Counts::kInstructionsSecondaryNonLibrary] = 2;
  const Histogram histogram = {{"function: name hash matching", 1}};
  ASSERT_EQ(one->GetPrime(), two->GetPrime());
  ASSERT_NE(one->GetHash(), two->GetHash());
  EXPECT_EQ(GetSimilarityScore(*one, *one, histogram, counts), 1.0);
  EXPECT_LT(GetSimilarityScore(*one, *two, histogram, counts), 1.0);
}

// BinExport ends a basic block where another function branches to. The same
// function then has more basic blocks in one build than in the other.
TEST(FlowGraphFromProtoTest, JoinsBasicBlocksThatOnlyFollowEachOther) {
  LoadedFunction split({{{"MOV", {kMovX0X1}}},
                        {{"MOV", {kMovX0X1}}, {"MOV", {kMovX0X1}}},
                        {{"RET", {kRet}}}},
                       {{0, 1, kUnconditional}, {1, 2, kUnconditional}});
  LoadedFunction whole({{{"MOV", {kMovX0X1}},
                         {"MOV", {kMovX0X1}},
                         {"MOV", {kMovX0X1}},
                         {"RET", {kRet}}}},
                       {});
  EXPECT_EQ(split->GetBasicBlockCount(), 1);
  EXPECT_EQ(split->GetInstructionCount(), 4);
  ExpectSameCode(*split, *whole);

  // Basic blocks that lie apart stay apart: whether they end up next to each
  // other is a matter of layout.
  LoadedFunction apart({{{"MOV", {kMovX0X1}}},
                        {{"MOV", {kMovX0X1}}, {"MOV", {kMovX0X1}}},
                        {{"RET", {kRet}}}},
                       {{0, 1, kUnconditional}, {1, 2, kUnconditional}},
                       /*gap=*/16);
  EXPECT_EQ(apart->GetBasicBlockCount(), 3);
}

TEST(FlowGraphFromProtoTest, KeepsBasicBlocksWithSeveralWaysInOrOut) {
  // 0 branches to 1 or 2, 1 goes on to 2.
  LoadedFunction diamond(
      {{{"CBZ", {kCbzX0}}}, {{"MOV", {kMovX0X1}}}, {{"RET", {kRet}}}},
      {{0, 2, kTrue}, {0, 1, kFalse}, {1, 2, kUnconditional}});
  EXPECT_EQ(diamond->GetBasicBlockCount(), 3);

  // Two basic blocks that only lead to each other: the second is joined to
  // the first, and the way back becomes an edge of that basic block to itself.
  LoadedFunction loop({{{"MOV", {kMovX0X1}}}, {{"MOV", {kMovX0X1}}}},
                      {{0, 1, kUnconditional}, {1, 0, kUnconditional}});
  EXPECT_EQ(loop->GetBasicBlockCount(), 1);
  EXPECT_EQ(loop->GetInstructionCount(), 2);
}

// The linker encodes an address computation by how far away the address is.
TEST(FlowGraphFromProtoTest, LinkerEncodingsOfAnAddressAreTheSameCode) {
  // IDA shows ADRP and ADD as a single ADRL.
  LoadedFunction far({{{"ADRL", {kAdrpX8, kAddX8X8}}, {"RET", {kRet}}}}, {});
  LoadedFunction near_(
      {{{"ADR", {kAdrX8}}, {"NOP", {kNop}}, {"RET", {kRet}}}}, {});
  EXPECT_EQ(far->GetInstructionCount(), 2);
  ExpectSameCode(*far, *near_);

  LoadedFunction page_load(
      {{{"MOV", {kMovX0X1}},
        {"ADRP", {kAdrpX8}},
        {"LDR", {kLdrX0X8}},
        {"RET", {kRet}}}},
      {});
  LoadedFunction literal_load(
      {{{"MOV", {kMovX0X1}},
        {"NOP", {kNop}},
        {"LDR", {kLdrX0Literal}},
        {"RET", {kRet}}}},
      {});
  EXPECT_EQ(page_load->GetInstructionCount(), 3);
  ExpectSameCode(*page_load, *literal_load);

  LoadedFunction other({{{"MOV", {kMovX0X1}}, {"RET", {kRet}}}}, {});
  EXPECT_NE(far->GetHash(), other->GetHash());
  EXPECT_NE(far->GetPrime(), other->GetPrime());
}

// A function goes by the strings that its instructions refer to, each string
// once however many of the instructions that form its address refer to it.
TEST(FlowGraphFromProtoTest, ReadsTheStringsAFunctionRefersTo) {
  LoadedFunction none({{{"ADRL", {kAdrpX8, kAddX8X8}}, {"RET", {kRet}}}}, {});
  EXPECT_EQ(none->GetStringReferences(), 1);

  LoadedFunction one(
      {{{"ADRL", {kAdrpX8, kAddX8X8}, {"one"}}, {"RET", {kRet}}}}, {});
  LoadedFunction other(
      {{{"ADRL", {kAdrpX8, kAddX8X8}, {"other"}}, {"RET", {kRet}}}}, {});
  LoadedFunction near_(
      {{{"ADR", {kAdrX8}, {"one"}}, {"NOP", {kNop}, {"one"}}, {"RET", {kRet}}}},
      {});
  EXPECT_GT(one->GetStringReferences(), 1);
  EXPECT_NE(one->GetStringReferences(), other->GetStringReferences());
  EXPECT_EQ(one->GetStringReferences(), near_->GetStringReferences());
  const auto entry = boost::vertex(0, one->GetGraph());
  EXPECT_EQ(one->GetStringReferences(entry), one->GetStringReferences());
}

// An instruction that is left out of a comparison still starts its basic
// block, both where the block is split and where it is not.
TEST(FlowGraphFromProtoTest, ElidedInstructionStartingABasicBlockStays) {
  LoadedFunction page_load({{{"CBZ", {kCbzX0}}},
                            {{"ADRP", {kAdrpX8}}, {"LDR", {kLdrX0X8}}},
                            {{"RET", {kRet}}}},
                           {{0, 2, kTrue}, {0, 1, kFalse},
                            {1, 2, kUnconditional}});
  LoadedFunction literal_load({{{"CBZ", {kCbzX0}}},
                               {{"NOP", {kNop}}, {"LDR", {kLdrX0Literal}}},
                               {{"RET", {kRet}}}},
                              {{0, 2, kTrue}, {0, 1, kFalse},
                               {1, 2, kUnconditional}});
  EXPECT_EQ(page_load->GetBasicBlockCount(), 3);
  EXPECT_EQ(page_load->GetInstructionCount(1), 2);
  EXPECT_EQ(page_load->GetAddress(1), 0x1004);
  ExpectSameCode(*page_load, *literal_load);

  // The ADRP starts a basic block that is joined to the one before it.
  LoadedFunction split({{{"MOV", {kMovX0X1}}},
                        {{"ADRP", {kAdrpX8}}, {"LDR", {kLdrX0X8}}},
                        {{"RET", {kRet}}}},
                       {{0, 1, kUnconditional}, {1, 2, kUnconditional}});
  LoadedFunction whole({{{"MOV", {kMovX0X1}},
                         {"NOP", {kNop}},
                         {"LDR", {kLdrX0Literal}},
                         {"RET", {kRet}}}},
                       {});
  EXPECT_EQ(split->GetInstructionCount(), 3);
  ExpectSameCode(*split, *whole);
}

// Which registers hold a page address follows the control flow, not the
// order of the instructions.
TEST(FlowGraphFromProtoTest, PageRegistersFollowControlFlow) {
  constexpr uint32_t kAdrpX19 = 0x90000013;
  constexpr uint32_t kLdpX19X20 = 0xA8C153F3;  // LDP X19, X20, [SP], #16
  constexpr uint32_t kLdrX0X19 = 0xF9400A60;   // LDR X0, [X19, #0x10]
  constexpr uint32_t kLdrX0X19Other = 0xF9400E60;  // LDR X0, [X19, #0x18]
  constexpr uint32_t kLdrX0X8Other = 0xF9400D00;   // LDR X0, [X8, #0x18]
  // An early return restores X19 from the stack. The load at the end still
  // goes through the page that the first basic block put there.
  const auto early_return = [&](uint32_t load) {
    return LoadedFunction({{{"ADRP", {kAdrpX19}}, {"CBZ", {kCbzX0}}},
                           {{"LDP", {kLdpX19X20}}, {"RET", {kRet}}},
                           {{"LDR", {load}}, {"RET", {kRet}}}},
                          {{0, 2, kTrue}, {0, 1, kFalse}});
  };
  LoadedFunction one = early_return(kLdrX0X19);
  LoadedFunction other = early_return(kLdrX0X19Other);
  EXPECT_EQ(one->GetHash(), other->GetHash());
  EXPECT_EQ(one->GetHashWithInlinedCallees(),
            other->GetHashWithInlinedCallees());

  // X8 is loaded with a page on one of two ways to the load. On the other it
  // holds something else, and the offset is an offset.
  const auto one_path = [&](uint32_t load) {
    return LoadedFunction({{{"CBZ", {kCbzX0}}},
                           {{"ADRP", {kAdrpX8}}},
                           {{"LDR", {load}}, {"RET", {kRet}}}},
                          {{0, 2, kTrue}, {0, 1, kFalse},
                           {1, 2, kUnconditional}});
  };
  LoadedFunction one_page = one_path(kLdrX0X8);
  LoadedFunction other_page = one_path(kLdrX0X8Other);
  EXPECT_NE(one_page->GetHash(), other_page->GetHash());
  EXPECT_NE(one_page->GetHashWithInlinedCallees(),
            other_page->GetHashWithInlinedCallees());

  // A basic block copies a register to X19. What X19 held before does not
  // matter then, only what the register it was copied from held.
  constexpr uint32_t kMovX19X8 = 0xAA0803F3;  // MOV X19, X8
  const auto copied = [&](uint32_t first, uint32_t load) {
    return LoadedFunction({{{"ADRP", {first}}, {"CBZ", {kCbzX0}}},
                           {{"MOV", {kMovX19X8}}, {"CBZ", {kCbzX0}}},
                           {{"LDR", {load}}, {"RET", {kRet}}},
                           {{"RET", {kRet}}}},
                          {{0, 1, kTrue}, {0, 3, kFalse},
                           {1, 2, kTrue}, {1, 3, kFalse}});
  };
  // X8 holds a page where it is copied: so does X19 afterwards.
  EXPECT_EQ(copied(kAdrpX8, kLdrX0X19)->GetHash(),
            copied(kAdrpX8, kLdrX0X19Other)->GetHash());
  // X19 held one, X8 did not: the copy ends it.
  EXPECT_NE(copied(kAdrpX19, kLdrX0X19)->GetHash(),
            copied(kAdrpX19, kLdrX0X19Other)->GetHash());
}

// Several AArch64 functions, each a single basic block at its address.
class LoadedBinary {
 public:
  explicit LoadedBinary(
      std::initializer_list<std::pair<Address, std::vector<uint32_t>>>
          functions, const std::map<Address, std::string>& strings = {},
      const std::map<Address, std::string>& raw_overrides = {},
      const std::map<Address, Address>& call_targets = {}) {
    BinExport2 proto;
    proto.mutable_meta_information()->set_architecture_name("ARM-64");
    proto.add_mnemonic()->set_name("INSN");
    for (const auto& [address, words] : functions) {
      proto.mutable_call_graph()->add_vertex()->set_address(address);
      auto* range = proto.add_basic_block()->add_instruction_index();
      range->set_begin_index(proto.instruction_size());
      Address instruction_address = address;
      for (const uint32_t word : words) {
        if (auto s = strings.find(instruction_address); s != strings.end()) {
          auto* ref = proto.add_string_reference();
          ref->set_instruction_index(proto.instruction_size());
          ref->set_string_table_index(proto.string_table_size());
          proto.add_string_table(s->second);
        }
        auto* proto_instruction = proto.add_instruction();
        if (auto ref = call_targets.find(instruction_address);
            ref != call_targets.end()) {
          proto_instruction->add_call_target(ref->second);
        }
        proto_instruction->set_address(instruction_address);
        proto_instruction->set_mnemonic_index(0);
        std::string raw_bytes;
        for (int shift = 0; shift < 32; shift += 8) {
          raw_bytes.push_back(static_cast<char>(word >> shift));
        }
        if (const auto it = raw_overrides.find(instruction_address);
            it != raw_overrides.end()) {
          raw_bytes = it->second;
        }
        proto_instruction->set_raw_bytes(std::move(raw_bytes));
        instruction_address += 4;
      }
      range->set_end_index(proto.instruction_size());
      auto* proto_flow_graph = proto.add_flow_graph();
      proto_flow_graph->add_basic_block_index(proto.basic_block_size() - 1);
      proto_flow_graph->set_entry_basic_block_index(proto.basic_block_size() -
                                                    1);
    }
    EXPECT_THAT(call_graph_.Read(proto, "test"), IsOk());
    for (const auto& proto_flow_graph : proto.flow_graph()) {
      auto flow_graph =
          FlowGraph::FromProto(proto, proto_flow_graph, call_graph_, cache_);
      EXPECT_THAT(flow_graph, IsOk());
      flow_graphs_.push_back(std::move(*flow_graph));
    }
  }

  const FlowGraph& at(Address address) const {
    return *call_graph_.GetFlowGraph(call_graph_.GetVertex(address));
  }

  FlowGraph* mutable_at(Address address) {
    return call_graph_.GetFlowGraph(call_graph_.GetVertex(address));
  }

  CallGraph& call_graph() { return call_graph_; }

  FlowGraphs flow_graphs() {
    FlowGraphs result;
    for (const auto& flow_graph : flow_graphs_) {
      result.insert(flow_graph.get());
    }
    return result;
  }

 private:
  Instruction::Cache cache_;
  CallGraph call_graph_;
  std::vector<std::unique_ptr<FlowGraph>> flow_graphs_;
};

uint32_t BlTo(Address from, Address to) {
  return 0x94000000 | (((to - from) / 4) & 0x03FFFFFF);
}
uint32_t BTo(Address from, Address to) {
  return 0x14000000 | (((to - from) / 4) & 0x03FFFFFF);
}

void PairBlocksInOrder(FixedPoint* match) {
  FlowGraph* left = match->GetPrimary();
  FlowGraph* right = match->GetSecondary();
  ASSERT_EQ(left->GetBasicBlockCount(), right->GetBasicBlockCount());
  left->SetFixedPoint(match);
  right->SetFixedPoint(match);
  for (FlowGraph::Vertex v = 0; v < left->GetBasicBlockCount(); ++v) {
    match->Add(v, v, "test");
  }
}

TEST(FlowGraphFromProtoTest, LoadSitesRequireAnIndependentlyReachableBase) {
  const auto binary = [](uint32_t base, uint32_t displacement) {
    return LoadedBinary({{0x1000, {base, kAddX8X8, displacement, kRet}}});
  };
  auto left = binary(kAdrpX8, kLdrX0X8);
  auto right = binary(kAdrpX8, kLdrX0X8 + (1 << 10));
  FixedPoint pair(left.mutable_at(0x1000), right.mutable_at(0x1000));
  PairBlocksInOrder(&pair);
  const auto sites = left.at(0x1000).GetDifferingLoadSites(right.at(0x1000));
  ASSERT_EQ(sites.size(), 2);
  EXPECT_EQ(sites[0].address, 0x1008);
  EXPECT_EQ(sites[0].target, 0x1000 + 0x123 + 0x10);
  EXPECT_EQ(sites[1].target, sites[0].target + 8);
  auto unknown = binary(0xD503201F, kLdrX0X8 + (1 << 10));
  left.mutable_at(0x1000)->ResetMatches();
  FixedPoint unknown_pair(left.mutable_at(0x1000), unknown.mutable_at(0x1000));
  PairBlocksInOrder(&unknown_pair);
  EXPECT_TRUE(
      left.at(0x1000).GetDifferingLoadSites(unknown.at(0x1000)).empty());
}

std::vector<FlowGraph::LoadSite> CompareLoadWords(uint32_t one, uint32_t two) {
  LoadedBinary left({{0x1000, {kAdrpX8, kAddX8X8, one, kRet}}});
  LoadedBinary right({{0x1000, {kAdrpX8, kAddX8X8, two, kRet}}});
  FixedPoint pair(left.mutable_at(0x1000), right.mutable_at(0x1000));
  PairBlocksInOrder(&pair);
  return left.at(0x1000).GetDifferingLoadSites(right.at(0x1000));
}

TEST(FlowGraphFromProtoTest, LoopLoadRequiresAgreementOnEveryIncomingPath) {
  // Two arms join at a loop. The second arm can instead be a disconnected
  // self-loop feeding the join, with no definition anywhere on that path.
  const auto compare = [](uint32_t second_base, uint32_t loop_op,
                          bool disconnected = false, bool untraced = false) {
    const auto binary = [&](uint32_t load) {
      return LoadedFunction(
          {{{"CBZ", {0xB4000080}}},  // 0x1000 -> second arm at 0x1010
           {{"ADRP", {kAdrpX8}}, {"ADD", {kAddX8X8}}, {"B", {0x14000003}}},
           {{"base", {second_base}}, {"op", {disconnected ? kNop : kAddX8X8}}},
           {{"op", {loop_op}}, {"CBZ", {0xB4FFFFE0}}},  // Back to op.
           {{"LDR", {load}}, {"RET", {kRet}}}},
          {{0, 1, kFalse}, {disconnected ? 2 : 0, 2, kTrue},
           {1, 3, kUnconditional}, {2, 3, kUnconditional},
           {3, 3, kTrue}, {3, 4, kFalse}});
    };
    auto left = binary(kLdrX0X8);
    auto right = binary(kLdrX0X8 + (1 << 10));
    FixedPoint pair(&*left, &*right);
    PairBlocksInOrder(&pair);
    return left->GetDifferingLoadSites(*right, untraced);
  };
  const auto sites = compare(kAdrpX8, kNop);
  ASSERT_EQ(sites.size(), 2);
  EXPECT_EQ(sites[0].target, 0x1133);
  EXPECT_EQ(sites[1].target, 0x113B);
  EXPECT_TRUE(compare(kAdrX8, kNop).empty());  // Different base on second arm.
  EXPECT_TRUE(compare(kNop, kNop).empty());    // Entry without a definition.
  EXPECT_TRUE(compare(kNop, kNop, true).empty());
  EXPECT_TRUE(compare(kAdrpX8, kAddX8X8).empty());  // Offset changes per lap.

  // A traced target is the same either way. Two definitions that disagree
  // are evidence against any target and list nothing. A base this graph
  // cannot follow is listed without a target, at the address of its load.
  const auto traced = compare(kAdrpX8, kNop, false, true);
  ASSERT_EQ(traced.size(), 2);
  EXPECT_EQ(traced[0].target, 0x1133);
  EXPECT_EQ(traced[1].target, 0x113B);
  EXPECT_TRUE(compare(kAdrX8, kNop, false, true).empty());
  EXPECT_TRUE(compare(kAdrpX8, kAddX8X8, false, true).empty());
  for (const auto& untraced :
       {compare(kNop, kNop, false, true), compare(kNop, kNop, true, true)}) {
    ASSERT_EQ(untraced.size(), 2);
    for (const auto& site : untraced) {
      EXPECT_EQ(site.target, 0);
      EXPECT_EQ(site.address, sites[0].address);
    }
    EXPECT_EQ(untraced[0].side, 1);
    EXPECT_EQ(untraced[1].side, 2);
  }
}

TEST(FlowGraphFromProtoTest, UntracedLoadSitesKeepEveryOtherRequirement) {
  // X23 is set by the caller: a piece of a function that became its own.
  constexpr uint32_t kLdrX0X23 = 0xF9400AE0;  // LDR X0, [X23, #16]
  const auto sites = [](std::vector<uint32_t> left_words,
                        std::vector<uint32_t> right_words) {
    LoadedBinary left({{0x1000, std::move(left_words)}});
    LoadedBinary right({{0x1000, std::move(right_words)}});
    FixedPoint pair(left.mutable_at(0x1000), right.mutable_at(0x1000));
    PairBlocksInOrder(&pair);
    EXPECT_TRUE(left.at(0x1000).GetDifferingLoadSites(right.at(0x1000)).empty());
    return left.at(0x1000).GetDifferingLoadSites(right.at(0x1000), true);
  };
  const auto listed =
      sites({kNop, kLdrX0X23, kRet}, {kNop, kLdrX0X23 + (1 << 10), kRet});
  ASSERT_EQ(listed.size(), 2);
  EXPECT_EQ(listed[0].address, 0x1004);
  EXPECT_EQ(listed[0].word, kLdrX0X23);
  EXPECT_EQ(listed[0].target, 0);
  EXPECT_EQ(listed[1].word, kLdrX0X23 + (1 << 10));
  // A store through the same register is listed like a load.
  EXPECT_EQ(sites({kNop, 0xF9000AE0, kRet}, {kNop, 0xF9000EE0, kRet}).size(), 2);
  // A store that writes its base back, another register and another
  // instruction are no relocated access.
  EXPECT_TRUE(sites({kNop, 0xF8010EE0, kRet}, {kNop, 0xF8018EE0, kRet}).empty());
  EXPECT_TRUE(
      sites({kNop, kLdrX0X23, kRet}, {kNop, kLdrX0X23 + (1 << 5), kRet}).empty());
  EXPECT_TRUE(sites({kNop, kLdrX0X23, kRet, kRet},
                    {kNop, kLdrX0X23 + (1 << 10), kNop, kRet})
                  .empty());
}

TEST(FlowGraphFromProtoTest, LoadSitesScaleSimdUnsignedOffsetsByAccessWidth) {
  struct Load {
    uint32_t word;  // imm12 = 2
    unsigned width;
  };
  constexpr Load loads[] = {
      {0xBD400900, 4}, {0xFD400900, 8}, {0x3DC00900, 16},
      {0x3D400900, 1},   // LDR B0
      {0x7D400900, 2},   // LDR H0
      {0xBD000900, 4},   // STR S0
      {0xFD000900, 8},   // STR D0
      {0x3D800900, 16},  // STR Q0
      {0x7D000900, 2},   // STR H0
      {0x39400900, 1},   // LDRB W0
      {0x79400900, 2},   // LDRH W0
      {0x39000900, 1},   // STRB W0
      {0x79000900, 2},   // STRH W0
      {0xB9000900, 4},   // STR W0
      {0xF9000900, 8},   // STR X0
      {0x39800900, 1},   // LDRSB X0
      {0x79800900, 2},   // LDRSH X0
      {0x39C00900, 1},   // LDRSB W0
      {0x79C00900, 2},   // LDRSH W0
  };
  for (const Load load : loads) {
    SCOPED_TRACE(load.word);
    const uint32_t other = load.word | (0x800u << 10);
    const auto sites = CompareLoadWords(load.word, other);
    ASSERT_EQ(sites.size(), 2);
    EXPECT_EQ(sites[0].word, load.word);
    EXPECT_EQ(sites[1].word, other);
    EXPECT_EQ(sites[0].target, 0x1123 + 2 * load.width);
    EXPECT_EQ(sites[1].target, 0x1123 + 0x802 * load.width);
  }
}

TEST(FlowGraphFromProtoTest, LoadSitesRejectOtherLoadStoreEncodings) {
  // Vary only a bit inside the candidate imm12 field on a known base.
  constexpr uint32_t unsupported[] = {
      0xB9C00900, 0xF9C00900,              // Not allocated: W/X with opc 11
      0xBD800900, 0x7DC00900, 0xFDC00900,  // Not allocated: S/H/D with opc 1x
      0x3CC01100,                          // LDUR Q
      0x3CC01D00, 0x3CC01500,              // pre/post-index LDR Q
      0x3CE16900,                          // register-offset LDR Q
      0xAD410500, 0xF9800900,              // LDP Q, PRFM
  };
  for (uint32_t word : unsupported) {
    EXPECT_TRUE(CompareLoadWords(word, word ^ (1u << 12)).empty()) << word;
  }
  // A load and a store, or two sizes, are not the same access.
  EXPECT_TRUE(CompareLoadWords(0xF9400900, 0xF9000D00).empty());
  EXPECT_TRUE(CompareLoadWords(0x79400900, 0x39400D00).empty());
  // Two accepted encodings must still agree on width and destination.
  EXPECT_TRUE(CompareLoadWords(0xBD400900, 0xFD400D00).empty());
  EXPECT_TRUE(CompareLoadWords(0x3DC00900, 0x3DC00D01).empty());
}

TEST(FlowGraphFromProtoTest, AnAddThatFormsAnAddressIsASite) {
  // ADD X0, X8, #imm after the page and its low half: the address of another
  // object than the one X8 has.
  const auto sites = CompareLoadWords(0x91004100, 0x91006100);
  ASSERT_EQ(sites.size(), 2);
  EXPECT_EQ(sites[0].address, 0x1008);
  EXPECT_EQ(sites[0].word, 0x91004100);
  EXPECT_EQ(sites[0].target, 0x1000 + 0x123 + 0x10);
  EXPECT_EQ(sites[1].target, 0x1000 + 0x123 + 0x18);
  // Into the register it adds to: followed like any other ADD before a load.
  EXPECT_EQ(CompareLoadWords(0x91004108, 0x91006108).size(), 2);
  constexpr uint32_t unsupported[] = {
      0x9100411F,  // ADD SP, X8, #0x10
      0x91404100,  // ADD X0, X8, #0x10, LSL #12
      0x11004100,  // ADD W0, W8, #0x10
      0xD1004100,  // SUB X0, X8, #0x10
      0xB1004100,  // ADDS X0, X8, #0x10
  };
  for (uint32_t word : unsupported) {
    EXPECT_TRUE(CompareLoadWords(word, word ^ (1u << 13)).empty()) << word;
  }
  // An ADD and a load, or two destinations, are not the same instruction.
  EXPECT_TRUE(CompareLoadWords(0x91004100, 0xF9400D00).empty());
  EXPECT_TRUE(CompareLoadWords(0x91004100, 0x91006101).empty());
  // From the stack pointer it is a place in the frame.
  EXPECT_TRUE(CompareLoadWords(0x910043E0, 0x910063E0).empty());
}

std::vector<FlowGraph::LoadSite> TraceLoadPast(uint32_t reg,
                                               uint32_t instruction) {
  const uint32_t page = 0x90000000 | reg;               // ADRP Xn, .
  const uint32_t base = 0x91048C00 | (reg << 5) | reg;  // ADD Xn, Xn, #0x123
  const auto binary = [&](uint32_t load) {
    return LoadedBinary(
        {{0x1000, {page, base, instruction, load | (reg << 5), kRet}}});
  };
  auto left = binary(0xFD400800);   // LDR D0, [Xn, #16]
  auto right = binary(0xFD400C00);  // LDR D0, [Xn, #24]
  FixedPoint pair(left.mutable_at(0x1000), right.mutable_at(0x1000));
  PairBlocksInOrder(&pair);
  return left.at(0x1000).GetDifferingLoadSites(right.at(0x1000));
}

TEST(FlowGraphFromProtoTest, ShiftedRegisterAddSubAndCmpRespectTheLoadBase) {
  constexpr uint32_t preserves_x9[] = {
      0x8B00002C,  // ADD X12, X1, X0
      0x0B400D2C,  // ADD W12, W9, W0, LSR #3
      0x8B89FC2C,  // ADD X12, X1, X9, ASR #63
      0xCB0D016C,  // SUB X12, X11, X13
      0x4B4D7D2C,  // SUB W12, W9, W13, LSR #31
      0xCB89FD6C,  // SUB X12, X11, X9, ASR #63
      0xEB0B011F,  // CMP X8, X11
      0x6B4B7D3F,  // CMP W9, W11, LSR #31
      0xEB89FD1F,  // CMP X8, X9, ASR #63
  };
  for (uint32_t word : preserves_x9) {
    SCOPED_TRACE(word);
    const auto sites = TraceLoadPast(9, word);
    ASSERT_EQ(sites.size(), 2);
    EXPECT_EQ(sites[0].target, 0x1123 + 16);
    EXPECT_EQ(sites[1].target, 0x1123 + 24);
  }
  constexpr uint32_t stops_trace[] = {
      0x8B000029,  // ADD X9, X1, X0
      0x0B000829,  // ADD W9, W1, W0, LSL #2
      0x8BC0002C,  // reserved shift kind
      0x0B00802C,  // invalid 32-bit shift by 32
      0x8B20402C,  // extended register, not shifted
      0xCB0D0169,  // SUB X9, X11, X13
      0x4B0D0969,  // SUB W9, W11, W13, LSL #2
      0xCBCD016C,  // SUB with reserved shift kind
      0x4B0D816C,  // SUB with invalid 32-bit shift by 32
      0xCB2D416C,  // SUB with extended register, not shifted
      0xEB0D016C,  // SUBS, not SUB
      0xEB0B0109,  // SUBS X9, X8, X11
      0x6B0B0109,  // SUBS W9, W8, W11
      0xEBCB011F,  // CMP with reserved shift kind
      0x6B0B811F,  // CMP with invalid 32-bit shift by 32
      0xEB2B411F,  // CMP X8, W11, UXTW (extended register)
  };
  for (uint32_t word : stops_trace) {
    EXPECT_TRUE(TraceLoadPast(9, word).empty()) << word;
  }
}

TEST(FlowGraphFromProtoTest, AndAndTstImmediateRespectTheLoadBase) {
  constexpr uint32_t preserves_x9[] = {
      0x927BE90B,  // AND X11, X8, #0xffffffffffffffe0
      0x1200F12B,  // AND W11, W9, #0x55555555
      0x92089D2B,  // AND X11, X9, #0xff00ff00ff00ff00
      0xF27D051F,  // TST X8, #0x18
      0x7200F13F,  // TST W9, #0x55555555
      0xF241013F,  // TST X9, #0x8000000000000000
  };
  for (uint32_t word : preserves_x9) {
    SCOPED_TRACE(word);
    const auto sites = TraceLoadPast(9, word);
    ASSERT_EQ(sites.size(), 2);
    EXPECT_EQ(sites[0].target, 0x1123 + 16);
    EXPECT_EQ(sites[1].target, 0x1123 + 24);
  }
  constexpr uint32_t stops_trace[] = {
      0x927BE909,  // AND X9, X8, #0xffffffffffffffe0
      0x121B6909,  // AND W9, W8, #0xffffffe0
      0x127BE90B,  // 64-bit element in a 32-bit operation
      0x9200FC0B,  // no element size
      0x9200F80B,  // one-bit element
      0x92007C0B,  // all-ones 32-bit element
      0x9240FC0B,  // all-ones 64-bit element
      0xB27BE90B,  // ORR immediate, not AND
      0xF27D0509,  // ANDS X9, X8, #0x18
      0x721D0509,  // ANDS W9, W8, #0x18
      0x727D051F,  // invalid TST: 64-bit element in a 32-bit operation
      0xF240FC1F,  // invalid TST: all-ones 64-bit element
  };
  for (uint32_t word : stops_trace) {
    EXPECT_TRUE(TraceLoadPast(9, word).empty()) << word;
  }
}

TEST(FlowGraphFromProtoTest, WideMovesOnlyClobberTheirDestinationRegister) {
  constexpr uint32_t preserves_x0[] = {
      0xD280000B,  // MOVZ X11, #0
      0xD2F579AB,  // MOVZ X11, #0xabcd, LSL #48
      0x52BFFFEB,  // MOVZ W11, #0xffff, LSL #16
      0x12800014,  // MOVN W20, #0
      0x92F579B4,  // MOVN X20, #0xabcd, LSL #48
      0x12BFFFF4,  // MOVN W20, #0xffff, LSL #16
      0x72A001C9,  // MOVK W9, #0xe, LSL #16
      0xF2F579A9,  // MOVK X9, #0xabcd, LSL #48
  };
  for (uint32_t word : preserves_x0) {
    SCOPED_TRACE(word);
    const auto sites = TraceLoadPast(0, word);
    ASSERT_EQ(sites.size(), 2);
    EXPECT_EQ(sites[0].target, 0x1123 + 16);
    EXPECT_EQ(sites[1].target, 0x1123 + 24);
  }
  constexpr uint32_t stops_trace[] = {
      0xD2800000,  // MOVZ X0, #0
      0x52A00000,  // MOVZ W0, #0, LSL #16
      0x52C0000B,  // Reserved: 32-bit MOVZ with shift 32
      0x52E0000B,  // Reserved: 32-bit MOVZ with shift 48
      0x92800000,  // MOVN X0, #0
      0x12A00000,  // MOVN W0, #0, LSL #16
      0x12C00014,  // Reserved: 32-bit MOVN with shift 32
      0x12E00014,  // Reserved: 32-bit MOVN with shift 48
      0xF2A001C0,  // MOVK X0, #0xe, LSL #16
      0x72A001C0,  // MOVK W0, #0xe, LSL #16
      0x72C00009,  // Reserved: 32-bit MOVK with shift 32
      0x72E00009,  // Reserved: 32-bit MOVK with shift 48
      0x32800009,  // Reserved move-wide opcode
  };
  for (uint32_t word : stops_trace) {
    EXPECT_TRUE(TraceLoadPast(0, word).empty()) << word;
  }
}

TEST(FlowGraphFromProtoTest, SubImmediateOnlyClobbersItsDestinationRegister) {
  constexpr uint32_t preserves_x9[] = {
      0xF100811F,  // CMP X8, #0x20
      0xF140053F,  // CMP X9, #1, LSL #12
      0x713FFD3F,  // CMP W9, #4095
      0xF10003FF,  // CMP SP, #0
      0xF10081AD,  // SUBS X13, X13, #0x20
      0x7140052D,  // SUBS W13, W9, #1, LSL #12
      0x5100096B,  // SUB W11, W11, #2
      0xD140052D,  // SUB X13, X9, #1, LSL #12
  };
  for (uint32_t word : preserves_x9) {
    SCOPED_TRACE(word);
    const auto sites = TraceLoadPast(9, word);
    ASSERT_EQ(sites.size(), 2);
    EXPECT_EQ(sites[0].target, 0x1123 + 16);
    EXPECT_EQ(sites[1].target, 0x1123 + 24);
  }
  EXPECT_TRUE(TraceLoadPast(9, 0xF1008109).empty());  // SUBS X9, X8, #0x20
  EXPECT_TRUE(TraceLoadPast(9, 0x71008109).empty());  // SUBS W9, W8, #0x20
  EXPECT_TRUE(TraceLoadPast(8, 0x51000908).empty());  // SUB W8, W8, #2
  EXPECT_TRUE(TraceLoadPast(8, 0xD1000908).empty());  // SUB X8, X8, #2
}

TEST(FlowGraphFromProtoTest, VectorWritesDoNotClobberTheLoadBase) {
  constexpr uint32_t vector_writes[] = {
      0x4F00E400,  // MOVI V0.16B, #0
      0x0F07E5E9,  // MOVI V9.8B, #0xef
      0x4F07E7E9,  // MOVI V9.16B, #0xff
      0x4E081D81,  // MOV V1.D[0], X12
      0x4E181D29,  // MOV V9.D[1], X9
      0x4E1C1D29,  // MOV V9.S[3], W9
      0x4E1E1D29,  // MOV V9.H[7], W9
      0x4E1F1D29,  // MOV V9.B[15], W9
      0x4E040D22,  // DUP V2.4S, W9
      0x4E040D29,  // DUP V9.4S, W9
      0x4E040421,  // DUP V1.4S, V1.S[0]
      0x4E1C07E9,  // DUP V9.4S, V31.S[3]
      0x5EF1B800,  // ADDP D0, V0.2D
      0x5EF1BBE9,  // ADDP D9, V31.2D
      0x4EB1B821,  // ADDV S1, V1.4S
      0x4EB1BBE9,  // ADDV S9, V31.4S
      0x4EE18400,  // ADD V0.2D, V0.2D, V1.2D
      0x4EF687E9,  // ADD V9.2D, V31.2D, V22.2D
      0x4EA58421,  // ADD V1.4S, V1.4S, V5.4S
      0x4EB687E9,  // ADD V9.4S, V31.4S, V22.4S
      0x4EA29401,  // MLA V1.4S, V0.4S, V2.4S
      0x4EB697E9,  // MLA V9.4S, V31.4S, V22.4S
      0x4EA29C29,  // MUL V9.4S, V1.4S, V2.4S
      0x2F10A429,  // USHLL V9.4S, V1.4H, #0
      0x4EA46F9C,  // SMIN V28.4S, V28.4S, V4.4S
      0x4EA06FE9,  // SMIN V9.4S, V31.4S, V0.4S
      0x4EA36449,  // SMAX V9.4S, V2.4S, V3.4S
      0x6EA38449,  // SUB V9.4S, V2.4S, V3.4S
      0x6EA0B849,  // NEG V9.4S, V2.4S
      0x4EA0A849,  // CMLT V9.4S, V2.4S, #0
      0x6EA31C49,  // BIT V9.16B, V2.16B, V3.16B
      0x6E631C49,  // BSL V9.16B, V2.16B, V3.16B
      0x6F3A0449,  // USHR V9.4S, V2.4S, #6
      0x0F1E8C49,  // RSHRN V9.4H, V2.4S, #2
      0x4F1E8C49,  // RSHRN2 V9.8H, V2.4S, #2
      0x0F10A449,  // SSHLL V9.4S, V2.4H, #0
      0x4F10A449,  // SSHLL2 V9.4S, V2.8H, #0
      0x3CDFD2B2,  // LDUR Q18, [X21, #-3]
      0x3CD00129,  // LDUR Q9, [X9, #-256]
      0x2D140FE0,  // STP S0, S3, [SP, #160]
      0x2D3F8D29,  // STP S9, S3, [X9, #-4]
      0xBC500129,  // LDUR S9, [X9, #-256]
      0xFC4FF3E9,  // LDUR D9, [SP, #255]
      0xBC404EE9,  // LDR S9, [X23, #4]!
      0xAD3E2929,  // STP Q9, Q10, [X9, #-64]
      0xAC812AC9,  // STP Q9, Q10, [X22], #32
      0x2E6480E1,  // UMLAL V1.4S, V7.4H, V4.4H
      0x2E7683E9,  // UMLAL V9.4S, V31.4H, V22.4H
      0x6EBD137B,  // UADDW2 V27.2D, V27.2D, V29.4S
      0x6EA013E9,  // UADDW2 V9.2D, V31.2D, V0.4S
      0x2EBD1318,  // UADDW V24.2D, V24.2D, V29.2S
      0x2EA013E9,  // UADDW V9.2D, V31.2D, V0.2S
      0x4E1703BD,  // TBL V29.16B, {V29.16B}, V23.16B
      0x4E0003E9,  // TBL V9.16B, {V31.16B}, V0.16B
      0x6F0907BD,  // USHR V29.16B, V29.16B, #7
      0x6F0F07E9,  // USHR V9.16B, V31.16B, #1
      0x6F080409,  // USHR V9.16B, V0.16B, #8
      0x2F08A421,  // USHLL V1.8H, V1.8B, #0
      0x2F08A7E9,  // USHLL V9.8H, V31.8B, #0
      0x4EA11C20,  // MOV V0.16B, V1.16B
      0x4EBF1FE9,  // MOV V9.16B, V31.16B
      0xAD7FF59C,  // LDP Q28, Q29, [X12, #-16]
      0xAD5F8129,  // LDP Q9, Q0, [X9, #1008]
      0xAD6027E0,  // LDP Q0, Q9, [SP, #-1024]
  };
  for (uint32_t word : vector_writes) {
    SCOPED_TRACE(word);
    const auto sites = TraceLoadPast(9, word);
    ASSERT_EQ(sites.size(), 2);
    EXPECT_EQ(sites[0].target, 0x1123 + 16);
    EXPECT_EQ(sites[1].target, 0x1123 + 24);
  }
  EXPECT_TRUE(TraceLoadPast(9, 0x4E083C09).empty());  // UMOV X9, V0.D[0]
  EXPECT_TRUE(TraceLoadPast(9, 0x0E043C09).empty());  // UMOV W9, V0.S[0]
  EXPECT_TRUE(TraceLoadPast(9, 0x4E001D81).empty());  // no element size
  EXPECT_TRUE(TraceLoadPast(9, 0x4E101D81).empty());  // reserved element size
  EXPECT_TRUE(TraceLoadPast(9, 0xADC08520).empty());  // LDP Q0, Q1, [X9, #16]!
  EXPECT_TRUE(TraceLoadPast(9, 0xACC08520).empty());  // LDP Q0, Q1, [X9], #16
  EXPECT_TRUE(TraceLoadPast(9, 0xA9412580).empty());  // LDP X0, X9, [X12, #16]
  EXPECT_TRUE(TraceLoadPast(9, 0xAD402529).empty());  // overlapping Q9 destinations
  EXPECT_TRUE(TraceLoadPast(9, 0xF85FD049).empty());  // LDUR X9, [X2, #-3]
  EXPECT_TRUE(TraceLoadPast(9, 0x3CC10529).empty());  // LDR Q9, [X9], #16
  EXPECT_TRUE(TraceLoadPast(9, 0x3CC10D29).empty());  // LDR Q9, [X9, #16]!
  EXPECT_TRUE(TraceLoadPast(9, 0x2D810D20).empty());  // STP S0, S3, [X9, #8]!
  EXPECT_TRUE(TraceLoadPast(9, 0x2C810D20).empty());  // STP S0, S3, [X9], #8
  EXPECT_TRUE(TraceLoadPast(9, 0xBC404D29).empty());  // LDR S9, [X9, #4]!
  EXPECT_TRUE(TraceLoadPast(9, 0xAC812929).empty());  // STP Q9, Q10, [X9], #32
  EXPECT_TRUE(TraceLoadPast(9, 0x0F008D29).empty());  // immh == 0: not a narrowing shift
}

TEST(FlowGraphFromProtoTest, IntegerResultsInvalidateOnlyTheirDestination) {
  constexpr uint32_t writes_x8[] = {
      0x11000528,  // ADD W8, W9, #1
      0xB1001128,  // ADDS X8, X9, #4
      0x0AAB7D28,  // BIC W8, W9, W11, ASR #31
      0x1A8B1128,  // CSEL W8, W9, W11, NE
      0xD37FF928,  // LSL X8, X9, #1
      0x53027D28,  // LSR W8, W9, #2
      0x1B0B3128,  // MADD W8, W9, W11, W12
      0x1B0B7D28,  // MUL W8, W9, W11
      0x93407D08,  // SXTW X8, W8
  };
  for (uint32_t word : writes_x8) {
    SCOPED_TRACE(word);
    EXPECT_TRUE(TraceLoadPast(8, word).empty());
    const auto sites = TraceLoadPast(9, word);
    ASSERT_EQ(sites.size(), 2);
    EXPECT_EQ(sites[0].target, 0x1123 + 16);
    EXPECT_EQ(sites[1].target, 0x1123 + 24);
  }
  EXPECT_TRUE(TraceLoadPast(9, 0x53207EE8).empty());  // Invalid 32-bit UBFM shift
  EXPECT_TRUE(TraceLoadPast(9, 0x1A981AF5).empty());  // Reserved CSEL opcode
}

TEST(FlowGraphFromProtoTest, WordLoadPairTracksBothDestinationsAndWriteback) {
  constexpr uint32_t preserves_x8[] = {
      0x297FB10A,  // LDP W10, W12, [X8, #-4]
      0x28C1312A,  // LDP W10, W12, [X9], #8
      0x28C133EA,  // LDP W10, W12, [SP], #8
  };
  for (uint32_t word : preserves_x8) {
    SCOPED_TRACE(word);
    const auto sites = TraceLoadPast(8, word);
    ASSERT_EQ(sites.size(), 2);
    EXPECT_EQ(sites[0].target, 0x1123 + 16);
    EXPECT_EQ(sites[1].target, 0x1123 + 24);
  }
  constexpr uint32_t stops_trace[] = {
      0x29413128,  // LDP W8, W12, [X9, #8]
      0x2941212A,  // LDP W10, W8, [X9, #8]
      0x28C1310A,  // LDP W10, W12, [X8], #8
      0x2941312C,  // Overlapping W12 destinations
      0x28C13129,  // Writeback overlaps first destination
      0x28C1252A,  // Writeback overlaps second destination
  };
  for (uint32_t word : stops_trace) {
    EXPECT_TRUE(TraceLoadPast(8, word).empty()) << word;
  }
}

TEST(FlowGraphFromProtoTest, ScalarFpWritesDoNotClobberTheLoadBase) {
  constexpr uint32_t fp_writes[] = {
      0x1E210808,  // FMUL S8, S0, S1
      0x1E601C28,  // FCSEL D8, D1, D0, NE
      0x1E2E1008,  // FMOV S8, #1.0
      0x1E2703E8,  // FMOV S8, WZR
      0x9E670008,  // FMOV D8, X0
      0x1F410408,  // FMADD D8, D0, D1, D1
  };
  for (uint32_t word : fp_writes) {
    SCOPED_TRACE(word);
    const auto sites = TraceLoadPast(8, word);
    ASSERT_EQ(sites.size(), 2);
    EXPECT_EQ(sites[0].target, 0x1123 + 16);
    EXPECT_EQ(sites[1].target, 0x1123 + 24);
  }
  constexpr uint32_t gpr_writes[] = {
      0x9E660008,  // FMOV X8, D0
      0x1E260008,  // FMOV W8, S0 (also overwrites X8)
      0x9E780008,  // FCVTZS X8, D0
      0x1E19BC08,  // FCVTZU W8, S0, #17
      0x9EAE0008,  // FMOV X8, V0.D[1]
  };
  for (uint32_t word : gpr_writes) {
    EXPECT_TRUE(TraceLoadPast(8, word).empty()) << word;
  }
}

TEST(FlowGraphFromProtoTest, LoadSitesRequireMappedTypedEdgesAndEntry) {
  const auto graph = [](uint32_t load, int target, int entry, bool swap_types) {
    return LoadedFunction(
        {{{"ADRL", {kAdrpX8, kAddX8X8}}, {"LDR", {load}},
          {"CBZ", {kCbzX0 + (target - 2) * 32}}},
         {{"RET", {kRet}}}, {{"RET", {kRet}}}, {{"RET", {kRet}}}},
        {{0, target, swap_types ? kFalse : kTrue},
         {0, 1, swap_types ? kTrue : kFalse}}, 0, entry);
  };
  auto compare = [&](int target, int entry, bool swap_types) {
    auto left = graph(kLdrX0X8, 2, 0, false);
    auto right = graph(kLdrX0X8 + (1 << 10), target, entry, swap_types);
    FixedPoint match(&*left, &*right);
    PairBlocksInOrder(&match);
    return left->GetDifferingLoadSites(*right).size();
  };
  EXPECT_EQ(compare(2, 0, false), 2);
  EXPECT_EQ(compare(3, 0, false), 0);  // same edge count, different destination
  EXPECT_EQ(compare(2, 0, true), 0);   // same destinations, opposite conditions
  EXPECT_EQ(compare(2, 1, false), 0);  // same edges, different entry
}

TEST(FlowGraphFromProtoTest, LoadSitesCheckEveryNestedOwner) {
  const auto binary = [](uint32_t load, const char* text) {
    return LoadedBinary(
        {{0x1000, {kAdrpX8, kAddX8X8, load, BlTo(0x100c, 0x2000), kRet}},
         {0x2000, {BlTo(0x2000, 0x3000), kRet}},
         {0x3000, {kAdrX8, kRet}}}, {{0x3000, text}});
  };
  auto compare = [&](const char* text, bool changed_call, bool matched_leaf) {
    auto left = binary(kLdrX0X8, "first");
    auto right = binary(kLdrX0X8 + (1 << 10), text);
    FixedPoint caller(left.mutable_at(0x1000), right.mutable_at(0x1000));
    FixedPoint helper(left.mutable_at(0x2000), right.mutable_at(0x2000));
    FixedPoint leaf(left.mutable_at(0x3000), right.mutable_at(0x3000));
    PairBlocksInOrder(&caller);
    PairBlocksInOrder(&helper);
    if (matched_leaf) PairBlocksInOrder(&leaf);
    if (changed_call) leaf.SetFlag(CHANGE_CALLS);
    return left.at(0x1000).GetDifferingLoadSites(right.at(0x1000)).size();
  };
  EXPECT_EQ(compare("first", false, true), 2);
  EXPECT_EQ(compare("second", false, true), 0);
  EXPECT_EQ(compare("first", true, true), 0);
  EXPECT_EQ(compare("first", false, false), 0);
}

std::vector<uint32_t> ThunkWords(Address pc, Address target, uint32_t reg) {
  const uint32_t pages = (target >> 12) - (pc >> 12);
  return {0x90000000 | ((pages & 3) << 29) | (((pages >> 2) & 0x7ffff) << 5) |
              reg,
          0x91000000 | (static_cast<uint32_t>(target & 4095) << 10) |
              (reg << 5) | reg,
          0xd61f0000 | (reg << 5)};
}

// The caller uses a load whose field is checked later, then makes a call
// through two thunks (one forward, one backward) to a small matched leaf.
struct ThunkChain {
  Address first = 0x3200;
  Address second = 0x4100;
  Address leaf = 0x2280;
  uint32_t reg = 16;
  bool direct = false;
  bool missing_bytes = false;
  Address target_override = 0;
  bool wrong_reference = false;
  bool extra_string = false;

  LoadedBinary Load(uint32_t displacement) const {
    const Address destination = target_override ? target_override : leaf;
    auto thunk = ThunkWords(second, destination, reg);
    std::map<Address, std::string> bytes, strings;
    if (missing_bytes) {
      thunk.push_back(kNop);
      bytes[second + 12] = "";
    }
    if (extra_string) strings[second] = "different";
    return LoadedBinary(
        {{0x1000, {kAdrpX8, kAddX8X8, displacement,
                   BlTo(0x100c, direct ? leaf : first), kRet}},
         {leaf, {kMovX0X1, kRet}}, {0x2800, {kMovX0X1, kRet}},
         {first, ThunkWords(first, second, 16)}, {second, thunk}},
        strings, bytes,
        {{first + 8, second}, {second + 8, wrong_reference ? first : destination}});
  }
};

std::vector<FlowGraph::LoadSite> CompareThunkChains(
    const ThunkChain& left, const ThunkChain& right,
    bool pair_second = true, int second_flags = CHANGE_NONE) {
  auto one = left.Load(kLdrX0X8);
  auto two = right.Load(kLdrX0X8 + (1 << 10));
  FixedPoint caller(one.mutable_at(0x1000), two.mutable_at(0x1000));
  FixedPoint first(one.mutable_at(left.first), two.mutable_at(right.first));
  FixedPoint second(one.mutable_at(left.second), two.mutable_at(right.second));
  FixedPoint leaf(one.mutable_at(left.leaf), two.mutable_at(right.leaf));
  PairBlocksInOrder(&caller);
  PairBlocksInOrder(&first);
  if (pair_second) PairBlocksInOrder(&second);
  second.SetFlags(second_flags);
  PairBlocksInOrder(&leaf);
  return one.at(0x1000).GetDifferingLoadSites(two.at(0x1000));
}

TEST(FlowGraphFromProtoTest, LoadSitesVerifyBothThunkChainsAtThePairedCall) {
  const auto sites = CompareThunkChains({}, {.first = 0x3350, .second = 0x5120,
                                             .leaf = 0x2340});
  ASSERT_EQ(sites.size(), 2);
  // Only candidate sites: don't erase the field displacement or conflate
  // different effective addresses for the downstream object check.
  EXPECT_EQ(sites[0].target, 0x1133);
  EXPECT_EQ(sites[1].target, 0x113b);

  EXPECT_TRUE(CompareThunkChains({}, {.direct = true}).empty());
  EXPECT_TRUE(CompareThunkChains({}, {.reg = 17}).empty());
  EXPECT_TRUE(CompareThunkChains({}, {}, /*pair_second=*/false).empty());
  EXPECT_TRUE(CompareThunkChains({}, {}, true, CHANGE_CALLS).empty());
}

TEST(FlowGraphFromProtoTest, LoadSitesRequireCompleteResolvedThunkHops) {
  EXPECT_TRUE(CompareThunkChains({}, {.missing_bytes = true}).empty());
  EXPECT_TRUE(CompareThunkChains({}, {.extra_string = true}).empty());
  EXPECT_TRUE(CompareThunkChains({}, {.wrong_reference = true}).empty());
  // Same instructions at a different, unmatched owner.
  EXPECT_TRUE(CompareThunkChains({}, {.target_override = 0x2800}).empty());
  // No flow graph at the decoded destination, on one or both sides.
  EXPECT_TRUE(CompareThunkChains({}, {.target_override = 0x7800}).empty());
  EXPECT_TRUE(CompareThunkChains({.target_override = 0x7800},
                                 {.target_override = 0x7800}).empty());
}

TEST(FlowGraphFromProtoTest, LoadSitesCheckHelperAtEachCallPosition) {
  const auto binary = [](uint32_t load, Address first, Address second) {
    return LoadedBinary(
        {{0x1000, {kAdrpX8, kAddX8X8, load, BlTo(0x100c, first),
                   BlTo(0x1010, second), BlTo(0x1014, 0x2000), kRet}},
         {0x2000, {kAdrX8, kRet}}, {0x3000, {kAdrX8, kRet}}},
        {{0x2000, "first"}, {0x3000, "second"}});
  };
  auto compare = [&](Address first, Address second) {
    auto left = binary(kLdrX0X8, 0x2000, 0x3000);
    auto right = binary(kLdrX0X8 + (1 << 10), first, second);
    FixedPoint caller(left.mutable_at(0x1000), right.mutable_at(0x1000));
    FixedPoint a(left.mutable_at(0x2000), right.mutable_at(0x2000));
    FixedPoint b(left.mutable_at(0x3000), right.mutable_at(0x3000));
    PairBlocksInOrder(&caller);
    PairBlocksInOrder(&a);
    PairBlocksInOrder(&b);
    return left.at(0x1000).GetDifferingLoadSites(right.at(0x1000)).size();
  };
  EXPECT_EQ(compare(0x2000, 0x3000), 2);
  EXPECT_EQ(compare(0x3000, 0x2000), 0);
}

TEST(FlowGraphFromProtoTest, LoadSitesAllowOneSidedRegisterOnlyOutlining) {
  LoadedBinary left({{0x1000, {kAdrpX8, kAddX8X8, kLdrX0X8, kMovX0X1, kRet}}});
  LoadedBinary right(
      {{0x1000, {kAdrpX8, kAddX8X8, kLdrX0X8 + (1 << 10),
                 BlTo(0x100c, 0x2000), kRet}},
       {0x2000, {kMovX0X1, kRet}}});
  FixedPoint caller(left.mutable_at(0x1000), right.mutable_at(0x1000));
  PairBlocksInOrder(&caller);
  EXPECT_EQ(left.at(0x1000).GetDifferingLoadSites(right.at(0x1000)).size(), 2);
}

TEST(FlowGraphFromProtoTest, LoadSitesRequireTheMatchedCallInstruction) {
  // Both streams make one call to the same matched helper, which emits no
  // bytes after expansion. Moving it across MOV leaves the streams equal
  // except for the load, but the expansion is no longer at the paired site.
  LoadedBinary left(
      {{0x1000, {kAdrpX8, kAddX8X8, kLdrX0X8, BlTo(0x100c, 0x2000),
                 kMovX0X1, kRet}}, {0x2000, {kRet}}});
  LoadedBinary right(
      {{0x1000, {kAdrpX8, kAddX8X8, kLdrX0X8 + (1 << 10), kMovX0X1,
                 BlTo(0x1010, 0x2000), kRet}}, {0x2000, {kRet}}});
  FixedPoint caller(left.mutable_at(0x1000), right.mutable_at(0x1000));
  FixedPoint helper(left.mutable_at(0x2000), right.mutable_at(0x2000));
  PairBlocksInOrder(&caller);
  PairBlocksInOrder(&helper);
  EXPECT_TRUE(left.at(0x1000).GetDifferingLoadSites(right.at(0x1000)).empty());
}

TEST(FlowGraphFromProtoTest, LoadSitesRequireWholeInstructionsInEveryOwner) {
  using Overrides = std::map<Address, std::string>;
  const auto binary = [](uint32_t load, bool outlined, const Overrides& raw) {
    if (outlined) {
      return LoadedBinary(
          {{0x1000, {kAdrpX8, kAddX8X8, load, BlTo(0x100c, 0x2000), kRet}},
           {0x2000, {kNop, kNop, kRet}}}, {}, raw);
    }
    return LoadedBinary(
        {{0x1000, {kAdrpX8, kAddX8X8, load, kNop, kNop, kRet}}}, {}, raw);
  };
  constexpr uint32_t other_load = kLdrX0X8 + (1 << 10);
  for (bool outlined : {false, true}) {
    SCOPED_TRACE(outlined);
    const Address nop = outlined ? 0x2000 : 0x100c;
    const auto words =
        binary(kLdrX0X8, outlined, {}).at(0x1000).GetInlinedWords();
    const auto other_words =
        binary(other_load, outlined, {}).at(0x1000).GetInlinedWords();
    const auto compare = [&](const Overrides& primary,
                             const Overrides& secondary) {
      auto left = binary(kLdrX0X8, outlined, primary);
      auto right = binary(other_load, outlined, secondary);
      FixedPoint caller(left.mutable_at(0x1000), right.mutable_at(0x1000));
      PairBlocksInOrder(&caller);
      FixedPoint helper;
      if (outlined) {
        helper = FixedPoint(left.mutable_at(0x2000), right.mutable_at(0x2000));
        PairBlocksInOrder(&helper);
      }
      EXPECT_EQ(left.at(0x1000).GetInlinedWords(), words);
      EXPECT_EQ(right.at(0x1000).GetInlinedWords(), other_words);
      return left.at(0x1000).GetDifferingLoadSites(right.at(0x1000)).size();
    };
    ASSERT_EQ(compare({}, {}), 2);
    // Either omit an instruction or split a NOP into two half words. Both
    // concatenations are word-aligned and leave normal scoring unchanged.
    const Overrides malformed[] = {
        {{nop, ""}}, {{nop, "\x1f\x20"}, {nop + 4, "\x03\xd5"}}};
    for (const auto& raw : malformed) {
      EXPECT_EQ(compare(raw, {}), 0);
      EXPECT_EQ(compare({}, raw), 0);
    }
  }
}

TEST(FlowGraphFromProtoTest, LoadSitesAcceptMultiwordSourceInstructions) {
  const auto function = [](uint32_t load) {
    return LoadedFunction(
        {{{"ADRL", {kAdrpX8, kAddX8X8}}, {"LDR", {load}}, {"RET", {kRet}}}},
        {});
  };
  auto left = function(kLdrX0X8);
  auto right = function(kLdrX0X8 + (1 << 10));
  FixedPoint pair(&*left, &*right);
  PairBlocksInOrder(&pair);
  const auto sites = left->GetDifferingLoadSites(*right);
  ASSERT_EQ(sites.size(), 2);
  EXPECT_EQ(sites[0].address, 0x1008);
  EXPECT_EQ(sites[1].address, 0x1008);
}

TEST(FlowGraphFromProtoTest, OnlyRegularResultDatabaseWritesLoadSites) {
  LoadedBinary left({{0x1000, {kAdrpX8, kAddX8X8, kLdrX0X8, kRet}}});
  LoadedBinary right(
      {{0x1000, {kAdrpX8, kAddX8X8, kLdrX0X8 + (1 << 10), kRet}}});
  FixedPoint pair(left.mutable_at(0x1000), right.mutable_at(0x1000),
                  MatchingStep::kFunctionManualName);
  PairBlocksInOrder(&pair);
  const FixedPoints pairs{pair};
  ABSL_ASSERT_OK_AND_ASSIGN(auto full, DatabaseWriter::Create(":memory:"));
  ABSL_ASSERT_OK_AND_ASSIGN(
      auto visual, DatabaseWriter::Create("test_loadsite_visual.database",
                                          /*recreate=*/true));
  for (auto* writer : {full.get(), visual.get()}) {
    ASSERT_THAT(writer->Write(left.call_graph(), right.call_graph(),
                              left.flow_graphs(), right.flow_graphs(), pairs),
                IsOk());
    ABSL_ASSERT_OK_AND_ASSIGN(
        auto stmt,
        writer->database()->Statement("SELECT COUNT(*) FROM loadsite"));
    ASSERT_THAT(stmt.Execute(), IsOk());
    int count;
    stmt.Into(&count);
    EXPECT_EQ(count, writer == full.get() ? 2 : 0);
  }
  visual->Close();
  std::remove(visual->filename().c_str());
}

// An outliner moves instructions into a function of their own in one build
// and leaves them in place, or cuts them differently, in the next.
TEST(FlowGraphFromProtoTest, InliningUndoesOutlining) {
  constexpr uint32_t kAddX0 = 0x91004260;   // ADD X0, X19, #0x10
  constexpr uint32_t kMovX1X20 = 0xAA1403E1;
  // In place: add, mov, call, return.
  LoadedBinary in_place({{0x1000, {kAddX0, kMovX1X20, BlTo(0x1008, 0x9000),
                                   kRet}},
                         {0x9000, {kRet}}});
  // The add and the mov in a fragment that is called.
  LoadedBinary called({{0x1000, {BlTo(0x1000, 0x5000), BlTo(0x1004, 0x9000),
                                 kRet}},
                       {0x5000, {kAddX0, kMovX1X20, kRet}},
                       {0x9000, {kRet}}});
  // The fragment also makes the call, by jumping to the callee, and the
  // function jumps to the fragment.
  LoadedBinary jumped({{0x1000, {BTo(0x1000, 0x5000)}},
                       {0x5000, {kAddX0, kMovX1X20, BTo(0x5008, 0x9000)}},
                       {0x9000, {kRet}}});
  // A fragment that calls a fragment.
  LoadedBinary nested({{0x1000, {BlTo(0x1000, 0x5000), BlTo(0x1004, 0x9000),
                                 kRet}},
                       {0x5000, {kAddX0, BTo(0x5004, 0x6000)}},
                       {0x6000, {kMovX1X20, kRet}},
                       {0x9000, {kRet}}});

  const uint64_t expected = in_place.at(0x1000).GetHashWithInlinedCallees();
  EXPECT_EQ(called.at(0x1000).GetHashWithInlinedCallees(), expected);
  EXPECT_EQ(nested.at(0x1000).GetHashWithInlinedCallees(), expected);
  EXPECT_NE(called.at(0x1000).GetHash(), in_place.at(0x1000).GetHash());

  // The callee at 0x9000 only returns, so with it in place nothing is left
  // of the call to it. Compare what jumps there with the same without it.
  LoadedBinary without_call({{0x1000, {kAddX0, kMovX1X20, kRet}}});
  EXPECT_EQ(jumped.at(0x1000).GetHashWithInlinedCallees(),
            without_call.at(0x1000).GetHashWithInlinedCallees());
  EXPECT_EQ(in_place.at(0x1000).GetHashWithInlinedCallees(),
            without_call.at(0x1000).GetHashWithInlinedCallees());

  // An address whose page is loaded in a fragment and completed in the
  // function is still an address, wherever it points.
  LoadedBinary split_address(
      {{0x1000, {BlTo(0x1000, 0x5000), kAddX8X8, kRet}},
       {0x5000, {kAdrpX8, kRet}}});
  LoadedBinary whole_address(
      {{0x1000, {kAdrpX8 | 0x60000000, kAddX8X8 ^ (0x7 << 10), kRet}}});
  EXPECT_EQ(split_address.at(0x1000).GetHashWithInlinedCallees(),
            whole_address.at(0x1000).GetHashWithInlinedCallees());
  EXPECT_NE(split_address.at(0x1000).GetHash(),
            whole_address.at(0x1000).GetHash());

  // A fragment that makes a call keeps the return address of its own caller
  // around it, in a frame record or by itself.
  constexpr uint32_t kLdrX0X0 = 0xF9400000;
  constexpr uint32_t kPushFrame = 0xA9BF7BFD;
  constexpr uint32_t kMovX29Sp = 0x910003FD;
  constexpr uint32_t kPopFrame = 0xA8C17BFD;
  constexpr uint32_t kPushLr = 0xF81F0FFE;
  constexpr uint32_t kPopLr = 0xF84107FE;
  constexpr uint32_t kBlrX22 = 0xD63F02C0;
  constexpr uint32_t kBrX22 = 0xD61F02C0;
  LoadedBinary call_in_place({{0x1000, {kLdrX0X0, kBlrX22, kAddX0, kRet}}});
  LoadedBinary call_in_frame(
      {{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
       {0x5000, {kPushFrame, kMovX29Sp, kLdrX0X0, kBlrX22, kPopFrame, kRet}}});
  LoadedBinary call_with_lr_pushed(
      {{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
       {0x5000, {kPushLr, kLdrX0X0, kBlrX22, kPopLr, kRet}}});
  // The fragment ends in the call, made as a jump through a register.
  LoadedBinary call_as_jump({{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
                             {0x5000, {kLdrX0X0, kBrX22}}});
  // The function keeps its own return address in a register around a call
  // of a fragment that does not follow the calling convention.
  constexpr uint32_t kMovX1X30 = 0xAA1E03E1;
  constexpr uint32_t kMovX30X1 = 0xAA0103FE;
  LoadedBinary lr_in_register(
      {{0x1000, {kMovX1X30, BlTo(0x1004, 0x5000), kMovX30X1, kAddX0, kRet}},
       {0x5000, {kLdrX0X0, kBlrX22, kRet}}});
  for (const LoadedBinary* binary :
       {&call_in_frame, &call_with_lr_pushed, &call_as_jump, &lr_in_register}) {
    EXPECT_EQ(binary->at(0x1000).GetHashWithInlinedCallees(),
              call_in_place.at(0x1000).GetHashWithInlinedCallees());
  }

  // The fragment goes on to another function after it took the return address
  // back, or is itself reached by a jump from a fragment.
  LoadedBinary frame_then_jump(
      {{0x1000, {BlTo(0x1000, 0x5000), kRet}},
       {0x5000, {kPushFrame, kMovX29Sp, kLdrX0X0, kBlrX22, kPopFrame,
                 BTo(0x5014, 0x9000)}},
       {0x9000, {kAddX0, kAddX0, kAddX0, kAddX0, kAddX0, kAddX0, kAddX0,
                 kAddX0, kAddX0, kAddX0, kAddX0, kAddX0, kAddX0, kAddX0,
                 kAddX0, kAddX0, kAddX0, kAddX0, kAddX0, kAddX0, kAddX0,
                 kAddX0, kAddX0, kAddX0, kAddX0, kRet}}});
  LoadedBinary frame_then_jump_in_place(
      {{0x1000, {kLdrX0X0, kBlrX22, BlTo(0x1008, 0x9000), kRet}},
       {0x9000, {kAddX0, kAddX0, kAddX0, kAddX0, kAddX0, kAddX0, kAddX0,
                 kAddX0, kAddX0, kAddX0, kAddX0, kAddX0, kAddX0, kAddX0,
                 kAddX0, kAddX0, kAddX0, kAddX0, kAddX0, kAddX0, kAddX0,
                 kAddX0, kAddX0, kAddX0, kAddX0, kRet}}});
  EXPECT_EQ(frame_then_jump.at(0x1000).GetHashWithInlinedCallees(),
            frame_then_jump_in_place.at(0x1000).GetHashWithInlinedCallees());
  LoadedBinary frame_behind_jump(
      {{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
       {0x5000, {kMovX1X30 ^ 0x1E0000 ^ 0x140000, BTo(0x5004, 0x6000)}},
       {0x6000, {kPushFrame, kMovX29Sp, kLdrX0X0, kBlrX22, kPopFrame, kRet}}});
  LoadedBinary frame_behind_jump_in_place(
      {{0x1000,
        {kMovX1X30 ^ 0x1E0000 ^ 0x140000, kLdrX0X0, kBlrX22, kAddX0, kRet}}});
  EXPECT_EQ(frame_behind_jump.at(0x1000).GetHashWithInlinedCallees(),
            frame_behind_jump_in_place.at(0x1000).GetHashWithInlinedCallees());

  // The return address is pushed around the call of a fragment by a function
  // that has not saved it otherwise.
  LoadedBinary pushed_at_call(
      {{0x1000, {kPushLr, BlTo(0x1004, 0x5000), kPopLr, kAddX0, kRet}},
       {0x5000, {kLdrX0X0, kBlrX22, kRet}}});
  LoadedBinary pushed_at_call_in_place(
      {{0x1000, {kLdrX0X0, kBlrX22, kAddX0, kRet}}});
  EXPECT_EQ(pushed_at_call.at(0x1000).GetHashWithInlinedCallees(),
            pushed_at_call_in_place.at(0x1000).GetHashWithInlinedCallees());

  // Code that restores what its caller saved, the link register among it,
  // returns through another register that it copied the return address to.
  constexpr uint32_t kMovX16X30 = 0xAA1E03F0;       // MOV X16, X30
  constexpr uint32_t kRetX16 = 0xD65F0200;          // RET X16
  constexpr uint32_t kLdpX29X30Sp16 = 0xA9417BFD;   // LDP X29, X30, [SP, #16]
  constexpr uint32_t kMovX0X16 = 0xAA1003E0;        // MOV X0, X16
  LoadedBinary restores_elsewhere(
      {{0x1000, {kLdrX0X0, BlTo(0x1004, 0x5000), kRet}},
       {0x5000, {kMovX16X30, kLdpX29X30Sp16, kRetX16}}});
  LoadedBinary restores_in_place(
      {{0x1000, {kLdrX0X0, kLdpX29X30Sp16, kRet}}});
  EXPECT_EQ(restores_elsewhere.at(0x1000).GetHashWithInlinedCallees(),
            restores_in_place.at(0x1000).GetHashWithInlinedCallees());
  // The register is used for something else as well: stays a call.
  LoadedBinary uses_register(
      {{0x1000, {kLdrX0X0, BlTo(0x1004, 0x5000), kRet}},
       {0x5000, {kMovX16X30, kMovX0X16, kLdpX29X30Sp16, kRetX16}}});
  LoadedBinary uses_register_in_place(
      {{0x1000, {kLdrX0X0, kMovX0X16, kLdpX29X30Sp16, kRet}}});
  EXPECT_NE(uses_register.at(0x1000).GetHashWithInlinedCallees(),
            uses_register_in_place.at(0x1000).GetHashWithInlinedCallees());

  // A jump that does not reach its target goes through a thunk the linker
  // made: ADRP X16; ADD X16, X16, #0x10; BR X16, here to 0x9010.
  constexpr uint32_t kAdrpX16TwoPages = 0xD0000010;
  constexpr uint32_t kAddX16X16 = 0x91004210;
  constexpr uint32_t kBrX16 = 0xD61F0200;
  LoadedBinary through_thunk(
      {{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
       {0x5000, {kLdrX0X0, BTo(0x5004, 0x7000)}},
       {0x7000, {kAdrpX16TwoPages, kAddX16X16, kBrX16}},
       {0x9010, {kMovX0X1, kRet}}});
  LoadedBinary without_thunk(
      {{0x1000, {kLdrX0X0, kMovX0X1, kAddX0, kRet}}});
  LoadedBinary other_target(
      {{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
       {0x5000, {kLdrX0X0, BTo(0x5004, 0x7000)}},
       {0x7000, {kAdrpX16TwoPages, kAddX16X16, kBrX16}},
       {0x9010, {kAddX0, kRet}}});
  EXPECT_EQ(through_thunk.at(0x1000).GetHashWithInlinedCallees(),
            without_thunk.at(0x1000).GetHashWithInlinedCallees());
  EXPECT_NE(through_thunk.at(0x1000).GetHashWithInlinedCallees(),
            other_target.at(0x1000).GetHashWithInlinedCallees());
  // Without their callees the two with a thunk are the same instructions.
  EXPECT_EQ(through_thunk.at(0x5000).GetHash(),
            other_target.at(0x5000).GetHash());
  EXPECT_NE(through_thunk.at(0x5000).GetHashWithInlinedCallees(),
            other_target.at(0x5000).GetHashWithInlinedCallees());

  // A fragment that reaches into the stack does so 16 bytes further in than
  // the same instructions in place, for the return address it pushed.
  constexpr uint32_t kLdrX0Sp16 = 0xF9400BE0;  // LDR X0, [SP, #16]
  constexpr uint32_t kLdrX0Sp32 = 0xF94013E0;  // LDR X0, [SP, #32]
  LoadedBinary stack_in_place({{0x1000, {kLdrX0Sp16, kBlrX22, kAddX0, kRet}}});
  LoadedBinary stack_in_fragment(
      {{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
       {0x5000, {kPushLr, kLdrX0Sp32, kBlrX22, kPopLr, kRet}}});
  LoadedBinary stack_elsewhere(
      {{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
       {0x5000, {kPushLr, kLdrX0Sp16, kBlrX22, kPopLr, kRet}}});
  EXPECT_EQ(stack_in_fragment.at(0x1000).GetHashWithInlinedCallees(),
            stack_in_place.at(0x1000).GetHashWithInlinedCallees());
  EXPECT_NE(stack_elsewhere.at(0x1000).GetHashWithInlinedCallees(),
            stack_in_place.at(0x1000).GetHashWithInlinedCallees());

  // Pushing the return address alone leaves the frame pointer where it was,
  // so what a fragment reaches through it is the same in place. A frame
  // record of its own moves the frame pointer.
  constexpr uint32_t kLdurX0X29 = 0xF85F83A0;  // LDUR X0, [X29, #-8]
  LoadedBinary frame_pointer_in_place(
      {{0x1000, {kLdurX0X29, kBlrX22, kAddX0, kRet}}});
  LoadedBinary frame_pointer_pushed_lr(
      {{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
       {0x5000, {kPushLr, kLdurX0X29, kBlrX22, kPopLr, kRet}}});
  LoadedBinary frame_pointer_pushed_at_call(
      {{0x1000, {kPushLr, BlTo(0x1004, 0x5000), kPopLr, kAddX0, kRet}},
       {0x5000, {kLdurX0X29, kBlrX22, kRet}}});
  LoadedBinary frame_pointer_frame_record(
      {{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
       {0x5000,
        {kPushFrame, kMovX29Sp, kLdurX0X29, kBlrX22, kPopFrame, kRet}}});
  const uint64_t frame_pointer_hash =
      frame_pointer_in_place.at(0x1000).GetHashWithInlinedCallees();
  EXPECT_EQ(frame_pointer_pushed_lr.at(0x1000).GetHashWithInlinedCallees(),
            frame_pointer_hash);
  EXPECT_EQ(
      frame_pointer_pushed_at_call.at(0x1000).GetHashWithInlinedCallees(),
      frame_pointer_hash);
  EXPECT_NE(frame_pointer_frame_record.at(0x1000).GetHashWithInlinedCallees(),
            frame_pointer_hash);

  // The copy of the return address is used for something else afterwards: it
  // is not there just for the call.
  constexpr uint32_t kMovX0X1 = 0xAA0103E0;
  LoadedBinary lr_copy_used(
      {{0x1000,
        {kMovX1X30, BlTo(0x1004, 0x5000), kMovX30X1, kMovX0X1, kAddX0, kRet}},
       {0x5000, {kLdrX0X0, kBlrX22, kRet}}});
  LoadedBinary lr_copy_gone(
      {{0x1000, {kLdrX0X0, kBlrX22, kMovX0X1, kAddX0, kRet}}});
  EXPECT_NE(lr_copy_used.at(0x1000).GetHashWithInlinedCallees(),
            lr_copy_gone.at(0x1000).GetHashWithInlinedCallees());

  // A fragment that works out where to jump does not come back.
  constexpr uint32_t kAddX22Table = 0x8B170AD6;  // ADD X22, X22, X23, LSL #2
  LoadedBinary dispatch({{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
                         {0x5000, {kAddX22Table, kBrX22}}});
  LoadedBinary dispatch_in_place(
      {{0x1000, {kAddX22Table, kBlrX22, kAddX0, kRet}}});
  EXPECT_NE(dispatch.at(0x1000).GetHashWithInlinedCallees(),
            dispatch_in_place.at(0x1000).GetHashWithInlinedCallees());

  // Other instructions in the fragment are other code.
  LoadedBinary other({{0x1000, {BlTo(0x1000, 0x5000), BlTo(0x1004, 0x9000),
                                kRet}},
                      {0x5000, {kAddX0, kAddX0, kRet}},
                      {0x9000, {kRet}}});
  EXPECT_NE(other.at(0x1000).GetHashWithInlinedCallees(), expected);
}

// A function leaves for another one that the linker placed right behind it
// in one build and elsewhere in the other. Where it is behind, and nothing
// else makes it a function, the two are one function with a jump to the
// next instruction in it.
TEST(FlowGraphFromProtoTest, JumpToTheNextInstructionIsLeftOut) {
  constexpr uint32_t kAddX0 = 0x91004260;  // ADD X0, X19, #0x10
  LoadedBinary elsewhere({{0x1000, {kMovX0X1, BTo(0x1004, 0x5000)}},
                          {0x5000, {kAddX0, kRet}}});
  LoadedBinary behind(
      {{0x1000, {kMovX0X1, BTo(0x1004, 0x1008), kAddX0, kRet}}});
  LoadedBinary without({{0x1000, {kMovX0X1, kAddX0, kRet}}});
  EXPECT_EQ(behind.at(0x1000).GetHash(), without.at(0x1000).GetHash());
  EXPECT_EQ(behind.at(0x1000).GetHashWithInlinedCallees(),
            elsewhere.at(0x1000).GetHashWithInlinedCallees());
  // A function of its own behind the jump is left for like any other.
  LoadedBinary function_behind({{0x1000, {kMovX0X1, BTo(0x1004, 0x1008)}},
                                {0x1008, {kAddX0, kRet}}});
  EXPECT_EQ(function_behind.at(0x1000).GetHash(),
            elsewhere.at(0x1000).GetHash());
  EXPECT_NE(function_behind.at(0x1000).GetHash(),
            behind.at(0x1000).GetHash());
}

// An outlined fragment can change a register that the calling convention
// says a call leaves alone, and that its caller holds a page address in.
TEST(FlowGraphFromProtoTest, SmallCalleesCanEndPageRegisters) {
  constexpr uint32_t kAdrpX19 = 0x90000013;
  constexpr uint32_t kMovX19X0 = 0xAA0003F3;       // MOV X19, X0
  constexpr uint32_t kLdrX0X19 = 0xF9400A60;       // LDR X0, [X19, #0x10]
  constexpr uint32_t kLdrX0X19Other = 0xF9400E60;  // LDR X0, [X19, #0x18]
  constexpr uint32_t kMovX1X20 = 0xAA1403E1;
  const auto build = [&](uint32_t load, uint32_t fragment) {
    return LoadedBinary({{0x1000, {kAdrpX19, BlTo(0x1004, 0x5000), load,
                                   kRet}},
                         {0x5000, {fragment, kRet}}});
  };
  // The fragment overwrites X19: the offset is an offset into what X0 held.
  EXPECT_NE(build(kLdrX0X19, kMovX19X0).at(0x1000).GetHash(),
            build(kLdrX0X19Other, kMovX19X0).at(0x1000).GetHash());
  // A fragment saves X19 in a fragment of its own and restores it in a third
  // that it leaves for: the page is still there after all of that.
  constexpr uint32_t kPushX19 = 0xF81F0FF3;  // STR X19, [SP, #-16]!
  constexpr uint32_t kPopX19 = 0xF84107F3;   // LDR X19, [SP], #16
  const auto saved = [&](uint32_t load, uint32_t restore) {
    return LoadedBinary(
        {{0x1000, {kAdrpX19, BlTo(0x1004, 0x5000), load, kRet}},
         {0x5000, {BlTo(0x5000, 0x6000), kMovX19X0, BTo(0x5008, 0x7000)}},
         {0x6000, {kPushX19, kRet}},
         {0x7000, {restore, kRet}}});
  };
  EXPECT_EQ(saved(kLdrX0X19, kPopX19).at(0x1000).GetHash(),
            saved(kLdrX0X19Other, kPopX19).at(0x1000).GetHash());
  EXPECT_EQ(
      saved(kLdrX0X19, kPopX19).at(0x1000).GetHashWithInlinedCallees(),
      saved(kLdrX0X19Other, kPopX19).at(0x1000).GetHashWithInlinedCallees());
  constexpr uint32_t kAddSp16 = 0x910043FF;  // ADD SP, SP, #16
  EXPECT_NE(saved(kLdrX0X19, kAddSp16).at(0x1000).GetHash(),
            saved(kLdrX0X19Other, kAddSp16).at(0x1000).GetHash());
  EXPECT_NE(
      saved(kLdrX0X19, kAddSp16).at(0x1000).GetHashWithInlinedCallees(),
      saved(kLdrX0X19Other, kAddSp16).at(0x1000).GetHashWithInlinedCallees());
  // The restore is in code that returns through another register.
  constexpr uint32_t kMovX16X30 = 0xAA1E03F0;  // MOV X16, X30
  constexpr uint32_t kRetX16 = 0xD65F0200;     // RET X16
  const auto restored = [&](uint32_t load) {
    return LoadedBinary(
        {{0x1000, {kAdrpX19, BlTo(0x1004, 0x5000), load, kRet}},
         {0x5000, {kPushX19, kMovX19X0, BTo(0x5008, 0x7000)}},
         {0x7000, {kMovX16X30, kPopX19, kRetX16}}});
  };
  EXPECT_EQ(restored(kLdrX0X19).at(0x1000).GetHash(),
            restored(kLdrX0X19Other).at(0x1000).GetHash());
  EXPECT_EQ(restored(kLdrX0X19).at(0x1000).GetHashWithInlinedCallees(),
            restored(kLdrX0X19Other).at(0x1000).GetHashWithInlinedCallees());
  // The code that overwrites X19 is behind a thunk of the linker: ADRP X16;
  // ADD X16, X16, #0x10; BR X16, to 0x9010.
  constexpr uint32_t kAdrpX16TwoPages = 0xD0000010;
  constexpr uint32_t kAddX16X16 = 0x91004210;
  constexpr uint32_t kBrX16 = 0xD61F0200;
  const auto behind_thunk = [&](uint32_t load) {
    return LoadedBinary(
        {{0x1000, {kAdrpX19, BlTo(0x1004, 0x5000), load, kRet}},
         {0x5000, {kMovX1X20, BTo(0x5004, 0x7000)}},
         {0x7000, {kAdrpX16TwoPages, kAddX16X16, kBrX16}},
         {0x9010, {kMovX19X0, kRet}}});
  };
  EXPECT_NE(behind_thunk(kLdrX0X19).at(0x1000).GetHash(),
            behind_thunk(kLdrX0X19Other).at(0x1000).GetHash());
  // The fragment leaves X19 alone: still the page.
  EXPECT_EQ(build(kLdrX0X19, kMovX1X20).at(0x1000).GetHash(),
            build(kLdrX0X19Other, kMovX1X20).at(0x1000).GetHash());
  // The page is moved to X20 while X19 is used for something else, and a
  // fragment moves it back. Not if what it moves back is not the page.
  constexpr uint32_t kMovX20X19 = 0xAA1303F4;  // MOV X20, X19
  constexpr uint32_t kMovX19X20 = 0xAA1403F3;  // MOV X19, X20
  constexpr uint32_t kMovX20X0 = 0xAA0003F4;   // MOV X20, X0
  const auto moved_back = [&](uint32_t keep, uint32_t load) {
    return LoadedBinary(
        {{0x1000, {kAdrpX19, keep, kMovX19X0, BlTo(0x100C, 0x5000), load,
                   kRet}},
         {0x5000, {kMovX0X1, kMovX19X20, kRet}}});
  };
  EXPECT_EQ(moved_back(kMovX20X19, kLdrX0X19).at(0x1000).GetHash(),
            moved_back(kMovX20X19, kLdrX0X19Other).at(0x1000).GetHash());
  EXPECT_EQ(moved_back(kMovX20X19, kLdrX0X19)
                .at(0x1000)
                .GetHashWithInlinedCallees(),
            moved_back(kMovX20X19, kLdrX0X19Other)
                .at(0x1000)
                .GetHashWithInlinedCallees());
  EXPECT_NE(moved_back(kMovX20X0, kLdrX0X19).at(0x1000).GetHash(),
            moved_back(kMovX20X0, kLdrX0X19Other).at(0x1000).GetHash());
}

// A fragment that only one binary has is no difference between the two if
// the functions that use it are the same with it in place.
TEST(FunctionsComparedInPlaceTest, FindsFragmentsOfIdenticalFunctions) {
  constexpr uint32_t kAddX0 = 0x91004260;    // ADD X0, X19, #0x10
  constexpr uint32_t kLdrX0X0 = 0xF9400000;  // LDR X0, [X0]
  constexpr uint32_t kMovX0X1 = 0xAA0103E0;  // MOV X0, X1
  const auto match = [](LoadedBinary& primary, Address address1,
                        LoadedBinary& secondary, Address address2,
                        FixedPoint* fixed_point) {
    *fixed_point = FixedPoint(primary.mutable_at(address1),
                              secondary.mutable_at(address2), "test");
    primary.mutable_at(address1)->SetFixedPoint(fixed_point);
    secondary.mutable_at(address2)->SetFixedPoint(fixed_point);
  };
  {
    // One function has the instructions in a fragment, its counterpart in
    // place. A fragment of the fragment is in place as well.
    LoadedBinary primary(
        {{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
         {0x5000, {kLdrX0X0, BTo(0x5004, 0x6000)}},
         {0x6000, {kMovX0X1, kRet}}});
    LoadedBinary secondary({{0x1000, {kLdrX0X0, kMovX0X1, kAddX0, kRet}}});
    FixedPoint callers;
    match(primary, 0x1000, secondary, 0x1000, &callers);
    const auto found = FindFunctionsComparedInPlace(primary.flow_graphs(),
                                                    secondary.flow_graphs());
    EXPECT_THAT(found.primary, ::testing::ElementsAre(0x5000, 0x6000));
    EXPECT_THAT(found.secondary, ::testing::IsEmpty());
  }
  {
    // Two fragments were matched although they are other code. The functions
    // that use them are each the same as their counterpart.
    LoadedBinary primary({{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
                          {0x2000, {kMovX0X1, kAddX0, kRet}},
                          {0x5000, {kLdrX0X0, kRet}}});
    LoadedBinary secondary({{0x1000, {kLdrX0X0, kAddX0, kRet}},
                            {0x2000, {BlTo(0x2000, 0x5000), kAddX0, kRet}},
                            {0x5000, {kMovX0X1, kRet}}});
    FixedPoint first, second, fragments;
    match(primary, 0x1000, secondary, 0x1000, &first);
    match(primary, 0x2000, secondary, 0x2000, &second);
    match(primary, 0x5000, secondary, 0x5000, &fragments);
    const auto found = FindFunctionsComparedInPlace(primary.flow_graphs(),
                                                    secondary.flow_graphs());
    EXPECT_THAT(found.primary, ::testing::ElementsAre(0x5000));
    EXPECT_THAT(found.secondary, ::testing::ElementsAre(0x5000));
  }
  {
    // Two fragments with the same instructions of their own that lead on to
    // other code, a part of what an outliner cut in two, are a match of two
    // unchanged functions by their score. They are other code all the same.
    LoadedBinary primary({{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
                          {0x2000, {kMovX0X1, kMovX0X1, kAddX0, kRet}},
                          {0x5000, {kMovX0X1, BTo(0x5004, 0x6000)}},
                          {0x6000, {kLdrX0X0, kRet}}});
    LoadedBinary secondary({{0x1000, {kMovX0X1, kLdrX0X0, kAddX0, kRet}},
                            {0x2000, {BlTo(0x2000, 0x5000), kAddX0, kRet}},
                            {0x5000, {kMovX0X1, BTo(0x5004, 0x6000)}},
                            {0x6000, {kMovX0X1, kRet}}});
    FixedPoint first, second, fragments;
    match(primary, 0x1000, secondary, 0x1000, &first);
    match(primary, 0x2000, secondary, 0x2000, &second);
    match(primary, 0x5000, secondary, 0x5000, &fragments);
    fragments.SetSimilarity(1.0);
    const auto found = FindFunctionsComparedInPlace(primary.flow_graphs(),
                                                    secondary.flow_graphs());
    EXPECT_THAT(found.primary, ::testing::ElementsAre(0x5000, 0x6000));
    EXPECT_THAT(found.secondary, ::testing::ElementsAre(0x5000, 0x6000));
  }
  {
    // A second function that uses the fragment has no counterpart, a third
    // has one with other code: the fragment is part of what is new.
    for (const bool matched : {false, true}) {
      LoadedBinary primary({{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
                            {0x2000, {BlTo(0x2000, 0x5000), kRet}},
                            {0x5000, {kLdrX0X0, kRet}}});
      LoadedBinary secondary({{0x1000, {kLdrX0X0, kAddX0, kRet}},
                              {0x2000, {kMovX0X1, kRet}}});
      FixedPoint first, second;
      match(primary, 0x1000, secondary, 0x1000, &first);
      if (matched) {
        match(primary, 0x2000, secondary, 0x2000, &second);
      }
      const auto found = FindFunctionsComparedInPlace(
          primary.flow_graphs(), secondary.flow_graphs());
      EXPECT_THAT(found.primary, ::testing::IsEmpty()) << matched;
      EXPECT_THAT(found.secondary, ::testing::IsEmpty()) << matched;
    }
  }
  {
    // A function that reaches the fragment with a conditional branch does
    // not have it in place, and is the same as a counterpart that goes
    // somewhere else. Nothing uses the other function at all.
    constexpr uint32_t kCbzX0Far = 0xB4000000;  // CBZ X0, +0
    const auto cbz = [](Address from, Address to) {
      return kCbzX0Far | (((to - from) / 4) & 0x7FFFF) << 5;
    };
    LoadedBinary primary({{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
                          {0x2000, {cbz(0x2000, 0x5000), kRet}},
                          {0x5000, {kLdrX0X0, kRet}},
                          {0x7000, {kMovX0X1, kRet}}});
    LoadedBinary secondary({{0x1000, {kLdrX0X0, kAddX0, kRet}},
                            {0x2000, {cbz(0x2000, 0x6000), kRet}},
                            {0x6000, {kAddX0, kRet}}});
    FixedPoint first, second;
    match(primary, 0x1000, secondary, 0x1000, &first);
    match(primary, 0x2000, secondary, 0x2000, &second);
    const auto found = FindFunctionsComparedInPlace(primary.flow_graphs(),
                                                    secondary.flow_graphs());
    EXPECT_THAT(found.primary, ::testing::IsEmpty());
    EXPECT_THAT(found.secondary, ::testing::IsEmpty());
  }
}

// Two functions with the same instructions of their own can differ in what
// an outliner took out of them.
TEST(MatchesDifferingInPlaceTest, FindsMatchesWhoseFragmentsDiffer) {
  constexpr uint32_t kAddX0 = 0x91004260;    // ADD X0, X19, #0x10
  constexpr uint32_t kLdrX0X0 = 0xF9400000;  // LDR X0, [X0]
  constexpr uint32_t kMovX0X1 = 0xAA0103E0;  // MOV X0, X1
  LoadedBinary primary({{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
                        {0x2000, {BlTo(0x2000, 0x5000), kRet}},
                        {0x3000, {kLdrX0X0, kMovX0X1, kRet}},
                        {0x5000, {kLdrX0X0, kRet}}});
  // The fragment the first function calls has other code here. The second
  // calls one that was cut differently. The third has the same instructions
  // and no callee.
  LoadedBinary secondary({{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
                          {0x2000, {BlTo(0x2000, 0x6000), kRet}},
                          {0x3000, {kLdrX0X0, kMovX0X1, kRet}},
                          {0x5000, {kMovX0X1, kRet}},
                          {0x6000, {kLdrX0X0, kRet}}});
  FixedPoints fixed_points;
  for (const Address address : {0x1000, 0x2000, 0x3000}) {
    const auto [fixed_point, is_new] = fixed_points.emplace(
        primary.mutable_at(address), secondary.mutable_at(address), "test");
    ASSERT_TRUE(is_new);
  }
  EXPECT_THAT(FindMatchesDifferingInPlace(fixed_points),
              ::testing::ElementsAre(::testing::Pair(0x1000, 0x1000)));
}

// A match that differs in nothing but callees that were matched with each
// other is listed with those callees.
TEST(MatchesDifferingInPlaceTest, FindsTheMatchedCalleesThatDiffer) {
  constexpr uint32_t kAddX0 = 0x91004260;    // ADD X0, X19, #0x10
  constexpr uint32_t kLdrX0X0 = 0xF9400000;  // LDR X0, [X0]
  constexpr uint32_t kMovX0X1 = 0xAA0103E0;  // MOV X0, X1
  // The first function calls one fragment that differs, the second that one
  // and another that differs.
  LoadedBinary primary(
      {{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
       {0x2000, {BlTo(0x2000, 0x5000), BlTo(0x2004, 0x6000), kRet}},
       {0x5000, {kLdrX0X0, kRet}},
       {0x6000, {kLdrX0X0, kLdrX0X0, kRet}}});
  LoadedBinary secondary(
      {{0x1000, {BlTo(0x1000, 0x5000), kAddX0, kRet}},
       {0x2000, {BlTo(0x2000, 0x5000), BlTo(0x2004, 0x6000), kRet}},
       {0x5000, {kMovX0X1, kRet}},
       {0x6000, {kMovX0X1, kMovX0X1, kRet}}});
  FixedPoints fixed_points;
  const auto match = [&](Address address) {
    const auto [fixed_point, is_new] = fixed_points.emplace(
        primary.mutable_at(address), secondary.mutable_at(address), "test");
    ASSERT_TRUE(is_new);
    auto* stored = const_cast<FixedPoint*>(&*fixed_point);
    primary.mutable_at(address)->SetFixedPoint(stored);
    secondary.mutable_at(address)->SetFixedPoint(stored);
  };
  match(0x1000);
  match(0x2000);
  // Nothing says that the fragments are each other's counterpart.
  EXPECT_THAT(FindCalleesDifferingInPlace(fixed_points), ::testing::IsEmpty());

  match(0x5000);
  const auto callees = FindCalleesDifferingInPlace(fixed_points);
  ASSERT_EQ(callees.size(), 1);
  EXPECT_EQ(callees[0].primary, 0x1000);
  EXPECT_EQ(callees[0].secondary, 0x1000);
  EXPECT_EQ(callees[0].primary_callee, 0x5000);
  EXPECT_EQ(callees[0].secondary_callee, 0x5000);

  match(0x6000);
  EXPECT_EQ(FindCalleesDifferingInPlace(fixed_points).size(), 3);
  primary.mutable_at(0x1000)->ResetMatches();
  primary.mutable_at(0x2000)->ResetMatches();
  primary.mutable_at(0x5000)->ResetMatches();
  primary.mutable_at(0x6000)->ResetMatches();
}

TEST(CodeSimilarityTest, CountsSharedWords) {
  EXPECT_EQ(GetWordSimilarity({1, 2, 3, 4}, {1, 2, 3, 4}), 1.0);
  EXPECT_EQ(GetWordSimilarity({1, 2, 3, 4}, {5, 6, 7, 8}), 0.0);
  EXPECT_EQ(GetWordSimilarity({1, 2, 3, 4}, {1, 2, 5, 6}), 0.5);
  // A word counts as often as both have it.
  EXPECT_EQ(GetWordSimilarity({1, 1, 1, 2}, {1, 3, 4, 5}), 0.25);
  EXPECT_EQ(GetWordSimilarity({}, {}), 0.0);
}

// Functions that the other steps cannot tell apart are matched by the code
// they share, and not by where they are.
class CodeSimilarityStepTest : public ::testing::Test {
 protected:
  static constexpr uint32_t kA = 0x91000400;  // ADD X0, X0, #1
  static constexpr uint32_t kB = 0x91000800;  // ADD X0, X0, #2
  static constexpr uint32_t kC = 0x91000421;  // ADD X1, X1, #1
  static constexpr uint32_t kD = 0xD1000400;  // SUB X0, X0, #1
  static constexpr uint32_t kE = 0xAA0103E0;  // MOV X0, X1
  static constexpr uint32_t kF = 0xAA1403E1;  // MOV X1, X20
  static constexpr uint32_t kG = 0xF9400000;  // LDR X0, [X0]
  static constexpr uint32_t kH = 0x91004260;  // ADD X0, X19, #0x10
  static constexpr uint32_t kI = 0xD1000821;  // SUB X1, X1, #2
  static constexpr uint32_t kJ = 0x91000C42;  // ADD X2, X2, #3
  static constexpr uint32_t kX = 0xD1001063;  // SUB X3, X3, #4
  static constexpr uint32_t kY = 0x91001484;  // ADD X4, X4, #5

  template <typename StepT>
  std::map<Address, Address> Match(LoadedBinary& primary,
                                   LoadedBinary& secondary) {
    FlowGraphs flow_graphs_1 = primary.flow_graphs();
    FlowGraphs flow_graphs_2 = secondary.flow_graphs();
    FixedPoints fixed_points;
    MatchingContext context(primary.call_graph(), secondary.call_graph(),
                            flow_graphs_1, flow_graphs_2, fixed_points);
    StepT step;
    MatchingSteps steps = {&step};
    MatchingStepsFlowGraph basic_block_steps;
    FlowGraphs group_1 = flow_graphs_1;
    FlowGraphs group_2 = flow_graphs_2;
    step.FindFixedPoints(nullptr, nullptr, group_1, group_2, context, steps,
                         basic_block_steps);
    std::map<Address, Address> matches;
    for (const FixedPoint& fixed_point : fixed_points) {
      matches[fixed_point.GetPrimary()->GetEntryPointAddress()] =
          fixed_point.GetSecondary()->GetEntryPointAddress();
    }
    for (FlowGraph* flow_graph : flow_graphs_1) {
      flow_graph->ResetMatches();
    }
    for (FlowGraph* flow_graph : flow_graphs_2) {
      flow_graph->ResetMatches();
    }
    return matches;
  }
};

TEST_F(CodeSimilarityStepTest, MatchesTheMostSimilarCode) {
  // Each function has one instruction changed, and the two come in the other
  // order. A third function has nothing like it on the other side.
  LoadedBinary primary({{0x1000, {kA, kB, kC, kD, kE, kRet}},
                        {0x2000, {kF, kG, kH, kI, kJ, kRet}},
                        {0x3000, {kX, kX, kX, kX, kX, kRet}}});
  LoadedBinary secondary({{0x5000, {kF, kG, kH, kI, kY, kRet}},
                          {0x6000, {kA, kB, kC, kD, kX, kRet}},
                          {0x7000, {kY, kY, kY, kY, kY, kRet}}});
  EXPECT_THAT(
      Match<MatchingStepCodeSimilarity>(primary, secondary),
      ::testing::ElementsAre(::testing::Pair(0x1000, 0x6000),
                             ::testing::Pair(0x2000, 0x5000)));
}

TEST_F(CodeSimilarityStepTest, LeavesWhatItCannotTellApart) {
  // Two candidates that are equally close.
  LoadedBinary primary({{0x1000, {kA, kB, kC, kD, kE, kRet}}});
  LoadedBinary secondary({{0x5000, {kA, kB, kC, kD, kX, kRet}},
                          {0x6000, {kA, kB, kC, kD, kY, kRet}}});
  EXPECT_THAT(Match<MatchingStepCodeSimilarity>(primary, secondary),
              ::testing::IsEmpty());
}

TEST_F(CodeSimilarityStepTest, PairsTheSameCodeInAddressOrder) {
  LoadedBinary primary({{0x1000, {kA, kB, kC, kD, kE, kRet}},
                        {0x2000, {kA, kB, kC, kD, kE, kRet}}});
  LoadedBinary secondary({{0x5000, {kA, kB, kC, kD, kE, kRet}},
                          {0x6000, {kA, kB, kC, kD, kE, kRet}}});
  EXPECT_THAT(
      Match<MatchingStepCodeSimilarity>(primary, secondary),
      ::testing::ElementsAre(::testing::Pair(0x1000, 0x5000),
                             ::testing::Pair(0x2000, 0x6000)));
}

// Functions that only call outlined code have the same instructions of their
// own. What tells them apart is the code they call.
TEST_F(CodeSimilarityStepTest, PairsCallersOfFragmentsByTheFragments) {
  // Two callers each, of a fragment with one code and of one with another,
  // in the other order in the secondary.
  LoadedBinary primary({{0x1000, {BlTo(0x1000, 0x8000), kRet}},
                        {0x2000, {BlTo(0x2000, 0x9000), kRet}},
                        {0x8000, {kA, kB, kRet}},
                        {0x9000, {kC, kD, kRet}}});
  LoadedBinary secondary({{0x5000, {BlTo(0x5000, 0x9000), kRet}},
                          {0x6000, {BlTo(0x6000, 0x8000), kRet}},
                          {0x8000, {kA, kB, kRet}},
                          {0x9000, {kC, kD, kRet}}});
  EXPECT_THAT(
      Match<MatchingStepCodeSimilarity>(primary, secondary),
      ::testing::IsSupersetOf({::testing::Pair(0x1000, 0x6000),
                               ::testing::Pair(0x2000, 0x5000)}));
}

// A weaker step does not give such a caller to one that calls other code
// while the one that calls the same code is still to be had.
TEST_F(CodeSimilarityStepTest, CodeInPlaceIsNotGivenAwayToOtherCode) {
  // The step that would pair the two in the end has to be there.
  config::Proto().add_function_matching()->set_name(
      "function: code similarity");
  LoadedBinary primary({{0x1000, {kE, BlTo(0x1004, 0x8000), kRet}},
                        {0x2000, {kE, BlTo(0x2004, 0x9000), kRet}},
                        {0x8000, {kA, kB, kRet}},
                        {0x9000, {kC, kD, kRet}}});
  LoadedBinary secondary({{0x5000, {kE, BlTo(0x5004, 0x9000), kRet}},
                          {0x6000, {kE, BlTo(0x6004, 0x8000), kRet}},
                          {0x8000, {kA, kB, kRet}},
                          {0x9000, {kC, kD, kRet}}});
  FlowGraphs flow_graphs_1 = primary.flow_graphs();
  FlowGraphs flow_graphs_2 = secondary.flow_graphs();
  FixedPoints fixed_points;
  MatchingContext context(primary.call_graph(), secondary.call_graph(),
                          flow_graphs_1, flow_graphs_2, fixed_points);
  const std::string step = "function: hash matching";
  EXPECT_FALSE(context
                   .AddFixedPoint(primary.mutable_at(0x1000),
                                  secondary.mutable_at(0x5000), step)
                   .second);
  EXPECT_TRUE(context
                  .AddFixedPoint(primary.mutable_at(0x1000),
                                 secondary.mutable_at(0x6000), step)
                  .second);
  EXPECT_TRUE(context
                  .AddFixedPoint(primary.mutable_at(0x2000),
                                 secondary.mutable_at(0x5000), step)
                  .second);
  // With nothing left that calls the same code, other code will do.
  LoadedBinary other({{0x5000, {kE, BlTo(0x5004, 0x9000), kRet}},
                      {0x9000, {kC, kD, kRet}}});
  FlowGraphs flow_graphs_3 = other.flow_graphs();
  FixedPoints other_fixed_points;
  primary.mutable_at(0x1000)->ResetMatches();
  MatchingContext other_context(primary.call_graph(), other.call_graph(),
                                flow_graphs_1, flow_graphs_3,
                                other_fixed_points);
  EXPECT_TRUE(other_context
                  .AddFixedPoint(primary.mutable_at(0x1000),
                                 other.mutable_at(0x5000), step)
                  .second);
  for (FlowGraph* flow_graph : flow_graphs_1) {
    flow_graph->ResetMatches();
  }
  for (FlowGraph* flow_graph : flow_graphs_2) {
    flow_graph->ResetMatches();
  }
  for (FlowGraph* flow_graph : flow_graphs_3) {
    flow_graph->ResetMatches();
  }
  config::Proto().mutable_function_matching()->RemoveLast();
}

// The steps that go by position do not match two functions that have next to
// nothing in common.
TEST_F(CodeSimilarityStepTest, PositionAloneIsNotEnough) {
  LoadedBinary primary({{0x1000, {kA, kB, kC, kD, kE, kRet}}});
  LoadedBinary unrelated({{0x5000, {kF, kG, kH, kI, kJ, kRet}}});
  LoadedBinary related({{0x5000, {kA, kB, kC, kI, kJ, kRet}}});
  EXPECT_THAT(Match<MatchingStepSequence>(primary, unrelated),
              ::testing::IsEmpty());
  EXPECT_THAT(Match<MatchingStepSequence>(primary, related),
              ::testing::ElementsAre(::testing::Pair(0x1000, 0x5000)));
}

}  // namespace
}  // namespace security::bindiff
