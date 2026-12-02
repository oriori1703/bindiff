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

#include <algorithm>
#include <bit>
#include <map>
#include <boost/graph/breadth_first_search.hpp>  // NOLINT
#include <boost/graph/dominator_tree.hpp>        // NOLINT
#include <boost/graph/filtered_graph.hpp>        // NOLINT
#include <boost/graph/iteration_macros.hpp>      // NOLINT
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "third_party/absl/container/flat_hash_map.h"
#include "third_party/absl/log/check.h"
#include "third_party/absl/log/log.h"
#include "third_party/absl/status/status.h"
#include "third_party/absl/status/status_macros.h"
#include "third_party/absl/status/statusor.h"
#include "third_party/absl/strings/str_cat.h"
#include "third_party/zynamics/bindiff/call_graph.h"
#include "third_party/zynamics/bindiff/comment.h"
#include "third_party/zynamics/bindiff/fixed_points.h"
#include "third_party/zynamics/bindiff/graph_util.h"
#include "third_party/zynamics/bindiff/instruction.h"
#include "third_party/zynamics/bindiff/position_independent.h"
#include "third_party/zynamics/bindiff/prime_signature.h"
#include "third_party/zynamics/binexport/binexport.h"
#include "third_party/zynamics/binexport/binexport2.pb.h"
#include "third_party/zynamics/binexport/util/format.h"
#include "third_party/zynamics/binexport/util/hash.h"
#include "third_party/zynamics/binexport/util/types.h"

namespace security::bindiff {

using ::security::binexport::FormatAddress;
using ::security::binexport::GetInstructionAddress;

namespace {

// Maximum number of basic blocks/edges/instructions we want to allow for a
// single function. If a function has more than this, we simply discard it as
// invalid.
enum {
  kMaxFunctionBasicBlocks = 5000,
  kMaxFunctionEdges = 5000,
  kMaxFunctionInstructions = 10000
};

// Translates from BinExport2 protocol buffer edge type to the one used
// internally by the Differ.
uint8_t ProtoToFlowGraphEdgeType(BinExport2::FlowGraph::Edge::Type edge_type) {
  switch (edge_type) {
    case BinExport2::FlowGraph::Edge::CONDITION_TRUE:
      return FlowGraph::EDGE_TRUE;
    case BinExport2::FlowGraph::Edge::CONDITION_FALSE:
      return FlowGraph::EDGE_FALSE;
    case BinExport2::FlowGraph::Edge::UNCONDITIONAL:
      return FlowGraph::EDGE_UNCONDITIONAL;
    case BinExport2::FlowGraph::Edge::SWITCH:
      return FlowGraph::EDGE_SWITCH;
    default:
      LOG(QFATAL) << "Invalid flow graph edge type (proto): " << edge_type;
      return FlowGraph::EDGE_UNCONDITIONAL;  // Not reached
  }
}

bool SortByAddressLevel(const std::pair<Address, FlowGraph::Level>& one,
                        const std::pair<Address, FlowGraph::Level>& two) {
  return one.first < two.first;
}

}  // namespace

// Returns the index of address in addresses.
FlowGraph::Vertex FindVertex(const std::vector<Address>& addresses,
                             Address address) {
  auto it = std::lower_bound(addresses.begin(), addresses.end(), address);
  if (it == addresses.end() || *it != address) {
    LOG(ERROR) << absl::StrCat("Could not find basic block: ",
                               FormatAddress(address));
    it = addresses.begin();
  }
  return FlowGraph::Vertex(std::distance(addresses.begin(), it));
}

// We ned to mutate call_graph, so we can't make it const here.
absl::StatusOr<std::unique_ptr<FlowGraph>> FlowGraph::Create(
    CallGraph& call_graph, Address entry_point) {
  auto flow_graph = std::make_unique<FlowGraph>();
  flow_graph->call_graph_ = &call_graph;
  flow_graph->call_graph_vertex_ = call_graph.GetVertex(entry_point);
  flow_graph->entry_point_address_ = entry_point;
  ABSL_RETURN_IF_ERROR(call_graph.AttachFlowGraph(*flow_graph));
  return flow_graph;
}

FlowGraph::~FlowGraph() {
  if (call_graph_) {
    if (absl::Status status = call_graph_->DetachFlowGraph(*this);
        !status.ok()) {
      LOG(ERROR) << status;
    }
  }
}

FlowGraph::Graph& FlowGraph::GetGraph() { return graph_; }

const FlowGraph::Graph& FlowGraph::GetGraph() const { return graph_; }

const std::string& FlowGraph::GetName() const {
  return call_graph_->GetName(call_graph_vertex_);
}

const std::string& FlowGraph::GetDemangledName() const {
  return call_graph_->GetDemangledName(call_graph_vertex_);
}

const std::string& FlowGraph::GetGoodName() const {
  return call_graph_->GetGoodName(call_graph_vertex_);
}

uint64_t FlowGraph::GetNameKey() const {
  return call_graph_->GetNameKey(call_graph_vertex_);
}

bool FlowGraph::HasRealName() const {
  return call_graph_->HasRealName(call_graph_vertex_);
}

// Translates from the BinExport2 comment type to the one used internally.
Comment::Type ToCommentType(BinExport2::Comment::Type type) {
  switch (type) {
    case BinExport2::Comment::DEFAULT:
      return Comment::REGULAR;
    case BinExport2::Comment::ANTERIOR:
      return Comment::ANTERIOR;
    case BinExport2::Comment::POSTERIOR:
      return Comment::POSTERIOR;
    case BinExport2::Comment::FUNCTION:
      return Comment::FUNCTION;

    case BinExport2::Comment::ENUM:
      return Comment::ENUM;
    case BinExport2::Comment::LOCATION:
      return Comment::LOCATION;
    case BinExport2::Comment::GLOBAL_REFERENCE:
      return Comment::GLOBAL_REFERENCE;
    case BinExport2::Comment::LOCAL_REFERENCE:
      return Comment::LOCAL_REFERENCE;

    default:
      LOG(QFATAL) << "Invalid comment type: " << type;
      return Comment::REGULAR;  // Not reached
  }
}

// Returns the internal operand number for a comment using the same offsets as
// the BinExport plugin.
int GetInternalCommentOperandNum(int operand_num, Comment::Type type,
                                 bool repeatable) {
  // The constants in the switch below are informally defined in BinExport's
  // ida/names.cc.
  constexpr int kMaxOp = 8;  // Same as IDA's UA_MAXOP
  switch (type) {
    case Comment::REGULAR:
      operand_num = kMaxOp + (repeatable ? 1 : 2);
      break;
    case Comment::ENUM:
      // Leave as is
      break;
    case Comment::ANTERIOR:
      operand_num = kMaxOp + 3;
      break;
    case Comment::POSTERIOR:
      operand_num = kMaxOp + 4;
      break;
    case Comment::FUNCTION:
      operand_num = kMaxOp + (repeatable ? 5 : 6);
      break;
    case Comment::LOCATION:
      operand_num = kMaxOp + 7;
      break;
    case Comment::GLOBAL_REFERENCE:
      operand_num = kMaxOp + 1024 + operand_num;
      break;
    case Comment::LOCAL_REFERENCE:
      operand_num = kMaxOp + 2018 + operand_num;
      break;
    default:
      LOG(QFATAL) << "Invalid comment type: " << type;
  }
  return operand_num;
}

// Joins a basic block with the one before it if control can only pass from the
// one to the other: the later block starts where the earlier one ends, the
// earlier block's single way out is an unconditional edge to the later block,
// and nothing else in this function leads there. Two blocks that merely end up
// next to each other are left alone, as that depends on how the code was laid
// out.
//
// BinExport ends a basic block wherever any function of the binary branches
// to, so where the blocks of a function end depends on what other functions
// do. Two builds then cut the same, unchanged function into different basic
// blocks. `vertices`, `addresses`, `end_addresses` and `bytes` are per basic
// block, in address order. `edges` holds indices into them.
template <typename VertexInfoT, typename EdgeDescriptorT, typename EdgeInfoT>
void MergeFallThroughBasicBlocks(size_t entry_vertex,
                                 std::vector<VertexInfoT>* vertices,
                                 std::vector<Address>* addresses,
                                 const std::vector<Address>& end_addresses,
                                 std::vector<std::string>* bytes,
                                 std::vector<EdgeDescriptorT>* edges,
                                 std::vector<EdgeInfoT>* edge_properties) {
  const size_t num_vertices = vertices->size();
  if (num_vertices < 2) {
    return;
  }
  std::vector<uint32_t> in_degree(num_vertices, 0);
  std::vector<uint32_t> out_degree(num_vertices, 0);
  for (const auto& [source, target] : *edges) {
    ++out_degree[source];
    ++in_degree[target];
  }
  // The index of the edge that joins a basic block to the one before it.
  constexpr size_t kNoEdge = std::numeric_limits<size_t>::max();
  std::vector<size_t> joining_edge(num_vertices, kNoEdge);
  bool any = false;
  for (size_t i = 0; i < edges->size(); ++i) {
    const auto [source, target] = (*edges)[i];
    if (target == source + 1 && target != entry_vertex &&
        (*addresses)[target] == end_addresses[source] &&
        out_degree[source] == 1 && in_degree[target] == 1 &&
        (*edge_properties)[i].flags_ == FlowGraph::EDGE_UNCONDITIONAL) {
      joining_edge[target] = i;
      any = true;
    }
  }
  if (!any) {
    return;
  }

  std::vector<size_t> merged_index(num_vertices);
  size_t num_merged = 0;
  for (size_t vertex = 0; vertex < num_vertices; ++vertex) {
    if (joining_edge[vertex] == kNoEdge) {
      merged_index[vertex] = num_merged;
      (*vertices)[num_merged] = (*vertices)[vertex];
      (*addresses)[num_merged] = (*addresses)[vertex];
      if (num_merged != vertex) {
        (*bytes)[num_merged] = std::move((*bytes)[vertex]);
      }
      ++num_merged;
      continue;
    }
    const size_t head = num_merged - 1;
    merged_index[vertex] = head;
    auto& head_info = (*vertices)[head];
    const auto& info = (*vertices)[vertex];
    head_info.prime_ += info.prime_;
    head_info.string_hash_ += info.string_hash_;
    head_info.call_target_start_ =
        std::min(head_info.call_target_start_, info.call_target_start_);
    (*bytes)[head] += (*bytes)[vertex];
  }
  vertices->resize(num_merged);
  addresses->resize(num_merged);
  bytes->resize(num_merged);

  size_t num_edges = 0;
  for (size_t i = 0; i < edges->size(); ++i) {
    const auto [source, target] = (*edges)[i];
    if (joining_edge[target] == i) {
      continue;
    }
    (*edges)[num_edges] = {merged_index[source], merged_index[target]};
    (*edge_properties)[num_edges] = (*edge_properties)[i];
    ++num_edges;
  }
  edges->resize(num_edges);
  edge_properties->resize(num_edges);
}

// The largest function, in bytes of instructions, that is put in the place of
// a call to it, see FlowGraph::GetHashWithInlinedCallees(), and whose effect
// on the page registers is followed through a call to it.
constexpr size_t kMaxInlinedBytes = 4 * 24;
constexpr int kMaxJumpThunkHops = 4;

uint32_t LastWordOf(const std::string& bytes) {
  if (bytes.size() < 4) {
    return 0;
  }
  const auto* word =
      reinterpret_cast<const uint8_t*>(bytes.data() + bytes.size() - 4);
  return word[0] | word[1] << 8 | word[2] << 16 |
         static_cast<uint32_t>(word[3]) << 24;
}

// Returns what the strings add up to that each instruction of a binary refers
// to.
StringReferenceHashes ComputeStringReferenceHashes(const BinExport2& proto) {
  StringReferenceHashes hashes;
  hashes.reserve(proto.string_reference_size());
  for (const auto& reference : proto.string_reference()) {
    hashes[reference.instruction_index()] += static_cast<uint32_t>(
        GetStableHash(proto.string_table(reference.string_table_index())));
  }
  return hashes;
}

// Adds `hash` to `sum` unless it is in `seen` already. The linker may turn the
// two instructions that form an address into one, and each of the two may
// refer to the string.
void AddStringHash(uint32_t hash, std::vector<uint32_t>* seen, uint32_t* sum) {
  if (std::find(seen->begin(), seen->end(), hash) == seen->end()) {
    seen->push_back(hash);
    *sum += hash;
  }
}

// Returns what calls of the small functions of a binary do to the registers
// that hold page addresses: of the functions that are a single run of at most
// kMaxInlinedBytes of instructions ending in a return or a jump, the ones
// that FlowGraph::AppendInlined() puts in the place of calls to them.
PageRegisterEffects ComputePageRegisterEffects(const BinExport2& proto) {
  PageRegisterEffects effects;
  PositionIndependentEncoder encoder(
      proto.meta_information().architecture_name());
  if (!encoder.position_independent()) {
    return effects;
  }
  struct SmallFunction {
    Address address;
    const BinExport2::FlowGraph* flow_graph;
    // Ends in a jump and not in a return. `leaves_for` is where a direct
    // jump goes, zero for one through a register.
    bool leaves;
    Address leaves_for;
  };
  std::vector<SmallFunction> functions;
  const auto ranges = [&proto](int basic_block_index) -> const auto& {
    return proto.basic_block(basic_block_index).instruction_index();
  };
  for (const auto& flow_graph : proto.flow_graph()) {
    const int num_blocks = flow_graph.basic_block_index_size();
    if (num_blocks == 0 || flow_graph.edge_size() != num_blocks - 1) {
      continue;
    }
    // One run of instructions: every basic block only leads to the next.
    bool one_run = true;
    for (int i = 0; i < flow_graph.edge_size() && one_run; ++i) {
      const auto& edge = flow_graph.edge(i);
      one_run = edge.type() == BinExport2::FlowGraph::Edge::UNCONDITIONAL;
    }
    size_t size = 0;
    Address next_address = 0;
    std::string last_bytes;
    std::string tail;  // The last three instruction words
    Address address = 0;
    for (int block = 0; block < num_blocks && one_run; ++block) {
      for (const auto& range : ranges(flow_graph.basic_block_index(block))) {
        const int end = range.has_end_index() ? range.end_index()
                                              : range.begin_index() + 1;
        for (int i = range.begin_index(); i < end && one_run; ++i) {
          const auto& instruction = proto.instruction(i);
          const Address instruction_address =
              instruction.has_address() || size == 0
                  ? GetInstructionAddress(proto, i)
                  : next_address;
          if (size == 0) {
            address = instruction_address;
          } else if (instruction_address != next_address) {
            one_run = false;
          }
          size += instruction.raw_bytes().size();
          next_address = instruction_address + instruction.raw_bytes().size();
          last_bytes = instruction.raw_bytes();
          tail += last_bytes;
          if (tail.size() > 12) {
            tail.erase(0, tail.size() - 12);
          }
        }
      }
    }
    if (!one_run || size == 0 || size > kMaxInlinedBytes || size % 4 != 0) {
      continue;
    }
    const uint32_t last = LastWordOf(last_bytes);
    const bool returns = (last & 0xFFFFFC1F) == 0xD65F0000;  // RET Xn
    const bool leaves = (last & 0xFC000000) == 0x14000000 ||
                        (last & 0xFFFFFC1F) == 0xD61F0000;
    if (returns || leaves) {
      Address leaves_for = 0;
      if ((last & 0xFC000000) == 0x14000000) {
        const int64_t offset =
            static_cast<int64_t>((last & 0x03FFFFFF) ^ 0x02000000) - 0x02000000;
        leaves_for = next_address - 4 + 4 * offset;
      } else if (leaves && tail.size() == 12) {
        // ADRP Xr, page; ADD Xr, Xr, #offset; BR Xr is a jump to a fixed
        // address as well, see FlowGraph::ThroughJumpThunks().
        const uint32_t page = LastWordOf(tail.substr(0, 4));
        const uint32_t offset = LastWordOf(tail.substr(0, 8));
        const uint32_t reg = (last >> 5) & 0x1F;
        if ((page & 0x9F00001F) == (0x90000000 | reg) &&
            (offset & 0xFFC003FF) == (0x91000000 | reg << 5 | reg)) {
          const int64_t pages =
              static_cast<int64_t>(
                  ((((page >> 5) & 0x7FFFF) << 2 | ((page >> 29) & 3)) ^
                   0x100000)) -
              0x100000;
          leaves_for = ((next_address - 12) & ~Address{0xFFF}) + pages * 4096 +
                       ((offset >> 10) & 0xFFF);
        }
      }
      functions.push_back({address, &flow_graph, leaves, leaves_for});
    }
  }

  absl::flat_hash_map<Address, int> small_function_at;
  small_function_at.reserve(functions.size());
  for (int i = 0; i < functions.size(); ++i) {
    small_function_at.emplace(functions[i].address, i);
  }

  // Goes through the instructions of a small function as they run, with
  // those of the small functions it calls or leaves for where it does that.
  // What a function does to the stack and gets back from it, a register it
  // saves for example, can be spread over several of them.
  struct Run {
    PositionIndependentEncoder* encoder;
    int words_left = 1024;
    bool gave_up = false;  // Too deep or too long to say anything
  };
  constexpr int kMaxDepth = 8;
  std::string scratch;
  const auto small_callee = [&](Address address, uint32_t word) {
    if ((word & 0xFC000000) != 0x94000000) {  // BL
      return small_function_at.end();
    }
    const int64_t offset =
        static_cast<int64_t>((word & 0x03FFFFFF) ^ 0x02000000) - 0x02000000;
    return small_function_at.find(address + 4 * offset);
  };
  const auto follow = [&](auto&& self, int index, int depth, Run* run) {
    if (depth > kMaxDepth) {
      run->gave_up = true;
      return;
    }
    const SmallFunction& function = functions[index];
    Address address = function.address;
    for (const int block : function.flow_graph->basic_block_index()) {
      for (const auto& range : ranges(block)) {
        const int end = range.has_end_index() ? range.end_index()
                                              : range.begin_index() + 1;
        for (int i = range.begin_index(); i < end && !run->gave_up; ++i) {
          const auto& raw_bytes = proto.instruction(i).raw_bytes();
          const Address instruction_address = address;
          address += raw_bytes.size();
          if (raw_bytes.size() == 4) {
            const auto callee =
                small_callee(instruction_address, LastWordOf(raw_bytes));
            if (callee != small_function_at.end()) {
              self(self, callee->second, depth + 1, run);
              continue;
            }
          } else {
            // Not expected inside what a disassembler shows as one.
            for (size_t offset = 0; offset + 4 <= raw_bytes.size();
                 offset += 4) {
              if (small_callee(instruction_address + offset,
                               LastWordOf(raw_bytes.substr(0, offset + 4))) !=
                  small_function_at.end()) {
                run->gave_up = true;
              }
            }
          }
          run->words_left -= raw_bytes.size() / 4;
          if (run->words_left < 0) {
            run->gave_up = true;
          }
          scratch.clear();
          run->encoder->Append(instruction_address, raw_bytes, &scratch);
        }
      }
    }
    if (run->gave_up || !function.leaves) {
      return;
    }
    // What it jumps to does the rest: another small function, or code that
    // keeps to the calling convention.
    const auto rest = function.leaves_for == 0
                          ? small_function_at.end()
                          : small_function_at.find(function.leaves_for);
    if (rest != small_function_at.end()) {
      self(self, rest->second, depth + 1, run);
    } else {
      run->encoder->EndCallerSavedRegisters();
    }
  };

  effects.reserve(functions.size());
  for (int index = 0; index < functions.size(); ++index) {
    PageRegisterEffect effect;
    effect.leaves_stack_alone = true;
    bool gave_up = false;
    for (const uint32_t before : {uint32_t{0}, ~uint32_t{0}}) {
      encoder.set_page_registers(before);
      Run run = {&encoder};
      follow(follow, index, 0, &run);
      gave_up |= run.gave_up;
      (before == 0 ? effect.loads : effect.keeps) = encoder.page_registers();
      effect.leaves_stack_alone &= encoder.stack_unchanged();
    }
    // A register that ends up with what another one held holds a page if
    // that one did.
    for (uint32_t reg = 0; reg < 32; ++reg) {
      if ((effect.keeps >> reg & 1) &&
          encoder.page_register_sources()[reg] != reg) {
        effect.copies = true;
        effect.sources = encoder.page_register_sources();
        break;
      }
    }
    if (gave_up) {
      effect = PageRegisterEffect();
    }
    effects.emplace(functions[index].address, effect);
  }
  return effects;
}

// Returns for every basic block of a flow graph, in the order of its
// basic_block_index, which registers hold a page address whenever control
// arrives there: those that do at the end of every basic block leading to it.
// The encoder by itself goes through the instructions in address order, which
// is not the order they run in. A register written on the way out of the
// function, a restore from the stack for example, would end its use as a page
// for all code at higher addresses, and one loaded on one of two paths would
// count as loaded on both.
std::vector<uint32_t> PageRegistersOnEntry(
    const BinExport2& proto, const BinExport2::FlowGraph& proto_flow_graph,
    PositionIndependentEncoder encoder) {
  const int num_blocks = proto_flow_graph.basic_block_index_size();
  std::vector<uint32_t> on_entry(num_blocks, 0);
  if (num_blocks < 2 || !encoder.position_independent()) {
    return on_entry;
  }

  // What a basic block does to the registers: those it leaves holding a page
  // whatever came before, and those it leaves alone.
  std::vector<uint32_t> loads(num_blocks);
  std::vector<uint32_t> keeps(num_blocks);
  // For the registers a basic block keeps, whose value they end up with if
  // not their own: a MOV copies a page like anything else. Only filled in for
  // basic blocks that do this.
  std::vector<PositionIndependentEncoder::Sources> sources(num_blocks);
  std::vector<bool> copies(num_blocks, false);
  // What holds at the end of a basic block given what holds at its start.
  const auto at_end = [&](int block, uint32_t at_start) {
    uint32_t kept = at_start & keeps[block];
    if (copies[block]) {
      kept = 0;
      for (uint32_t reg = 0; reg < 32; ++reg) {
        const uint32_t source = sources[block][reg];
        if ((keeps[block] >> reg & 1) && (at_start >> source & 1)) {
          kept |= uint32_t{1} << reg;
        }
      }
    }
    return kept | loads[block];
  };
  std::string scratch;
  bool any_load = false;
  for (int block = 0; block < num_blocks; ++block) {
    const auto& proto_basic_block =
        proto.basic_block(proto_flow_graph.basic_block_index(block));
    for (const uint32_t before : {uint32_t{0}, ~uint32_t{0}}) {
      encoder.set_page_registers(before);
      for (const auto& range : proto_basic_block.instruction_index()) {
        const int end = range.has_end_index() ? range.end_index()
                                              : range.begin_index() + 1;
        // The address matters for where a call goes.
        Address address = GetInstructionAddress(proto, range.begin_index());
        for (int i = range.begin_index(); i < end; ++i) {
          const auto& instruction = proto.instruction(i);
          if (instruction.has_address()) {
            address = instruction.address();
          }
          scratch.clear();
          encoder.Append(address, instruction.raw_bytes(), &scratch);
          address += instruction.raw_bytes().size();
        }
      }
      (before == 0 ? loads : keeps)[block] = encoder.page_registers();
    }
    for (uint32_t reg = 0; reg < 32; ++reg) {
      if ((keeps[block] >> reg & 1) &&
          encoder.page_register_sources()[reg] != reg) {
        copies[block] = true;
        sources[block] = encoder.page_register_sources();
        break;
      }
    }
    any_load |= loads[block] != 0;
  }
  if (!any_load) {
    return on_entry;
  }

  std::vector<std::pair<int, int>> block_of;  // Proto index to position.
  block_of.reserve(num_blocks);
  for (int block = 0; block < num_blocks; ++block) {
    block_of.emplace_back(proto_flow_graph.basic_block_index(block), block);
  }
  std::sort(block_of.begin(), block_of.end());
  const auto find_block = [&block_of](int proto_index) {
    const auto found = std::lower_bound(block_of.begin(), block_of.end(),
                                        std::make_pair(proto_index, 0));
    return found != block_of.end() && found->first == proto_index
               ? found->second
               : -1;
  };
  const int entry = find_block(proto_flow_graph.entry_basic_block_index());
  std::vector<std::vector<int>> predecessors(num_blocks);
  std::vector<std::vector<int>> successors(num_blocks);
  for (const auto& edge : proto_flow_graph.edge()) {
    const int source = find_block(edge.source_basic_block_index());
    const int target = find_block(edge.target_basic_block_index());
    if (source >= 0 && target >= 0) {
      predecessors[target].push_back(source);
      successors[source].push_back(target);
    }
  }
  if (entry < 0) {
    return on_entry;
  }

  // Only what can be reached from the entry point counts as leading anywhere.
  std::vector<bool> reachable(num_blocks, false);
  std::vector<int> pending = {entry};
  reachable[entry] = true;
  while (!pending.empty()) {
    const int block = pending.back();
    pending.pop_back();
    for (const int successor : successors[block]) {
      if (!reachable[successor]) {
        reachable[successor] = true;
        pending.push_back(successor);
      }
    }
  }
  // Start from every register and take away, until nothing changes.
  for (int block = 0; block < num_blocks; ++block) {
    if (reachable[block] && block != entry) {
      on_entry[block] = ~uint32_t{0};
    }
  }
  for (bool changed = true; changed;) {
    changed = false;
    for (int block = 0; block < num_blocks; ++block) {
      if (!reachable[block] || block == entry) {
        continue;
      }
      uint32_t registers = ~uint32_t{0};
      for (const int predecessor : predecessors[block]) {
        if (reachable[predecessor]) {
          registers &= at_end(predecessor, on_entry[predecessor]);
        }
      }
      if (registers != on_entry[block]) {
        on_entry[block] = registers;
        changed = true;
      }
    }
  }
  // Nothing in the flow graph leads to an exception handler, for example.
  // Take what holds where the basic block before it ends, which is as good a
  // guess as any and the same for the same code.
  for (int block = 1; block < num_blocks; ++block) {
    if (!reachable[block]) {
      on_entry[block] = at_end(block - 1, on_entry[block - 1]);
    }
  }
  return on_entry;
}

// instruction_cache needs to be passed in because otherwise flow graphs
// wouldn't be thread safe. The cache has to be a thread local object.
absl::StatusOr<std::unique_ptr<FlowGraph>> FlowGraph::FromProto(
    const BinExport2& proto, const BinExport2::FlowGraph& proto_flow_graph,
    CallGraph& call_graph, Instruction::Cache& instruction_cache) {
  ABSL_ASSIGN_OR_RETURN(
      auto flow_graph,
      FlowGraph::Create(
          call_graph,
          proto
              .instruction(
                  proto.basic_block(proto_flow_graph.entry_basic_block_index())
                      .instruction_index(0)
                      .begin_index())
              .address()));

  flow_graph->call_graph_vertex_ =
      call_graph.GetVertex(flow_graph->entry_point_address_);

  flow_graph->prime_ = 0;  // Sum of basic block primes.

  // 1 stands for a function that refers to no strings.
  flow_graph->string_references_ = 1;
  if (call_graph.string_reference_hashes() == nullptr) {
    call_graph.set_string_reference_hashes(
        ComputeStringReferenceHashes(proto));
  }
  const StringReferenceHashes& string_hashes =
      *call_graph.string_reference_hashes();
  // The hashes that the function and the basic block at hand have counted.
  std::vector<uint32_t> function_strings;
  std::vector<uint32_t> basic_block_strings;
  uint32_t function_string_hash = 0;

  Address computed_instruction_address = 0;
  int last_instruction_index = 0;
  std::string function_bytes;
  PositionIndependentEncoder encoder(
      proto.meta_information().architecture_name());
  // What every instruction that yields an address counts as, whichever
  // encoding the linker chose for it.
  if (encoder.position_independent()) {
    if (call_graph.page_register_effects() == nullptr) {
      call_graph.set_page_register_effects(ComputePageRegisterEffects(proto));
    }
    encoder.set_call_effects(call_graph.page_register_effects());
  }
  static const auto& kAddressMnemonic = *new std::string("ADRL");
  static const auto& kElidedMnemonic = *new std::string("NOP");
  static const uint32_t kElidedPrime = bindiff::GetPrime(kElidedMnemonic);
  flow_graph->position_independent_ = encoder.position_independent();
  flow_graph->has_complete_instruction_bytes_ = encoder.position_independent();
  std::vector<Address> direct_branches;
  std::vector<Transfer> transfers;
  std::string function_raw_bytes;
  Address next_raw_address = flow_graph->entry_point_address_;
  bool valid_thunk_sites = true;
  std::vector<FlowGraph::BlockStart> block_starts;
  const std::vector<uint32_t> page_registers_on_entry =
      PageRegistersOnEntry(proto, proto_flow_graph, encoder);
  // Indices into the instructions of those that only exist in one of the
  // linker's encodings of an address computation.
  std::vector<uint32_t> elided_instructions;
  std::vector<VertexInfo> temp_vertices(
      proto_flow_graph.basic_block_index_size());
  std::vector<Address> temp_addresses(temp_vertices.size());
  std::vector<std::string> temp_bytes(temp_vertices.size());
  // The address after the last instruction of each basic block.
  std::vector<Address> temp_end_addresses(temp_vertices.size());
  auto& comments = call_graph.comments();
  for (int basic_block_index = 0;
       basic_block_index < proto_flow_graph.basic_block_index_size();
       ++basic_block_index) {
    const BinExport2::BasicBlock& proto_basic_block(proto.basic_block(
        proto_flow_graph.basic_block_index(basic_block_index)));
    std::string& basic_block_bytes = temp_bytes[basic_block_index];
    encoder.set_page_registers(page_registers_on_entry[basic_block_index]);
    if (temp_vertices.size() > 1 && flow_graph->position_independent_) {
      block_starts.push_back(
          {static_cast<uint32_t>(function_raw_bytes.size()),
           page_registers_on_entry[basic_block_index]});
    }

    VertexInfo& vertex_info(temp_vertices[basic_block_index]);
    vertex_info.instruction_start_ = flow_graph->instructions_.size();
    vertex_info.prime_ = 0;        // Sum of instruction primes.
    vertex_info.fixed_point_ = 0;  // Not a fixed point yet...

    // Flags will be set by analysis steps later on. Currently the only flag
    // used is VERTEX_LOOPENTRY.
    vertex_info.flags_ = 0;

    vertex_info.string_hash_ = 0;
    basic_block_strings.clear();
    vertex_info.call_target_start_ = std::numeric_limits<uint32_t>::max();
    CHECK(proto_basic_block.instruction_index_size());
    for (int interval_index = 0;
         interval_index < proto_basic_block.instruction_index_size();
         ++interval_index) {
      const BinExport2::BasicBlock::IndexRange& instruction_interval(
          proto_basic_block.instruction_index(interval_index));
      const int instruction_end_index(instruction_interval.has_end_index()
                                          ? instruction_interval.end_index()
                                          : instruction_interval.begin_index() +
                                                1);
      for (int instruction_index = instruction_interval.begin_index();
           instruction_index < instruction_end_index; ++instruction_index) {
        const BinExport2::Instruction& proto_instruction(
            proto.instruction(instruction_index));
        if (proto_instruction.raw_bytes().empty() ||
            proto_instruction.raw_bytes().size() % 4 != 0) {
          flow_graph->has_complete_instruction_bytes_ = false;
        }
        Address instruction_address = 0;
        if (last_instruction_index == instruction_index - 1 &&
            !proto_instruction.has_address()) {
          instruction_address = computed_instruction_address;
        } else {
          instruction_address = GetInstructionAddress(proto, instruction_index);
        }
        computed_instruction_address =
            instruction_address + proto_instruction.raw_bytes().size();
        last_instruction_index = instruction_index;
        const std::string& mnemonic(
            proto.mnemonic(proto_instruction.mnemonic_index()).name());
        const auto encoded =
            encoder.Append(instruction_address, proto_instruction.raw_bytes(),
                           &basic_block_bytes);
        if (encoded.branch_target) {
          direct_branches.push_back(*encoded.branch_target);
        }
        // A jump to the next instruction does nothing where no function
        // starts there. The code behind it is then part of this function,
        // and where the linker placed that code elsewhere, it is a function
        // that this one leaves for: the same code once that is in place.
        const bool jumps_to_next =
            flow_graph->position_independent_ &&
            proto_instruction.raw_bytes().size() == 4 &&
            encoded.unconditional && encoded.branch_target &&
            *encoded.branch_target == instruction_address + 4 &&
            call_graph.GetVertex(*encoded.branch_target) ==
                CallGraph::kInvalidVertex;
        if (jumps_to_next) {
          valid_thunk_sites = false;
          basic_block_bytes.resize(basic_block_bytes.size() - 4);
        } else if (proto_instruction.raw_bytes().size() == 4 &&
                   (encoded.call_target ||
                    (encoded.branch_target && encoded.unconditional))) {
          transfers.push_back(
              {static_cast<uint32_t>(function_raw_bytes.size()),
               encoded.call_target.has_value(),
               encoded.call_target ? *encoded.call_target
                                   : *encoded.branch_target});
        }
        if (flow_graph->position_independent_ && !jumps_to_next) {
          if (instruction_address != next_raw_address) {
            flow_graph->raw_address_breaks_.emplace_back(
                function_raw_bytes.size(), instruction_address);
          }
          function_raw_bytes += proto_instruction.raw_bytes();
          next_raw_address = computed_instruction_address;
        }
        using Kind = PositionIndependentEncoder::Kind;
        if (encoded.kind == Kind::kElided || jumps_to_next) {
          elided_instructions.push_back(flow_graph->instructions_.size());
        }
        // The instruction cache maps a prime back to one mnemonic, so these
        // go by the name their prime was made from.
        const std::string& compared_as =
            encoded.kind == Kind::kAddress                    ? kAddressMnemonic
            : encoded.kind == Kind::kElided || jumps_to_next ? kElidedMnemonic
                                                              : mnemonic;
        const uint32_t instruction_prime = bindiff::GetPrime(compared_as);
        vertex_info.prime_ += instruction_prime;
        flow_graph->instructions_.emplace_back(&instruction_cache,
                                               instruction_address, compared_as,
                                               instruction_prime);

        if (!string_hashes.empty()) {
          const auto found = string_hashes.find(instruction_index);
          if (found != string_hashes.end()) {
            AddStringHash(found->second, &basic_block_strings,
                          &vertex_info.string_hash_);
            AddStringHash(found->second, &function_strings,
                          &function_string_hash);
          }
        }

        if (proto_instruction.call_target_size() > 0) {
          if (computed_instruction_address !=
              flow_graph->entry_point_address_ + 12) {
            valid_thunk_sites = false;
          }
          if (vertex_info.call_target_start_ ==
              std::numeric_limits<uint32_t>::max()) {
            vertex_info.call_target_start_ = flow_graph->call_targets_.size();
          }
        }
        for (int i = 0; i < proto_instruction.call_target_size(); ++i) {
          flow_graph->call_targets_.push_back(proto_instruction.call_target(i));
        }

        for (const auto& comment_index : proto_instruction.comment_index()) {
          const BinExport2::Comment& proto_comment =
              proto.comment(comment_index);
          const auto comment_type = ToCommentType(proto_comment.type());
          const bool repeatable = proto_comment.repeatable();
          const int operand_num = GetInternalCommentOperandNum(
              proto_comment.instruction_operand_index(), comment_type,
              repeatable);

          auto& comment = comments[{instruction_address, operand_num}];
          comment.comment =
              proto.string_table(proto_comment.string_table_index());
          comment.repeatable = repeatable;
          comment.type = comment_type;
        }
      }
    }

    temp_addresses[basic_block_index] =
        flow_graph->instructions_[vertex_info.instruction_start_].GetAddress();
    temp_end_addresses[basic_block_index] = computed_instruction_address;
    flow_graph->prime_ += vertex_info.prime_;
    function_bytes += basic_block_bytes;
  }

  flow_graph->byte_hash_ = GetStableHash(function_bytes);
  if (!function_strings.empty()) {
    flow_graph->string_references_ =
        std::max<uint32_t>(function_string_hash, 2);
  }

  if (!std::is_sorted(temp_addresses.begin(), temp_addresses.end())) {
    return absl::FailedPreconditionError("Basic blocks not sorted by address");
  }

  if (flow_graph->position_independent_) {
    for (const Transfer& transfer : transfers) {
      // To another function, as opposed to one of the basic blocks above.
      if (transfer.target != flow_graph->entry_point_address_ &&
          !std::binary_search(temp_addresses.begin(), temp_addresses.end(),
                              transfer.target) &&
          call_graph.GetVertex(transfer.target) != CallGraph::kInvalidVertex) {
        flow_graph->transfers_.push_back(transfer);
      }
    }
    flow_graph->transfers_.shrink_to_fit();
    flow_graph->has_jump_thunk_layout_ =
        valid_thunk_sites && flow_graph->has_complete_instruction_bytes_ &&
        temp_vertices.size() == 1 && function_raw_bytes.size() == 12 &&
        flow_graph->raw_address_breaks_.empty();
    flow_graph->raw_bytes_ = std::move(function_raw_bytes);
    flow_graph->block_starts_ = std::move(block_starts);
  }

  for (const Address target : direct_branches) {
    // A branch to the start of another function, as opposed to one of the
    // basic blocks collected above.
    if (target != flow_graph->entry_point_address_ &&
        !std::binary_search(temp_addresses.begin(), temp_addresses.end(),
                            target) &&
        call_graph.GetVertex(target) != CallGraph::kInvalidVertex) {
      flow_graph->branch_targets_.push_back(target);
    }
  }

  using EdgeDescriptor =
      std::pair<Graph::edges_size_type, Graph::edges_size_type>;
  std::vector<EdgeDescriptor> edges(proto_flow_graph.edge_size());
  std::vector<EdgeInfo> edge_properties(proto_flow_graph.edge_size());
  for (int i = 0; i < proto_flow_graph.edge_size(); ++i) {
    const BinExport2::FlowGraph::Edge& proto_edge = proto_flow_graph.edge(i);
    const Address source_address = GetInstructionAddress(
        proto, proto.basic_block(proto_edge.source_basic_block_index())
                   .instruction_index(0)
                   .begin_index());
    const Address target_address = GetInstructionAddress(
        proto, proto.basic_block(proto_edge.target_basic_block_index())
                   .instruction_index(0)
                   .begin_index());
    edges[i] = EdgeDescriptor(FindVertex(temp_addresses, source_address),
                              FindVertex(temp_addresses, target_address));
    edge_properties[i].flags_ = ProtoToFlowGraphEdgeType(proto_edge.type());
  }

  // Only where the hash steps can match a function that is a single basic
  // block. Elsewhere such a function is left to weaker steps, and joining
  // basic blocks would make more of them.
  if (encoder.position_independent()) {
    MergeFallThroughBasicBlocks(
        FindVertex(temp_addresses, flow_graph->entry_point_address_),
        &temp_vertices, &temp_addresses, temp_end_addresses, &temp_bytes,
        &edges, &edge_properties);
  }
  for (size_t i = 0; i < temp_vertices.size(); ++i) {
    temp_vertices[i].basic_block_hash_ = GetSdbmHash(temp_bytes[i]);
  }

  // Leave the elided instructions out, as they would make unchanged code look
  // changed. One that starts a basic block stays, since it gives the basic
  // block its address.
  if (!elided_instructions.empty()) {
    auto& instructions = flow_graph->instructions_;
    size_t vertex = 0;
    size_t kept = 0;
    auto elided = elided_instructions.begin();
    uint32_t old_start = temp_vertices[0].instruction_start_;
    for (size_t i = 0; i < instructions.size(); ++i) {
      while (vertex + 1 < temp_vertices.size() &&
             temp_vertices[vertex + 1].instruction_start_ <= i) {
        ++vertex;
        old_start = temp_vertices[vertex].instruction_start_;
        temp_vertices[vertex].instruction_start_ = kept;
      }
      if (elided != elided_instructions.end() && *elided == i) {
        ++elided;
        if (i != old_start) {
          temp_vertices[vertex].prime_ -= kElidedPrime;
          flow_graph->prime_ -= kElidedPrime;
          continue;
        }
      }
      if (kept != i) {
        instructions[kept] = instructions[i];
      }
      ++kept;
    }
    instructions.erase(instructions.begin() + kept, instructions.end());
  }

  // This leaves prime, byte hash etc unaffected. It's debatable whether that is
  // good or bad. It doesn't reflect the current reality of the loaded graph
  // after truncation, but it does reflect the actual disassembly.
  if (flow_graph->instructions_.size() >= kMaxFunctionInstructions ||
      edges.size() >= kMaxFunctionEdges ||
      temp_addresses.size() >= kMaxFunctionBasicBlocks) {
    LOG(WARNING) << absl::StrCat(
        "Function ", FormatAddress(flow_graph->entry_point_address_),
        " is excessively large: ", temp_addresses.size(), " basic blocks, ",
        edges.size(), " edges, ", flow_graph->instructions_.size(),
        " instructions. Discarding.");
  } else {
    Graph temp_graph(boost::edges_are_unsorted_multi_pass, edges.begin(),
                     edges.end(), edge_properties.begin(),
                     temp_addresses.size());
    std::swap(flow_graph->graph_, temp_graph);

    int j = 0;
    for (auto [it, end] = boost::vertices(flow_graph->graph_); it != end;
         ++it, ++j)
      flow_graph->graph_[*it] = temp_vertices[j];
  }

  flow_graph->Init();
  return flow_graph;
}

void FlowGraph::Init() {
  instructions_.shrink_to_fit();
  call_targets_.shrink_to_fit();

  // Adjust end iterators to one-past-the-end of instructions array instead of
  // std::numeric_limits::max.
  for (auto [it, end] = boost::vertices(graph_); it != end; ++it) {
    graph_[*it].instruction_start_ =
        std::min(graph_[*it].instruction_start_,
                 static_cast<uint32_t>(instructions_.size()));
    graph_[*it].call_target_start_ =
        std::min(graph_[*it].call_target_start_,
                 static_cast<uint32_t>(call_targets_.size()));
  }

  CalculateTopology();
  SetMdIndex(CalculateMdIndex(*this));
  SetMdIndexInverted(CalculateMdIndex(*this, true));
  CalculateCallLevels();
  MarkLoops();
}

uint8_t FlowGraph::GetFlags(const Edge& edge) const {
  return graph_[edge].flags_;
}

void FlowGraph::SetFlags(const Edge& edge, uint8_t flags) {
  graph_[edge].flags_ = flags;
}

uint32_t FlowGraph::GetFlags(Vertex vertex) const {
  return graph_[vertex].flags_;
}

void FlowGraph::SetFlags(Vertex vertex, uint32_t flags) {
  graph_[vertex].flags_ = flags;
}

Address FlowGraph::GetAddress(Vertex vertex) const {
  return GetInstructions(vertex).first->GetAddress();
}

void FlowGraph::MarkLoops() {
  std::vector<Vertex> dominator_nodes(
      num_vertices(graph_), boost::graph_traits<Graph>::null_vertex());
  boost::lengauer_tarjan_dominator_tree(
      // Need boost::filtered_graph<> to satisfy Boost.Graph concept.
      boost::make_filtered_graph(graph_, boost::keep_all()),
      boost::vertex(0, graph_),
      make_iterator_property_map(dominator_nodes.begin(),
                                 get(boost::vertex_index, graph_)));

  for (auto [it, end] = boost::edges(graph_); it != end; ++it) {
    const Vertex target = boost::target(*it, graph_);
    const Vertex source = boost::source(*it, graph_);
    if (dominator_nodes[source] != boost::graph_traits<Graph>::null_vertex()) {
      for (Vertex node = dominator_nodes[source];
           node != boost::graph_traits<Graph>::null_vertex();
           node = dominator_nodes[node]) {
        if (node == target) {
          SetFlags(*it, GetFlags(*it) | EDGE_DOMINATED);
          graph_[target].flags_ |= VERTEX_LOOPENTRY;
          ++num_loops_;
          break;
        }
      }
    }
  }
}

uint16_t FlowGraph::GetLoopCount() const { return num_loops_; }

bool FlowGraph::IsLoopEntry(Vertex vertex) const {
  return (GetFlags(vertex) & VERTEX_LOOPENTRY) != 0;
}

// Precondition: CalculateTopology() has been called already.
void FlowGraph::CalculateCallLevels() {
  level_for_call_.clear();
  for (auto [it, end] = boost::vertices(graph_); it != end; ++it) {
    auto calls = GetCallTargets(*it);
    if (calls.first == calls.second) {
      continue;
    }

    const size_t level = GetTopologyLevel(*it);
    for (size_t sequence = 0; calls.first != calls.second;
         ++calls.first, ++sequence) {
      level_for_call_.emplace_back(*calls.first,
                                   std::make_pair(level, sequence));
    }
  }
  level_for_call_.shrink_to_fit();
  // Warning: Stable sort is required here as call levels are not necessarily
  //          unique. There were differing diff results between Linux and
  //          Windows versions because of this.
  // TODO(cblichmann): Check whether we should be sorting by level in addition
  //                   to source address (what we are currently doing).
  std::stable_sort(level_for_call_.begin(), level_for_call_.end(),
                   &SortByAddressLevel);
}

void FlowGraph::CalculateTopology() {
  BreadthFirstSearch(&graph_);
  InvertedBreadthFirstSearch(&graph_);
}

size_t FlowGraph::GetTopologyLevel(Vertex vertex) const {
  return graph_[vertex].bfs_top_down_;
}

size_t FlowGraph::GetTopologyLevelInverted(Vertex vertex) const {
  return graph_[vertex].bfs_bottom_up_;
}

// MD index for a vertex is defined as the sum of all edge MD indices for
// that vertex.
double FlowGraph::GetMdIndex(Vertex vertex) const {
  const Graph& graph = GetGraph();
  std::vector<double> md_indices(in_degree(vertex, graph) +
                                 out_degree(vertex, graph));

  size_t index = 0;
  for (auto [it, end] = in_edges(vertex, graph); it != end; ++it, ++index) {
    md_indices[index] = GetMdIndex(*it);
  }
  for (auto [it, end] = out_edges(vertex, graph); it != end; ++it, ++index) {
    md_indices[index] = GetMdIndex(*it);
  }

  // Summation is not commutative for doubles.
  std::sort(md_indices.begin(), md_indices.end());
  return std::accumulate(md_indices.begin(), md_indices.end(), 0.0);
}

double FlowGraph::GetMdIndexInverted(Vertex vertex) const {
  const Graph& graph = GetGraph();
  std::vector<double> md_indices(boost::in_degree(vertex, graph) +
                                 boost::out_degree(vertex, graph));

  size_t index = 0;
  for (auto [it, end] = boost::in_edges(vertex, graph); it != end;
       ++it, ++index) {
    md_indices[index] = GetMdIndexInverted(*it);
  }
  for (auto [it, end] = boost::out_edges(vertex, graph); it != end;
       ++it, ++index) {
    md_indices[index] = GetMdIndexInverted(*it);
  }

  // Summation is not commutative for doubles.
  std::sort(md_indices.begin(), md_indices.end());
  return std::accumulate(md_indices.begin(), md_indices.end(), 0.0);
}

bool FlowGraph::IsCircular(const Edge& edge) const {
  return boost::source(edge, graph_) == boost::target(edge, graph_);
}

double FlowGraph::GetMdIndex(const Edge& edge) const {
  return graph_[edge].md_index_top_down_;
}

double FlowGraph::GetMdIndexInverted(const Edge& edge) const {
  return graph_[edge].md_index_bottom_up_;
}

void FlowGraph::SetMdIndex(double index) { md_index_ = index; }

void FlowGraph::SetMdIndexInverted(double index) { md_index_inverted_ = index; }

uint64_t FlowGraph::GetPrime(Vertex vertex) const {
  return graph_[vertex].prime_;
}

uint32_t FlowGraph::GetHash(Vertex vertex) const {
  return graph_[vertex].basic_block_hash_;
}

uint64_t FlowGraph::GetPrime() const { return prime_; }

std::pair<FlowGraph::CallTargets::const_iterator,
          FlowGraph::CallTargets::const_iterator>
FlowGraph::GetCallTargets(Vertex vertex) const {
  std::pair<CallTargets::const_iterator, CallTargets::const_iterator> pair;
  pair.first = call_targets_.begin() + graph_[vertex].call_target_start_;
  pair.second =
      vertex + 1 != GetBasicBlockCount() && pair.first != call_targets_.end()
          ? call_targets_.begin() + graph_[vertex + 1].call_target_start_
          : call_targets_.end();
  return pair;
}

int FlowGraph::GetCallCount(Vertex vertex) const {
  const std::pair<CallTargets::const_iterator, CallTargets::const_iterator>
      pair(GetCallTargets(vertex));
  return pair.second - pair.first;
}

std::pair<Instructions::const_iterator, Instructions::const_iterator>
FlowGraph::GetInstructions(Vertex vertex) const {
  std::pair<Instructions::const_iterator, Instructions::const_iterator> pair;
  pair.first = instructions_.begin() + graph_[vertex].instruction_start_;
  pair.second =
      vertex + 1 != GetBasicBlockCount()
          ? instructions_.begin() + graph_[vertex + 1].instruction_start_
          : instructions_.end();
  return pair;
}

int FlowGraph::GetInstructionCount(Vertex vertex) const {
  const auto instructions(GetInstructions(vertex));
  return std::distance(instructions.first, instructions.second);
}

int FlowGraph::GetInstructionCount() const {
  int count = 0;
  for (auto vertices = boost::vertices(graph_);
       vertices.first != vertices.second; ++vertices.first) {
    count += GetInstructionCount(*vertices.first);
  }
  return count;
}

size_t FlowGraph::GetBasicBlockCount() const { return num_vertices(graph_); }

BasicBlockFixedPoint* FlowGraph::GetFixedPoint(Vertex vertex) const {
  return graph_[vertex].fixed_point_;
}

void FlowGraph::SetFixedPoint(FixedPoint* fixed_point) {
  fixed_point_ = fixed_point;
}

void FlowGraph::SetFixedPoint(Vertex vertex,
                              BasicBlockFixedPoint* fixed_point) {
  graph_[vertex].fixed_point_ = fixed_point;
}

FlowGraph::Vertex FlowGraph::GetVertex(Address address) const {
  Vertex first = 0;
  Vertex last = boost::num_vertices(graph_);
  Vertex count = last;
  while (count > 0) {
    Vertex count2 = count / 2;
    Vertex mid = first + count2;
    if (GetAddress(mid) < address) {
      first = ++mid;
      count -= count2 + 1;
    } else {
      count = count2;
    }
  }

  if (first == last || GetAddress(first) != address) {
    LOG(QFATAL) << absl::StrCat(
        "Invalid flow graph address (first: ", first, ", last: ", last,
        ", address: ", FormatAddress(address),
        ", first address in flow graph: ", FormatAddress(GetAddress(first)),
        ")");
  }
  return first;
}

FlowGraph::Level FlowGraph::GetLevelForCallAddress(Address address) const {
  Level min_level(std::numeric_limits<Level::first_type>::max(),
                  std::numeric_limits<Level::second_type>::max());

  AddressToLevelMap::const_iterator it = std::lower_bound(
      level_for_call_.begin(), level_for_call_.end(),
      std::make_pair(address, Level(0, 0)), &SortByAddressLevel);
  // TODO(cblichmann): Investigate this. The assert fails for the libssl
  //                   fixture. This implies that the call graph and flow graphs
  //                   somehow disagree, i.e. there is a child of this flow
  //                   graph node in the call graph but we cannot find the
  //                   corresponding call in the flow graph's instructions.
  // assert(i != level_for_call_.end());
  for (; it != level_for_call_.end() && it->first == address; ++it) {
    if (it->second.first <= min_level.first ||
        (it->second.first == min_level.first &&
         it->second.second <= min_level.second)) {
      min_level = it->second;
    }
  }

  return min_level;
}

uint32_t FlowGraph::GetStringReferences(Vertex vertex) const {
  return graph_[vertex].string_hash_;
}

CallGraph* FlowGraph::GetCallGraph() const { return call_graph_; }

CallGraph::Vertex FlowGraph::GetCallGraphVertex() const {
  return call_graph_vertex_;
}

void FlowGraph::SetCallGraph(CallGraph* graph) {
  call_graph_ = graph;
  if (call_graph_) {
    call_graph_vertex_ = call_graph_->GetVertex(entry_point_address_);
  }
}

bool FlowGraph::IsLibrary() const {
  return call_graph_->IsLibrary(call_graph_vertex_);
}

void FlowGraph::ResetMatches() {
  for (auto [it, end] = boost::vertices(graph_); it != end; ++it) {
    graph_[*it].fixed_point_ = 0;
  }
  SetFixedPoint(nullptr);
}

uint64_t FlowGraph::GetHash() const { return byte_hash_; }

namespace {

// How far putting callees in the place of calls goes down the callees of
// callees, and how many bytes it may add to one function: this much, and
// this many for each byte of the function. Where two builds of a function
// run out at different calls, they no longer compare as the same code, so
// this has to be more than code that an outliner went over comes to. That
// adds a few instructions for a call, and most instructions are not calls.
constexpr int kMaxInlineDepth = 16;
constexpr size_t kMaxInlinedBytesPerFunction = 4 * 4096;
constexpr size_t kMaxInlinedBytesPerByte = 8;

constexpr uint32_t kReturn = 0xD65F03C0;
// What a function that calls another function does around the call, and what
// is of no use once its instructions stand in the place of a call to it:
// STP X29, X30, [SP, #-16]!; MOV X29, SP; ... LDP X29, X30, [SP], #16
constexpr uint32_t kPushFrame = 0xA9BF7BFD;
constexpr uint32_t kSetFramePointer = 0x910003FD;
constexpr uint32_t kPopFrame = 0xA8C17BFD;
// STR X30, [SP, #-16]!; ... LDR X30, [SP], #16
constexpr uint32_t kPushLinkRegister = 0xF81F0FFE;
constexpr uint32_t kPopLinkRegister = 0xF84107FE;

uint32_t WordAt(const std::string& bytes, size_t offset) {
  if (offset + 4 > bytes.size()) {
    return 0;
  }
  const auto* word = reinterpret_cast<const uint8_t*>(bytes.data() + offset);
  return word[0] | word[1] << 8 | word[2] << 16 |
         static_cast<uint32_t>(word[3]) << 24;
}

uint32_t LastWord(const std::string& bytes) {
  return bytes.size() < 4 ? 0 : WordAt(bytes, bytes.size() - 4);
}

bool IsBranch(uint32_t word) { return (word & 0xFC000000) == 0x14000000; }
// BR Xn
bool IsBranchRegister(uint32_t word) {
  return (word & 0xFFFFFC1F) == 0xD61F0000;
}
// RET Xn for a register other than the link register. Code that restores
// the link register of the function that called it has to return like this.
bool IsReturnThroughRegister(uint32_t word) {
  return (word & 0xFFFFFC1F) == 0xD65F0000 && word != kReturn;
}

// For instructions in `bytes` from `start` that end in a return through a
// register: where they copied the return address to it, with MOV Xn, X30.
// std::string::npos if they did not, or may have used the register for
// something else since.
size_t FindReturnAddressCopy(const std::string& bytes, size_t start) {
  const uint32_t reg = (LastWord(bytes) >> 5) & 0x1F;
  const uint32_t copy = 0xAA1E03E0 | reg;
  for (size_t offset = bytes.size() - 4; offset >= start + 4;) {
    offset -= 4;
    const uint32_t word = WordAt(bytes, offset);
    if (word == copy) {
      return offset;
    }
    // Any of the places an instruction may name a register in.
    if ((word & 0x1F) == reg || ((word >> 5) & 0x1F) == reg ||
        ((word >> 10) & 0x1F) == reg || ((word >> 16) & 0x1F) == reg) {
      return std::string::npos;
    }
  }
  return std::string::npos;
}
// MOV Xn, X30, as a function does to keep its return address while it calls
// code that does not follow the calling convention.
bool IsSaveLinkRegister(uint32_t word) {
  return (word & 0xFFFFFFE0) == 0xAA1E03E0 && (word & 0x1F) != 30;
}
// MOV X30, Xn for the register of `save`.
bool IsRestoreLinkRegister(uint32_t word, uint32_t save) {
  return word == (0xAA0003FE | (save & 0x1F) << 16);
}

// Whether the instructions from `offset` on write register `reg` before they
// read it, as far as a look at a few of them tells. Which bits of an
// instruction name a register depends on what kind it is.
bool IsDeadFrom(const std::string& bytes, size_t offset, uint32_t reg) {
  for (int i = 0; i < 16 && offset + 4 <= bytes.size(); ++i, offset += 4) {
    const uint32_t word = WordAt(bytes, offset);
    const bool rd = (word & 0x1F) == reg;
    const bool rn = ((word >> 5) & 0x1F) == reg;
    const bool rm = ((word >> 16) & 0x1F) == reg;
    if ((word & 0x7C000000) == 0x14000000) {  // B, BL
      // By the calling convention nothing is passed in a register that is
      // free to hold a return address, so what comes next does not read it.
      return true;
    }
    if ((word & 0xFE000000) == 0xD6000000) {  // BR, BLR, RET
      return !rn;
    }
    if ((word & 0x7C000000) == 0x34000000) {  // CBZ, CBNZ, TBZ, TBNZ
      if (rd) {
        return false;
      }
    } else if ((word & 0x0A000000) == 0x08000000) {  // Loads and stores
      const bool vector = word & 0x04000000;
      const bool load = word & 0x00400000;
      const bool pair = (word & 0x3A000000) == 0x28000000;
      const bool register_offset = (word & 0x3B200C00) == 0x38200800;
      const bool rt2 = pair && ((word >> 10) & 0x1F) == reg;
      if (rn || (register_offset && rm) ||
          (!load && !vector && (rd || rt2))) {
        return false;
      }
      if (load && !vector && (rd || rt2)) {
        return true;
      }
    } else if ((word & 0x0E000000) == 0x0A000000) {  // Register operands
      if (rn || rm) {
        return false;
      }
      if (rd) {
        return true;
      }
    } else if ((word & 0x1F000000) == 0x10000000) {  // ADR, ADRP
      if (rd) {
        return true;
      }
    } else if ((word & 0x1F800000) == 0x12800000) {  // MOVN, MOVZ, MOVK
      if (rd) {
        return (word & 0x60000000) != 0x60000000;  // MOVK keeps the rest
      }
    } else if ((word & 0x1C000000) == 0x10000000) {  // Immediate operand
      if (rn) {
        return false;
      }
      if (rd) {
        return true;
      }
    } else if ((word & 0x0E000000) == 0x0E000000) {  // Floating point, vector
      if (rd || rn) {
        return false;  // May move to or from a general purpose register
      }
    }
  }
  return true;
}

// Whether the callee that ends in a BR at the end of `bytes`, which start at
// `start`, jumps to a function it was given or loaded. One that works the
// address out, from a jump table, does not come back to its caller.
bool IsTailCallThroughRegister(const std::string& bytes, size_t start) {
  const uint32_t reg = (LastWord(bytes) >> 5) & 0x1F;
  for (size_t offset = bytes.size() - 4; offset >= start + 4;) {
    offset -= 4;
    const uint32_t word = WordAt(bytes, offset);
    if ((word & 0x1F) == reg && (word & 0x0A000000) != 0x08000000 &&
        (word & 0x1C000000) != 0x14000000) {
      return false;  // Written by something other than a load
    }
    if ((word & 0x1F) == reg && (word & 0x0A400000) == 0x08400000) {
      return true;
    }
  }
  return true;
}

// Takes 16 off the offsets of what the instructions in `bytes` from `begin`
// to `end` reach through the stack pointer, which is what an outliner added
// when it gave them a place on the stack for the return address. Returns
// false, and leaves the bytes alone, if they use the stack pointer in a way
// this does not cover, or the frame pointer where `frame_pointer_moved` says
// that it was set to the place of a frame record that goes away as well.
bool UndoStackOffset(std::string* bytes, size_t begin, size_t end,
                     bool frame_pointer_moved) {
  std::vector<std::pair<size_t, uint32_t>> changes;
  for (size_t offset = begin; offset + 4 <= end; offset += 4) {
    const uint32_t word = WordAt(*bytes, offset);
    const uint32_t rd = word & 0x1F;
    const uint32_t rn = (word >> 5) & 0x1F;
    const uint32_t rm = (word >> 16) & 0x1F;
    // The frame pointer, in the instructions that have registers in these
    // places: loads and stores, and data processing.
    const bool load_or_store = (word & 0x0A000000) == 0x08000000;
    const bool register_operands = (word & 0x0E000000) == 0x0A000000;
    const bool immediate_operand = (word & 0x1C000000) == 0x10000000 &&
                                   (word & 0x1F000000) != 0x10000000;
    if (frame_pointer_moved &&
        (((load_or_store || register_operands || immediate_operand) &&
          (rd == 29 || rn == 29)) ||
         ((load_or_store || register_operands) && rm == 29))) {
      return false;
    }
    if ((word & 0x3B000000) == 0x39000000) {  // Load/store, unsigned offset
      if (rn != 31) {
        continue;
      }
      const uint32_t scale =
          word & 0x04000000 ? 0 : uint32_t{1} << (word >> 30);
      const uint32_t imm = (word >> 10) & 0xFFF;
      if (scale == 0 || 16 % scale != 0 || imm * scale < 16) {
        return false;
      }
      changes.emplace_back(
          offset, (word & ~uint32_t{0x003FFC00}) | (imm - 16 / scale) << 10);
    } else if ((word & 0x3A000000) == 0x28000000) {  // Load/store pair
      if (rn != 31) {
        continue;
      }
      const uint32_t scale = word & 0x80000000 ? 8 : 4;
      const int32_t imm = static_cast<int32_t>((word >> 15) & 0x7F);
      const bool plain_offset = (word & 0x01800000) == 0x01000000;
      if (!plain_offset || (word & 0x04000000) || imm >= 64 ||
          imm * scale < 16) {
        return false;
      }
      changes.emplace_back(
          offset, (word & ~uint32_t{0x003F8000}) | (imm - 16 / scale) << 15);
    } else if ((word & 0x0A000000) == 0x08000000) {  // Other loads and stores
      if (rn == 31) {
        return false;
      }
    } else if ((word & 0x1F000000) == 0x11000000) {  // ADD/SUB immediate
      if (rd == 31 || (rn == 31 && (word & 0x7FC00000) != 0x11000000)) {
        return false;
      }
      if (rn == 31) {
        const uint32_t imm = (word >> 10) & 0xFFF;
        if (imm < 16) {
          return false;
        }
        changes.emplace_back(
            offset, (word & ~uint32_t{0x003FFC00}) | (imm - 16) << 10);
      }
    } else if ((word & 0x1F200000) == 0x0B200000 && (rn == 31 || rd == 31)) {
      return false;  // ADD/SUB with an extended register, of the stack pointer
    }
  }
  for (const auto& [offset, word] : changes) {
    for (int i = 0; i < 4; ++i) {
      (*bytes)[offset + i] = static_cast<char>(word >> (8 * i));
    }
  }
  return true;
}

// A function that makes a call keeps the return address of its own caller
// around it, on the stack, in a frame record or by itself. Once its
// instructions stand in another function, which has done so already, that is
// of no use: takes it out of the instructions in `bytes` from `start`,
// wherever in them the return address is taken back, and with it the 16 bytes
// by which they reach further into the stack for it.
void RemoveReturnAddressSave(std::string* bytes, size_t start) {
  size_t save_size = 0;
  uint32_t restore = 0;
  bool frame_record = false;
  if (WordAt(*bytes, start) == kPushFrame &&
      WordAt(*bytes, start + 4) == kSetFramePointer) {
    save_size = 8;
    restore = kPopFrame;
    frame_record = true;
  } else if (WordAt(*bytes, start) == kPushLinkRegister) {
    save_size = 4;
    restore = kPopLinkRegister;
  } else {
    return;
  }
  for (size_t offset = start + save_size; offset + 4 <= bytes->size();
       offset += 4) {
    if (WordAt(*bytes, offset) != restore) {
      continue;
    }
    if (UndoStackOffset(bytes, start + save_size, offset, frame_record)) {
      bytes->erase(offset, 4);
      bytes->erase(start, save_size);
    }
    return;
  }
}

}  // namespace

bool FlowGraph::IsInlineCandidate() const {
  if (GetBasicBlockCount() != 1 || raw_bytes_.size() > kMaxInlinedBytes ||
      raw_bytes_.size() % 4 != 0) {
    return false;
  }
  const uint32_t last = LastWord(raw_bytes_);
  return last == kReturn || IsBranch(last) ||
         (IsBranchRegister(last) &&
          IsTailCallThroughRegister(raw_bytes_, 0)) ||
         (IsReturnThroughRegister(last) &&
          FindReturnAddressCopy(raw_bytes_, 0) != std::string::npos);
}

std::optional<FlowGraph::JumpThunk> FlowGraph::DecodeJumpThunk() const {
  if (raw_bytes_.size() != 12) return std::nullopt;
  const uint32_t page = WordAt(raw_bytes_, 0);
  const uint32_t offset = WordAt(raw_bytes_, 4);
  const uint32_t reg = page & 0x1F;
  // ADRP Xr, page; ADD Xr, Xr, #offset; BR Xr
  if ((page & 0x9F000000) != 0x90000000 ||
      (offset & 0xFFC00000) != 0x91000000 || (offset & 0x1F) != reg ||
      ((offset >> 5) & 0x1F) != reg ||
      WordAt(raw_bytes_, 8) != (0xD61F0000 | reg << 5)) {
    return std::nullopt;
  }
  const uint32_t imm = (((page >> 5) & 0x7FFFF) << 2) | ((page >> 29) & 3);
  const int64_t pages = static_cast<int64_t>(imm ^ 0x100000) - 0x100000;
  return JumpThunk{(entry_point_address_ & ~Address{0xFFF}) + pages * 4096 +
                       ((offset >> 10) & 0xFFF),
                   reg};
}

namespace {
// Unlike a Transfer, a decoded ADRP/ADD destination is not guaranteed to
// have a call graph vertex. Never index the graph with kInvalidVertex.
const FlowGraph* FindThunkDestination(const CallGraph& graph, Address address) {
  const auto vertex = graph.GetVertex(address);
  return vertex == CallGraph::kInvalidVertex ? nullptr
                                             : graph.GetFlowGraph(vertex);
}
}  // namespace

const FlowGraph* FlowGraph::ThroughJumpThunks() const {
  const FlowGraph* function = this;
  for (int i = 0; i < kMaxJumpThunkHops; ++i) {
    const auto thunk = function->DecodeJumpThunk();
    if (!thunk) break;
    const FlowGraph* next =
        FindThunkDestination(*call_graph_, thunk->destination);
    if (next == nullptr || next == function) {
      break;
    }
    function = next;
  }
  return function;
}

void FlowGraph::AppendInlined(int depth, bool as_callee, InlineBudget* budget,
                              std::string* out,
                              std::vector<BlockStart>* block_starts,
                              ExpansionTrace* trace) const {
  const size_t start = out->size();
  auto block_start = block_starts_.begin();
  // Appends the bytes from `position` up to `end`, and notes the basic blocks
  // that start there or at `end`.
  size_t position = 0;
  const auto append_own = [&](size_t end) {
    if (block_starts != nullptr) {
      for (; block_start != block_starts_.end() && block_start->offset <= end;
           ++block_start) {
        const size_t offset = std::max<size_t>(block_start->offset, position);
        block_starts->push_back(
            {static_cast<uint32_t>(out->size() + offset - position),
             block_start->page_registers});
      }
    }
    out->append(raw_bytes_, position, end - position);
  };
  for (const Transfer& transfer : transfers_) {
    const FlowGraph* direct = call_graph_->GetFlowGraph(transfer.target);
    const FlowGraph* target = direct ? direct->ThroughJumpThunks() : nullptr;
    if (target == nullptr || target == this || !target->IsInlineCandidate()) {
      // The normalized call alone cannot vouch for an unresolved thunk or
      // for what it reached. Leave ordinary matching unchanged.
      if (trace && direct && direct->DecodeJumpThunk()) {
        trace->unexpanded_thunk = true;
      }
      continue;
    }
    if (depth >= kMaxInlineDepth ||
        target->raw_bytes_.size() > budget->bytes) {
      budget->exceeded = true;
      continue;
    }
    budget->bytes -= target->raw_bytes_.size();
    append_own(transfer.offset);
    position = transfer.offset + 4;
    // Takes out the instruction before what stands in for the call, and
    // skips the one after it.
    const auto remove_around = [&](size_t callee_start) {
      out->erase(callee_start - 4, 4);
      position += 4;
      if (block_starts != nullptr) {
        for (auto block = block_starts->rbegin();
             block != block_starts->rend() &&
             block->offset > callee_start - 4;
             ++block) {
          block->offset -= 4;
        }
      }
    };
    // A return address kept in another register around the call is not kept
    // around the instructions that take the place of the call.
    if (transfer.call && out->size() >= start + 4 &&
        IsSaveLinkRegister(LastWord(*out)) &&
        IsRestoreLinkRegister(WordAt(raw_bytes_, position), LastWord(*out)) &&
        IsDeadFrom(raw_bytes_, position + 4, LastWord(*out) & 0x1F)) {
      remove_around(out->size());
    }
    // In place of a call the callee without its return, in place of a branch
    // all of it.
    const size_t callee_start = out->size();
    if (trace) {
      trace->expansions.push_back({this, target, &transfer, depth});
    }
    target->AppendInlined(depth + 1, /*as_callee=*/transfer.call, budget, out,
                          nullptr, trace);
    RemoveReturnAddressSave(out, callee_start);
    // Nor is one that was pushed for the call and popped after it. The
    // callee reaches 16 bytes further into the stack because of it.
    if (transfer.call && callee_start >= start + 4 &&
        WordAt(*out, callee_start - 4) == kPushLinkRegister &&
        WordAt(raw_bytes_, position) == kPopLinkRegister &&
        UndoStackOffset(out, callee_start, out->size(),
                        /*frame_pointer_moved=*/false)) {
      remove_around(callee_start);
    }
  }
  append_own(raw_bytes_.size());

  if (!as_callee || out->size() < start + 4) {
    return;
  }
  const uint32_t last = LastWord(*out);
  if (last == kReturn) {
    out->resize(out->size() - 4);
  } else if (IsBranch(last)) {
    // Leaving for another function and returning from there to the caller is
    // a call of that function: turn the B into a BL.
    (*out)[out->size() - 1] |= static_cast<char>(0x80);
  } else if (IsBranchRegister(last)) {
    // Likewise, BR into BLR.
    (*out)[out->size() - 2] |= static_cast<char>(0x20);
  } else if (IsReturnThroughRegister(last)) {
    // The return goes with the copy of the return address it uses.
    const size_t copy = FindReturnAddressCopy(*out, start);
    if (copy != std::string::npos) {
      out->resize(out->size() - 4);
      out->erase(copy, 4);
    }
  }
}

std::vector<FlowGraph::TransferTarget> FlowGraph::GetTransferTargets()
    const {
  std::vector<TransferTarget> result;
  result.reserve(transfers_.size());
  for (const Transfer& transfer : transfers_) {
    const FlowGraph* target = call_graph_->GetFlowGraph(transfer.target);
    if (target != nullptr) {
      target = target->ThroughJumpThunks();
    }
    result.push_back({transfer.offset, target});
  }
  return result;
}

std::string FlowGraph::GetInlinedBytes(ExpansionTrace* trace) const {
  std::string inlined;
  inlined.reserve(raw_bytes_.size());
  std::vector<BlockStart> block_starts;
  InlineBudget budget = {kMaxInlinedBytesPerFunction +
                         kMaxInlinedBytesPerByte * raw_bytes_.size()};
  AppendInlined(0, /*as_callee=*/false, &budget, &inlined, &block_starts,
                 trace);
  inlined_complete_ = !budget.exceeded;
  // Make the bytes position independent only now. An address can be put
  // together across what used to be a call, its page loaded in a fragment
  // and the offset added in the function.
  PositionIndependentEncoder encoder("aarch64");
  std::string bytes;
  bytes.reserve(inlined.size());
  auto block_start = block_starts.begin();
  for (size_t i = 0; i + 4 <= inlined.size(); i += 4) {
    for (; block_start != block_starts.end() && block_start->offset <= i;
         ++block_start) {
      encoder.set_page_registers(block_start->page_registers);
    }
    encoder.Append(/*address=*/0, absl::string_view(inlined).substr(i, 4),
                   &bytes);
  }
  return bytes;
}

namespace {

// Byte scale of imm12 for the instructions accepted as site evidence: the
// unsigned-offset loads and stores of every size of a general or SIMD&FP
// register, and the ADD of an unshifted immediate to an X register, which
// forms the address of what a load would read. Zero for a prefetch, for an
// encoding that is not allocated, for an ADD that writes SP and for anything
// else.
unsigned LoadSiteScale(uint32_t word) {
  if ((word & 0xFFC00000) == 0x91000000) return (word & 31) == 31 ? 0 : 1;
  if ((word & 0x3B000000) != 0x39000000) return 0;
  const uint32_t size = word >> 30;
  const uint32_t opc = (word >> 22) & 3;
  if (word & 0x04000000) {            // SIMD&FP
    if (opc < 2) return 1u << size;   // STR, LDR: Bt, Ht, St, Dt
    return size == 0 ? 16 : 0;        // STR, LDR: Qt
  }
  if (opc < 2) return 1u << size;     // STR, LDR: byte, halfword, Wt, Xt
  if (opc == 2) return size == 3 ? 0 : 1u << size;  // LDRS* to Xt; PRFM
  return size < 2 ? 1u << size : 0;   // LDRSB, LDRSH to Wt
}

bool HasValidLogicalImmediate(uint32_t word) {
  const uint32_t n = (word >> 22) & 1;
  const uint32_t imms = (word >> 10) & 63;
  // In DecodeBitMasks, the highest set bit of N:NOT(imms) selects the
  // repeated element size. A full element of ones is reserved for this form.
  const uint32_t width = std::bit_floor((n << 6) | (imms ^ 63u));
  const uint32_t register_width = word >> 31 ? 64 : 32;
  return width >= 2 && width <= register_width &&
         (imms & (width - 1)) != width - 1;
}

// For these instructions Rd is the only possible GPR result. Writing Wd
// replaces Xd. The trace does not depend on SP or NZCV.
bool IntegerResultInRd(uint32_t w) {
  if ((w & 0xFF800000) == 0x11000000 ||  // ADD Wd|WSP, Wn|WSP, #imm
      (w & 0xFF800000) == 0xB1000000 ||  // ADDS Xd, Xn|SP, #imm
      (w & 0x5F800000) == 0x51000000 ||  // SUB/SUBS (immediate), including CMP
      (w & 0xFFE08000) == 0x0AA00000 ||  // BIC Wd, Wn, Wm, ASR #0..31
      (w & 0xFFE00C00) == 0x1A800000 ||  // CSEL Wd, Wn, Wm, cond
      (w & 0xFFE08000) == 0x1B000000 ||  // MADD W (including MUL)
      (w & 0xFFFFFC00) == 0x93407C00 ||  // SXTW Xd, Wn
      (w & 0xFFE0FC00) == 0x53007C00) {  // LSR Wd, Wn, #0..31
    return true;
  }
  // LSL Xd, Xn, #1..63: UBFM X with immr == imms + 1.
  return (w & 0xFFC00000) == 0xD3400000 &&
         ((w >> 16) & 63) == ((w >> 10) & 63) + 1;
}

// These vector data operations write only Vd, even when d is the number
// of the tracked GPR. Fix the opcode and lane arrangement in each case.
bool VectorDataOpPreservesGpr(uint32_t word) {
  switch (word & 0xFFE0FC00) {
    case 0x6EA01C00:  // BIT Vd.16B, Vn.16B, Vm.16B
    case 0x6E601C00:  // BSL Vd.16B, Vn.16B, Vm.16B
    case 0x4EA06400:  // SMAX Vd.4S, Vn.4S, Vm.4S
    case 0x4EA06C00:  // SMIN Vd.4S, Vn.4S, Vm.4S
    case 0x6EA08400:  // SUB Vd.4S, Vn.4S, Vm.4S
    case 0x4EA09400:  // MLA Vd.4S, Vn.4S, Vm.4S
    case 0x4EA09C00:  // MUL Vd.4S, Vn.4S, Vm.4S
    case 0x2E608000:  // UMLAL Vd.4S, Vn.4H, Vm.4H
    case 0x6F200400:  // USHR Vd.4S, Vn.4S, #1..32
      return true;
  }
  switch (word & 0xFFFFFC00) {
    case 0x4EA0A800:  // CMLT Vd.4S, Vn.4S, #0
    case 0x6EA0B800:  // NEG Vd.4S, Vn.4S
      return true;
  }
  // The encoded shift field is 16..31: shift = 32 - field when narrowing,
  // or field - 16 when widening.
  switch (word & 0xFFF0FC00) {
    case 0x0F108C00:  // RSHRN Vd.4H, Vn.4S, #1..16
    case 0x4F108C00:  // RSHRN2 Vd.8H, Vn.4S, #1..16
    case 0x0F10A400:  // SSHLL Vd.4S, Vn.4H, #0..15
    case 0x4F10A400:  // SSHLL2 Vd.4S, Vn.8H, #0..15
      return true;
    default:
      return false;
  }
}

// Scalar FP instructions can also write Wd/Xd (moves and conversions). Only
// cross an instruction naming the traced register if the destination is known
// to be in the FP register file, or the instruction only sets flags.
bool ScalarFpPreservesGpr(uint32_t word, uint32_t reg) {
  if ((word & 0xFF800000) == 0x1F000000) return true;  // S/D fused multiply-add
  if ((word & 0x5F000000) != 0x1E000000) return false;
  if ((word & 31) != reg) return true;
  if ((word & 0x5F207C00) == 0x1E204000 ||  // unary FP -> FP
      (word & 0x5F203C00) == 0x1E202000) {  // FCMP
    return true;
  }
  const uint32_t op = word & 0xFFFFFC00;
  if (op == 0x1E270000 || op == 0x9E670000) return true;  // FMOV S<-W, D<-X
  if ((word & 0xFFA00000) != 0x1E200000) return false;
  // The S/D two-source arithmetic, conditional select and immediate forms.
  // The prefix excludes fixed-point conversions, whose scale overlaps the
  // opcode bits below.
  return ((word & 0xC00) == 0x800 && ((word >> 12) & 15) <= 8) ||
         (word & 0xC00) == 0xC00 || (word & 0x1FE0) == 0x1000;
}

}  // namespace

std::optional<Address> FlowGraph::LoadTarget(size_t offset, uint32_t load,
                                             bool* conflict) const {
  // Recover the raw byte ranges of the vertices after fall-through merging.
  // An omitted B .+4 creates a hole, but cannot write a register.
  std::vector<Address> pcs;
  std::vector<size_t> starts;
  Address pc = entry_point_address_;
  auto brk = raw_address_breaks_.begin();
  for (size_t off = 0; off < raw_bytes_.size(); off += 4, pc += 4) {
    if (brk != raw_address_breaks_.end() && brk->first == off) {
      pc = (brk++)->second;
    }
    if (starts.size() < GetBasicBlockCount()) {
      const Address next = GetAddress(starts.size());
      if (pc > next) return std::nullopt;
      if (pc == next) starts.push_back(off / 4);
    }
    pcs.push_back(pc);
  }
  if (starts.empty() || starts.front() != 0 ||
      starts.size() != GetBasicBlockCount())
    return std::nullopt;
  const size_t index = offset / 4;
  const Vertex block = std::upper_bound(starts.begin(), starts.end(), index) -
                       starts.begin() - 1;
  starts.push_back(pcs.size());
  // A block prefix, tracked register and displacement fully determine the
  // remaining search. The first visit may start partway through a loop.
  using TraceKey = std::tuple<Vertex, size_t, uint32_t, Address>;
  struct State {
    TraceKey key;
    std::vector<size_t> users;
    bool reaches_definition = false;
  };
  std::map<TraceKey, size_t> ids;
  std::vector<State> states;
  const auto intern = [&](TraceKey key) {
    const auto [it, inserted] = ids.emplace(key, states.size());
    if (inserted) states.push_back({key, {}});
    return it->second;
  };
  const Address displacement = ((load >> 10) & 4095) * LoadSiteScale(load);
  intern({block, index, (load >> 5) & 31, displacement});
  std::vector<size_t> resolved;
  std::optional<Address> result;
  int budget = 2048;
  for (size_t current = 0; current < states.size(); ++current) {
    auto [v, i, reg, add] = states[current].key;
    bool defined = false;
    while (i > starts[v]) {
      if (--budget < 0 || reg == 31) return std::nullopt;
      --i;
      const uint32_t w = WordAt(raw_bytes_, i * 4);
      const uint32_t rd = w & 31;
      if ((w & 0x1F000000) == 0x10000000) {  // ADR/ADRP
        if (rd != reg) continue;
        const uint32_t imm = (((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3);
        const int64_t disp = static_cast<int64_t>(imm ^ 0x100000) - 0x100000;
        const Address base =
            w >> 31 ? (pcs[i] & ~Address{4095}) + disp * 4096 : pcs[i] + disp;
        if (result && *result != base + add) {
          if (conflict != nullptr) *conflict = true;
          return std::nullopt;
        }
        result = base + add;
        defined = true;
        break;
      }
      if (IntegerResultInRd(w)) {
        if (rd == reg) return std::nullopt;
        continue;
      }
      if ((w & 0x3F800000) == 0x12800000 ||   // MOVN or MOVZ
          (w & 0x7F800000) == 0x72800000) {  // MOVK
        // A W destination replaces Xd; shifts of 32 or 48 require an Xd.
        if (rd == reg || (!(w >> 31) && (w & (1u << 22)))) return std::nullopt;
        continue;
      }
      if ((w & 0xFF800000) == 0x91000000) {  // ADD Xd, Xn, #imm
        if (rd == reg) {
          reg = (w >> 5) & 31;
          add += ((w >> 10) & 4095) << ((w & 0x400000) ? 12 : 0);
        }
        continue;
      }
      // Shifted-register ADD/SUB or CMP (SUBS with result discarded).
      if ((w & 0x3F200000) == 0x0B000000 ||
          (w & 0x7F20001F) == 0x6B00001F) {
        const uint32_t shift = (w >> 22) & 3;
        const uint32_t amount = (w >> 10) & 63;
        // Both Xd and Wd replace the tracked base. Other destinations leave
        // it intact, even when the base is one of the input registers.
        if (rd == reg || shift == 3 || (!(w >> 31) && amount >= 32))
          return std::nullopt;
        continue;
      }
      if ((w & 0x7F800000) == 0x12000000 ||   // AND (immediate)
          (w & 0x7F80001F) == 0x7200001F) {  // TST: ANDS to WZR/XZR
        if (rd == reg || !HasValidLogicalImmediate(w)) return std::nullopt;
        continue;
      }
      if ((w & 0xFFE0FFE0) == 0xAA0003E0) {  // MOV Xd, Xm
        if (rd == reg) reg = (w >> 16) & 31;
        continue;
      }
      // MOVI Vd.8B/16B, #imm8 writes only Vd, even when d == reg.
      if ((w & 0xBFF8FC00) == 0x0F00E400) continue;
      // Scalar ADDP Dd, Vn.2D writes Dd, not Xd.
      if ((w & 0xFFFFFC00) == 0x5EF1B800) continue;
      // ADDV Sd, Vn.4S sums four lanes into Sd and preserves all GPRs.
      if ((w & 0xFFFFFC00) == 0x4EB1B800) continue;
      // Vector ADD writes only Vd; bit 22 selects .4S or .2D.
      if ((w & 0xFFA0FC00) == 0x4EA08400) continue;
      if (VectorDataOpPreservesGpr(w)) continue;
      // UADDW/UADDW2 into Vd.2D: Q selects the low/high half of Vm.
      // Both forms write only Vd.
      if ((w & 0xBFE0FC00) == 0x2EA01000) continue;
      // Single-table TBL Vd.16B, {Vn.16B}, Vm.16B writes only Vd.
      if ((w & 0xFFE0FC00) == 0x4E000000) continue;
      // USHR Vd.16B, Vn.16B, #1..8 writes only Vd.
      if ((w & 0xFFF8FC00) == 0x6F080400) continue;
      // USHLL #0 widens eight bytes or four halfwords into Vd.
      if ((w & 0xFFFFFC00) == 0x2F08A400 ||
          (w & 0xFFFFFC00) == 0x2F10A400) continue;
      // MOV Vd.16B, Vn.16B is vector ORR with both sources set to Vn.
      if ((w & 0xFFE0FC00) == 0x4EA01C00 &&
          ((w >> 5) & 31) == ((w >> 16) & 31)) {
        continue;
      }
      // DUP Vd.4S, Wn reads Wn and writes only Vd.
      if ((w & 0xFFFFFC00) == 0x4E040C00) continue;
      // DUP Vd.4S, Vn.S[index] writes only Vd; bits 20:19 select the lane.
      if ((w & 0xFFE7FC00) == 0x4E040400) continue;
      // INS (general register) reads Wn/Xn and writes only the vector lane.
      // A set bit in imm5[3:0] selects a byte, halfword, word or doubleword.
      if ((w & 0xFFE0FC00) == 0x4E001C00 && (w & 0x000F0000) != 0) continue;
      // LDP Qt, Qt2, [Xn|SP, #offset] writes only the two SIMD registers.
      // Overlapping destinations are constrained unpredictable.
      if ((w & 0xFFC00000) == 0xAD400000 && rd != ((w >> 10) & 31)) continue;
      const uint32_t unscaled_opcode = w & 0xFFE00C00;
      if (unscaled_opcode == 0xBC400000 ||   // LDUR St
          unscaled_opcode == 0xFC400000 ||   // LDUR Dt
          unscaled_opcode == 0x3CC00000) {   // LDUR Qt
        continue;
      }
      const uint32_t pair_opcode = w & 0xFFC00000;
      if (pair_opcode == 0x2D000000 || pair_opcode == 0xAD000000) {
        continue;  // STP St, St2 or Qt, Qt2 with signed offset: no writeback.
      }
      // Pre-index LDR St and post-index STP Qt, Qt2 update only Xn|SP.
      if (unscaled_opcode == 0xBC400C00 || pair_opcode == 0xAC800000) {
        if (((w >> 5) & 31) == reg) return std::nullopt;
        continue;
      }
      // LDP Wt, Wt2: both destinations overwrite their X registers. The
      // post-index form also writes the base; reject unpredictable overlaps.
      if (pair_opcode == 0x29400000 || pair_opcode == 0x28C00000) {
        const uint32_t rt2 = (w >> 10) & 31;
        const uint32_t rn = (w >> 5) & 31;
        if (rd == rt2 || rd == reg || rt2 == reg) return std::nullopt;
        if (pair_opcode == 0x28C00000 &&
            (rn == reg || (rn != 31 && (rn == rd || rn == rt2)))) {
          return std::nullopt;
        }
        continue;
      }
      // Neither the unsigned-offset nor the register-offset encoding writes
      // its base back. GPR loads can still replace the tracked register.
      if (((w & 0x3B000000) == 0x39000000 || (w & 0x3B200C00) == 0x38200800) &&
          ((w & 0x04000000) || !(w & 0x00C00000) || rd != reg))
        continue;
      if (w == 0xD503201F || IsBranch(w) || (w & 0xFF000010) == 0x54000000 ||
          (w & 0x7C000000) == 0x34000000 || ScalarFpPreservesGpr(w, reg)) {
        continue;
      }
      return std::nullopt;
    }
    if (defined) {
      states[current].reaches_definition = true;
      resolved.push_back(current);
      continue;
    }
    auto [pred, end] = boost::in_edges(v, graph_);
    if (pred == end || GetAddress(v) == entry_point_address_)
      return std::nullopt;
    for (; pred != end; ++pred) {
      const auto previous = boost::source(*pred, graph_);
      const size_t id = intern({previous, starts[previous + 1], reg, add});
      states[id].users.push_back(current);
    }
  }
  // A repeated state alone proves nothing. Every state, including those
  // in cycles, must connect to a concrete definition. Conflicting targets
  // and undefined entries have already been rejected on the backward walk.
  for (size_t i = 0; i < resolved.size(); ++i) {
    for (size_t user : states[resolved[i]].users) {
      if (!states[user].reaches_definition) {
        states[user].reaches_definition = true;
        resolved.push_back(user);
      }
    }
  }
  if (resolved.size() != states.size()) return std::nullopt;
  return result;
}

namespace {

// The byte streams are compared in block address order. Require the match to
// cover those same blocks, including the entry and every typed edge (parallel
// edges count). The change flags alone only check counts and matched vertices.
bool CorrespondingOwners(const FlowGraph& left, const FlowGraph& right) {
  const FixedPoint* match = left.GetFixedPoint();
  if (!match || match != right.GetFixedPoint() || match->GetPrimary() != &left ||
      match->GetSecondary() != &right || match->GetFlags() != CHANGE_NONE ||
      left.GetStringReferences() != right.GetStringReferences()) {
    return false;
  }
  const size_t blocks = left.GetBasicBlockCount();
  if (!blocks || blocks != right.GetBasicBlockCount() ||
      match->GetBasicBlockFixedPoints().size() != blocks) {
    return false;
  }
  constexpr int kEdgeTypes = FlowGraph::EDGE_UNCONDITIONAL |
                             FlowGraph::EDGE_TRUE | FlowGraph::EDGE_FALSE |
                             FlowGraph::EDGE_SWITCH;
  const auto successors = [&](const FlowGraph& owner, FlowGraph::Vertex v) {
    std::vector<std::pair<FlowGraph::Vertex, int>> result;
    const auto& graph = owner.GetGraph();
    for (auto [edge, end] = boost::out_edges(v, graph); edge != end; ++edge) {
      result.emplace_back(boost::target(*edge, graph),
                          owner.GetFlags(*edge) & kEdgeTypes);
    }
    std::sort(result.begin(), result.end());
    return result;
  };
  for (const auto& block : match->GetBasicBlockFixedPoints()) {
    const auto v = block.GetPrimaryVertex();
    if (v != block.GetSecondaryVertex() ||
        (left.GetAddress(v) == left.GetEntryPointAddress()) !=
            (right.GetAddress(v) == right.GetEntryPointAddress()) ||
        successors(left, v) != successors(right, v)) {
      return false;
    }
  }
  return true;
}

}  // namespace

Address FlowGraph::RawAddress(size_t offset) const {
  auto next = std::upper_bound(
      raw_address_breaks_.begin(), raw_address_breaks_.end(), offset,
      [](size_t off, const auto& brk) { return off < brk.first; });
  if (next == raw_address_breaks_.begin()) return entry_point_address_ + offset;
  const auto& [start, address] = *std::prev(next);
  return address + (offset - start);
}

bool FlowGraph::IsTransparentOutlinedLeaf() const {
  // An unmatched leaf can stand for the same instructions in the caller
  // without a match to vouch for its strings, calls or jumps. Limit this to
  // register operations whose complete encodings survive normalization.
  if (GetFixedPoint() || GetStringReferences() != 1 ||
      GetBasicBlockCount() != 1 || boost::num_edges(graph_) != 0 ||
      !call_targets_.empty() || !branch_targets_.empty() ||
      LastWord(raw_bytes_) != kReturn) {
    return false;
  }
  for (size_t i = 0; i + 4 < raw_bytes_.size(); i += 4) {
    const uint32_t w = WordAt(raw_bytes_, i);
    if ((w & 0x1F000000) != 0x0A000000 &&  // logical (shifted register)
        (w & 0x1F200000) != 0x0B000000) {   // ADD/SUB (shifted register)
      return false;
    }
    // Inlining can remove copies of the link register around a call; a
    // calculation on the return address itself is sensitive to outlining.
    if ((w & 31) == 30 || ((w >> 5) & 31) == 30 || ((w >> 16) & 31) == 30) {
      return false;
    }
  }
  return true;
}

bool FlowGraph::CorrespondingJumpThunks(const Expansion& left,
                                       const Expansion& right) {
  Address target1 = left.site->target;
  Address target2 = right.site->target;
  for (int hops = 0; target1 != left.callee->entry_point_address_ ||
                     target2 != right.callee->entry_point_address_; ++hops) {
    const auto* a = FindThunkDestination(*left.caller->call_graph_, target1);
    const auto* b = FindThunkDestination(*right.caller->call_graph_, target2);
    if (!a || !b || a == left.callee || b == right.callee ||
        hops == kMaxJumpThunkHops || !a->has_jump_thunk_layout_ ||
        !b->has_jump_thunk_layout_ || !CorrespondingOwners(*a, *b) ||
        boost::num_edges(a->graph_) != 0 || a->GetStringReferences() != 1 ||
        a->call_targets_.size() != b->call_targets_.size()) {
      return false;
    }
    const auto one = a->DecodeJumpThunk();
    const auto two = b->DecodeJumpThunk();
    if (!one || !two || one->reg == 31 || one->reg != two->reg) return false;
    // Some exporters annotate BR as a tail call. If present, that reference
    // must corroborate the destination decoded independently on each side.
    if (!a->call_targets_.empty() &&
        (a->call_targets_.size() != 1 ||
         a->call_targets_.front() != one->destination ||
         b->call_targets_.front() != two->destination)) {
      return false;
    }
    target1 = one->destination;
    target2 = two->destination;
  }
  // ThroughJumpThunks can stop at a cycle, an unknown target or its hop
  // limit. A remaining thunk is not a verified terminal owner.
  return !left.callee->DecodeJumpThunk() && !right.callee->DecodeJumpThunk();
}

bool FlowGraph::CorrespondingExpansions(const std::vector<Expansion>& left,
                                        const std::vector<Expansion>& right) {
  if (left.size() != right.size()) return false;
  std::set<const FlowGraph*> checked;
  std::map<const FlowGraph*, std::map<Address, Address>> matched_sites;
  for (size_t i = 0; i < left.size(); ++i) {
    const auto& a = left[i];
    const auto& b = right[i];
    const FixedPoint* caller = a.caller->GetFixedPoint();
    const FixedPoint* callee = a.callee->GetFixedPoint();
    if (a.depth != b.depth || a.site->call != b.site->call ||
        !caller || caller->GetSecondary() != b.caller ||
        !callee || callee->GetSecondary() != b.callee ||
        (checked.insert(a.callee).second &&
         !CorrespondingOwners(*a.callee, *b.callee))) {
      return false;
    }
    // Check the actual instruction correspondence as well as traversal
    // order: calling the same helper earlier or later is not evidence.
    auto [sites, first] = matched_sites.try_emplace(a.caller);
    if (first) {
      for (const auto& block : caller->GetBasicBlockFixedPoints()) {
        // A partial LCS can align a call moved past an unmatched instruction.
        // Index only blocks whose full sequence of retained instructions maps.
        const auto& instructions = block.GetInstructionMatches();
        const int count = static_cast<int>(instructions.size());
        if (count != a.caller->GetInstructionCount(block.GetPrimaryVertex()) ||
            count != b.caller->GetInstructionCount(block.GetSecondaryVertex())) {
          continue;
        }
        for (const auto& [one, two] : instructions) {
          auto [it, inserted] =
              sites->second.emplace(one->GetAddress(), two->GetAddress());
          if (!inserted && it->second != two->GetAddress()) return false;
        }
      }
    }
    const auto paired = sites->second.find(a.caller->RawAddress(a.site->offset));
    if (paired == sites->second.end() ||
        paired->second != b.caller->RawAddress(b.site->offset) ||
        !CorrespondingJumpThunks(a, b)) {
      return false;
    }
  }
  return true;
}

std::vector<FlowGraph::LoadSite> FlowGraph::GetDifferingLoadSites(
    const FlowGraph& other, bool include_untraced) const {
  if (!position_independent_ || !other.position_independent_ ||
      GetStringReferences() != other.GetStringReferences())
    return {};
  ExpansionTrace traces[2];
  const std::string left = GetInlinedBytes(&traces[0]);
  const std::string right = other.GetInlinedBytes(&traces[1]);
  if (!inlined_complete_ || !other.inlined_complete_ ||
      traces[0].unexpanded_thunk || traces[1].unexpanded_thunk ||
      left.size() != right.size())
    return {};
  std::set<std::pair<uint32_t, uint32_t>> differences;
  for (size_t i = 0; i < left.size(); i += 4) {
    const uint32_t a = WordAt(left, i), b = WordAt(right, i);
    if (a == b) continue;
    // Require the same unsigned-offset load or store, or the same ADD of an
    // immediate. Excluding SP also excludes words manufactured by stack
    // rebasing and by page/literal folding.
    if (LoadSiteScale(a) == 0 || ((a >> 5) & 31) == 31 ||
        ((a ^ b) & ~0x003FFC00))
      return {};
    differences.emplace(a, b);
  }
  if (differences.empty() || !CorrespondingOwners(*this, other)) return {};

  std::set<const FlowGraph*> owners[2] = {{this}, {&other}};
  for (int side = 0; side < 2; ++side) {
    for (const auto& expansion : traces[side].expansions) {
      owners[side].insert(expansion.callee);
    }
    std::erase_if(traces[side].expansions, [](const Expansion& e) {
      return e.site->call && e.site->target == e.callee->GetEntryPointAddress() &&
             e.callee->IsTransparentOutlinedLeaf();
    });
    for (const FlowGraph* owner : owners[side]) {
      if (!owner->has_complete_instruction_bytes_) return {};
    }
  }
  if (!CorrespondingExpansions(traces[0].expansions, traces[1].expansions)) {
    return {};
  }
  std::vector<LoadSite> result;
  uint32_t index = 0;
  for (const auto& [a, b] : differences) {
    for (int side = 0; side < 2; ++side) {
      const uint32_t wanted = side == 0 ? a : b;
      const size_t before = result.size();
      // Each raw occurrence in an expanded owner is a possible source.
      // Equality requires independent evidence for every occurrence.
      for (const FlowGraph* owner : owners[side]) {
        Address ea = owner->entry_point_address_;
        auto next = owner->raw_address_breaks_.begin();
        for (size_t off = 0; off < owner->raw_bytes_.size();
             off += 4, ea += 4) {
          if (next != owner->raw_address_breaks_.end() && next->first == off) {
            ea = (next++)->second;
          }
          if (WordAt(owner->raw_bytes_, off) == wanted) {
            bool conflict = false;
            const auto target = owner->LoadTarget(off, wanted, &conflict);
            if (!target && (conflict || !include_untraced)) return {};
            result.push_back({side + 1, index, ea, wanted, target.value_or(0)});
          }
        }
      }
      if (result.size() == before) return {};
    }
    ++index;
  }
  return result;
}

uint64_t FlowGraph::GetHashWithInlinedCallees() const {
  if (!position_independent_ || raw_bytes_.empty() ||
      raw_bytes_.size() % 4 != 0) {
    return byte_hash_;
  }
  if (!inlined_hash_valid_) {
    inlined_hash_ = GetStableHash(GetInlinedBytes());
    inlined_hash_valid_ = true;
  }
  return inlined_hash_;
}

std::vector<FlowGraph::FunctionReference> FlowGraph::GetFunctionReferences()
    const {
  // How often each function is called by what the disassembler found, is
  // branched to, and is called or branched to by a single instruction that
  // AppendInlined() replaces.
  struct Counts {
    int calls = 0;
    int branches = 0;
    int replaced_calls = 0;
    int replaced_branches = 0;
  };
  std::map<Address, Counts> counts;
  for (const Address target : call_targets_) {
    ++counts[target].calls;
  }
  for (const Address target : branch_targets_) {
    ++counts[target].branches;
  }
  for (const Transfer& transfer : transfers_) {
    Counts& count = counts[transfer.target];
    ++(transfer.call ? count.replaced_calls : count.replaced_branches);
  }
  std::vector<FunctionReference> references;
  references.reserve(counts.size());
  for (const auto& [target, count] : counts) {
    if (target == entry_point_address_) {
      continue;
    }
    // A branch out of a function may have been exported as a call of where
    // it goes. Anything beyond the instructions that are replaced is a
    // reference that stays one.
    references.push_back(
        {target, position_independent_ &&
                     count.replaced_calls + count.replaced_branches > 0 &&
                     count.branches == count.replaced_branches &&
                     count.calls <= count.replaced_calls + count.branches});
  }
  return references;
}

bool FlowGraph::HasAllSmallCalleesInPlace() const {
  if (!position_independent_) {
    return false;
  }
  if (transfers_.empty()) {
    return true;
  }
  GetHashWithInlinedCallees();
  return inlined_complete_;
}

std::vector<uint32_t> FlowGraph::GetInlinedWords() const {
  std::vector<uint32_t> words;
  if (!position_independent_ || raw_bytes_.empty() ||
      raw_bytes_.size() % 4 != 0) {
    return words;
  }
  const std::string bytes = GetInlinedBytes();
  words.reserve(bytes.size() / 4);
  for (size_t i = 0; i + 4 <= bytes.size(); i += 4) {
    words.push_back(WordAt(bytes, i));
  }
  std::sort(words.begin(), words.end());
  return words;
}

uint64_t FlowGraph::GetHashWithMatchedCallees() const {
  uint64_t hash = byte_hash_;
  for (const auto* targets : {&call_targets_, &branch_targets_}) {
    hash = CombineStableHash(hash, targets->size());
    for (const Address target : *targets) {
      const CallGraph::Vertex vertex = call_graph_->GetVertex(target);
      uint64_t callee = 0;
      if (vertex == CallGraph::kInvalidVertex) {
        callee = 1;
      } else if (call_graph_->HasRealName(vertex)) {
        callee = GetStableHash(call_graph_->GetName(vertex));
      } else if (const FlowGraph* flow_graph =
                     call_graph_->GetFlowGraph(vertex);
                 flow_graph) {
        // A match is known to both sides by the address of its primary
        // function.
        const FixedPoint* fixed_point = flow_graph->GetFixedPoint();
        callee = fixed_point
                     ? CombineStableHash(
                           2, fixed_point->GetPrimary()->GetEntryPointAddress())
                     : flow_graph->GetHash();
      }
      hash = CombineStableHash(hash, callee);
    }
  }
  return hash;
}

uint64_t FlowGraph::GetHashWithCallees(int depth) const {
  if (depth <= 0) {
    return byte_hash_;
  }
  const uint8_t valid_bit = 1 << (depth - 1);
  if (callee_hashes_valid_ & valid_bit) {
    return callee_hashes_[depth - 1];
  }
  uint64_t hash = byte_hash_;
  for (const auto* targets : {&call_targets_, &branch_targets_}) {
    // Keeps the calls apart from the branches.
    hash = CombineStableHash(hash, targets->size());
    for (const Address target : *targets) {
      const CallGraph::Vertex vertex = call_graph_->GetVertex(target);
      uint64_t callee = 0;
      if (vertex == CallGraph::kInvalidVertex) {
        callee = 1;
      } else if (call_graph_->HasRealName(vertex)) {
        callee = GetStableHash(call_graph_->GetName(vertex));
      } else if (const FlowGraph* flow_graph =
                     call_graph_->GetFlowGraph(vertex);
                 flow_graph) {
        callee = flow_graph->GetHashWithCallees(depth - 1);
      }
      hash = CombineStableHash(hash, callee);
    }
  }
  callee_hashes_[depth - 1] = hash;
  callee_hashes_valid_ |= valid_bit;
  return hash;
}

bool FlowGraph::IsTrivial() const { return GetMdIndex() == 0; }

uint32_t FlowGraph::GetStringReferences() const { return string_references_; }

}  // namespace security::bindiff
