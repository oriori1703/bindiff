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

#ifndef FLOW_GRAPH_H_
#define FLOW_GRAPH_H_

#include <array>
#include <boost/graph/compressed_sparse_row_graph.hpp>  // NOLINT
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "third_party/absl/status/status.h"
#include "third_party/absl/status/statusor.h"
#include "third_party/zynamics/bindiff/call_graph.h"
#include "third_party/zynamics/bindiff/graph_util.h"
#include "third_party/zynamics/bindiff/instruction.h"
#include "third_party/zynamics/binexport/binexport2.pb.h"
#include "third_party/zynamics/binexport/util/types.h"

namespace security::bindiff {

class FixedPoint;
class BasicBlockFixedPoint;

class FlowGraph {
 public:
  struct VertexInfo {
    uint64_t prime_ = 0;  // Prime signature
    uint32_t flags_ = 0;
    uint32_t string_hash_ = 0;       // String reference hash
    uint32_t basic_block_hash_ = 0;  // Basic block binary hash
    uint32_t instruction_start_ =
        std::numeric_limits<uint32_t>::max();  // Start index of instructions in
                                               // instruction vector
    uint32_t call_target_start_ =
        std::numeric_limits<uint32_t>::max();  // Start index of call targets in
                                               // call target vector
    BasicBlockFixedPoint* fixed_point_ = nullptr;  // Basic block match (if any)
    uint16_t bfs_top_down_ = 0;                    // BFS level top down
    uint16_t bfs_bottom_up_ = 0;                   // BFS level bottom up
  };

  struct EdgeInfo {
    double md_index_top_down_ = 0;
    double md_index_bottom_up_ = 0;
    uint8_t flags_ = 0;  // Unconditional, true, false, switch
  };

  using Graph = boost::compressed_sparse_row_graph<
      boost::bidirectionalS,
      VertexInfo,          // Vertex properties
      EdgeInfo,            // Edge properties
      boost::no_property,  // Graph properties
      uint32_t,            // Index type for vertices (see b/35456354)
      uint32_t             // Index type for edges
      >;

  using Vertex = boost::graph_traits<Graph>::vertex_descriptor;
  using VertexIterator = boost::graph_traits<Graph>::vertex_iterator;
  using Edge = boost::graph_traits<Graph>::edge_descriptor;
  using EdgeIterator = boost::graph_traits<Graph>::edge_iterator;
  using OutEdgeIterator = boost::graph_traits<Graph>::out_edge_iterator;
  using InEdgeIterator = boost::graph_traits<Graph>::in_edge_iterator;
  // Basic block level, inner basic block level
  using Level = std::pair<uint16_t, uint16_t>;
  using CallTargets = std::vector<Address>;

  enum {
    EDGE_UNCONDITIONAL = 1 << 0,
    EDGE_TRUE = 1 << 1,
    EDGE_FALSE = 1 << 2,
    EDGE_SWITCH = 1 << 3,
    EDGE_DOMINATED = 1 << 4,
    VERTEX_LOOPENTRY = 1 << 31
    // The lower bits are used to indicate matching steps.
  };

  static absl::StatusOr<std::unique_ptr<FlowGraph>> Create(
      CallGraph& call_graph, Address entry_point);

  // Reads and initializes flow graph from given proto message. The instruction
  // cache should be shared between flow graphs and stores mnemonic strings and
  // operand trees.
  static absl::StatusOr<std::unique_ptr<FlowGraph>> FromProto(
      const BinExport2& proto, const BinExport2::FlowGraph& proto_flow_graph,
      CallGraph& call_graph, Instruction::Cache& instruction_cache);

  FlowGraph() = default;

  FlowGraph(const FlowGraph&) = delete;
  FlowGraph& operator=(const FlowGraph&) = delete;

  FlowGraph(FlowGraph&&) = delete;
  FlowGraph& operator=(FlowGraph&&) = delete;

  virtual ~FlowGraph();

  // O(logn) binary search for the vertex (==basic block) starting at "address".
  Vertex GetVertex(Address address) const;

  // O(1) return cached MD index calculated from top down or bottom up BFS.
  double GetMdIndex() const { return md_index_; }
  double GetMdIndexInverted() const { return md_index_inverted_; }
  void SetMdIndex(double index);
  void SetMdIndexInverted(double index);

  // Return MD index for a given vertex. Inverted MD index uses the bottom up
  // breadth first node level for calculating MD indices. This method is quite
  // expensive: it iterates its in and out edges and calculates and sums the
  // edge MD indices.
  double GetMdIndex(Vertex vertex) const;
  double GetMdIndexInverted(Vertex vertex) const;

  // O(1) return cached MD index for the edge.
  double GetMdIndex(const Edge& edge) const;
  double GetMdIndexInverted(const Edge& edge) const;

  // O(|V| + |E|) two breadth first searches over the graph. Stores resulting
  // BFS indices in vertices.
  void CalculateTopology();

  // Access boost graph implementation.
  Graph& GetGraph();
  const Graph& GetGraph() const;
  size_t GetBasicBlockCount() const;

  // Returns the number of loops in the graph. A loop is defined as a back edge
  // by Lengauer Tarjan (http://goo.gl/GEIMB).
  uint16_t GetLoopCount() const;

  // The function's entry point address.
  // This actually showed up in profiles as a significant (16.9%) chunk.
  Address GetEntryPointAddress() const { return entry_point_address_; }

  // Calculates the "level" for every call in the flow graph. Level is defined
  // as the shortest path from function entry point to the call. Multiple calls
  // within the same basic block are ordered by code flow through the block.
  void CalculateCallLevels();

  // Return the level for the call at "address".
  // This is logarithmic in the number of calls in the function plus linear in
  // the number of calls at the same level.
  Level GetLevelForCallAddress(Address address) const;

  // O(1) return the function matched to us if any. nullptr for no match.
  FixedPoint* GetFixedPoint() const { return fixed_point_; }
  void SetFixedPoint(FixedPoint* fixed_point);

  // Returns the basic block matched to the one at vertex. nullptr for none.
  BasicBlockFixedPoint* GetFixedPoint(Vertex vertex) const;
  void SetFixedPoint(Vertex vertex, BasicBlockFixedPoint* fixed_point);

  // O(1) get address for basic block.
  Address GetAddress(Vertex vertex) const;

  // Return BFS index for vertex. The inverted BFS iteration starts at a virtual
  // node that connects all basic blocks without any out edges. The regular, top
  // down iteration simply starts at the uniquely defined function entry point
  // basic block.
  size_t GetTopologyLevel(Vertex vertex) const;
  size_t GetTopologyLevelInverted(Vertex vertex) const;

  // Return associated call graph.
  CallGraph* GetCallGraph() const;
  void SetCallGraph(CallGraph* graph);
  CallGraph::Vertex GetCallGraphVertex() const;

  // Return all call targets for this basic block, in order of appearance.
  std::pair<CallTargets::const_iterator, CallTargets::const_iterator>
  GetCallTargets(Vertex vertex) const;
  int GetCallCount(Vertex vertex) const;

  std::pair<Instructions::const_iterator, Instructions::const_iterator>
  GetInstructions(Vertex vertex) const;
  int GetInstructionCount(Vertex vertex) const;
  int GetInstructionCount() const;

  // Reset all fixed point information, i.e. remove function match and all
  // fixed point matches.
  void ResetMatches();

  // Am I a IsLibrary function? O(logn), accesses call graph.
  bool IsLibrary() const;

  // O(1) is this vertex a loop entry point? This is defined as being the
  // target of a back edge in Lengauer Tarjan.
  bool IsLoopEntry(Vertex vertex) const;

  // O(1) a graph is considered trivial if it consists of a single basic block.
  bool IsTrivial() const;

  // O(1) edge source == edge target?
  bool IsCircular(const Edge& edge) const;

  bool HasRealName() const;

  // Return the flags for a basic block or edge. See enum declaration above.
  uint32_t GetFlags(Vertex vertex) const;
  void SetFlags(Vertex vertex, uint32_t flags);
  uint8_t GetFlags(const Edge& edge) const;
  void SetFlags(const Edge& edge, uint8_t flags);

  // Get the string reference hash for a vertex or the whole function: what
  // the strings add up to that its instructions refer to, each string counted
  // once. For the function, 1 if it refers to no strings.
  uint32_t GetStringReferences(Vertex vertex) const;
  uint32_t GetStringReferences() const;

  // Return the instruction prime product for a basic block or the whole
  // function the prime is defined in binexport.proto.
  uint64_t GetPrime(Vertex vertex) const;
  uint64_t GetPrime() const;

  // Return the hash of the instruction bytes of a basic block or of the whole
  // function. Where the architecture allows it the bytes are made position
  // independent first, see PositionIndependentEncoder.
  uint32_t GetHash(Vertex vertex) const;
  uint64_t GetHash() const;

  // True if GetHash() does not depend on where the function was placed.
  bool HasPositionIndependentHash() const { return position_independent_; }

  // Like GetHash(), but also covers which functions this one calls or branches
  // to, down to kCalleeHashDepth levels. A callee with a real name counts as
  // its name, any other callee as its own hash.
  static constexpr int kCalleeHashDepth = 3;
  uint64_t GetHashWithCallees() const {
    return GetHashWithCallees(kCalleeHashDepth);
  }

  // Like GetHash(), but with every small callee that is a single run of
  // instructions put in the place of the call to it, and likewise for those
  // callees. An outliner moves such runs of instructions into functions of
  // their own, and picks them anew for every build, so the same function
  // calls other fragments from one build to the next, or has the instructions
  // in place. With the fragments back in place it is the same bytes again.
  // Only available with a position independent hash, GetHash() otherwise.
  uint64_t GetHashWithInlinedCallees() const;

  // Whether a call to this function can be replaced by its instructions, as
  // GetHashWithInlinedCallees() does: a single run of a few instructions.
  bool IsInlineCandidate() const;

  // Another function that this one calls or branches to.
  struct FunctionReference {
    Address target;
    // Whether GetHashWithInlinedCallees() has the instructions of the target
    // in the place of every call and branch to it, given that the target is
    // small enough and that HasAllSmallCalleesInPlace(). It never does for a
    // conditional branch.
    bool in_place;
  };
  std::vector<FunctionReference> GetFunctionReferences() const;

  // False if GetHashWithInlinedCallees() left a small callee where it is
  // because there were too many of them.
  bool HasAllSmallCalleesInPlace() const;

  // What a single instruction of this function calls or jumps to outside of
  // it, in the order of those instructions: where in the function's bytes
  // the instruction is, and the function it ends up in, null if that is none
  // of the binary. Only available with a position independent hash.
  struct TransferTarget {
    uint32_t offset;
    const FlowGraph* target;
  };
  std::vector<TransferTarget> GetTransferTargets() const;

  // The words of the bytes that GetHashWithInlinedCallees() is the hash of,
  // sorted, for telling how much two functions have in common. Empty without
  // a position independent hash.
  std::vector<uint32_t> GetInlinedWords() const;

  // Possible source sites when all residuals in the complete normalized
  // streams are unsigned load displacements or the immediates of ADDs that
  // form an address. Not a verdict of equality.
  struct LoadSite {
    int side;
    uint32_t difference;
    Address address;
    uint32_t word;
    Address target;
  };
  // With `include_untraced`, a load whose base this graph cannot follow to
  // its definition is listed with target zero: the base may be set in another
  // function, or behind a call. Two definitions that disagree list nothing.
  std::vector<LoadSite> GetDifferingLoadSites(
      const FlowGraph& other, bool include_untraced = false) const;

  // Like GetHash(), but also covers the callees as far as they are known at
  // this point of the matching: by its name if a callee has a real one, by the
  // function it has been matched with if it has been matched, and by its own
  // hash otherwise. The value is the same for a function and its counterpart
  // in the other binary only while both see the same matches.
  uint64_t GetHashWithMatchedCallees() const;

  // O(1) The function accesses a call graph vertex in order to retrieve the
  // name.
  const std::string& GetName() const;
  const std::string& GetDemangledName() const;
  // Returns the demangled name if available, raw name otherwise.
  const std::string& GetGoodName() const;
  // What the function is matched by if it has a real name, see
  // CallGraph::GetNameKey().
  uint64_t GetNameKey() const;

 protected:
  using AddressToLevelMap = std::vector<std::pair<Address, Level>>;

  friend class FlowGraphPeer;

  void Init();
  void MarkLoops();
  uint64_t GetHashWithCallees(int depth) const;
  Address RawAddress(size_t offset) const;
  bool IsTransparentOutlinedLeaf() const;
  // `conflict` is set when two definitions reach the load with different
  // targets, which is evidence against any single target.
  std::optional<Address> LoadTarget(size_t offset, uint32_t word,
                                    bool* conflict = nullptr) const;

  // Where a basic block starts in a sequence of instruction bytes, and which
  // registers hold a page address there.
  struct BlockStart {
    uint32_t offset;
    uint32_t page_registers;
  };

  // A direct call or unconditional branch to another function.
  struct Transfer {
    uint32_t offset;  // Of the instruction in raw_bytes_
    bool call;
    Address target;
  };
  // The actual call/branch replaced, before any adjustments to the stream.
  struct Expansion {
    const FlowGraph* caller;
    const FlowGraph* callee;
    const Transfer* site;
    int depth;
  };
  struct ExpansionTrace {
    std::vector<Expansion> expansions;
    bool unexpanded_thunk = false;
  };
  std::string GetInlinedBytes(ExpansionTrace* trace = nullptr) const;
  static bool CorrespondingJumpThunks(const Expansion& left,
                                     const Expansion& right);
  static bool CorrespondingExpansions(const std::vector<Expansion>& left,
                                      const std::vector<Expansion>& right);
  // How many more bytes may be added by putting callees in place, and
  // whether one was left where it is because that or the depth ran out.
  struct InlineBudget {
    size_t bytes;
    bool exceeded = false;
  };
  struct JumpThunk {
    Address destination;
    uint32_t reg;
  };
  std::optional<JumpThunk> DecodeJumpThunk() const;
  // The function a call of this one ends up in: this function, unless it is
  // nothing but a jump to a fixed address, as the linker puts between a
  // branch and a target that is out of its reach (ADRP, ADD, BR).
  const FlowGraph* ThroughJumpThunks() const;
  // Appends the instruction bytes with small callees put in place. With
  // `as_callee` what ends the function is left out or adjusted, so that the
  // result can stand in for a call to this function. `block_starts`, if
  // given, receives where in `out` the basic blocks of this function start.
  void AppendInlined(int depth, bool as_callee, InlineBudget* budget,
                     std::string* out, std::vector<BlockStart>* block_starts,
                     ExpansionTrace* trace = nullptr) const;

  Graph graph_;
  AddressToLevelMap level_for_call_;
  CallGraph* call_graph_ = nullptr;
  CallGraph::Vertex call_graph_vertex_;
  double md_index_ = 0.0;
  double md_index_inverted_ = 0.0;
  Address entry_point_address_ = 0;
  FixedPoint* fixed_point_ = nullptr;
  uint64_t prime_ = 0;
  uint64_t byte_hash_ = 1;
  uint32_t string_references_ = 1;
  bool position_independent_ = false;
  // True only for imported AArch64 code with whole words for every instruction.
  bool has_complete_instruction_bytes_ = false;
  // The original block covers exactly three consecutive words, and any
  // exported call target belongs to its final instruction (possibly a BR).
  bool has_jump_thunk_layout_ = false;
  // Memoized GetHashWithCallees() per depth, valid if the bit is set.
  mutable std::array<uint64_t, kCalleeHashDepth> callee_hashes_ = {};
  mutable uint8_t callee_hashes_valid_ = 0;
  Instructions instructions_;
  CallTargets call_targets_;
  // Other functions this one branches to without calling them.
  CallTargets branch_targets_;
  // The bytes of all instructions as they are in the binary, kept for
  // GetHashWithInlinedCallees() where the hash is position independent, and
  // where they call or leave for another function.
  std::string raw_bytes_;
  // Contiguous bytes need only the entry address. Record breaks at chunks
  // and omitted jumps to recover original instruction addresses on demand.
  std::vector<std::pair<size_t, Address>> raw_address_breaks_;
  // For functions of several basic blocks, where in raw_bytes_ each basic
  // block starts and which registers hold a page address there.
  std::vector<BlockStart> block_starts_;
  std::vector<Transfer> transfers_;
  mutable uint64_t inlined_hash_ = 0;
  mutable bool inlined_hash_valid_ = false;
  // Whether inlined_hash_ covers every small callee, see InlineBudget.
  mutable bool inlined_complete_ = false;
  uint16_t num_loops_ = 0;
};

struct SortByAddress {
  bool operator()(const FlowGraph* one, const FlowGraph* two) const {
    return one->GetEntryPointAddress() < two->GetEntryPointAddress();
  }
};

using FlowGraphs = std::set<FlowGraph*, SortByAddress>;

}  // namespace security::bindiff

#endif  // FLOW_GRAPH_H_
