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

#ifndef POSITION_INDEPENDENT_H_
#define POSITION_INDEPENDENT_H_

#include <cstdint>
#include <optional>
#include <array>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "third_party/absl/container/flat_hash_map.h"
#include "third_party/absl/strings/string_view.h"
#include "third_party/zynamics/binexport/util/types.h"

namespace security::bindiff {

// What a call of a small function does to the registers that hold a page
// address: `keeps` are the registers it leaves alone, `loads` those it leaves
// holding a page. Compiled code keeps to the calling convention, but an
// outliner moves any run of instructions into a function, one that sets a
// register its caller goes on to use for example.
struct PageRegisterEffect {
  uint32_t keeps = 0;
  uint32_t loads = 0;
  // Whether it returns with the stack pointer where it was and has stored
  // nothing at or above it.
  bool leaves_stack_alone = false;
  // Whether one of the registers it keeps ends up with what another register
  // held: an outlined MOV that puts a page back into the register it was
  // moved out of, for example. `sources` then has for each register it keeps
  // the register whose value that is.
  bool copies = false;
  std::array<uint8_t, 32> sources = {};
};
using PageRegisterEffects = absl::flat_hash_map<Address, PageRegisterEffect>;

// What the strings add up to that an instruction refers to, by the index of
// the instruction in the export. Instructions that refer to none are absent.
using StringReferenceHashes = absl::flat_hash_map<int32_t, uint32_t>;

// Rewrites the bytes of a function's instructions so that they no longer
// depend on where the function or the code and data it refers to were placed.
// Unchanged code then has the same bytes in two builds of a binary, which raw
// bytes almost never have: inserting a single instruction anywhere moves the
// distance encoded in every later call.
//
// Only AArch64 is rewritten. Other architectures pass through unchanged.
//
// On AArch64 the linker also picks between several encodings of one address
// computation by how far away the address ends up: ADRP and ADD become ADR
// and NOP, an ADRP whose page is already in a register becomes a NOP, and an
// ADRP and LDR become a NOP and a literal load. The rewritten bytes are the
// same for all of them, and Encoded::kind says how to treat the instruction
// when comparing mnemonics.
class PositionIndependentEncoder {
 public:
  enum class Kind {
    kOther,
    // Present in one encoding of an address computation and absent in
    // another: an ADRP or a NOP. Leave it out of a comparison.
    kElided,
    // Yields an address: an ADR, or the ADD that completes an ADRP, alone or
    // merged with it. All of these compare equal.
    kAddress,
  };

  struct Encoded {
    // The target, if the instruction branches directly to another address
    // without being a call.
    std::optional<Address> branch_target;
    // Whether that branch is unconditional.
    bool unconditional = false;
    // The target, if the instruction calls an address directly.
    std::optional<Address> call_target;
    Kind kind = Kind::kOther;
  };

  // `architecture_name` is the architecture from the BinExport meta
  // information, such as "ARM-64".
  explicit PositionIndependentEncoder(absl::string_view architecture_name);

  // True if Append() removes position dependent fields for this architecture.
  bool position_independent() const { return aarch64_; }

  // Starts a new function.
  void Reset() { set_page_registers(0); }

  // The registers that hold a page address, bit n for Xn. The encoder follows
  // them from one instruction to the next in the order it is given them. Where
  // control arrives from elsewhere, at the start of a basic block, the caller
  // sets what holds there, see PageRegistersOnEntry() in flow_graph.cc.
  uint32_t page_registers() const { return page_registers_; }
  void set_page_registers(uint32_t registers) {
    page_registers_ = registers;
    std::iota(page_register_sources_.begin(), page_register_sources_.end(),
              uint8_t{0});
    stack_slots_.clear();
    stack_pointer_ = 0;
    stack_known_ = true;
    stored_above_stack_ = false;
    frame_known_ = false;
    stack_anywhere_ = false;
    address_register_ = kNoRegister;
    unused_address_register_ = kNoRegister;
  }

  // Ends the registers that do not survive a call of a function that keeps
  // to the calling convention.
  void EndCallerSavedRegisters();

  // Whether, since the last set_page_registers(), the stack pointer is back
  // where it was and nothing was stored at or above it.
  bool stack_unchanged() const {
    return stack_known_ && stack_pointer_ == 0 && !stored_above_stack_;
  }

  // For a register that holds a page since the last set_page_registers()
  // without having been loaded with one: the register whose value it had
  // then. That is the register itself unless a MOV copied another one to it.
  using Sources = std::array<uint8_t, 32>;
  const Sources& page_register_sources() const {
    return page_register_sources_;
  }

  // What calls of the functions at the given addresses do to those registers.
  // A call of any other function ends the registers that a function may
  // change by the calling convention. `effects` has to outlive the encoder.
  void set_call_effects(const PageRegisterEffects* effects) {
    call_effects_ = effects;
  }

  // Appends the instruction at `address` to `out`. Instructions of a function
  // have to be passed in address order.
  Encoded Append(Address address, absl::string_view raw_bytes,
                 std::string* out);

 private:
  Encoded AppendWord(Address address, uint32_t word, std::string* out);
  // Follows the stack pointer and the registers stored relative to it, so
  // that a register that is saved and restored is the page it was before.
  // Code is taken to store to such a place only through the stack pointer.
  void TrackStack(uint32_t word);
  void LeaveOutUnusedAddress(std::string* out);
  // The stack pointer was written with a value that is not known: `below`
  // if that is lower than it was. ForgetStored() is for a store to a place
  // in the stack that is not known.
  void ForgetStack(bool below);
  void ForgetStored();

  bool aarch64_;
  // Bit n is set while Xn holds the page address an ADRP computed.
  uint32_t page_registers_ = 0;
  Sources page_register_sources_ = {0,  1,  2,  3,  4,  5,  6,  7,
                                    8,  9,  10, 11, 12, 13, 14, 15,
                                    16, 17, 18, 19, 20, 21, 22, 23,
                                    24, 25, 26, 27, 28, 29, 30, 31};
  const PageRegisterEffects* call_effects_ = nullptr;
  // The register that the instruction before, NOPs aside, left an address in
  // that an ADRP and an ADD or an ADR formed, see AppendWord().
  static constexpr uint32_t kNoRegister = 32;
  uint32_t address_register_ = kNoRegister;
  // The register of an address that was formed for the one access through it
  // that followed, as long as nothing has used the register since. Once it
  // is given another value, the address was for that access alone and is
  // left out of the bytes, see LeaveOutUnusedAddress(): where they are in
  // the output, the access as it was appended, and the access alone.
  uint32_t unused_address_register_ = kNoRegister;
  size_t unused_address_offset_ = 0;
  uint32_t unused_address_access_ = 0;
  uint32_t unused_address_alone_ = 0;
  // A register stored relative to the stack pointer: where, as an offset
  // from the stack pointer at the last set_page_registers(), and whether it
  // held a page then, see page_registers_ and page_register_sources_.
  struct StackSlot {
    int64_t offset;
    bool page;
    uint8_t source;
    // Set if it is the frame pointer that was stored, while that was known:
    // what frame_pointer_ and frame_stack_known_ were then.
    bool frame_known = false;
    int64_t frame_pointer = 0;
    bool frame_stack_known = false;
  };
  std::vector<StackSlot> stack_slots_;
  int64_t stack_pointer_ = 0;  // As an offset, like StackSlot::offset
  bool stack_known_ = true;
  bool stored_above_stack_ = false;
  // Where the frame pointer points, as an offset like the stack pointer,
  // while X29 holds what an ADD X29, SP, #n gave it. A function that moves
  // the stack pointer by an amount it computes gets it back from there, and
  // only then restores the registers it saved. `frame_stack_known_` is what
  // stack_known_ was when the frame pointer was set.
  int64_t frame_pointer_ = 0;
  bool frame_known_ = false;
  bool frame_stack_known_ = false;
  // Set while the stack pointer is not known and may point into what was
  // stored, rather than below it: after MOV SP, Xn for example.
  bool stack_anywhere_ = false;
};

// X0 to X18 and the link register, which do not survive a call by the calling
// convention.
inline constexpr uint32_t kCallerSavedRegisters = 0x4007FFFF;

// A 64-bit FNV-1a hash. Unlike absl::Hash the result is the same in every
// process, which keeps the order of matching reproducible.
uint64_t GetStableHash(absl::string_view data);

// Folds `value` into `seed`.
uint64_t CombineStableHash(uint64_t seed, uint64_t value);

}  // namespace security::bindiff

#endif  // POSITION_INDEPENDENT_H_
