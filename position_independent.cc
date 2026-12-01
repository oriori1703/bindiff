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

#include "third_party/zynamics/bindiff/position_independent.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "third_party/absl/strings/ascii.h"
#include "third_party/absl/strings/match.h"
#include "third_party/absl/strings/string_view.h"
#include "third_party/zynamics/binexport/util/types.h"

namespace security::bindiff {
namespace {

// The 12-bit immediate of an ADD or of a load/store with an unsigned offset.
constexpr uint32_t kImm12 = 0x003FFC00;
constexpr uint32_t kNop = 0xD503201F;
constexpr uint32_t kBaseRegister = 31 << 5;
// Stands in for the base register and offset of a load or store that goes
// through a page register, and of the literal load the linker may turn it
// into: SP with the largest offset, which compiled code does not use.
constexpr uint32_t kNoBase = kBaseRegister | kImm12;
// What an ADR, and an ADD that completes an ADRP, are both written as:
// ADD Xd, SP, #0xFFF.
constexpr uint32_t kAddressOf = 0x91000000 | kNoBase;

bool IsAArch64(absl::string_view architecture_name) {
  const std::string name = absl::AsciiStrToLower(architecture_name);
  return name == "arm-64" || absl::StartsWith(name, "aarch64") ||
         absl::StartsWith(name, "arm64");
}

std::string EncodedWord(uint32_t word) {
  return {static_cast<char>(word), static_cast<char>(word >> 8),
          static_cast<char>(word >> 16), static_cast<char>(word >> 24)};
}

// What an instruction does with a general purpose register, as far as it is
// certain: anything not known to leave the register alone or to replace its
// value without looking at it counts as a use.
enum class RegisterUse { kNone, kOverwritten, kUsed };

RegisterUse UseOfRegister(uint32_t word, uint32_t reg) {
  const bool rd = (word & 0x1F) == reg;
  const bool rn = ((word >> 5) & 0x1F) == reg;
  const bool rt2 = ((word >> 10) & 0x1F) == reg;
  const bool rm = ((word >> 16) & 0x1F) == reg;
  const bool vector = word & 0x04000000;
  const auto written = [rd]() {
    return rd ? RegisterUse::kOverwritten : RegisterUse::kNone;
  };
  if (word == kNop) {
    return RegisterUse::kNone;
  }
  if ((word & 0x1F000000) == 0x10000000) {  // ADR, ADRP
    return written();
  }
  if ((word & 0x1F800000) == 0x12800000) {  // MOVN, MOVZ, MOVK
    const uint32_t opc = (word >> 29) & 3;
    return rd && opc != 0 && opc != 2 ? RegisterUse::kUsed : written();
  }
  if ((word & 0x1F000000) == 0x11000000 ||    // ADD, SUB with an immediate
      (word & 0x1F000000) == 0x0A000000 ||    // AND, ORR, EOR, MOV of registers
      (word & 0x1F200000) == 0x0B000000) {    // ADD, SUB of registers
    const bool immediate = word & 0x10000000;
    return rn || (!immediate && rm) ? RegisterUse::kUsed : written();
  }
  if ((word & 0x3B000000) == 0x18000000) {  // LDR (literal)
    return vector || word >> 30 == 3 ? RegisterUse::kNone : written();
  }
  if ((word & 0x3B000000) == 0x39000000 ||    // Load/store, unsigned offset
      (word & 0x3B200000) == 0x38000000) {    // The same, other offsets
    if (rn) {
      return RegisterUse::kUsed;
    }
    const bool store = (word & 0x00C00000) == 0;
    const bool prefetch = (word & 0xC0C00000) == 0xC0800000;
    if (vector || prefetch) {
      return RegisterUse::kNone;
    }
    return rd && store ? RegisterUse::kUsed : written();
  }
  if ((word & 0x3A000000) == 0x28000000) {  // Load/store pair
    if (rn) {
      return RegisterUse::kUsed;
    }
    if (vector || (!rd && !rt2)) {
      return RegisterUse::kNone;
    }
    return word & 0x00400000 ? RegisterUse::kOverwritten : RegisterUse::kUsed;
  }
  return RegisterUse::kUsed;
}

// Whether an instruction may write a general purpose register other than
// the link register. Only what is known not to counts as not writing it.
bool MayWriteRegister(uint32_t word, uint32_t reg) {
  const bool rt = (word & 0x1F) == reg;
  const bool rn = ((word >> 5) & 0x1F) == reg;
  const bool rt2 = ((word >> 10) & 0x1F) == reg;
  const bool rs = ((word >> 16) & 0x1F) == reg;
  if ((word & 0x7C000000) == 0x14000000 ||  // B, BL
      (word & 0xFF000010) == 0x54000000 ||  // B.cond
      (word & 0x7C000000) == 0x34000000 ||  // CBZ, CBNZ, TBZ, TBNZ
      (word & 0xFE000000) == 0xD6000000 ||  // BR, BLR, RET
      (word & 0xFFFFF01F) == 0xD503201F) {  // NOP and the other hints
    return false;
  }
  if ((word & 0x0A000000) != 0x08000000) {
    return rt;  // What is no load or store names what it writes there
  }
  const bool vector = word & 0x04000000;
  if ((word & 0x3A000000) == 0x28000000) {  // Load/store pair
    const bool load = word & 0x00400000;
    const bool writes_base = word & 0x00800000;
    return (rn && writes_base) || (!vector && load && (rt || rt2));
  }
  const bool unsigned_offset = (word & 0x3B000000) == 0x39000000;
  const bool register_offset = (word & 0x3B200C00) == 0x38200800;
  const bool other_offset = (word & 0x3B200000) == 0x38000000;
  if (unsigned_offset || register_offset || other_offset) {
    const bool load = (word & 0x00C00000) != 0;  // Or a prefetch
    const bool writes_base = other_offset && (word & 0x00000400);
    return (rn && writes_base) || (!vector && load && rt);
  }
  // Exclusive and atomic ones, of several vectors, with a tag or a pointer
  // signature, a literal, a copy of memory.
  return rt || rn || rt2 || rs;
}

int64_t SignExtend(uint32_t value, int bits) {
  const uint32_t sign = uint32_t{1} << (bits - 1);
  return static_cast<int64_t>(value ^ sign) - static_cast<int64_t>(sign);
}

}  // namespace

PositionIndependentEncoder::PositionIndependentEncoder(
    absl::string_view architecture_name)
    : aarch64_(IsAArch64(architecture_name)) {}

PositionIndependentEncoder::Encoded PositionIndependentEncoder::Append(
    Address address, absl::string_view raw_bytes, std::string* out) {
  if (!aarch64_ || raw_bytes.empty() || raw_bytes.size() % 4 != 0) {
    out->append(raw_bytes);
    return {};
  }
  // A disassembler may present several machine instructions as one, such as
  // an ADRP and the ADD that completes it.
  Encoded result;
  bool all_elided = true;
  for (; !raw_bytes.empty(); raw_bytes.remove_prefix(4), address += 4) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(raw_bytes.data());
    const uint32_t word = bytes[0] | bytes[1] << 8 | bytes[2] << 16 |
                          static_cast<uint32_t>(bytes[3]) << 24;
    const Encoded encoded = AppendWord(address, word, out);
    result.branch_target = encoded.branch_target;
    result.unconditional = encoded.unconditional;
    result.call_target = encoded.call_target;
    all_elided &= encoded.kind == Kind::kElided;
    if (encoded.kind == Kind::kAddress) {
      result.kind = Kind::kAddress;
    }
  }
  if (all_elided) {
    result.kind = Kind::kElided;
  }
  return result;
}

PositionIndependentEncoder::Encoded PositionIndependentEncoder::AppendWord(
    Address address, uint32_t word, std::string* out) {
  Encoded result;
  uint32_t masked = word;
  const uint32_t rd = word & 0x1F;
  const uint32_t rn = (word >> 5) & 0x1F;
  const bool rn_is_page = page_registers_ & (uint32_t{1} << rn);
  const uint32_t address_register = address_register_;
  address_register_ = kNoRegister;
  if (unused_address_register_ != kNoRegister) {
    const RegisterUse use = UseOfRegister(word, unused_address_register_);
    if (use == RegisterUse::kOverwritten) {
      LeaveOutUnusedAddress(out);
    }
    if (use != RegisterUse::kNone) {
      unused_address_register_ = kNoRegister;
    }
  }

  if (word == kNop) {
    result.kind = Kind::kElided;
    address_register_ = address_register;
  } else if ((word & 0x7C000000) == 0x14000000) {  // B, BL
    masked &= 0xFC000000;
    const Address target = address + 4 * SignExtend(word & 0x03FFFFFF, 26);
    if (word & 0x80000000) {
      const auto effect = call_effects_ != nullptr
                              ? call_effects_->find(target)
                              : PageRegisterEffects::const_iterator();
      if (call_effects_ != nullptr && effect != call_effects_->end()) {
        if (effect->second.copies) {
          uint32_t kept = 0;
          Sources sources = page_register_sources_;
          for (uint32_t reg = 0; reg < 32; ++reg) {
            const uint32_t source = effect->second.sources[reg];
            if ((effect->second.keeps >> reg & 1) &&
                (page_registers_ >> source & 1)) {
              kept |= uint32_t{1} << reg;
              sources[reg] = page_register_sources_[source];
            }
          }
          page_registers_ = kept | effect->second.loads;
          page_register_sources_ = sources;
        } else {
          page_registers_ =
              (page_registers_ & effect->second.keeps) | effect->second.loads;
        }
        if (!(effect->second.keeps >> 29 & 1) ||
            (effect->second.copies && effect->second.sources[29] != 29)) {
          frame_known_ = false;  // May have written the frame pointer
        }
        if (!effect->second.leaves_stack_alone) {
          ForgetStored();
          ForgetStack(/*below=*/true);
        }
      } else {
        page_registers_ &= ~kCallerSavedRegisters;
      }
      result.call_target = target;
    } else {
      result.branch_target = target;
      result.unconditional = true;
    }
  } else if ((word & 0xFF000010) == 0x54000000 ||  // B.cond
             (word & 0x7E000000) == 0x34000000) {  // CBZ, CBNZ
    masked &= 0xFF00001F;
    result.branch_target =
        address + 4 * SignExtend((word >> 5) & 0x7FFFF, 19);
  } else if ((word & 0x7E000000) == 0x36000000) {  // TBZ, TBNZ
    masked &= 0xFFF8001F;
    result.branch_target = address + 4 * SignExtend((word >> 5) & 0x3FFF, 14);
  } else if ((word & 0x9F000000) == 0x90000000) {  // ADRP
    if (rd != 31) {
      page_registers_ |= uint32_t{1} << rd;
    }
    result.kind = Kind::kElided;
  } else if ((word & 0x9F000000) == 0x10000000) {  // ADR
    page_registers_ &= ~(uint32_t{1} << rd);
    masked = kAddressOf | rd;
    result.kind = Kind::kAddress;
    address_register_ = rd;
  } else if ((word & 0x3B000000) == 0x18000000) {  // LDR (literal)
    // The same load through a page register, see below.
    static constexpr uint32_t kUnsignedOffsetForm[2][4] = {
        {0xB9400000, 0xF9400000, 0xB9800000, 0xF9800000},
        {0xBD400000, 0xFD400000, 0x3DC00000, 0x3DC00000}};
    const bool vector = word & 0x04000000;
    masked = kUnsignedOffsetForm[vector][word >> 30] | kNoBase | rd;
    if (!vector && word >> 30 != 3) {  // PRFM has a hint in place of Rt.
      page_registers_ &= ~(uint32_t{1} << rd);
    }
  } else if ((word & 0x7F800000) == 0x11000000) {  // ADD (immediate)
    // The low half of an address whose page an ADRP loaded.
    if (rn_is_page) {
      masked = kAddressOf | rd;
      result.kind = Kind::kAddress;
      address_register_ = rd;
    }
    page_registers_ &= ~(uint32_t{1} << rd);
  } else if ((word & 0x3B000000) == 0x39000000) {  // Load/store, unsigned imm
    if (rn_is_page) {
      masked = (masked & ~(kImm12 | kBaseRegister)) | kNoBase;
    }
    // Everything but a store writes the register, the sign extending loads
    // included. A prefetch has a hint in its place.
    const bool store = (word & 0x00C00000) == 0;
    const bool prefetch = (word & 0xFFC00000) == 0xF9800000;
    const bool general = !prefetch && !(word & 0x04000000);
    if (!rn_is_page && rn != 31 && rn == address_register &&
        (word & kImm12) == 0 && out->size() >= 4 &&
        absl::string_view(*out).substr(out->size() - 4) ==
            EncodedWord(kAddressOf | rn)) {
      // An address formed just before, for this access: where the offset
      // allows, the linker leaves the ADD out and has the load or store add
      // it to the page. It does so only where nothing else uses the address,
      // and only then is the access alone the same code: with the address
      // left out, nothing says what the register holds from here on.
      const uint32_t access = (masked & ~(kImm12 | kBaseRegister)) | kNoBase;
      if (general && rd == rn) {
        if (!store) {  // The load replaces the address
          out->resize(out->size() - 4);
          masked = access;
        }
      } else {
        unused_address_register_ = rn;
        unused_address_offset_ = out->size() - 4;
        unused_address_access_ = masked;
        unused_address_alone_ = access;
      }
    }
    if (!store && !prefetch && !(word & 0x04000000)) {
      page_registers_ &= ~(uint32_t{1} << rd);
    }
  } else if ((word & 0xFFE0FFE0) == 0xAA0003E0) {  // MOV Xd, Xm
    // A copy of a page is a page: compilers keep one in a register that
    // survives calls and work with copies of it.
    const uint32_t rm = (word >> 16) & 0x1F;
    if (rm != 31 && (page_registers_ & (uint32_t{1} << rm))) {
      page_registers_ |= uint32_t{1} << rd;
      page_register_sources_[rd] = page_register_sources_[rm];
    } else {
      page_registers_ &= ~(uint32_t{1} << rd);
    }
  } else if ((word & 0xFFFFFC1F) == 0xD63F0000 ||  // BLR
             (word & 0xFEFFF800) == 0xD63F0800) {  // BLRAA and friends
    page_registers_ &= ~kCallerSavedRegisters;
  } else if ((word & 0x3A000000) == 0x28000000) {  // Load/store pair
    const bool load = word & 0x00400000;
    if (load && !(word & 0x04000000)) {
      page_registers_ &= ~(uint32_t{1} << rd);
      page_registers_ &= ~(uint32_t{1} << ((word >> 10) & 0x1F));
    }
    if (word & 0x00800000) {  // Writes the base register back
      page_registers_ &= ~(uint32_t{1} << rn);
    }
  } else if ((word & 0x3B200C00) == 0x38000400 ||  // Post-indexed
             (word & 0x3B200C00) == 0x38000C00) {  // Pre-indexed
    page_registers_ &= ~(uint32_t{1} << rn);
    if ((word & 0x00C00000) != 0 && !(word & 0x04000000)) {
      page_registers_ &= ~(uint32_t{1} << rd);
    }
  } else if ((word & 0x1F000000) == 0x14000000 ||  // Other direct branches
             (word & 0xFE000000) == 0xD6000000 ||  // BR, RET and friends
             (word & 0xFF000000) == 0xD4000000) {  // Exceptions
    // These write no general purpose register.
  } else {
    // Anything else may write the register in its low five bits. Where it
    // does not, a store for example, or a comparison whose low bits say
    // something else, no longer taking that register for a page only means
    // that an offset stays in the bytes that could have been removed.
    page_registers_ &= ~(uint32_t{1} << rd);
  }

  TrackStack(word);

  if (result.kind != Kind::kElided) {
    out->push_back(static_cast<char>(masked));
    out->push_back(static_cast<char>(masked >> 8));
    out->push_back(static_cast<char>(masked >> 16));
    out->push_back(static_cast<char>(masked >> 24));
  }
  return result;
}

void PositionIndependentEncoder::LeaveOutUnusedAddress(std::string* out) {
  const size_t offset = unused_address_offset_;
  const absl::string_view bytes(*out);
  if (bytes.size() < offset + 8 ||
      bytes.substr(offset, 4) !=
          EncodedWord(kAddressOf | unused_address_register_) ||
      bytes.substr(offset + 4, 4) != EncodedWord(unused_address_access_)) {
    return;  // Other bytes than the ones the access was appended to
  }
  out->replace(offset, 8, EncodedWord(unused_address_alone_));
}

void PositionIndependentEncoder::EndCallerSavedRegisters() {
  page_registers_ &= ~kCallerSavedRegisters;
}

void PositionIndependentEncoder::ForgetStack(bool below) {
  stack_known_ = false;
  if (!frame_known_) {
    stack_slots_.clear();
    return;
  }
  // The stack pointer may come back from the frame pointer, and what was
  // stored is then where it was. Until it does, the stack pointer counts as
  // far below all of that, so that nothing read through it is taken for it.
  // Where it may in fact be anywhere, a store through it ends what was
  // stored, see TrackStack().
  constexpr int64_t kFarBelow = int64_t{1} << 40;
  stack_pointer_ -= kFarBelow;
  if (!below) {
    stack_anywhere_ = true;
  }
}

void PositionIndependentEncoder::ForgetStored() {
  stack_slots_.clear();
  stored_above_stack_ = true;
  frame_stack_known_ = false;
  stack_anywhere_ = false;
}

void PositionIndependentEncoder::TrackStack(uint32_t word) {
  constexpr uint32_t kStackPointer = 31;
  const uint32_t rt = word & 0x1F;
  const uint32_t rn = (word >> 5) & 0x1F;
  // What is below the stack pointer is no longer anyone's.
  const auto moved_up = [this] {
    std::erase_if(stack_slots_, [this](const StackSlot& slot) {
      return slot.offset < stack_pointer_;
    });
  };

  // The frame pointer is only known from where it is set to where it may be
  // written again.
  constexpr uint32_t kFramePointer = 29;
  const bool sets_frame_pointer =
      (word & 0xFF8003FF) == 0x910003FD;  // ADD X29, SP, #n
  if (frame_known_ && !sets_frame_pointer &&
      MayWriteRegister(word, kFramePointer)) {
    frame_known_ = false;
  }

  // Instructions that write the stack pointer.
  if ((word & 0x1F800000) == 0x11000000) {  // ADD, SUB (immediate)
    int64_t amount = (word >> 10) & 0xFFF;
    if (word & 0x00400000) {
      amount <<= 12;
    }
    if (sets_frame_pointer) {
      frame_pointer_ = stack_pointer_ + amount;
      frame_known_ = true;
      frame_stack_known_ = stack_known_;
      return;
    }
    if (rt != kStackPointer || (word & 0x20000000)) {
      return;  // Another register, or only the flags
    }
    if (rn == kFramePointer && (word & 0x80000000) && frame_known_) {
      // ADD or SUB SP, X29, #n: back to a place in the frame.
      // What was stored while the stack pointer was not known is below.
      stack_pointer_ = frame_pointer_ +
                       ((word & 0x40000000) ? -amount : amount);
      stack_known_ = frame_stack_known_;
      stack_anywhere_ = false;
      moved_up();
      return;
    }
    if (rn != kStackPointer || !(word & 0x80000000)) {
      ForgetStack(/*below=*/false);
      return;
    }
    if (word & 0x40000000) {
      stack_pointer_ -= amount;
    } else {
      stack_pointer_ += amount;
      moved_up();
    }
    return;
  }
  if ((word & 0x1F200000) == 0x0B200000) {  // ADD, SUB (extended register)
    if (rt == kStackPointer && !(word & 0x20000000)) {
      // SUB SP, SP, Xm makes room for a local of that size.
      ForgetStack(/*below=*/rn == kStackPointer &&
                  (word & 0xC0000000) == 0xC0000000);
    }
    return;
  }
  if ((word & 0x1F800000) == 0x12000000) {  // AND, ORR, EOR (immediate)
    if (rt == kStackPointer && (word & 0x60000000) != 0x60000000) {
      // AND SP, SP, #mask aligns it downwards.
      ForgetStack(/*below=*/rn == kStackPointer &&
                  (word & 0xE0000000) == 0x80000000);
    }
    return;
  }

  // Loads and stores through the stack pointer. A literal load has no base
  // register.
  if ((word & 0x0A000000) != 0x08000000 ||
      (word & 0x3B000000) == 0x18000000 || rn != kStackPointer) {
    return;
  }
  const bool vector = word & 0x04000000;
  const uint32_t size = word >> 30;
  int64_t address = stack_pointer_;
  int64_t bytes_each = 0;
  int64_t move_after = 0;
  int count = 1;
  bool store = false;
  bool whole_register = false;  // An X register and all of it
  if ((word & 0x3A000000) == 0x28000000) {  // Pairs
    if (vector ? size == 3 : (size & 1) != 0) {
      // LDPSW, or one that stores more than the registers.
      ForgetStored();
      ForgetStack(/*below=*/true);
      return;
    }
    bytes_each = vector ? int64_t{4} << size : (size & 2 ? 8 : 4);
    const int64_t offset = SignExtend((word >> 15) & 0x7F, 7) * bytes_each;
    switch ((word >> 23) & 3) {
      case 1:  // Post-indexed
        move_after = offset;
        break;
      case 3:  // Pre-indexed
        stack_pointer_ += offset;
        address = stack_pointer_;
        break;
      default:
        address += offset;
    }
    count = 2;
    store = !(word & 0x00400000);
    whole_register = !vector && size == 2;
  } else if ((word & 0x3B000000) == 0x39000000 ||  // Unsigned offset
             ((word & 0x3B200000) == 0x38000000 &&
              (word & 0x00000C00) != 0x00000800)) {  // Unscaled or indexed
    const uint32_t opc = (word >> 22) & 3;
    bytes_each = vector && (opc & 2) ? 16 : int64_t{1} << size;
    if ((word & 0x3B000000) == 0x39000000) {
      address += ((word >> 10) & 0xFFF) * bytes_each;
    } else {
      const int64_t offset = SignExtend((word >> 12) & 0x1FF, 9);
      switch ((word >> 10) & 3) {
        case 1:  // Post-indexed
          move_after = offset;
          break;
        case 3:  // Pre-indexed
          stack_pointer_ += offset;
          address = stack_pointer_;
          break;
        default:
          address += offset;
      }
    }
    store = vector ? !(opc & 1) : opc == 0;
    // Not the loads that extend a smaller value, nor a prefetch.
    whole_register = !vector && size == 3 && opc < 2;
  } else {
    // With a register for an offset, exclusive, of several vectors.
    ForgetStored();
    ForgetStack(/*below=*/true);
    return;
  }

  const uint32_t registers[2] = {rt, (word >> 10) & 0x1F};
  if (store && stack_anywhere_) {
    ForgetStored();  // It may be what was stored before that is written
  }
  if (store) {
    if (address + count * bytes_each > 0) {
      stored_above_stack_ = true;
    }
    std::erase_if(stack_slots_, [&](const StackSlot& slot) {
      return slot.offset < address + count * bytes_each &&
             address < slot.offset + 8;
    });
    for (int i = 0; whole_register && i < count; ++i) {
      const uint32_t reg = registers[i];
      // Register 31 is the zero register here.
      StackSlot slot = {
          address + 8 * i,
          reg != 31 && (page_registers_ & (uint32_t{1} << reg)) != 0,
          page_register_sources_[reg]};
      if (reg == kFramePointer && frame_known_) {
        slot.frame_known = true;
        slot.frame_pointer = frame_pointer_;
        slot.frame_stack_known = frame_stack_known_;
      }
      stack_slots_.push_back(slot);
    }
  } else if (whole_register) {
    for (int i = 0; i < count; ++i) {
      const uint32_t reg = registers[i];
      for (const StackSlot& slot : stack_slots_) {
        if (slot.offset != address + 8 * i || reg == 31) {
          continue;
        }
        if (slot.page) {
          page_registers_ |= uint32_t{1} << reg;
          page_register_sources_[reg] = slot.source;
        }
        // The frame pointer a function called from here saved and restores.
        if (reg == kFramePointer && slot.frame_known) {
          frame_known_ = true;
          frame_pointer_ = slot.frame_pointer;
          frame_stack_known_ = slot.frame_stack_known;
        }
      }
    }
  }
  stack_pointer_ += move_after;
  moved_up();
}

uint64_t GetStableHash(absl::string_view data) {
  uint64_t hash = 0xCBF29CE484222325;
  for (const unsigned char c : data) {
    hash = (hash ^ c) * 0x100000001B3;
  }
  return hash;
}

uint64_t CombineStableHash(uint64_t seed, uint64_t value) {
  // The finalizer of SplitMix64, so that the order of values matters.
  uint64_t x = seed + 0x9E3779B97F4A7C15 + value;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EB;
  return x ^ (x >> 31);
}

}  // namespace security::bindiff
