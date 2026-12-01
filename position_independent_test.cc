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
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "third_party/zynamics/binexport/util/types.h"

namespace security::bindiff {
namespace {

using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Ne;
using ::testing::Optional;

constexpr uint32_t kRet = 0xD65F03C0;
constexpr uint32_t kNop = 0xD503201F;

std::string Bytes(uint32_t word) {
  return {static_cast<char>(word), static_cast<char>(word >> 8),
          static_cast<char>(word >> 16), static_cast<char>(word >> 24)};
}

// ADRP Xd to the page `page` pages away.
uint32_t Adrp(int rd, uint32_t page) {
  return 0x90000000 | (page & 3) << 29 | (page >> 2) << 5 | rd;
}
uint32_t AddImm(int rd, int rn, uint32_t imm) {
  return 0x91000000 | imm << 10 | rn << 5 | rd;
}
// LDR Xt, [Xn, #offset]
uint32_t Ldr(int rt, int rn, uint32_t offset) {
  return 0xF9400000 | (offset / 8) << 10 | rn << 5 | rt;
}
uint32_t Bl(int32_t words) { return 0x94000000 | (words & 0x03FFFFFF); }
uint32_t B(int32_t words) { return 0x14000000 | (words & 0x03FFFFFF); }

using Kind = PositionIndependentEncoder::Kind;

std::string Encode(Address address, std::initializer_list<uint32_t> words,
                   std::vector<Address>* branches = nullptr,
                   std::vector<Kind>* kinds = nullptr,
                   const char* architecture = "ARM-64") {
  PositionIndependentEncoder encoder(architecture);
  std::string out;
  for (const uint32_t word : words) {
    const auto encoded = encoder.Append(address, Bytes(word), &out);
    if (encoded.branch_target && branches) {
      branches->push_back(*encoded.branch_target);
    }
    if (kinds) {
      kinds->push_back(encoded.kind);
    }
    address += 4;
  }
  return out;
}

TEST(PositionIndependentEncoderTest, OtherArchitecturesPassThrough) {
  PositionIndependentEncoder encoder("x86-64");
  EXPECT_FALSE(encoder.position_independent());
  std::string out;
  const auto encoded = encoder.Append(0x1000, Bytes(Bl(4)), &out);
  EXPECT_THAT(encoded.branch_target, Eq(std::nullopt));
  EXPECT_THAT(encoded.kind, Eq(Kind::kOther));
  EXPECT_THAT(out, Eq(Bytes(Bl(4))));
}

TEST(PositionIndependentEncoderTest, RecognizesAArch64Names) {
  EXPECT_TRUE(PositionIndependentEncoder("ARM-64").position_independent());
  EXPECT_TRUE(PositionIndependentEncoder("aarch64").position_independent());
  EXPECT_FALSE(PositionIndependentEncoder("ARM-32").position_independent());
}

TEST(PositionIndependentEncoderTest, CallsDoNotDependOnDistance) {
  EXPECT_THAT(Encode(0x1000, {Bl(4), kRet}),
              Eq(Encode(0x8000, {Bl(-200), kRet})));
  EXPECT_THAT(Encode(0x1000, {Bl(4), kRet}),
              Ne(Encode(0x1000, {kRet, kRet})));
}

TEST(PositionIndependentEncoderTest, ReportsBranchesButNotCalls) {
  std::vector<Address> branches;
  Encode(0x1000, {Bl(4), B(0x100), /* CBZ X0, +8 */ 0xB4000040}, &branches);
  EXPECT_THAT(branches, ElementsAre(0x1004 + 0x400, 0x1008 + 8));
}

TEST(PositionIndependentEncoderTest, AddressPairsDoNotDependOnTarget) {
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 0x123), AddImm(8, 8, 0x456)}),
              Eq(Encode(0x2000, {Adrp(8, 0x77), AddImm(8, 8, 0x8)})));
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 0x123), Ldr(0, 8, 0x10)}),
              Eq(Encode(0x2000, {Adrp(8, 0x77), Ldr(0, 8, 0x7f8)})));
  // The register the address ends up in matters.
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 0x123), AddImm(8, 8, 0x456)}),
              Ne(Encode(0x1000, {Adrp(9, 0x123), AddImm(9, 9, 0x456)})));
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 0x123), Ldr(0, 8, 0x10)}),
              Ne(Encode(0x1000, {Adrp(8, 0x123), Ldr(1, 8, 0x10)})));
}

// IDA shows an ADRP and its ADD as one eight byte ADRL.
TEST(PositionIndependentEncoderTest, HandlesInstructionsOfSeveralWords) {
  PositionIndependentEncoder merged("ARM-64");
  std::string merged_out;
  const auto encoded = merged.Append(
      0x1000, Bytes(Adrp(8, 0x123)) + Bytes(AddImm(8, 8, 0x456)), &merged_out);
  EXPECT_THAT(encoded.kind, Eq(Kind::kAddress));
  EXPECT_THAT(merged_out,
              Eq(Encode(0x2000, {Adrp(8, 0x77), AddImm(8, 8, 0x8)})));
}

// The linker rewrites address computations when the target is close enough.
TEST(PositionIndependentEncoderTest, LinkerEncodingsOfAnAddressAreEqual) {
  constexpr uint32_t kAdrX8 = 0x10000008 | 0x1234 << 5;
  std::vector<Kind> far_kinds, near_kinds;
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 0x123), AddImm(8, 8, 0x456), kRet},
                     nullptr, &far_kinds),
              Eq(Encode(0x1000, {kAdrX8, kNop, kRet}, nullptr, &near_kinds)));
  EXPECT_THAT(far_kinds,
              ElementsAre(Kind::kElided, Kind::kAddress, Kind::kOther));
  EXPECT_THAT(near_kinds,
              ElementsAre(Kind::kAddress, Kind::kElided, Kind::kOther));

  // An ADRP whose page is already loaded.
  EXPECT_THAT(
      Encode(0x1000, {Adrp(19, 1), Ldr(0, 19, 0x10), Adrp(19, 1),
                      Ldr(1, 19, 0x18)}),
      Eq(Encode(0x1000, {Adrp(19, 1), Ldr(0, 19, 0x10), kNop,
                         Ldr(1, 19, 0x18)})));

  // ADRP and LDR turned into a literal load.
  constexpr uint32_t kLdrLiteralX0 = 0x58000000 | 0x40 << 5;
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 0x123), Ldr(0, 8, 0x10), kRet}),
              Eq(Encode(0x1000, {kNop, kLdrLiteralX0, kRet})));
}

// The linker leaves the ADD out where the load or store can add the offset
// to the page itself, which depends on the offset.
TEST(PositionIndependentEncoderTest, AddressForOneAccessIsTheAccess) {
  const std::string folded =
      Encode(0x1000, {Adrp(8, 1), kNop, Ldr(8, 8, 0x1d0)});
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), AddImm(8, 8, 0x2f8), Ldr(8, 8, 0)}),
              Eq(folded));
  // ADR; NOP is the same address, and a load of a literal the same access.
  EXPECT_THAT(Encode(0x1000, {/* ADR X8 */ 0x10000008, kNop, Ldr(8, 8, 0)}),
              Eq(folded));
  EXPECT_THAT(Encode(0x1000, {kNop, /* LDR X8, literal */ 0x58000808}),
              Eq(folded));
  // Not an access to something behind the address, or through another
  // register, or after something else.
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), AddImm(8, 8, 0x2f8), Ldr(8, 8, 8)}),
              Ne(folded));
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), AddImm(9, 8, 0x2f8), Ldr(8, 8, 0)}),
              Ne(folded));
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), AddImm(8, 8, 0x2f8), kRet,
                              Ldr(8, 8, 0)}),
              Ne(Encode(0x1000, {Adrp(8, 1), kNop, kRet, Ldr(8, 8, 0x1d0)})));
}

// With the ADD left out, nothing says that its register holds the address.
// The two are the same code only where nothing reads the register again.
TEST(PositionIndependentEncoderTest, AddressThatIsUsedAgainIsKept) {
  constexpr uint32_t kMovX9 = 0xD2800029;      // MOV X9, #1
  constexpr uint32_t kStrX9 = 0xF9000049;      // STR X9, [X2]
  constexpr uint32_t kLdrQ0X9 = 0x3DC00120;    // LDR Q0, [X9]
  constexpr uint32_t kLdrQ0Page = 0x3DC02100;  // LDR Q0, [X8, #0x80]
  // Another value in the register ends the address: the access alone.
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), AddImm(9, 8, 0x2f8), kLdrQ0X9,
                              kNop, Ldr(0, 1, 8), kMovX9, kRet}),
              Eq(Encode(0x1000, {Adrp(8, 1), kNop, kLdrQ0Page, kNop,
                                 Ldr(0, 1, 8), kMovX9, kRet})));
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), AddImm(9, 8, 0x2f8), kLdrQ0X9,
                              Ldr(9, 1, 8), kRet}),
              Eq(Encode(0x1000, {Adrp(8, 1), kNop, kLdrQ0Page, Ldr(9, 1, 8),
                                 kRet})));
  // A use of it does not: the register holds the address in one of them and
  // what it held before in the other.
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), AddImm(9, 8, 0x2f8), kLdrQ0X9,
                              kStrX9, kRet}),
              Ne(Encode(0x1000, {Adrp(8, 1), kNop, kLdrQ0Page, kStrX9,
                                 kRet})));
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), AddImm(9, 8, 0x2f8), kLdrQ0X9,
                              Ldr(0, 9, 8), kMovX9, kRet}),
              Ne(Encode(0x1000, {Adrp(8, 1), kNop, kLdrQ0Page, Ldr(0, 9, 8),
                                 kMovX9, kRet})));
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), AddImm(9, 8, 0x2f8), kLdrQ0X9,
                              /* MOVK X9, #1 */ 0xF2800029, kRet}),
              Ne(Encode(0x1000, {Adrp(8, 1), kNop, kLdrQ0Page, 0xF2800029,
                                 kRet})));
  // Nor does code that may use it where it cannot be seen: behind a call or
  // a return, or at the end of what there is.
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), AddImm(9, 8, 0x2f8), kLdrQ0X9,
                              Bl(16), kMovX9, kRet}),
              Ne(Encode(0x1000, {Adrp(8, 1), kNop, kLdrQ0Page, Bl(16),
                                 kMovX9, kRet})));
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), AddImm(9, 8, 0x2f8), kLdrQ0X9}),
              Ne(Encode(0x1000, {Adrp(8, 1), kNop, kLdrQ0Page})));
  // A store of the address to itself is a use by the access.
  EXPECT_THAT(Encode(0x1000, {Adrp(9, 1), AddImm(8, 9, 0x28),
                              /* STR X8, [X8] */ 0xF9000108, kRet}),
              Ne(Encode(0x1000, {Adrp(9, 1), kNop,
                                 /* STR X8, [X9, #0x28] */ 0xF9001528,
                                 kRet})));
}

TEST(PositionIndependentEncoderTest, PageRegisterIsTrackedAcrossInstructions) {
  // Two fields of the same page, with an unrelated instruction in between.
  EXPECT_THAT(
      Encode(0x1000, {Adrp(19, 1), kRet, Ldr(0, 19, 0x10), Ldr(1, 19, 0x18)}),
      Eq(Encode(0x1000,
                {Adrp(19, 2), kRet, Ldr(0, 19, 0x20), Ldr(1, 19, 0x28)})));
}

TEST(PositionIndependentEncoderTest, LiteralPrefetchDoesNotWriteARegister) {
  constexpr uint32_t kLiteralPrefetch = 0xD8000088;  // PRFM #8, PC+16
  constexpr uint32_t kPagePrefetch = 0xF9800128;     // PRFM #8, [X9]
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), kLiteralPrefetch, Ldr(0, 8, 16)}),
              Eq(Encode(0x1000, {Adrp(8, 2), Adrp(9, 3), kPagePrefetch,
                                 Ldr(0, 8, 24)})));
  constexpr uint32_t kLiteralLoad = 0x58000088;  // LDR X8, PC+16
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), kLiteralLoad, Ldr(0, 8, 16)}),
              Ne(Encode(0x1000, {Adrp(8, 2), kLiteralLoad, Ldr(0, 8, 24)})));
}

TEST(PositionIndependentEncoderTest, OrdinaryOffsetsAreKept) {
  EXPECT_THAT(Encode(0x1000, {Ldr(0, 8, 0x10)}),
              Ne(Encode(0x1000, {Ldr(0, 8, 0x18)})));
  EXPECT_THAT(Encode(0x1000, {AddImm(1, 2, 4)}),
              Ne(Encode(0x1000, {AddImm(1, 2, 8)})));
  // The page register was overwritten before the load.
  EXPECT_THAT(
      Encode(0x1000, {Adrp(8, 1), AddImm(8, 8, 0x10), Ldr(0, 8, 0x10)}),
      Ne(Encode(0x1000, {Adrp(8, 1), AddImm(8, 8, 0x10), Ldr(0, 8, 0x18)})));
  // A call clobbers X8 but not X19.
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), Bl(4), Ldr(0, 8, 0x10)}),
              Ne(Encode(0x1000, {Adrp(8, 1), Bl(4), Ldr(0, 8, 0x18)})));
  EXPECT_THAT(Encode(0x1000, {Adrp(19, 1), Bl(4), Ldr(0, 19, 0x10)}),
              Eq(Encode(0x1000, {Adrp(19, 1), Bl(4), Ldr(0, 19, 0x18)})));
}

// A register stops being a page whenever it is written, whatever writes it.
TEST(PositionIndependentEncoderTest, AnyWriteEndsAPageRegister) {
  constexpr uint32_t kLdrswX8X8 = 0xB9800108;    // LDRSW X8, [X8]
  constexpr uint32_t kMrsX8 = 0xD53BD048;        // MRS X8, TPIDR_EL0
  constexpr uint32_t kLdrX8PostX8 = 0xF8408508;  // LDR X8, [X8], #8
  constexpr uint32_t kLdpX8X9 = 0xA9402408;      // LDP X8, X9, [X0]
  for (const uint32_t write : {kLdrswX8X8, kMrsX8, kLdrX8PostX8, kLdpX8X9}) {
    EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), write, Ldr(0, 8, 0x10)}),
                Ne(Encode(0x1000, {Adrp(8, 1), write, Ldr(0, 8, 0x18)})))
        << std::hex << write;
    EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), write, AddImm(0, 8, 5)}),
                Ne(Encode(0x1000, {Adrp(8, 1), write, AddImm(0, 8, 7)})))
        << std::hex << write;
  }
  // A return of another function's code in between does not write X0.
  EXPECT_THAT(Encode(0x1000, {Adrp(0, 1), kRet, Ldr(1, 0, 0x10)}),
              Eq(Encode(0x1000, {Adrp(0, 1), kRet, Ldr(1, 0, 0x18)})));
  // A store through the page register leaves it a page.
  constexpr uint32_t kStrX9X8 = 0xF9000109;  // STR X9, [X8]
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), kStrX9X8, Ldr(0, 8, 0x10)}),
              Eq(Encode(0x1000, {Adrp(8, 1), kStrX9X8, Ldr(0, 8, 0x18)})));
}

// A copy of a page register is one too, and stops being one with the next
// write. A copy of anything else is not.
TEST(PositionIndependentEncoderTest, CopyOfAPageIsAPage) {
  constexpr uint32_t kMovX19X8 = 0xAA0803F3;  // MOV X19, X8
  constexpr uint32_t kMovW19W8 = 0x2A0803F3;  // MOV W19, W8
  constexpr uint32_t kMovX19X9 = 0xAA0903F3;  // MOV X19, X9
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), kMovX19X8, Ldr(0, 19, 0x10)}),
              Eq(Encode(0x1000, {Adrp(8, 1), kMovX19X8, Ldr(0, 19, 0x18)})));
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), kMovX19X8, AddImm(0, 19, 5)}),
              Eq(Encode(0x1000, {Adrp(8, 1), kMovX19X8, AddImm(0, 19, 7)})));
  for (const uint32_t other : {kMovW19W8, kMovX19X9}) {
    EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), other, Ldr(0, 19, 0x10)}),
                Ne(Encode(0x1000, {Adrp(8, 1), other, Ldr(0, 19, 0x18)})))
        << std::hex << other;
    EXPECT_THAT(
        Encode(0x1000, {Adrp(19, 1), other, Ldr(0, 19, 0x10)}),
        Ne(Encode(0x1000, {Adrp(19, 1), other, Ldr(0, 19, 0x18)})))
        << std::hex << other;
  }
  EXPECT_THAT(
      Encode(0x1000,
             {Adrp(8, 1), kMovX19X8, Ldr(19, 19, 0x10), Ldr(0, 19, 0x10)}),
      Ne(Encode(0x1000,
                {Adrp(8, 1), kMovX19X8, Ldr(19, 19, 0x10), Ldr(0, 19, 0x18)})));
}

// A register that is saved on the stack and restored from there holds what it
// held before, a page for example.
TEST(PositionIndependentEncoderTest, SavedAndRestoredRegisterKeepsItsPage) {
  constexpr uint32_t kPushX20X19 = 0xA9BF4FF4;  // STP X20, X19, [SP, #-16]!
  constexpr uint32_t kPopX20X19 = 0xA8C14FF4;   // LDP X20, X19, [SP], #16
  constexpr uint32_t kSubSp32 = 0xD10083FF;     // SUB SP, SP, #32
  constexpr uint32_t kAddSp32 = 0x910083FF;     // ADD SP, SP, #32
  constexpr uint32_t kStpX20X19Sp16 = 0xA9014FF4;  // STP X20, X19, [SP, #16]
  constexpr uint32_t kLdpX20X19Sp16 = 0xA9414FF4;  // LDP X20, X19, [SP, #16]
  constexpr uint32_t kLdpX20X19Sp0 = 0xA9404FF4;   // LDP X20, X19, [SP]
  constexpr uint32_t kStrX20Sp16 = 0xF9000BF4;     // STR X20, [SP, #16]
  constexpr uint32_t kLdrX20Sp16 = 0xF9400BF4;     // LDR X20, [SP, #16]
  constexpr uint32_t kStrX0Sp16 = 0xF9000BE0;      // STR X0, [SP, #16]
  constexpr uint32_t kStrW0Sp20 = 0xB90017E0;      // STR W0, [SP, #20]
  constexpr uint32_t kMovX20X0 = 0xAA0003F4;       // MOV X20, X0
  constexpr uint32_t kMovSpX29 = 0x910003BF;       // MOV SP, X29
  constexpr uint32_t kBlr = 0xD63F0100;            // BLR X8
  const auto same = [](std::initializer_list<uint32_t> between) {
    std::vector<uint32_t> one = {Adrp(20, 1)};
    one.insert(one.end(), between.begin(), between.end());
    std::vector<uint32_t> other = one;
    one.push_back(Ldr(0, 20, 0x10));
    other.push_back(Ldr(0, 20, 0x18));
    PositionIndependentEncoder encoder("ARM-64");
    std::string encoded[2];
    int i = 0;
    for (const auto* words : {&one, &other}) {
      encoder.Reset();
      Address address = 0x1000;
      for (const uint32_t word : *words) {
        encoder.Append(address, Bytes(word), &encoded[i]);
        address += 4;
      }
      ++i;
    }
    return encoded[0] == encoded[1];
  };
  // Pushed and popped, around a call, and with X20 used for something else
  // in between.
  EXPECT_TRUE(same({kPushX20X19, kBlr, kMovX20X0, kPopX20X19}));
  EXPECT_TRUE(same({kSubSp32, kStpX20X19Sp16, kMovX20X0, kLdpX20X19Sp16,
                    kAddSp32}));
  EXPECT_TRUE(same({kSubSp32, kStrX20Sp16, kMovX20X0, kLdrX20Sp16, kAddSp32}));
  // Without the restore it holds what was moved there.
  EXPECT_FALSE(same({kPushX20X19, kMovX20X0}));
  // Restored from another place.
  EXPECT_FALSE(same({kSubSp32, kStpX20X19Sp16, kMovX20X0, kLdpX20X19Sp0}));
  // The place was written in between, all of it or a part.
  EXPECT_FALSE(same({kSubSp32, kStrX20Sp16, kStrX0Sp16, kLdrX20Sp16}));
  EXPECT_FALSE(same({kSubSp32, kStrX20Sp16, kStrW0Sp20, kLdrX20Sp16}));
  // The stack pointer went somewhere else, or up and down again: what was
  // below it in between is not what was stored there.
  EXPECT_FALSE(same({kSubSp32, kStrX20Sp16, kMovSpX29, kLdrX20Sp16}));
  EXPECT_FALSE(same({kSubSp32, kStrX20Sp16, kAddSp32, kBlr, kSubSp32,
                     kLdrX20Sp16}));
  // A function that moves the stack pointer by an amount it computes gets
  // it back from the frame pointer before it restores what it saved.
  constexpr uint32_t kAddX29Sp16 = 0x910043FD;  // ADD X29, SP, #16
  constexpr uint32_t kSubSpX29_16 = 0xD10043BF;  // SUB SP, X29, #16
  constexpr uint32_t kSubSpSpX9 = 0xCB2963FF;   // SUB SP, SP, X9
  constexpr uint32_t kMovX29X0 = 0xAA0003FD;    // MOV X29, X0
  EXPECT_TRUE(same({kSubSp32, kStpX20X19Sp16, kAddX29Sp16, kSubSpSpX9,
                    kStrX0Sp16, kMovX20X0, kBlr, kSubSpX29_16,
                    kLdpX20X19Sp16, kAddSp32}));
  // Not if the frame pointer was written in between, and not through the
  // stack pointer while it is somewhere else.
  EXPECT_FALSE(same({kSubSp32, kStpX20X19Sp16, kAddX29Sp16, kSubSpSpX9,
                     kMovX20X0, kMovX29X0, kSubSpX29_16, kLdpX20X19Sp16}));
  EXPECT_FALSE(same({kSubSp32, kStpX20X19Sp16, kAddX29Sp16, kSubSpSpX9,
                     kMovX20X0, kLdpX20X19Sp16}));
  // Nor from another place in the frame.
  EXPECT_FALSE(same({kSubSp32, kStpX20X19Sp16, kAddX29Sp16, kSubSpSpX9,
                     kMovX20X0, kMovSpX29, kLdpX20X19Sp16}));
  // Whatever else may write the frame pointer ends it: a system register
  // read into it, a vector load that moves it on.
  for (const uint32_t writes_x29 :
       {/* MRS X29, TPIDR_EL0 */ 0xD53BD05Du,
        /* LDR Q0, [X29], #16 */ 0x3CC107A0u,
        /* LDXP X0, X29, [X1] */ 0xC87F7420u,
        /* STXR W29, X0, [X1] */ 0xC81D7C20u}) {
    EXPECT_FALSE(same({kSubSp32, kStpX20X19Sp16, kAddX29Sp16, kSubSpSpX9,
                       kMovX20X0, writes_x29, kSubSpX29_16, kLdpX20X19Sp16}))
        << std::hex << writes_x29;
  }
  // A stack pointer taken from a register may be anywhere. Nothing stored
  // through it then, what was saved is still there; a store may have hit it.
  constexpr uint32_t kMovX21Sp = 0x910003F5;  // MOV X21, SP
  constexpr uint32_t kMovSpX21 = 0x910002BF;  // MOV SP, X21
  EXPECT_TRUE(same({kSubSp32, kStpX20X19Sp16, kAddX29Sp16, kMovX21Sp,
                    kSubSpSpX9, kMovX20X0, kMovSpX21, kSubSpX29_16,
                    kLdpX20X19Sp16, kAddSp32}));
  EXPECT_FALSE(same({kSubSp32, kStpX20X19Sp16, kAddX29Sp16, kMovX21Sp,
                     kSubSpSpX9, kMovX20X0, kMovSpX21, kStrX0Sp16,
                     kSubSpX29_16, kLdpX20X19Sp16, kAddSp32}));
  // A function called in between saves the frame pointer, has a frame of
  // its own and restores it.
  constexpr uint32_t kPushFrame = 0xA9BF7BFD;  // STP X29, X30, [SP, #-16]!
  constexpr uint32_t kPopFrame = 0xA8C17BFD;   // LDP X29, X30, [SP], #16
  constexpr uint32_t kMovX29Sp = 0x910003FD;   // MOV X29, SP
  EXPECT_TRUE(same({kSubSp32, kStpX20X19Sp16, kAddX29Sp16, kPushFrame,
                    kMovX29Sp, kMovX20X0, kPopFrame, kSubSpSpX9,
                    kSubSpX29_16, kLdpX20X19Sp16, kAddSp32}));
  EXPECT_FALSE(same({kSubSp32, kStpX20X19Sp16, kAddX29Sp16, kPushFrame,
                     kMovX29Sp, kMovX20X0, kAddSp32, kSubSpSpX9,
                     kSubSpX29_16, kLdpX20X19Sp16, kAddSp32}));
  // The other register of the pair was not a page and is none afterwards.
  PositionIndependentEncoder encoder("ARM-64");
  std::string out;
  Address address = 0x1000;
  for (const uint32_t word : {Adrp(20, 1), kPushX20X19, kPopX20X19}) {
    encoder.Append(address, Bytes(word), &out);
    address += 4;
  }
  EXPECT_EQ(encoder.page_registers(), uint32_t{1} << 20);
  EXPECT_TRUE(encoder.stack_unchanged());
  encoder.Append(address, Bytes(kPushX20X19), &out);
  EXPECT_FALSE(encoder.stack_unchanged());
}

// What stands in for an address is not something code does to the stack.
TEST(PositionIndependentEncoderTest, AddressesAreNotStackAccesses) {
  constexpr uint32_t kLdrX0Sp = 0xF94003E0;  // LDR X0, [SP]
  constexpr uint32_t kMovX0Sp = 0x910003E0;  // MOV X0, SP
  constexpr uint32_t kAdrX0 = 0x10000000 | 0x1234 << 5;
  EXPECT_THAT(Encode(0x1000, {Adrp(8, 1), Ldr(0, 8, 0x10)}),
              Ne(Encode(0x1000, {kLdrX0Sp})));
  EXPECT_THAT(Encode(0x1000, {kAdrX0}), Ne(Encode(0x1000, {kMovX0Sp})));
}

TEST(StableHashTest, CombineDependsOnOrder) {
  EXPECT_THAT(GetStableHash("abc"), Ne(GetStableHash("abd")));
  EXPECT_THAT(CombineStableHash(CombineStableHash(1, 2), 3),
              Ne(CombineStableHash(CombineStableHash(1, 3), 2)));
}

}  // namespace
}  // namespace security::bindiff
