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
#include <string>

#include "third_party/absl/strings/string_view.h"
#include "third_party/zynamics/binexport/util/types.h"

namespace security::bindiff {

// Rewrites the bytes of a function's instructions so that they no longer
// depend on where the function or the code and data it refers to were placed.
// Unchanged code then has the same bytes in two builds of a binary, which raw
// bytes almost never have: inserting a single instruction anywhere moves the
// distance encoded in every later call.
//
// Only AArch64 is rewritten. Other architectures pass through unchanged.
class PositionIndependentEncoder {
 public:
  // `architecture_name` is the architecture from the BinExport meta
  // information, such as "ARM-64".
  explicit PositionIndependentEncoder(absl::string_view architecture_name);

  // True if Append() removes position dependent fields for this architecture.
  bool position_independent() const { return aarch64_; }

  // Starts a new function.
  void Reset() { page_registers_ = 0; }

  // Appends the instruction at `address` to `out`. Instructions of a function
  // have to be passed in address order. If the instruction branches directly
  // to another address without being a call, that address is returned.
  std::optional<Address> Append(Address address, absl::string_view raw_bytes,
                                std::string* out);

 private:
  std::optional<Address> AppendWord(Address address,
                                    absl::string_view raw_bytes,
                                    std::string* out);

  bool aarch64_;
  // Bit n is set while Xn holds the page address an ADRP computed.
  uint32_t page_registers_ = 0;
};

// A 64-bit FNV-1a hash. Unlike absl::Hash the result is the same in every
// process, which keeps the order of matching reproducible.
uint64_t GetStableHash(absl::string_view data);

// Folds `value` into `seed`.
uint64_t CombineStableHash(uint64_t seed, uint64_t value);

}  // namespace security::bindiff

#endif  // POSITION_INDEPENDENT_H_
