// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// RLE chord length `x1 - x0 + 1` is strictly positive for valid runs.
pub fn chord_len_pos(
  x0 : Int32,
  x1 : Int32,
) -> Int32 where {
  proof_require: x0 >= 0 && x1 >= x0 && x1 < 1000000,
  proof_ensure: r => r >= 1,
} {
  x1 - x0 + 1
}

///|
/// Two canonical RLE chords on the same row are disjoint when `a_x1 < b_x0`.
pub fn chords_disjoint_ordered(
  a_x0 : Int32,
  a_x1 : Int32,
  b_x0 : Int32,
  b_x1 : Int32,
) -> Bool where {
  proof_require: a_x0 >= 0 && a_x1 >= a_x0 && a_x1 < b_x0 && b_x1 >= b_x0,
  proof_ensure: r => r,
} {
  a_x1 < b_x0 && a_x0 < b_x1
}

///|
/// De Morgan duality law on binary region membership bits (`0` or `1`).
pub fn demorgan_region_bit(
  a : Int32,
  b : Int32,
) -> Bool where {
  proof_require: (a == 0 || a == 1) && (b == 0 || b == 1),
  proof_ensure: r => r,
} {
  let union_ab = if a == 1 || b == 1 { 1 } else { 0 }
  let lhs = 1 - union_ab
  let rhs = if 1 - a == 1 && 1 - b == 1 { 1 } else { 0 }
  lhs == rhs
}

///|
/// Symmetric difference of a region bit with itself is identically empty (`0`).
pub fn region_xor_self_zero(
  a : Int32,
) -> Int32 where {
  proof_require: a == 0 || a == 1,
  proof_ensure: r => r == 0,
} {
  let diff1 = if a == 1 && 1 - a == 1 { 1 } else { 0 }
  let diff2 = if 1 - a == 1 && a == 1 { 1 } else { 0 }
  if diff1 == 1 || diff2 == 1 {
    1
  } else {
    0
  }
}
