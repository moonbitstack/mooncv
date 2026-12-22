// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Pure MoonBit GF(256) arithmetic (primitive poly 0x11D) and Reed-Solomon
// systematic encoding + syndrome verification for QR / DataMatrix matrix codes.

///|
/// Multiplies two elements in `GF(2^8)` modulo `0x11D` (QR / DataMatrix field).
pub fn gf256_mul(a : Int32, b : Int32) -> Int32 {
  let mut x = a & 0xFF
  let mut y = b & 0xFF
  let mut p = 0
  for _i in 0..<8 {
    if (y & 1) != 0 {
      p = p ^ x
    }
    let hi = x & 0x80
    x = (x << 1) & 0xFF
    if hi != 0 {
      x = x ^ 0x1D
    }
    y = y >> 1
  }
  p
}

///|
/// Raises `alpha = 2` to power `exp` in `GF(2^8)`.
pub fn gf256_exp(exp : Int32) -> Int32 {
  let mut e = exp % 255
  if e < 0 {
    e = e + 255
  }
  let mut v = 1
  for _i in 0..<e {
    v = gf256_mul(v, 2)
  }
  v
}

///|
/// Builds the degree-`ec_len` Reed-Solomon generator polynomial over `GF(2^8)`.
fn rs_generator(ec_len : Int32) -> Array[Int32] {
  let mut g : Array[Int32] = [1]
  for i in 0..<ec_len {
    let root = gf256_exp(i)
    let next = Array::make(g.length() + 1, 0)
    for j in 0..<g.length() {
      next[j] = next[j] ^ g[j]
      next[j + 1] = next[j + 1] ^ gf256_mul(g[j], root)
    }
    g = next
  }
  g
}

///|
/// Encodes `msg` bytes appending `ec_len` Reed-Solomon error-correction bytes.
pub fn rs_encode(msg : ArrayView[Byte], ec_len : Int32) -> Array[Byte] {
  let g = rs_generator(ec_len)
  let rem = Array::make(ec_len, 0)
  for b in msg {
    let factor = b.to_int() ^ rem[0]
    for j in 0..<(ec_len - 1) {
      rem[j] = rem[j + 1] ^ gf256_mul(g[j + 1], factor)
    }
    rem[ec_len - 1] = gf256_mul(g[ec_len], factor)
  }
  let out : Array[Byte] = []
  for b in msg {
    out.push(b)
  }
  for r in rem {
    out.push(r.to_byte())
  }
  out
}

///|
/// Computes the `ec_len` Reed-Solomon syndrome values for a received codeword.
/// Returns all zeros iff no errors were detected.
pub fn rs_syndromes(codeword : ArrayView[Byte], ec_len : Int32) -> Array[Int32] {
  let syn = Array::make(ec_len, 0)
  for i in 0..<ec_len {
    let root = gf256_exp(i)
    let mut acc = 0
    for b in codeword {
      acc = gf256_mul(acc, root) ^ b.to_int()
    }
    syn[i] = acc
  }
  syn
}

///|
/// Returns `true` when every syndrome of `codeword` is zero.
pub fn rs_verify(codeword : ArrayView[Byte], ec_len : Int32) -> Bool {
  for s in rs_syndromes(codeword, ec_len) {
    if s != 0 {
      return false
    }
  }
  true
}
