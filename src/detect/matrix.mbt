// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Pure MoonBit GF(256) arithmetic (primitive poly 0x11D), Reed-Solomon
// systematic encoding, syndrome verification, and full Berlekamp-Massey +
// Chien search + Forney error-correcting decoding (`rs_decode`), plus the
// open `CodeReader` trait for matrix/barcode decoders.

///|
/// Open contract for 2D matrix code and 1D barcode readers.
pub(open) trait CodeReader {
  fn read_code(Self, @core.Mat) -> String? raise @core.Refused
}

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
/// Multiplicative inverse in `GF(2^8)` via Fermat's little theorem (`a^254`).
pub fn gf256_inv(a : Int32) -> Int32 raise @core.Refused {
  let x = a & 0xFF
  if x == 0 {
    raise @core.Singular("gf256_inv of zero")
  }
  let mut base = x
  let mut exp = 254
  let mut res = 1
  while exp > 0 {
    if (exp & 1) != 0 {
      res = gf256_mul(res, base)
    }
    base = gf256_mul(base, base)
    exp = exp >> 1
  }
  res
}

///|
/// Division `a / b` in `GF(2^8)`.
pub fn gf256_div(a : Int32, b : Int32) -> Int32 raise @core.Refused {
  if (a & 0xFF) == 0 {
    return 0
  }
  gf256_mul(a, gf256_inv(b))
}

///|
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

///|
/// Evaluates polynomial `p(x) = sum p[k] * x^k` in `GF(2^8)`.
fn poly_eval_gf(p : Array[Int32], x : Int32) -> Int32 {
  let mut acc = 0
  let mut i = p.length() - 1
  while i >= 0 {
    acc = gf256_mul(acc, x) ^ p[i]
    i = i - 1
  }
  acc
}

///|
/// Corrects up to `ec_len / 2` byte errors in `codeword` using Berlekamp-Massey,
/// Chien search, and Forney's formula. Returns the corrected codeword.
pub fn rs_decode(
  codeword : ArrayView[Byte],
  ec_len : Int32,
) -> Array[Byte] raise @core.Refused {
  let n = codeword.length()
  let ecl = ec_len.to_int()
  if n <= ecl || ecl <= 0 {
    raise @core.Shape("rs_decode requires codeword length > ec_len > 0")
  }
  let syn = rs_syndromes(codeword, ec_len)
  let mut all_zero = true
  for s in syn {
    if s != 0 {
      all_zero = false
    }
  }
  let out = Array::makei(n, i => codeword[i])
  if all_zero {
    return out
  }
  // Berlekamp-Massey: error locator polynomial sigma(x) (ascending degree)
  let sigma : Array[Int32] = [1]
  let mut b_poly : Array[Int32] = [1]
  let mut l_reg = 0
  let mut m_step = 1
  let mut b_val = 1
  for r in 0..<ecl {
    let mut delta = syn[r]
    for i in 1..<=l_reg {
      if i < sigma.length() {
        delta = delta ^ gf256_mul(sigma[i], syn[r - i])
      }
    }
    if delta == 0 {
      m_step = m_step + 1
    } else {
      let coef = gf256_div(delta, b_val)
      let t = sigma.copy()
      let need = b_poly.length() + m_step
      while sigma.length() < need {
        sigma.push(0)
      }
      for i in 0..<b_poly.length() {
        sigma[i + m_step] = sigma[i + m_step] ^ gf256_mul(coef, b_poly[i])
      }
      if 2 * l_reg <= r {
        l_reg = r + 1 - l_reg
        b_poly = t
        b_val = delta
        m_step = 1
      } else {
        m_step = m_step + 1
      }
    }
  }
  while sigma.length() > 1 && sigma[sigma.length() - 1] == 0 {
    ignore(sigma.pop())
  }
  let num_err = sigma.length() - 1
  if num_err > ecl / 2 {
    raise @core.Runtime("rs_decode: too many errors to correct")
  }
  // Chien search: find positions j where sigma(alpha^{-j}) == 0
  let err_pos : Array[Int32] = []
  for j in 0..<n {
    let x_inv = gf256_exp(-j)
    if poly_eval_gf(sigma, x_inv) == 0 {
      err_pos.push(n - 1 - j)
    }
  }
  if err_pos.length() != num_err {
    raise @core.Runtime("rs_decode: locator roots mismatch")
  }
  // Error evaluator omega(x) = S(x) * sigma(x) mod x^{ec_len}
  let omega = Array::make(ecl, 0)
  for i in 0..<ecl {
    for j in 0..<sigma.length() {
      if i + j < ecl {
        omega[i + j] = omega[i + j] ^ gf256_mul(syn[i], sigma[j])
      }
    }
  }
  // Formal derivative sigma'(x) in char 2: only odd powers survive
  let dsigma = Array::make(sigma.length(), 0)
  let mut k = 1
  while k < sigma.length() {
    dsigma[k - 1] = sigma[k]
    k = k + 2
  }
  // Forney formula (first consecutive root = 0 -> X_k * omega(X_k^{-1}) / sigma'(X_k^{-1}))
  for idx in err_pos {
    let j = n - 1 - idx
    let x_pos = gf256_exp(j)
    let x_inv = gf256_exp(-j)
    let num = gf256_mul(x_pos, poly_eval_gf(omega, x_inv))
    let den = poly_eval_gf(dsigma, x_inv)
    if den == 0 {
      raise @core.Singular("rs_decode: zero derivative denominator")
    }
    let mag = gf256_div(num, den)
    out[idx] = (out[idx].to_int() ^ mag).to_byte()
  }
  if !rs_verify(out[:], ec_len) {
    raise @core.Runtime("rs_decode: post-correction syndrome non-zero")
  }
  out
}
