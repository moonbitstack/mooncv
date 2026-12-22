// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Zero-mean normalized cross-correlation (ECC-style) metric and translational
// image registration for illumination-invariant alignment.

///|
/// Computes normalized zero-mean correlation coefficient (ECC) between two
/// equal-size grayscale images (`[-1.0, 1.0]`).
pub fn ecc_score(a : @core.Mat, b : @core.Mat) -> Double raise @core.Refused {
  if a.rows != b.rows || a.cols != b.cols {
    raise @core.Shape("ecc_score requires matching dimensions")
  }
  let h = a.rows.to_int()
  let w = a.cols.to_int()
  let n = (h * w).to_double()
  if n == 0.0 {
    return 0.0
  }
  let mut ma = 0.0
  let mut mb = 0.0
  for y in 0..<h {
    for x in 0..<w {
      ma = ma + a.at(y, x, c=0)
      mb = mb + b.at(y, x, c=0)
    }
  }
  ma = ma / n
  mb = mb / n
  let mut num = 0.0
  let mut da = 0.0
  let mut db = 0.0
  for y in 0..<h {
    for x in 0..<w {
      let va = a.at(y, x, c=0) - ma
      let vb = b.at(y, x, c=0) - mb
      num = num + va * vb
      da = da + va * va
      db = db + vb * vb
    }
  }
  let denom = (da * db).sqrt()
  if denom <= 1.0e-12 {
    0.0
  } else {
    num / denom
  }
}

///|
/// Aligns `moving` to `template` by integer shift maximizing ECC score within
/// `[-max_shift, max_shift]`.
pub fn align_ecc_shift(
  template : @core.Mat,
  moving : @core.Mat,
  max_shift~ : Int32 = 4,
) -> (Int32, Int32, Double) raise @core.Refused {
  let h = template.rows.to_int()
  let w = template.cols.to_int()
  let ms = max_shift.to_int()
  let mut best_dx = 0
  let mut best_dy = 0
  let mut best_sc = -2.0
  for dy = -ms; dy <= ms; dy = dy + 1 {
    for dx = -ms; dx <= ms; dx = dx + 1 {
      let shifted = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
      for y in 0..<h {
        let sy = y - dy
        let cy = if sy < 0 { 0 } else if sy >= h { h - 1 } else { sy }
        for x in 0..<w {
          let sx = x - dx
          let cx = if sx < 0 { 0 } else if sx >= w { w - 1 } else { sx }
          shifted.set(y, x, moving.at(cy, cx, c=0), c=0)
        }
      }
      let sc = ecc_score(template, shifted)
      if sc > best_sc {
        best_sc = sc
        best_dx = dx
        best_dy = dy
      }
    }
  }
  (best_dx, best_dy, best_sc)
}
