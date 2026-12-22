// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Histogram computation, global equalization, and 1D Earth Mover's Distance.

///|
/// Computes a `bins`-bucket histogram over `[0, 256)` for single-channel `gray`.
pub fn calc_hist(
  gray : @core.Mat,
  bins~ : Int32 = 256,
) -> Array[Int32] raise @core.Refused {
  let b = if bins < 1 { 1 } else { bins.to_int() }
  let hist = Array::make(b, 0)
  for y in 0..<gray.rows.to_int() {
    for x in 0..<gray.cols.to_int() {
      let v = gray.at(y, x, c=0)
      let idx = (v * b.to_double() / 256.0).floor().to_int()
      let ci = if idx < 0 { 0 } else if idx >= b { b - 1 } else { idx }
      hist[ci] = hist[ci] + 1
    }
  }
  hist
}

///|
/// Applies global histogram equalization to a single-channel 8-bit scale `Mat`.
pub fn equalize_hist(gray : @core.Mat) -> @core.Mat raise @core.Refused {
  let hist = calc_hist(gray, bins=256)
  let total = (gray.rows * gray.cols).to_double()
  if total == 0.0 {
    return gray.clone()
  }
  let cdf = Array::make(256, 0.0)
  let mut acc = 0.0
  let mut cdf_min = -1.0
  for i in 0..<256 {
    acc = acc + hist[i].to_double()
    cdf[i] = acc
    if cdf_min < 0.0 && acc > 0.0 {
      cdf_min = acc
    }
  }
  let denom = total - cdf_min
  let out = @core.Mat::zeros(gray.rows, gray.cols, channels=1, depth=@core.U8)
  for y in 0..<gray.rows.to_int() {
    for x in 0..<gray.cols.to_int() {
      let v = gray.at(y, x, c=0).round().to_int()
      let ci = if v < 0 { 0 } else if v > 255 { 255 } else { v }
      let eq = if denom <= 0.0 {
        ci.to_double()
      } else {
        (cdf[ci] - cdf_min) * 255.0 / denom
      }
      out.set(y, x, eq)
    }
  }
  out
}

///|
/// Computes the exact 1D Earth Mover's Distance (Wasserstein-1) between two
/// equal-length non-negative histograms.
pub fn emd_1d(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut diff = 0.0
  let mut total = 0.0
  for i in 0..<n {
    diff = diff + (a[i] - b[i])
    total = total + diff.abs()
  }
  total
}
