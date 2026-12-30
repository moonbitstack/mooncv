// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Z3 formal proofs for RLE masks, neuromorphic event-stream binning,
// camera-center inversion, and 4D batch tensor offsets.

///|
/// Splitting a foreground RLE mask run of length `n` at offset `k` conserves total area.
pub fn rle_area_conserved(
  n : Int32,
  k : Int32,
) -> Bool where {
  proof_require: n >= 0 && k >= 0 && k <= n && n < 1000000,
  proof_ensure: r => r,
} {
  k + (n - k) == n
}

///|
/// Adjacent RLE runs encode non-overlapping half-open intervals whose lengths sum cleanly.
pub fn rle_two_run_total(
  off1 : Int32,
  len1 : Int32,
  gap : Int32,
  len2 : Int32,
) -> Int32 where {
  proof_require: off1 >= 0 &&
  len1 >= 0 &&
  gap >= 0 &&
  len2 >= 0 &&
  off1 < 100000 &&
  len1 < 100000 &&
  gap < 100000 &&
  len2 < 100000,
  proof_ensure: r => r == len1 + len2,
} {
  let end1 = off1 + len1
  let start2 = end1 + gap
  let end2 = start2 + len2
  end1 - off1 + (end2 - start2)
}

///|
/// Neuromorphic event timestamp `t` maps to a valid bin index in `[0, bins - 1]`.
pub fn event_bin_in_bounds(
  t : Int32,
  t0 : Int32,
  dt : Int32,
  bins : Int32,
) -> Int32 where {
  proof_require: bins > 0 &&
  dt > 0 &&
  t0 >= 0 &&
  t >= t0 &&
  t0 < 1000000 &&
  dt < 1000 &&
  bins < 1000 &&
  t < t0 + bins * dt,
  proof_ensure: r => 0 <= r && r < bins,
} {
  (t - t0) / dt
}

///|
/// Two consecutive event-stream windows `[t0, t0+dt)` and `[t0+dt, t0+2*dt)` partition without overlap.
pub fn event_window_disjoint(
  t0 : Int32,
  dt : Int32,
  t : Int32,
) -> Bool where {
  proof_require: t0 >= 0 && dt > 0 && t0 < 1000000 && dt < 100000,
  proof_ensure: r => r,
} {
  let in_first = t >= t0 && t < t0 + dt
  let in_second = t >= t0 + dt && t < t0 + 2 * dt
  !(in_first && in_second)
}

///|
/// 1D translation camera center involution: `-( -c ) == c`.
pub fn camera_center_involution(
  c : Int32,
) -> Int32 where {
  proof_require: c > -1000000 && c < 1000000,
  proof_ensure: r => r == c,
} {
  let t = -c
  -t
}

///|
/// 2D batch-channel plane index `b * c_sz + c` stays in `[0, b_sz * c_sz - 1]`.
pub fn batch_plane_offset_safe(
  b : Int32,
  c : Int32,
  b_sz : Int32,
  c_sz : Int32,
) -> Bool where {
  proof_require: b_sz > 0 &&
  c_sz > 0 &&
  b_sz <= 1024 &&
  c_sz <= 256 &&
  0 <= b &&
  b < b_sz &&
  0 <= c &&
  c < c_sz,
  proof_ensure: r => r,
} {
  let idx = b * c_sz + c
  idx >= 0 && idx < b_sz * c_sz
}

///|
/// 2D spatial pixel index `y * w + x` stays in `[0, h * w - 1]`.
pub fn batch_pixel_offset_safe(
  y : Int32,
  x : Int32,
  h : Int32,
  w : Int32,
) -> Bool where {
  proof_require: h > 0 &&
  w > 0 &&
  h <= 1024 &&
  w <= 256 &&
  0 <= y &&
  y < h &&
  0 <= x &&
  x < w,
  proof_ensure: r => r,
} {
  let idx = y * w + x
  idx >= 0 && idx < h * w
}
