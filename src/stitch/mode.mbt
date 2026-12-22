// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Panorama vs planar scan stitching modes and horizon wave correction.

///|
/// High-level stitching geometry model.
#derive(Eq, @debug.Debug)
pub(all) enum StitchMode {
  Panorama
  Scans
}

///|
/// Computes horizon-leveling tilt offsets from a sequence of camera yaw/pitch
/// angle pairs `(yaw, pitch)` by removing linear drift across the sequence.
pub fn wave_correct(
  angles : ArrayView[(Double, Double)],
) -> Array[(Double, Double)] {
  let n = angles.length()
  if n <= 1 {
    let out : Array[(Double, Double)] = []
    for a in angles {
      out.push(a)
    }
    return out
  }
  let mut mean_pitch = 0.0
  for a in angles {
    mean_pitch = mean_pitch + a.1
  }
  mean_pitch = mean_pitch / n.to_double()
  let mut sum_x = 0.0
  let mut sum_y = 0.0
  let mut sum_xx = 0.0
  let mut sum_xy = 0.0
  for i in 0..<n {
    let x = i.to_double()
    let y = angles[i].1 - mean_pitch
    sum_x = sum_x + x
    sum_y = sum_y + y
    sum_xx = sum_xx + x * x
    sum_xy = sum_xy + x * y
  }
  let denom = n.to_double() * sum_xx - sum_x * sum_x
  let slope = if denom.abs() > 1.0e-12 {
    (n.to_double() * sum_xy - sum_x * sum_y) / denom
  } else {
    0.0
  }
  let intercept = (sum_y - slope * sum_x) / n.to_double()
  let out : Array[(Double, Double)] = []
  for i in 0..<n {
    let x = i.to_double()
    let residual = angles[i].1 - (mean_pitch + slope * x + intercept)
    out.push((angles[i].0, residual))
  }
  out
}

///|
/// End-to-end two-frame horizontal stitch applying gain compensation, seam
/// finding, and blending according to `mode`.
pub fn stitch_pair(
  left : @core.Mat,
  right : @core.Mat,
  overlap : Int32,
  mode~ : StitchMode = Panorama,
  bands~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  let (_, right_adj) = compensate_gain(left, right, overlap)
  match mode {
    Scans => {
      let seam = find_seam_dp(left, right_adj, overlap)
      blend_along_seam_x(left, right_adj, overlap, seam[:])
    }
    Panorama => multi_band_blend_x(left, right_adj, overlap, bands~)
  }
}
