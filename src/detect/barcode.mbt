// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// ArUco/fiducial marker sampling, 1D barcode edge-run decoding, and
// ISO/IEC 15415 & 15416 print-quality grading (`A`..`F`).

///|
/// Quality letter grade per ISO/IEC 15415 / 15416.
#derive(Eq, @debug.Debug)
pub(all) enum CodeGrade {
  A
  B
  C
  D
  F
}

///|
/// Structured barcode/matrix-code print quality report.
#derive(@debug.Debug)
pub(all) struct GradeReport {
  symbol_contrast : Double
  min_reflectance : Double
  modulation : Double
  edge_contrast : Double
  overall : CodeGrade
}

///|
/// Grade scalar score in `[0.0, 4.0]` to ISO letter grade.
fn score_to_grade(score : Double) -> CodeGrade {
  if score >= 3.5 {
    A
  } else if score >= 2.5 {
    B
  } else if score >= 1.5 {
    C
  } else if score >= 0.5 {
    D
  } else {
    F
  }
}

///|
/// Evaluates ISO/IEC 15416-style 1D scanline print quality from a luminance profile.
pub fn grade_code(profile : ArrayView[Double]) -> GradeReport {
  if profile.is_empty() {
    return {
      symbol_contrast: 0.0,
      min_reflectance: 0.0,
      modulation: 0.0,
      edge_contrast: 0.0,
      overall: F,
    }
  }
  let mut r_min = 1.0e30
  let mut r_max = -1.0e30
  let mut max_edge = 0.0
  for i in 0..<profile.length() {
    let v = profile[i]
    if v < r_min {
      r_min = v
    }
    if v > r_max {
      r_max = v
    }
    if i > 0 {
      let d = (v - profile[i - 1]).abs()
      if d > max_edge {
        max_edge = d
      }
    }
  }
  let sc = if r_max > r_min { (r_max - r_min) / 255.0 } else { 0.0 }
  let min_ref = r_min / 255.0
  let mod_v = if sc > 1.0e-6 { max_edge / 255.0 / sc } else { 0.0 }
  let ec = max_edge / 255.0
  let g_sc = if sc >= 0.7 {
    4.0
  } else if sc >= 0.55 {
    3.0
  } else if sc >= 0.4 {
    2.0
  } else if sc >= 0.2 {
    1.0
  } else {
    0.0
  }
  let g_mod = if mod_v >= 0.7 {
    4.0
  } else if mod_v >= 0.6 {
    3.0
  } else if mod_v >= 0.5 {
    2.0
  } else if mod_v >= 0.4 {
    1.0
  } else {
    0.0
  }
  let g_min = if min_ref <= 0.5 * (r_max / 255.0) { 4.0 } else { 0.0 }
  let worst = if g_sc <= g_mod && g_sc <= g_min {
    g_sc
  } else if g_mod <= g_min {
    g_mod
  } else {
    g_min
  }
  {
    symbol_contrast: sc,
    min_reflectance: min_ref,
    modulation: mod_v,
    edge_contrast: ec,
    overall: score_to_grade(worst),
  }
}

///|
/// Extracts bar/space run lengths from a 1D luminance profile at midpoint threshold.
pub fn barcode_runs(profile : ArrayView[Double]) -> Array[Int32] {
  if profile.is_empty() {
    return []
  }
  let mut lo = profile[0]
  let mut hi = profile[0]
  for v in profile {
    if v < lo {
      lo = v
    }
    if v > hi {
      hi = v
    }
  }
  let mid = 0.5 * (lo + hi)
  let runs : Array[Int32] = []
  let mut cur_dark = profile[0] < mid
  let mut cur_len : Int32 = 1
  for i in 1..<profile.length() {
    let dark = profile[i] < mid
    if dark == cur_dark {
      cur_len = cur_len + 1
    } else {
      runs.push(cur_len)
      cur_dark = dark
      cur_len = 1
    }
  }
  runs.push(cur_len)
  runs
}

///|
/// Samples an `n x n` binary fiducial marker grid (ArUco/AprilTag style) from a
/// rectified square image patch into a row-major `Bool` bit array (`true` = white).
pub fn sample_marker_bits(
  patch : @core.Mat,
  grid_n : Int32,
  thresh~ : Double = 128.0,
) -> Array[Bool] raise @core.Refused {
  if grid_n <= 0 {
    raise @core.Shape("sample_marker_bits requires positive grid_n")
  }
  let gn = grid_n.to_int()
  let h = patch.rows.to_int()
  let w = patch.cols.to_int()
  let bits : Array[Bool] = []
  for gy in 0..<gn {
    let y0 = gy * h / gn
    let y1 = (gy + 1) * h / gn
    for gx in 0..<gn {
      let x0 = gx * w / gn
      let x1 = (gx + 1) * w / gn
      let mut s = 0.0
      let mut cnt = 0.0
      for y in y0..<y1 {
        for x in x0..<x1 {
          s = s + patch.at(y, x, c=0)
          cnt = cnt + 1.0
        }
      }
      bits.push(if cnt > 0.0 { s / cnt >= thresh } else { false })
    }
  }
  bits
}

///|
/// Computes minimum Hamming distance between a sampled `n x n` marker bitmask
/// and a target marker bitmask over all four 90-degree rotations.
pub fn match_marker_rot(
  observed : ArrayView[Bool],
  expected : ArrayView[Bool],
  grid_n : Int32,
) -> (Int32, Int32) {
  let n = grid_n.to_int()
  if n <= 0 || observed.length() != n * n || expected.length() != n * n {
    return (0, n * n)
  }
  let mut best_rot = 0
  let mut best_dist = n * n + 1
  for rot in 0..<4 {
    let mut dist = 0
    for y in 0..<n {
      for x in 0..<n {
        let (ry, rx) = match rot {
          0 => (y, x)
          1 => (x, n - 1 - y)
          2 => (n - 1 - y, n - 1 - x)
          _ => (n - 1 - x, y)
        }
        if observed[ry * n + rx] != expected[y * n + x] {
          dist = dist + 1
        }
      }
    }
    if dist < best_dist {
      best_dist = dist
      best_rot = rot
    }
  }
  (best_rot, best_dist)
}

///|
/// Alias for ISO/IEC 15415 / 15416 quality grade letter.
pub type GradeLetter = CodeGrade

///|
/// Evaluates ISO/IEC 15416 multi-scanline print quality by averaging per-line
/// symbol contrast, minimum reflectance, modulation, and edge contrast, then
/// assigning the corresponding overall letter grade.
pub fn grade_iso(scanlines : ArrayView[ArrayView[Double]]) -> GradeReport {
  if scanlines.is_empty() {
    return grade_code([])
  }
  let mut sum_sc = 0.0
  let mut sum_min = 0.0
  let mut sum_mod = 0.0
  let mut sum_ec = 0.0
  let mut sum_score = 0.0
  for line in scanlines {
    let r = grade_code(line)
    sum_sc = sum_sc + r.symbol_contrast
    sum_min = sum_min + r.min_reflectance
    sum_mod = sum_mod + r.modulation
    sum_ec = sum_ec + r.edge_contrast
    let s = match r.overall {
      A => 4.0
      B => 3.0
      C => 2.0
      D => 1.0
      F => 0.0
    }
    sum_score = sum_score + s
  }
  let inv = 1.0 / scanlines.length().to_double()
  {
    symbol_contrast: sum_sc * inv,
    min_reflectance: sum_min * inv,
    modulation: sum_mod * inv,
    edge_contrast: sum_ec * inv,
    overall: score_to_grade(sum_score * inv),
  }
}
