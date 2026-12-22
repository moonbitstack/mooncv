// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Eye aspect ratio (EAR) blink detection, iris gaze estimation, horizon angle
// estimation, and feathered RGBA subject cutout.

///|
fn dist2d(a : (Double, Double), b : (Double, Double)) -> Double {
  let dx = a.0 - b.0
  let dy = a.1 - b.1
  (dx * dx + dy * dy).sqrt()
}

///|
/// Computes the standard 6-point Eye Aspect Ratio (EAR) used for blink detection.
/// Landmarks follow `[p1, p2, p3, p4, p5, p6]` ordered around the eye contour.
pub fn ear_score(pts : ArrayView[(Double, Double)]) -> Double {
  if pts.length() < 6 {
    return 0.0
  }
  let v1 = dist2d(pts[1], pts[5])
  let v2 = dist2d(pts[2], pts[4])
  let h = dist2d(pts[0], pts[3])
  if h < 1.0e-9 {
    0.0
  } else {
    (v1 + v2) / (2.0 * h)
  }
}

///|
/// Estimates normalized 2D iris gaze offset `(gx, gy)` inside `[-1, 1]` from
/// iris center relative to eye bounding corners `(left, right)` and lid height.
pub fn iris_gaze(
  iris : (Double, Double),
  left_corner : (Double, Double),
  right_corner : (Double, Double),
  lid_span : Double,
) -> (Double, Double) {
  let cx = 0.5 * (left_corner.0 + right_corner.0)
  let cy = 0.5 * (left_corner.1 + right_corner.1)
  let half_w = 0.5 * dist2d(left_corner, right_corner)
  let half_h = 0.5 * lid_span
  let gx = if half_w > 1.0e-9 { (iris.0 - cx) / half_w } else { 0.0 }
  let gy = if half_h > 1.0e-9 { (iris.1 - cy) / half_h } else { 0.0 }
  (gx, gy)
}

///|
/// Estimates dominant scene horizon tilt angle in radians via gradient-orientation
/// principal direction over strong near-vertical gradients.
pub fn detect_horizon(
  gray : @core.Mat,
  min_mag~ : Double = 20.0,
) -> Double raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let mut sum_sin = 0.0
  let mut sum_cos = 0.0
  for y in 1..<(h - 1) {
    for x in 1..<(w - 1) {
      let gx = gray.at(y, x + 1, c=0) - gray.at(y, x - 1, c=0)
      let gy = gray.at(y + 1, x, c=0) - gray.at(y - 1, x, c=0)
      let mag = (gx * gx + gy * gy).sqrt()
      if mag >= min_mag && gy.abs() >= gx.abs() {
        let ang = @math.atan2(gx, gy)
        sum_sin = sum_sin + mag * @math.sin(2.0 * ang)
        sum_cos = sum_cos + mag * @math.cos(2.0 * ang)
      }
    }
  }
  0.5 * @math.atan2(sum_sin, sum_cos)
}

///|
/// Produces a 4-channel RGBA subject cutout from an RGB/Gray image and a soft
/// alpha matte in `[0, 1]`.
pub fn subject_cutout(
  src : @core.Mat,
  alpha : @core.Mat,
) -> @core.Mat raise @core.Refused {
  if src.rows != alpha.rows || src.cols != alpha.cols {
    raise @core.Shape("subject_cutout requires matching image and alpha sizes")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let out = @core.Mat::zeros(h, w, channels=4, depth=@core.U8)
  for y in 0..<h {
    for x in 0..<w {
      let (r, g, b) = if src.channels >= 3 {
        (src.at(y, x, c=0), src.at(y, x, c=1), src.at(y, x, c=2))
      } else {
        let v = src.at(y, x, c=0)
        (v, v, v)
      }
      let a = alpha.at(y, x, c=0)
      let ac = if a < 0.0 { 0.0 } else if a > 1.0 { 1.0 } else { a }
      out.set(y, x, r, c=0)
      out.set(y, x, g, c=1)
      out.set(y, x, b, c=2)
      out.set(y, x, ac * 255.0, c=3)
    }
  }
  out
}
