// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Hessian saddle-point chessboard corner detection and planar focal estimation.

///|
/// Detects chessboard-like saddle corners using negative Hessian determinant
/// (`I_xx * I_yy - I_xy^2 < 0`) with local non-maximum suppression.
pub fn find_saddle_corners(
  gray : @core.Mat,
  min_response~ : Double = 50.0,
  max_corners~ : Int32 = 100,
) -> Array[@imgproc.Point2f] raise @core.Refused {
  let smooth = @imgproc.gaussian_blur(gray, ksize=3, sigma=1.0)
  let h = smooth.rows.to_int()
  let w = smooth.cols.to_int()
  let resp = Array::make(h * w, 0.0)
  for y in 2..<(h - 2) {
    for x in 2..<(w - 2) {
      let ixx = smooth.at(y, x + 1) -
        2.0 * smooth.at(y, x) +
        smooth.at(y, x - 1)
      let iyy = smooth.at(y + 1, x) -
        2.0 * smooth.at(y, x) +
        smooth.at(y - 1, x)
      let ixy = 0.25 *
        (
          smooth.at(y + 1, x + 1) -
          smooth.at(y + 1, x - 1) -
          smooth.at(y - 1, x + 1) +
          smooth.at(y - 1, x - 1)
        )
      let det = ixx * iyy - ixy * ixy
      if det < -min_response {
        resp[y * w + x] = -det
      }
    }
  }
  let cands : Array[(Double, Double, Double)] = []
  for y in 2..<(h - 2) {
    for x in 2..<(w - 2) {
      let r = resp[y * w + x]
      if r <= 0.0 {
        continue
      }
      let mut is_max = true
      for dy = -1; dy <= 1; dy = dy + 1 {
        for dx = -1; dx <= 1; dx = dx + 1 {
          if resp[(y + dy) * w + (x + dx)] > r {
            is_max = false
          }
        }
      }
      if is_max {
        cands.push((x.to_double(), y.to_double(), r))
      }
    }
  }
  cands.sort_by(fn(a, b) { b.2.compare(a.2) })
  let lim = if cands.length() < max_corners.to_int() {
    cands.length()
  } else {
    max_corners.to_int()
  }
  let out : Array[@imgproc.Point2f] = []
  for i in 0..<lim {
    out.push({ x: cands[i].0, y: cands[i].1, })
  }
  out
}

///|
/// Estimates isotropic focal length from a centered planar homography using
/// the orthogonality constraint `h1^T omega h2 = 0`.
pub fn calibrate_planar_focal(
  h : Array[Double],
  cx : Double,
  cy : Double,
) -> Double raise @core.Refused {
  if h.length() != 9 {
    raise @core.Shape("calibrate_planar_focal expects 3x3 homography")
  }
  let h0 = h[0] - cx * h[6]
  let h1 = h[1] - cx * h[7]
  let h3 = h[3] - cy * h[6]
  let h4 = h[4] - cy * h[7]
  let num = -(h0 * h1 + h3 * h4)
  let den = h[6] * h[7]
  if den.abs() < 1.0e-12 || num / den <= 0.0 {
    raise @core.Singular("degenerate homography for focal estimation")
  }
  (num / den).sqrt()
}
