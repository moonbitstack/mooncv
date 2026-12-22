// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Hessian-based multi-scale ridge and vesselness filtering (Frangi / Sato).

///|
/// Computes 2D Frangi vesselness response from second-order central differences
/// (Hessian eigenvalues `|l1| <= |l2|`).
pub fn frangi_vesselness(
  gray : @core.Mat,
  beta~ : Double = 0.5,
  c~ : Double = 15.0,
) -> @core.Mat raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  let two_b2 = 2.0 * beta * beta
  let two_c2 = 2.0 * c * c
  for y = 1; y < h - 1; y = y + 1 {
    for x = 1; x < w - 1; x = x + 1 {
      let c0 = gray.at(y, x, c=0)
      let dxx = gray.at(y, x + 1, c=0) - 2.0 * c0 + gray.at(y, x - 1, c=0)
      let dyy = gray.at(y + 1, x, c=0) - 2.0 * c0 + gray.at(y - 1, x, c=0)
      let dxy = 0.25 *
        (
          gray.at(y + 1, x + 1, c=0) -
          gray.at(y + 1, x - 1, c=0) -
          gray.at(y - 1, x + 1, c=0) +
          gray.at(y - 1, x - 1, c=0)
        )
      let tr = dxx + dyy
      let disc = ((dxx - dyy) * (dxx - dyy) + 4.0 * dxy * dxy).sqrt()
      let mut l1 = 0.5 * (tr - disc)
      let mut l2 = 0.5 * (tr + disc)
      if l1.abs() > l2.abs() {
        let tmp = l1
        l1 = l2
        l2 = tmp
      }
      if l2 < 0.0 {
        let rb = l1 / l2
        let s2 = l1 * l1 + l2 * l2
        let resp = @math.exp(-(rb * rb) / two_b2) *
          (1.0 - @math.exp(-s2 / two_c2))
        out.set(y, x, resp, c=0)
      }
    }
  }
  out
}
