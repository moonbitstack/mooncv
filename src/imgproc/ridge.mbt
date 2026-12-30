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

///|
fn hessian_eigs(
  gray : @core.Mat,
  y : Int32,
  x : Int32,
) -> (Double, Double) raise @core.Refused {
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
  (l1, l2)
}

///|
/// Sato (1998) single-scale tubeness filter for bright or dark ridges.
pub fn sato_tubeness(
  gray : @core.Mat,
  black_ridges~ : Bool = true,
) -> @core.Mat raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  let sign = if black_ridges { 1.0 } else { -1.0 }
  for y = 1; y < h - 1; y = y + 1 {
    for x = 1; x < w - 1; x = x + 1 {
      let (l1_raw, l2_raw) = hessian_eigs(gray, y, x)
      let l1 = sign * l1_raw
      let l2 = sign * l2_raw
      if l2 > 0.0 {
        let resp = if l1 <= 0.0 {
          l2 * @math.exp(-(l1 * l1) / (2.0 * 0.5 * 0.5 * l2 * l2))
        } else {
          l2 * @math.exp(-(l1 * l1) / (2.0 * 2.0 * 2.0 * l2 * l2))
        }
        out.set(y, x, resp, c=0)
      }
    }
  }
  out
}

///|
/// Meijering (2004) neuriteness filter using modified Hessian eigenvalues.
pub fn meijering_neuriteness(
  gray : @core.Mat,
  alpha~ : Double = -1.0 / 3.0,
) -> @core.Mat raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  let mut max_abs = 0.0
  let vals = Array::make(h * w, 0.0)
  for y = 1; y < h - 1; y = y + 1 {
    for x = 1; x < w - 1; x = x + 1 {
      let (l1, l2) = hessian_eigs(gray, y, x)
      let lp1 = l1 + alpha * l2
      let lp2 = l2 + alpha * l1
      let lam = if lp1.abs() >= lp2.abs() { lp1 } else { lp2 }
      vals[y * w + x] = lam
      if lam < 0.0 && -lam > max_abs {
        max_abs = -lam
      }
    }
  }
  if max_abs > 1.0e-12 {
    for y = 1; y < h - 1; y = y + 1 {
      for x = 1; x < w - 1; x = x + 1 {
        let v = vals[y * w + x]
        if v < 0.0 {
          out.set(y, x, -v / max_abs, c=0)
        }
      }
    }
  }
  out
}

///|
/// Determinant of the 2D Hessian matrix at each interior pixel.
pub fn hessian_response(gray : @core.Mat) -> @core.Mat raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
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
      out.set(y, x, dxx * dyy - dxy * dxy, c=0)
    }
  }
  out
}
