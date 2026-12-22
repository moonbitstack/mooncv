// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Subpixel 1D/2D profile edge & ridge peak localization (`edges_sub_pix`) using
// quadratic Taylor zero-crossing interpolation.

///|
/// Subpixel edge or ridge point with position `(x, y)` and gradient response.
#derive(Eq, @debug.Debug)
pub(all) struct SubpixPoint {
  x : Double
  y : Double
  response : Double
}

///|
/// Localizes a subpixel peak index in a 1D signal via three-point quadratic fit.
pub fn subpix_peak_1d(signal : ArrayView[Double], index : Int32) -> Double {
  let i = index.to_int()
  if i <= 0 || i >= signal.length() - 1 {
    return i.to_double()
  }
  let y0 = signal[i - 1]
  let y1 = signal[i]
  let y2 = signal[i + 1]
  let denom = y0 - 2.0 * y1 + y2
  if denom.abs() < 1.0e-12 {
    return i.to_double()
  }
  let shift = 0.5 * (y0 - y2) / denom
  let clamped = if shift < -0.5 {
    -0.5
  } else if shift > 0.5 {
    0.5
  } else {
    shift
  }
  i.to_double() + clamped
}

///|
/// Extracts horizontal subpixel edge locations along every row of `gray` where
/// the absolute finite-difference gradient exceeds `thresh` and forms a local max.
pub fn edges_sub_pix(
  gray : @core.Mat,
  thresh~ : Double = 20.0,
) -> Array[SubpixPoint] raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let out : Array[SubpixPoint] = []
  if w < 5 {
    return out
  }
  let grad = Array::make(w, 0.0)
  for y in 0..<h {
    for x in 1..<(w - 1) {
      grad[x] = (0.5 * (gray.at(y, x + 1) - gray.at(y, x - 1))).abs()
    }
    for x in 2..<(w - 2) {
      let g = grad[x]
      if g >= thresh && g >= grad[x - 1] && g > grad[x + 1] {
        let sx = subpix_peak_1d(grad[:], x)
        out.push({ x: sx, y: y.to_double(), response: g, })
      }
    }
  }
  out
}

///|
/// Steger 2D Hessian principal-direction subpixel ridge localization returning
/// subpixel ridge centers where the quadratic Taylor zero-crossing lies within
/// `[-0.5, 0.5]` along the dominant curvature eigenvector.
pub fn lines_gauss(
  gray : @core.Mat,
  min_response~ : Double = 6.0,
) -> Array[SubpixPoint] raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let out : Array[SubpixPoint] = []
  for y in 2..<(h - 2) {
    for x in 2..<(w - 2) {
      let ix = 0.5 * (gray.at(y, x + 1) - gray.at(y, x - 1))
      let iy = 0.5 * (gray.at(y + 1, x) - gray.at(y - 1, x))
      let ixx = gray.at(y, x + 1) - 2.0 * gray.at(y, x) + gray.at(y, x - 1)
      let iyy = gray.at(y + 1, x) - 2.0 * gray.at(y, x) + gray.at(y - 1, x)
      let ixy = 0.25 *
        (
          gray.at(y + 1, x + 1) -
          gray.at(y + 1, x - 1) -
          gray.at(y - 1, x + 1) +
          gray.at(y - 1, x - 1)
        )
      let diff = ixx - iyy
      let disc = (diff * diff + 4.0 * ixy * ixy).sqrt()
      let lam1 = 0.5 * (ixx + iyy + disc)
      let lam2 = 0.5 * (ixx + iyy - disc)
      let lam = if lam1.abs() >= lam2.abs() { lam1 } else { lam2 }
      if lam.abs() < min_response {
        continue
      }
      // Principal eigenvector corresponding to `lam`
      let (vx, vy) = if ixy.abs() > 1.0e-12 {
        (lam - iyy, ixy)
      } else if ixx.abs() >= iyy.abs() {
        (1.0, 0.0)
      } else {
        (0.0, 1.0)
      }
      let vn = (vx * vx + vy * vy).sqrt()
      if vn < 1.0e-12 {
        continue
      }
      let nx = vx / vn
      let ny = vy / vn
      let denom = nx * nx * ixx + 2.0 * nx * ny * ixy + ny * ny * iyy
      if denom.abs() < 1.0e-12 {
        continue
      }
      let t = -(nx * ix + ny * iy) / denom
      if t.abs() <= 0.5 {
        out.push({
          x: x.to_double() + t * nx,
          y: y.to_double() + t * ny,
          response: lam.abs(),
        })
      }
    }
  }
  out
}

///|
/// Rigid 2D dynamic inspection fixture frame mapping local part coordinates
/// `(lx, ly)` into image coordinates `(ix, iy)`.
#derive(Eq, @debug.Debug)
pub(all) struct Fixture2d {
  tx : Double
  ty : Double
  cos_a : Double
  sin_a : Double
}

///|
/// Creates a `Fixture2d` centered at `(tx, ty)` with rotation `angle_rad`.
pub fn Fixture2d::new(
  tx : Double,
  ty : Double,
  angle_rad : Double,
) -> Fixture2d {
  { tx, ty, cos_a: @math.cos(angle_rad), sin_a: @math.sin(angle_rad), }
}

///|
/// Transforms a local part-frame point into image coordinates.
pub fn Fixture2d::transform(
  self : Fixture2d,
  lx : Double,
  ly : Double,
) -> (Double, Double) {
  (
    self.tx + self.cos_a * lx - self.sin_a * ly,
    self.ty + self.sin_a * lx + self.cos_a * ly,
  )
}
