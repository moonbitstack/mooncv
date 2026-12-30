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

///|
/// Oriented subpixel contour (`XLD`) chain with optional closure.
#derive(Eq, @debug.Debug)
pub(all) struct Xld {
  points : Array[SubpixPoint]
  closed : Bool
}

///|
/// Arc length of an `Xld` contour.
pub fn Xld::length(self : Xld) -> Double {
  let n = self.points.length()
  if n < 2 {
    return 0.0
  }
  let mut sum = 0.0
  for i in 1..<n {
    let dx = self.points[i].x - self.points[i - 1].x
    let dy = self.points[i].y - self.points[i - 1].y
    sum = sum + (dx * dx + dy * dy).sqrt()
  }
  if self.closed {
    let dx = self.points[0].x - self.points[n - 1].x
    let dy = self.points[0].y - self.points[n - 1].y
    sum = sum + (dx * dx + dy * dy).sqrt()
  }
  sum
}

///|
/// Unsigned subpixel area enclosed by a contour via Green's shoelace formula.
pub fn Xld::area(self : Xld) -> Double {
  let n = self.points.length()
  if n < 3 {
    return 0.0
  }
  let mut acc = 0.0
  for i in 0..<n {
    let p = self.points[i]
    let q = self.points[(i + 1) % n]
    acc = acc + p.x * q.y - q.x * p.y
  }
  (0.5 * acc).abs()
}

///|
/// Mean vertex centroid of an `Xld` contour.
pub fn Xld::centroid(self : Xld) -> (Double, Double) {
  let n = self.points.length()
  if n == 0 {
    return (0.0, 0.0)
  }
  let mut sx = 0.0
  let mut sy = 0.0
  for p in self.points {
    sx = sx + p.x
    sy = sy + p.y
  }
  (sx / n.to_double(), sy / n.to_double())
}

///|
/// Fitted 2D line `(x0, y0) + t * (vx, vy)` with unit direction `(vx, vy)`.
#derive(Eq, @debug.Debug)
pub(all) struct LineFit2d {
  vx : Double
  vy : Double
  x0 : Double
  y0 : Double
  rms : Double
}

///|
/// Robust Huber IRLS 2D line fit resistant to outlier contour points.
pub fn fit_line_huber(
  pts : ArrayView[SubpixPoint],
  delta~ : Double = 1.5,
  iters~ : Int32 = 8,
) -> LineFit2d raise @core.Refused {
  let n = pts.length()
  if n < 2 {
    raise @core.Shape("fit_line_huber requires at least 2 points")
  }
  let w = Array::make(n, 1.0)
  let mut cx = pts[0].x
  let mut cy = pts[0].y
  let mut vx = 1.0
  let mut vy = 0.0
  // Initialize from pair minimizing median orthogonal distance to resist outliers.
  let mut best_med = 1.0e300
  let stride = if n > 24 { n / 12 } else { 1 }
  let dists = Array::make(n, 0.0)
  let mut i = 0
  while i < n {
    let mut j = i + stride
    while j < n {
      let dx = pts[j].x - pts[i].x
      let dy = pts[j].y - pts[i].y
      let len = (dx * dx + dy * dy).sqrt()
      if len > 1.0e-12 {
        let ux = dx / len
        let uy = dy / len
        for k in 0..<n {
          dists[k] = ((pts[k].x - pts[i].x) * -uy + (pts[k].y - pts[i].y) * ux).abs()
        }
        dists.sort()
        let med = dists[n / 2]
        if med < best_med {
          best_med = med
          cx = pts[i].x
          cy = pts[i].y
          vx = ux
          vy = uy
        }
      }
      j = j + stride
    }
    i = i + stride
  }
  for k in 0..<n {
    let d = ((pts[k].x - cx) * -vy + (pts[k].y - cy) * vx).abs()
    w[k] = if d <= delta {
      1.0
    } else if d <= 3.0 * delta {
      delta / d
    } else {
      let r = delta / d
      r * r
    }
  }
  for _ in 0..<iters.to_int() {
    let mut wsum = 0.0
    cx = 0.0
    cy = 0.0
    for i in 0..<n {
      wsum = wsum + w[i]
      cx = cx + w[i] * pts[i].x
      cy = cy + w[i] * pts[i].y
    }
    if wsum <= 1.0e-12 {
      break
    }
    cx = cx / wsum
    cy = cy / wsum
    let mut sxx = 0.0
    let mut sxy = 0.0
    let mut syy = 0.0
    for i in 0..<n {
      let dx = pts[i].x - cx
      let dy = pts[i].y - cy
      sxx = sxx + w[i] * dx * dx
      sxy = sxy + w[i] * dx * dy
      syy = syy + w[i] * dy * dy
    }
    let ang = 0.5 * @math.atan2(2.0 * sxy, sxx - syy)
    vx = @math.cos(ang)
    vy = @math.sin(ang)
    for i in 0..<n {
      let dx = pts[i].x - cx
      let dy = pts[i].y - cy
      let d = (dx * -vy + dy * vx).abs()
      w[i] = if d <= delta {
        1.0
      } else if d <= 3.0 * delta {
        delta / d
      } else {
        let r = delta / d
        r * r
      }
    }
  }
  let mut e2 = 0.0
  for p in pts {
    let d = (p.x - cx) * -vy + (p.y - cy) * vx
    e2 = e2 + d * d
  }
  { vx, vy, x0: cx, y0: cy, rms: (e2 / n.to_double()).sqrt(), }
}

///|
/// Fitted 2D circle center, radius, and radial RMS residual.
#derive(Eq, @debug.Debug)
pub(all) struct CircleFit2d {
  cx : Double
  cy : Double
  radius : Double
  rms : Double
}

///|
/// Robust Huber IRLS 2D circle fit initialized by mean radius estimation.
pub fn fit_circle_huber(
  pts : ArrayView[SubpixPoint],
  delta~ : Double = 1.5,
  iters~ : Int32 = 12,
) -> CircleFit2d raise @core.Refused {
  let n = pts.length()
  if n < 3 {
    raise @core.Shape("fit_circle_huber requires at least 3 points")
  }
  let mut cx = 0.0
  let mut cy = 0.0
  for p in pts {
    cx = cx + p.x
    cy = cy + p.y
  }
  cx = cx / n.to_double()
  cy = cy / n.to_double()
  let mut r = 0.0
  for p in pts {
    let dx = p.x - cx
    let dy = p.y - cy
    r = r + (dx * dx + dy * dy).sqrt()
  }
  r = r / n.to_double()
  // Gauss-Newton Huber refinement on (cx, cy, r).
  for _ in 0..<iters.to_int() {
    let mut g0 = 0.0
    let mut g1 = 0.0
    let mut g2 = 0.0
    let mut wsum = 0.0
    for p in pts {
      let dx = p.x - cx
      let dy = p.y - cy
      let d = (dx * dx + dy * dy).sqrt()
      if d < 1.0e-12 {
        continue
      }
      let res = d - r
      let wi = if res.abs() <= delta { 1.0 } else { delta / res.abs() }
      let ux = dx / d
      let uy = dy / d
      g0 = g0 + wi * res * -ux
      g1 = g1 + wi * res * -uy
      g2 = g2 + wi * res * -1.0
      wsum = wsum + wi
    }
    if wsum <= 1.0e-12 {
      break
    }
    cx = cx - 0.5 * g0 / wsum
    cy = cy - 0.5 * g1 / wsum
    r = r - 0.5 * g2 / wsum
  }
  let mut e2 = 0.0
  for p in pts {
    let dx = p.x - cx
    let dy = p.y - cy
    let err = (dx * dx + dy * dy).sqrt() - r
    e2 = e2 + err * err
  }
  { cx, cy, radius: r.abs(), rms: (e2 / n.to_double()).sqrt(), }
}

///|
/// Alias wrapper for robust Huber IRLS 2D circle fitting.
pub fn fit_circle_irls(
  pts : ArrayView[SubpixPoint],
  delta~ : Double = 1.5,
  iters~ : Int32 = 12,
) -> CircleFit2d raise @core.Refused {
  fit_circle_huber(pts, delta~, iters~)
}

///|
/// Steger subpixel ridge extraction configured via `@core.StegerConfig`.
pub fn lines_gauss_config(
  gray : @core.Mat,
  config : @core.StegerConfig,
) -> Array[SubpixPoint] raise @core.Refused {
  lines_gauss(gray, min_response=config.high_response)
}
