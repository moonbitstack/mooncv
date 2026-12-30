// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Single-object 2D tracking primitives: constant-velocity Kalman point tracker
// and iterative MeanShift window tracker over back-projection probability maps.

///|
/// Constant-velocity 2D Kalman tracker `[x, y, vx, vy]`.
pub struct KalmanTracker2D {
  state : Array[Double]
  cov : Array[Double]
  q_noise : Double
  r_noise : Double
}

///|
/// Constructs a 2D constant-velocity Kalman point tracker at `(x0, y0)`.
pub fn KalmanTracker2D::new(
  x0~ : Double = 0.0,
  y0~ : Double = 0.0,
  q_noise~ : Double = 0.05,
  r_noise~ : Double = 0.5,
) -> KalmanTracker2D {
  let cov = Array::make(16, 0.0)
  for i = 0; i < 4; i = i + 1 {
    cov[i * 4 + i] = 1.0
  }
  { state: [x0, y0, 0.0, 0.0], cov, q_noise, r_noise, }
}

///|
/// Advances state and covariance by time step `dt`, returning the predicted point.
pub fn KalmanTracker2D::predict(
  self : KalmanTracker2D,
  dt~ : Double = 1.0,
) -> @imgproc.Point2f {
  self.state[0] = self.state[0] + dt * self.state[2]
  self.state[1] = self.state[1] + dt * self.state[3]
  for i = 0; i < 4; i = i + 1 {
    self.cov[i * 4 + i] = self.cov[i * 4 + i] + self.q_noise
  }
  { x: self.state[0], y: self.state[1], }
}

///|
/// Fuses a noisy 2D measurement `(zx, zy)` and returns the updated estimate.
pub fn KalmanTracker2D::update(
  self : KalmanTracker2D,
  zx : Double,
  zy : Double,
) -> @imgproc.Point2f {
  let kx = self.cov[0] / (self.cov[0] + self.r_noise)
  let ky = self.cov[5] / (self.cov[5] + self.r_noise)
  let rx = zx - self.state[0]
  let ry = zy - self.state[1]
  self.state[0] = self.state[0] + kx * rx
  self.state[1] = self.state[1] + ky * ry
  self.state[2] = self.state[2] + 0.5 * kx * rx
  self.state[3] = self.state[3] + 0.5 * ky * ry
  self.cov[0] = (1.0 - kx) * self.cov[0]
  self.cov[5] = (1.0 - ky) * self.cov[5]
  { x: self.state[0], y: self.state[1], }
}

///|
/// Iteratively shifts a rectangular window `(x, y, w, h)` to the centroid of a
/// non-negative probability map `prob` until convergence or `max_iters`.
pub fn mean_shift(
  prob : @core.Mat,
  x0 : Int32,
  y0 : Int32,
  win_w : Int32,
  win_h : Int32,
  max_iters~ : Int32 = 20,
  eps~ : Double = 0.5,
) -> (Int32, Int32) raise @core.Refused {
  let h = prob.rows.to_int()
  let w = prob.cols.to_int()
  let ww = win_w.to_int()
  let wh = win_h.to_int()
  let mut x = x0.to_int()
  let mut y = y0.to_int()
  for _it in 0..<max_iters {
    let x1 = if x < 0 { 0 } else { x }
    let y1 = if y < 0 { 0 } else { y }
    let x2 = if x + ww > w { w } else { x + ww }
    let y2 = if y + wh > h { h } else { y + wh }
    let mut m00 = 0.0
    let mut m10 = 0.0
    let mut m01 = 0.0
    for yy in y1..<y2 {
      for xx in x1..<x2 {
        let p = prob.at(yy, xx, c=0)
        if p > 0.0 {
          m00 = m00 + p
          m10 = m10 + p * xx.to_double()
          m01 = m01 + p * yy.to_double()
        }
      }
    }
    if m00 <= 1.0e-12 {
      break
    }
    let cx = m10 / m00
    let cy = m01 / m00
    let nx = (cx - ww.to_double() * 0.5).round().to_int()
    let ny = (cy - wh.to_double() * 0.5).round().to_int()
    let dx = (nx - x).to_double().abs()
    let dy = (ny - y).to_double().abs()
    x = nx
    y = ny
    if dx < eps && dy < eps {
      break
    }
  }
  (x, y)
}

///|
/// Open single-object bounding-box tracker contract (`P05` Sans-I/O state
/// machine).
pub(open) trait Tracker {
  fn init_box(Self, @core.Mat, @core.DetBox) -> Unit raise @core.Refused
  fn track(Self, @core.Mat) -> (@core.DetBox, Bool) raise @core.Refused
}

///|
/// Adaptive scale and orientation CamShift tracker over a non-negative
/// back-projection probability map. Returns `(cx, cy, width, height, angle)`.
pub fn cam_shift(
  prob : @core.Mat,
  x0 : Int32,
  y0 : Int32,
  win_w : Int32,
  win_h : Int32,
  max_iters~ : Int32 = 20,
  eps~ : Double = 0.5,
) -> (Double, Double, Double, Double, Double) raise @core.Refused {
  let (mx, my) = mean_shift(prob, x0, y0, win_w, win_h, max_iters~, eps~)
  let h = prob.rows.to_int()
  let w = prob.cols.to_int()
  let x1 = if mx < 0 { 0 } else { mx.to_int() }
  let y1 = if my < 0 { 0 } else { my.to_int() }
  let x2 = if mx.to_int() + win_w.to_int() > w {
    w
  } else {
    mx.to_int() + win_w.to_int()
  }
  let y2 = if my.to_int() + win_h.to_int() > h {
    h
  } else {
    my.to_int() + win_h.to_int()
  }
  let mut m00 = 0.0
  let mut m10 = 0.0
  let mut m01 = 0.0
  let mut m20 = 0.0
  let mut m02 = 0.0
  let mut m11 = 0.0
  for yy in y1..<y2 {
    for xx in x1..<x2 {
      let p = prob.at(yy, xx, c=0)
      if p > 0.0 {
        let fx = xx.to_double()
        let fy = yy.to_double()
        m00 = m00 + p
        m10 = m10 + p * fx
        m01 = m01 + p * fy
        m20 = m20 + p * fx * fx
        m02 = m02 + p * fy * fy
        m11 = m11 + p * fx * fy
      }
    }
  }
  if m00 <= 1.0e-12 {
    return (
      mx.to_double() + win_w.to_double() * 0.5,
      my.to_double() + win_h.to_double() * 0.5,
      win_w.to_double(),
      win_h.to_double(),
      0.0,
    )
  }
  let xc = m10 / m00
  let yc = m01 / m00
  let a = m20 / m00 - xc * xc
  let b = 2.0 * (m11 / m00 - xc * yc)
  let c = m02 / m00 - yc * yc
  let angle = 0.5 * @math.atan2(b, a - c)
  let disc = ((a - c) * (a - c) + b * b).sqrt()
  let rw = 2.0 * (0.5 * (a + c + disc)).max(0.0).sqrt()
  let rh = 2.0 * (0.5 * (a + c - disc)).max(0.0).sqrt()
  (xc, yc, rw, rh, angle)
}
