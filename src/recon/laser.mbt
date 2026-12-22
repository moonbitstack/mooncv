// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Line-laser triangulation profiler (`LaserProfiler`) and phase-shifting
// deflectometry curvature reconstruction (`Deflectometry`).

///|
/// Line-laser triangulation height profiler mapping subpixel laser row centers
/// to 3D profile heights `(x, z)` via calibrated plane angle and focal scale.
pub struct LaserProfiler {
  fx : Double
  cx : Double
  cy : Double
  baseline : Double
  sin_angle : Double
  cos_angle : Double
}

///|
/// Constructs a `LaserProfiler` with horizontal focal length `fx`, principal
/// point `(cx, cy)`, camera-laser `baseline`, and laser plane tilt `angle_rad`.
pub fn LaserProfiler::new(
  fx~ : Double,
  cx~ : Double,
  cy~ : Double,
  baseline~ : Double,
  angle_rad~ : Double,
) -> LaserProfiler {
  {
    fx,
    cx,
    cy,
    baseline,
    sin_angle: @math.sin(angle_rad),
    cos_angle: @math.cos(angle_rad),
  }
}

///|
/// Extracts one height profile point per column using intensity-weighted
/// subpixel laser centroid localization and ray-plane intersection.
pub fn LaserProfiler::profile(
  self : LaserProfiler,
  frame : @core.Mat,
  min_intensity~ : Double = 30.0,
) -> Array[Point3d] raise @core.Refused {
  let h = frame.rows.to_int()
  let w = frame.cols.to_int()
  let pts : Array[Point3d] = []
  for x in 0..<w {
    let mut num = 0.0
    let mut den = 0.0
    for y in 0..<h {
      let v = frame.at(y, x, c=0)
      if v >= min_intensity {
        num = num + y.to_double() * v
        den = den + v
      }
    }
    if den <= 0.0 {
      continue
    }
    let yc = num / den
    let ray_y = (yc - self.cy) / self.fx
    let ray_x = (x.to_double() - self.cx) / self.fx
    // Intersect camera ray (ray_x*z, ray_y*z, z) with laser plane:
    // (y - baseline) * cos(angle) - z * sin(angle) = 0
    let denom = ray_y * self.cos_angle - self.sin_angle
    if denom.abs() < 1.0e-9 {
      continue
    }
    let z = self.baseline * self.cos_angle / denom
    if z > 0.0 {
      pts.push(Point3d::new(ray_x * z, ray_y * z, z))
    }
  }
  pts
}

///|
/// Computes mirror-surface local slope field `(dz/dx, dz/dy)` from wrapped
/// orthogonal sinusoidal fringe phases in phase-measuring deflectometry.
pub fn deflectometry_slopes(
  phase_x : @core.Mat,
  phase_y : @core.Mat,
  period_m~ : Double = 0.01,
  screen_dist_m~ : Double = 0.5,
) -> (@core.Mat, @core.Mat) raise @core.Refused {
  if phase_x.rows != phase_y.rows || phase_x.cols != phase_y.cols {
    raise @core.Shape("deflectometry_slopes requires matching phase dimensions")
  }
  let h = phase_x.rows.to_int()
  let w = phase_x.cols.to_int()
  let sx = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  let sy = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  let two_pi = 6.283185307179586
  let scale = period_m / (two_pi * 2.0 * screen_dist_m)
  for y in 0..<h {
    for x in 0..<w {
      sx.set(y, x, phase_x.at(y, x, c=0) * scale, c=0)
      sy.set(y, x, phase_y.at(y, x, c=0) * scale, c=0)
    }
  }
  (sx, sy)
}
