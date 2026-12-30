// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Polymorphic `CameraModel` projection/unprojection bridge covering Pinhole,
// Fisheye, Omni, Telecentric, Scheimpflug, and LineScan lenses plus image undistortion.

///|
/// Brown-Conrady pinhole camera intrinsics and distortion coefficients.
#derive(Eq, @debug.Debug)
pub(all) struct CameraIntrinsics {
  fx : Double
  fy : Double
  cx : Double
  cy : Double
  k1 : Double
  k2 : Double
  p1 : Double
  p2 : Double
  k3 : Double
}

///|
/// Constructs a `CameraIntrinsics` record.
pub fn CameraIntrinsics::new(
  fx~ : Double,
  fy~ : Double,
  cx~ : Double,
  cy~ : Double,
  k1~ : Double = 0.0,
  k2~ : Double = 0.0,
  p1~ : Double = 0.0,
  p2~ : Double = 0.0,
  k3~ : Double = 0.0,
) -> CameraIntrinsics {
  { fx, fy, cx, cy, k1, k2, p1, p2, k3, }
}

///|
/// Rigid camera pose with Rodrigues vector, translation, and 3x3 rotation matrix.
#derive(Eq, @debug.Debug)
pub(all) struct Pose {
  rvec : @math64.Vec3
  tvec : @math64.Vec3
  rmat : Array[Double]
}

///|
/// Open polymorphic camera projection and ray unprojection contract.
pub(open) trait CameraModel {
  fn project(Self, @math64.Vec3) -> @imgproc.Point2f
  fn unproject_ray(Self, @imgproc.Point2f) -> (@math64.Vec3, @math64.Vec3)
}

///|
/// Standard Brown-Conrady pinhole camera model.
#derive(Eq, @debug.Debug)
pub(all) struct PinholeCamera {
  intrinsics : CameraIntrinsics
}

///|
pub impl CameraModel for PinholeCamera with fn project(self, p) {
  let c = self.intrinsics
  let z = if p.z.abs() > 1.0e-12 { p.z } else { 1.0e-12 }
  let x = p.x / z
  let y = p.y / z
  let r2 = x * x + y * y
  let r4 = r2 * r2
  let r6 = r4 * r2
  let radial = 1.0 + c.k1 * r2 + c.k2 * r4 + c.k3 * r6
  let xd = x * radial + 2.0 * c.p1 * x * y + c.p2 * (r2 + 2.0 * x * x)
  let yd = y * radial + c.p1 * (r2 + 2.0 * y * y) + 2.0 * c.p2 * x * y
  { x: xd * c.fx + c.cx, y: yd * c.fy + c.cy, }
}

///|
pub impl CameraModel for PinholeCamera with fn unproject_ray(self, px) {
  let u = undistort_points([px], self.intrinsics)[0]
  let c = self.intrinsics
  let dir = @math64.Vec3::new((u.x - c.cx) / c.fx, (u.y - c.cy) / c.fy, 1.0).normalize()
  (@math64.Vec3::new(0.0, 0.0, 0.0), dir)
}

///|
/// Equidistant Kannala-Brandt fisheye camera model.
#derive(Eq, @debug.Debug)
pub(all) struct FisheyeCamera {
  fx : Double
  fy : Double
  cx : Double
  cy : Double
  k1 : Double
}

///|
pub impl CameraModel for FisheyeCamera with fn project(self, p) {
  let r = (p.x * p.x + p.y * p.y).sqrt()
  if r < 1.0e-12 {
    return { x: self.cx, y: self.cy, }
  }
  let theta = @math.atan2(r, p.z)
  let th_d = theta * (1.0 + self.k1 * theta * theta)
  let scale = th_d / r
  { x: self.fx * p.x * scale + self.cx, y: self.fy * p.y * scale + self.cy, }
}

///|
pub impl CameraModel for FisheyeCamera with fn unproject_ray(self, px) {
  let xn = (px.x - self.cx) / self.fx
  let yn = (px.y - self.cy) / self.fy
  let r = (xn * xn + yn * yn).sqrt()
  if r < 1.0e-12 {
    return (@math64.Vec3::new(0.0, 0.0, 0.0), @math64.Vec3::new(0.0, 0.0, 1.0))
  }
  let mut theta = r
  for _ in 0..<5 {
    let f = theta * (1.0 + self.k1 * theta * theta) - r
    let df = 1.0 + 3.0 * self.k1 * theta * theta
    theta = theta - f / df
  }
  let s = @math.sin(theta)
  let dir = @math64.Vec3::new(s * xn / r, s * yn / r, @math.cos(theta)).normalize()
  (@math64.Vec3::new(0.0, 0.0, 0.0), dir)
}

///|
/// Mei unified omnidirectional catadioptric camera model.
#derive(Eq, @debug.Debug)
pub(all) struct OmniCamera {
  fx : Double
  fy : Double
  cx : Double
  cy : Double
  xi : Double
}

///|
pub impl CameraModel for OmniCamera with fn project(self, p) {
  let n = p.length()
  let denom = p.z + self.xi * n
  let d = if denom.abs() > 1.0e-12 { denom } else { 1.0e-12 }
  { x: self.fx * p.x / d + self.cx, y: self.fy * p.y / d + self.cy, }
}

///|
pub impl CameraModel for OmniCamera with fn unproject_ray(self, px) {
  let x = (px.x - self.cx) / self.fx
  let y = (px.y - self.cy) / self.fy
  let r2 = x * x + y * y
  let factor = (self.xi + (1.0 + (1.0 - self.xi * self.xi) * r2).sqrt()) /
    (r2 + 1.0)
  let dir = @math64.Vec3::new(factor * x, factor * y, factor - self.xi).normalize()
  (@math64.Vec3::new(0.0, 0.0, 0.0), dir)
}

///|
/// Industrial orthographic telecentric camera model (constant magnification).
#derive(Eq, @debug.Debug)
pub(all) struct TelecentricCamera {
  sx : Double
  sy : Double
  cx : Double
  cy : Double
}

///|
pub impl CameraModel for TelecentricCamera with fn project(self, p) {
  { x: self.sx * p.x + self.cx, y: self.sy * p.y + self.cy, }
}

///|
pub impl CameraModel for TelecentricCamera with fn unproject_ray(self, px) {
  let org = @math64.Vec3::new(
    (px.x - self.cx) / self.sx,
    (px.y - self.cy) / self.sy,
    0.0,
  )
  (org, @math64.Vec3::new(0.0, 0.0, 1.0))
}

///|
/// Scheimpflug tilted-sensor camera model with small tilt angles `(tau_x, tau_y)`.
#derive(Eq, @debug.Debug)
pub(all) struct ScheimpflugCamera {
  intrinsics : CameraIntrinsics
  tau_x : Double
  tau_y : Double
}

///|
pub impl CameraModel for ScheimpflugCamera with fn project(self, p) {
  let cx = @math.cos(self.tau_x)
  let sx = @math.sin(self.tau_x)
  let cy = @math.cos(self.tau_y)
  let sy = @math.sin(self.tau_y)
  let px = cy * p.x + sy * p.z
  let py = sx * sy * p.x + cx * p.y - sx * cy * p.z
  let pz = -cx * sy * p.x + sx * p.y + cx * cy * p.z
  let z = if pz.abs() > 1.0e-12 { pz } else { 1.0e-12 }
  {
    x: self.intrinsics.fx * px / z + self.intrinsics.cx,
    y: self.intrinsics.fy * py / z + self.intrinsics.cy,
  }
}

///|
pub impl CameraModel for ScheimpflugCamera with fn unproject_ray(self, px) {
  let xn = (px.x - self.intrinsics.cx) / self.intrinsics.fx
  let yn = (px.y - self.intrinsics.cy) / self.intrinsics.fy
  let cx = @math.cos(self.tau_x)
  let sx = @math.sin(self.tau_x)
  let cy = @math.cos(self.tau_y)
  let sy = @math.sin(self.tau_y)
  let dir = @math64.Vec3::new(
    cy * xn + sx * sy * yn - cx * sy,
    cx * yn + sx,
    sy * xn - sx * cy * yn + cx * cy,
  ).normalize()
  (@math64.Vec3::new(0.0, 0.0, 0.0), dir)
}

///|
/// Pushbroom line-scan camera model advancing along Y at velocity `scan_step`.
#derive(Eq, @debug.Debug)
pub(all) struct LineScanCamera {
  fx : Double
  cx : Double
  scan_step : Double
}

///|
pub impl CameraModel for LineScanCamera with fn project(self, p) {
  let z = if p.z.abs() > 1.0e-12 { p.z } else { 1.0e-12 }
  { x: self.fx * p.x / z + self.cx, y: p.y / self.scan_step, }
}

///|
pub impl CameraModel for LineScanCamera with fn unproject_ray(self, px) {
  let org = @math64.Vec3::new(0.0, px.y * self.scan_step, 0.0)
  let dir = @math64.Vec3::new((px.x - self.cx) / self.fx, 0.0, 1.0).normalize()
  (org, dir)
}

///|
/// Undistorts 2D pixel coordinates using the Brown-Conrady radial and tangential model.
pub fn undistort_points(
  pts : Array[@imgproc.Point2f],
  cam : CameraIntrinsics,
  iters~ : Int32 = 8,
) -> Array[@imgproc.Point2f] {
  let out : Array[@imgproc.Point2f] = []
  for p in pts {
    let xd = (p.x - cam.cx) / cam.fx
    let yd = (p.y - cam.cy) / cam.fy
    let mut x = xd
    let mut y = yd
    for _k = 0; _k < iters.to_int(); _k = _k + 1 {
      let r2 = x * x + y * y
      let r4 = r2 * r2
      let r6 = r4 * r2
      let radial = 1.0 + cam.k1 * r2 + cam.k2 * r4 + cam.k3 * r6
      let dx = 2.0 * cam.p1 * x * y + cam.p2 * (r2 + 2.0 * x * x)
      let dy = cam.p1 * (r2 + 2.0 * y * y) + 2.0 * cam.p2 * x * y
      x = (xd - dx) / radial
      y = (yd - dy) / radial
    }
    out.push({ x: x * cam.fx + cam.cx, y: y * cam.fy + cam.cy, })
  }
  out
}

///|
/// Undistorts an entire image using inverse distortion mapping and bilinear remap.
pub fn undistort(
  src : @core.Mat,
  cam : CameraIntrinsics,
) -> @core.Mat raise @core.Refused {
  let h = src.rows
  let w = src.cols
  let mx = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  let my = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y = 0; y < h.to_int(); y = y + 1 {
    for x = 0; x < w.to_int(); x = x + 1 {
      let xn = (x.to_double() - cam.cx) / cam.fx
      let yn = (y.to_double() - cam.cy) / cam.fy
      let r2 = xn * xn + yn * yn
      let r4 = r2 * r2
      let r6 = r4 * r2
      let radial = 1.0 + cam.k1 * r2 + cam.k2 * r4 + cam.k3 * r6
      let xd = xn * radial +
        2.0 * cam.p1 * xn * yn +
        cam.p2 * (r2 + 2.0 * xn * xn)
      let yd = yn * radial +
        cam.p1 * (r2 + 2.0 * yn * yn) +
        2.0 * cam.p2 * xn * yn
      mx.set(y, x, xd * cam.fx + cam.cx)
      my.set(y, x, yd * cam.fy + cam.cy)
    }
  }
  @imgproc.remap(src, mx, my, interp=@imgproc.Bilinear)
}

///|
/// Computes the 2x3 row-major Jacobian `d(u, v) / d(X, Y, Z)` of any
/// `CameraModel::project` at 3D point `p` using central finite differences.
pub fn[C : CameraModel] project_jacobian(
  cam : C,
  p : @math64.Vec3,
  eps~ : Double = 1.0e-6,
) -> FixedArray[Double] {
  let inv2 = 0.5 / eps
  let pxp = cam.project(@math64.Vec3::new(p.x + eps, p.y, p.z))
  let pxm = cam.project(@math64.Vec3::new(p.x - eps, p.y, p.z))
  let pyp = cam.project(@math64.Vec3::new(p.x, p.y + eps, p.z))
  let pym = cam.project(@math64.Vec3::new(p.x, p.y - eps, p.z))
  let pzp = cam.project(@math64.Vec3::new(p.x, p.y, p.z + eps))
  let pzm = cam.project(@math64.Vec3::new(p.x, p.y, p.z - eps))
  [
    (pxp.x - pxm.x) * inv2,
    (pyp.x - pym.x) * inv2,
    (pzp.x - pzm.x) * inv2,
    (pxp.y - pxm.y) * inv2,
    (pyp.y - pym.y) * inv2,
    (pzp.y - pzm.y) * inv2,
  ]
}

///|
/// Builds generic undistortion remap maps `(map_x, map_y)` projecting ideal
/// pinhole rays through any distorted `CameraModel`.
pub fn[C : CameraModel] init_undistort_rectify_map(
  cam : C,
  new_cam : CameraIntrinsics,
  rows : Int32,
  cols : Int32,
) -> (@core.Mat, @core.Mat) raise @core.Refused {
  let h = rows.to_int()
  let w = cols.to_int()
  let mx = @core.Mat::zeros(rows, cols, channels=1, depth=@core.F64)
  let my = @core.Mat::zeros(rows, cols, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let xn = (x.to_double() - new_cam.cx) / new_cam.fx
      let yn = (y.to_double() - new_cam.cy) / new_cam.fy
      let pt = cam.project(@math64.Vec3::new(xn, yn, 1.0))
      mx.set(y, x, pt.x)
      my.set(y, x, pt.y)
    }
  }
  (mx, my)
}
