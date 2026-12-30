// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Rodrigues rotation conversion, planar/DLT Perspective-n-Point pose
// estimation, and RMS pixel reprojection error.

///|
/// Converts an axis-angle rotation vector `rvec` into a 3x3 row-major rotation matrix.
pub fn rodrigues(rvec : @math64.Vec3) -> Array[Double] {
  let theta = rvec.length()
  if theta < 1.0e-12 {
    return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
  }
  let kx = rvec.x / theta
  let ky = rvec.y / theta
  let kz = rvec.z / theta
  let c = @math.cos(theta)
  let s = @math.sin(theta)
  let t = 1.0 - c
  [
    c + kx * kx * t,
    kx * ky * t - kz * s,
    kx * kz * t + ky * s,
    ky * kx * t + kz * s,
    c + ky * ky * t,
    ky * kz * t - kx * s,
    kz * kx * t - ky * s,
    kz * ky * t + kx * s,
    c + kz * kz * t,
  ]
}

///|
/// Planar/DLT Perspective-n-Point camera pose estimation.
pub fn solve_pnp(
  obj_pts : Array[@math64.Vec3],
  img_pts : Array[@imgproc.Point2f],
  cam : CameraIntrinsics,
) -> Pose raise @core.Refused {
  let n = obj_pts.length()
  if n < 4 || n != img_pts.length() {
    raise @core.Shape("solve_pnp requires >= 4 3D-2D point correspondences")
  }
  let norm_img = undistort_points(img_pts, cam)
  let p2d_src : Array[@imgproc.Point2f] = []
  let p2d_dst : Array[@imgproc.Point2f] = []
  for i = 0; i < n; i = i + 1 {
    p2d_src.push({ x: obj_pts[i].x, y: obj_pts[i].y, })
    p2d_dst.push({
      x: (norm_img[i].x - cam.cx) / cam.fx,
      y: (norm_img[i].y - cam.cy) / cam.fy,
    })
  }
  let (h, _) = find_homography(p2d_src, p2d_dst)
  let c1 = @math64.Vec3::new(h[0], h[3], h[6])
  let c2 = @math64.Vec3::new(h[1], h[4], h[7])
  let t0 = @math64.Vec3::new(h[2], h[5], h[8])
  let n1 = c1.length()
  let n2 = c2.length()
  let scale = 0.5 * (n1 + n2)
  if scale < 1.0e-12 {
    raise @core.Singular("degenerate PnP geometry")
  }
  let mut r1 = c1.scale(1.0 / n1)
  let mut r2 = c2.scale(1.0 / n2)
  let mut t = t0.scale(1.0 / scale)
  if t.z < 0.0 {
    r1 = r1.scale(-1.0)
    r2 = r2.scale(-1.0)
    t = t.scale(-1.0)
  }
  let r3 = r1.cross(r2).normalize()
  let r2_ortho = r3.cross(r1).normalize()
  let rmat = [
    r1.x,
    r2_ortho.x,
    r3.x,
    r1.y,
    r2_ortho.y,
    r3.y,
    r1.z,
    r2_ortho.z,
    r3.z,
  ]
  let trace = rmat[0] + rmat[4] + rmat[8]
  let raw_cos = (trace - 1.0) * 0.5
  let cos_a = if raw_cos < -1.0 {
    -1.0
  } else if raw_cos > 1.0 {
    1.0
  } else {
    raw_cos
  }
  let ang = @math.acos(cos_a)
  let rvec = if ang.abs() < 1.0e-9 {
    @math64.Vec3::new(0.0, 0.0, 0.0)
  } else {
    let k = ang / (2.0 * @math.sin(ang))
    @math64.Vec3::new(
      (rmat[7] - rmat[5]) * k,
      (rmat[2] - rmat[6]) * k,
      (rmat[3] - rmat[1]) * k,
    )
  }
  { rvec, tvec: t, rmat, }
}

///|
/// Computes root-mean-square pixel reprojection error for a pose and camera model.
pub fn reprojection_error(
  obj_pts : Array[@math64.Vec3],
  img_pts : Array[@imgproc.Point2f],
  pose : Pose,
  cam : CameraIntrinsics,
) -> Double raise @core.Refused {
  if obj_pts.length() == 0 || obj_pts.length() != img_pts.length() {
    raise @core.Shape("reprojection_error point length mismatch")
  }
  let r = pose.rmat
  let t = pose.tvec
  let mut sum_sq = 0.0
  for i = 0; i < obj_pts.length(); i = i + 1 {
    let p = obj_pts[i]
    let xc = r[0] * p.x + r[1] * p.y + r[2] * p.z + t.x
    let yc = r[3] * p.x + r[4] * p.y + r[5] * p.z + t.y
    let zc = r[6] * p.x + r[7] * p.y + r[8] * p.z + t.z
    let u = cam.fx * (xc / zc) + cam.cx
    let v = cam.fy * (yc / zc) + cam.cy
    let du = u - img_pts[i].x
    let dv = v - img_pts[i].y
    sum_sq = sum_sq + du * du + dv * dv
  }
  (sum_sq / obj_pts.length().to_double()).sqrt()
}
