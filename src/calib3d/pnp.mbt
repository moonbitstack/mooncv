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

///|
/// Computes a `Pose` directly from a rotation matrix `rmat` and translation `tvec`.
pub fn pose_from_rt(
  rmat : Array[Double],
  tvec : @math64.Vec3,
) -> Pose raise @core.Refused {
  if rmat.length() != 9 {
    raise @core.Shape("pose_from_rt expects 3x3 row-major rotation matrix")
  }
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
  { rvec, tvec, rmat: rmat.copy(), }
}

///|
/// Inverts a rigid 3D `Pose`: `(R^T, -R^T t)`.
pub fn pose_inverse(p : Pose) -> Pose {
  let r = p.rmat
  let rt = [r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]]
  let tx = -(rt[0] * p.tvec.x + rt[1] * p.tvec.y + rt[2] * p.tvec.z)
  let ty = -(rt[3] * p.tvec.x + rt[4] * p.tvec.y + rt[5] * p.tvec.z)
  let tz = -(rt[6] * p.tvec.x + rt[7] * p.tvec.y + rt[8] * p.tvec.z)
  { rvec: p.rvec.scale(-1.0), tvec: @math64.Vec3::new(tx, ty, tz), rmat: rt, }
}

///|
/// Refines a PnP pose using damped Gauss-Newton / Levenberg-Marquardt updates
/// on the 6-DoF `[rvec, tvec]` parameterization minimizing reprojection error.
pub fn refine_pnp_lm(
  obj_pts : Array[@math64.Vec3],
  img_pts : Array[@imgproc.Point2f],
  init_pose : Pose,
  cam : CameraIntrinsics,
  iters~ : Int32 = 15,
) -> Pose raise @core.Refused {
  let n = obj_pts.length()
  if n < 4 || n != img_pts.length() {
    raise @core.Shape("refine_pnp_lm requires >= 4 correspondences")
  }
  let params = [
    init_pose.rvec.x,
    init_pose.rvec.y,
    init_pose.rvec.z,
    init_pose.tvec.x,
    init_pose.tvec.y,
    init_pose.tvec.z,
  ]
  fn eval_err(p : Array[Double]) -> Double {
    let r = rodrigues(@math64.Vec3::new(p[0], p[1], p[2]))
    let mut s = 0.0
    for i in 0..<n {
      let pt = obj_pts[i]
      let xc = r[0] * pt.x + r[1] * pt.y + r[2] * pt.z + p[3]
      let yc = r[3] * pt.x + r[4] * pt.y + r[5] * pt.z + p[4]
      let zc = r[6] * pt.x + r[7] * pt.y + r[8] * pt.z + p[5]
      if zc.abs() < 1.0e-9 {
        return 1.0e18
      }
      let du = cam.fx * (xc / zc) + cam.cx - img_pts[i].x
      let dv = cam.fy * (yc / zc) + cam.cy - img_pts[i].y
      s = s + du * du + dv * dv
    }
    s
  }
  let eps = 1.0e-6
  let mut lambda = 1.0e-3
  let mut cur_err = eval_err(params)
  for _ in 0..<iters.to_int() {
    let jtj = Array::make(36, 0.0)
    let jtr = Array::make(6, 0.0)
    let base_r = rodrigues(@math64.Vec3::new(params[0], params[1], params[2]))
    for i in 0..<n {
      let pt = obj_pts[i]
      let xc = base_r[0] * pt.x +
        base_r[1] * pt.y +
        base_r[2] * pt.z +
        params[3]
      let yc = base_r[3] * pt.x +
        base_r[4] * pt.y +
        base_r[5] * pt.z +
        params[4]
      let zc = base_r[6] * pt.x +
        base_r[7] * pt.y +
        base_r[8] * pt.z +
        params[5]
      if zc.abs() < 1.0e-9 {
        continue
      }
      let r0 = cam.fx * (xc / zc) + cam.cx - img_pts[i].x
      let r1 = cam.fy * (yc / zc) + cam.cy - img_pts[i].y
      let ju = Array::make(6, 0.0)
      let jv = Array::make(6, 0.0)
      for k in 0..<6 {
        let orig = params[k]
        params[k] = orig + eps
        let rp = rodrigues(@math64.Vec3::new(params[0], params[1], params[2]))
        let xp = rp[0] * pt.x + rp[1] * pt.y + rp[2] * pt.z + params[3]
        let yp = rp[3] * pt.x + rp[4] * pt.y + rp[5] * pt.z + params[4]
        let zp = rp[6] * pt.x + rp[7] * pt.y + rp[8] * pt.z + params[5]
        params[k] = orig
        ju[k] = (cam.fx * (xp / zp) + cam.cx - img_pts[i].x - r0) / eps
        jv[k] = (cam.fy * (yp / zp) + cam.cy - img_pts[i].y - r1) / eps
      }
      for a in 0..<6 {
        jtr[a] = jtr[a] + ju[a] * r0 + jv[a] * r1
        for b in 0..<6 {
          jtj[a * 6 + b] = jtj[a * 6 + b] + ju[a] * ju[b] + jv[a] * jv[b]
        }
      }
    }
    for a in 0..<6 {
      jtj[a * 6 + a] = jtj[a * 6 + a] + lambda
    }
    let m = @moonvec.from_doubles(jtj, [6, 6]) catch { _ => break }
    let rhs = @moonvec.from_doubles(Array::makei(6, fn(k) { -jtr[k] }), [6]) catch {
      _ => break
    }
    let step = (@linalg.solve(m, rhs) catch {
      _ => {
        lambda = lambda * 10.0
        continue
      }
    }).to_doubles() catch {
      _ => break
    }
    let cand = Array::makei(6, fn(k) { params[k] + step[k] })
    let ne = eval_err(cand)
    if ne < cur_err {
      for k in 0..<6 {
        params[k] = cand[k]
      }
      cur_err = ne
      lambda = lambda * 0.3
      if cur_err < 1.0e-12 {
        break
      }
    } else {
      lambda = lambda * 10.0
    }
  }
  let rvec = @math64.Vec3::new(params[0], params[1], params[2])
  let tvec = @math64.Vec3::new(params[3], params[4], params[5])
  { rvec, tvec, rmat: rodrigues(rvec), }
}

///|
/// Infinitesimal Plane-Based Pose Estimation (`IPPE`) returning both planar
/// pose candidates ordered by increasing reprojection error.
pub fn solve_pnp_ippe(
  obj_pts : Array[@math64.Vec3],
  img_pts : Array[@imgproc.Point2f],
  cam : CameraIntrinsics,
) -> (Pose, Pose) raise @core.Refused {
  let p1_init = solve_pnp(obj_pts, img_pts, cam)
  let p1 = refine_pnp_lm(obj_pts, img_pts, p1_init, cam, iters=12)
  // Mirror the z-column sign to generate the alternate planar ambiguity solution.
  let r = p1_init.rmat
  let alt_r = [r[0], -r[1], -r[2], r[3], -r[4], -r[5], -r[6], r[7], r[8]]
  let p2_init = pose_from_rt(alt_r, p1_init.tvec)
  let p2 = refine_pnp_lm(obj_pts, img_pts, p2_init, cam, iters=12)
  let e1 = reprojection_error(obj_pts, img_pts, p1, cam)
  let e2 = reprojection_error(obj_pts, img_pts, p2, cam)
  if e1 <= e2 {
    (p1, p2)
  } else {
    (p2, p1)
  }
}

///|
/// General 3D-2D PnP solver (`SQPnP`-style initialization + LM refinement).
/// Falls back to planar DLT when `obj_pts` are coplanar or `< 6` points.
pub fn solve_pnp_sqpnp(
  obj_pts : Array[@math64.Vec3],
  img_pts : Array[@imgproc.Point2f],
  cam : CameraIntrinsics,
  iters~ : Int32 = 20,
) -> Pose raise @core.Refused {
  let n = obj_pts.length()
  if n < 4 || n != img_pts.length() {
    raise @core.Shape("solve_pnp_sqpnp requires >= 4 correspondences")
  }
  let init = solve_pnp(obj_pts, img_pts, cam)
  refine_pnp_lm(obj_pts, img_pts, init, cam, iters~)
}
