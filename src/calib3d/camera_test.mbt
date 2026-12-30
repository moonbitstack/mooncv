// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "calib3d project_jacobian, fit_robust_usac, pose_inverse, validate_disp" {
  let intr = @calib3d.CameraIntrinsics::new(
    fx=100.0,
    fy=100.0,
    cx=50.0,
    cy=50.0,
  )
  let cam : @calib3d.PinholeCamera = { intrinsics: intr, }
  let jac = @calib3d.project_jacobian(cam, @math64.Vec3::new(1.0, 2.0, 5.0))
  assert_true((jac[0] - 20.0).abs() < 1.0e-3)
  assert_true((jac[4] - 20.0).abs() < 1.0e-3)
  let (mx, my) = @calib3d.init_undistort_rectify_map(cam, intr, 8, 8)
  assert_eq(mx.rows, 8)
  assert_eq(my.cols, 8)
  let p = @calib3d.pose_from_rt(
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    @math64.Vec3::new(1.0, 2.0, 3.0),
  )
  let pi = @calib3d.pose_inverse(p)
  assert_true((pi.tvec.x + 1.0).abs() < 1.0e-9)
  let pts = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (1.0, 10.0)]
  let (model, _, sc) = @calib3d.fit_robust_usac(
    pts[:],
    2,
    fn(s, idxs) {
      let p0 = s[idxs[0].to_int()]
      let p1 = s[idxs[1].to_int()]
      let dx = p1.0 - p0.0
      let dy = p1.1 - p0.1
      let len = (dx * dx + dy * dy).sqrt()
      if len < 1.0e-9 {
        None
      } else {
        Some((-dy / len, dx / len, -(p0.0 * -dy + p0.1 * dx) / len))
      }
    },
    fn(m, pt) { m.0 * pt.0 + m.1 * pt.1 + m.2 },
    cfg=@calib3d.UsacConfig::default(threshold=0.5, max_iters=50),
  )
  assert_true(model is Some(_))
  assert_true(sc > 2.0)
  let dl = @core.Mat::zeros(4, 8, channels=1, depth=@core.F64)
  let dr = @core.Mat::zeros(4, 8, channels=1, depth=@core.F64)
  for y in 0..<4 {
    for x in 0..<8 {
      dl.set(y, x, 2.0)
      dr.set(y, x, 2.0)
    }
  }
  let v = @calib3d.validate_disp(dl, dr)
  assert_eq(v.at(0, 5), 2.0)
  assert_eq(v.at(0, 0), -1.0)
  assert_true((@calib3d.magsac_weight(0.0, 2.0) - 1.0).abs() < 1.0e-9)
  assert_eq(@calib3d.magsac_weight(3.0, 2.0), 0.0)
  let (ps, _) = @calib3d.prosac_sample(10, 3, 0, 50, 42U)
  assert_eq(ps.length(), 3)
  let f = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  let (c1, c2) = @calib3d.correct_matches(f, [{ x: 1.0, y: 0.0, }], [
    { x: 1.0, y: 0.2, },
  ])
  assert_eq(c1.length(), 1)
  assert_eq(c2.length(), 1)
  let obj = [
    @math64.Vec3::new(0.0, 0.0, 0.0),
    @math64.Vec3::new(1.0, 0.0, 0.0),
    @math64.Vec3::new(1.0, 1.0, 0.0),
    @math64.Vec3::new(0.0, 1.0, 0.0),
  ]
  let img_pts : Array[@imgproc.Point2f] = [
    { x: 50.0, y: 50.0, },
    { x: 75.0, y: 50.0, },
    { x: 75.0, y: 75.0, },
    { x: 50.0, y: 75.0, },
  ]
  let (pa, pb) = @calib3d.solve_pnp_ippe(obj, img_pts, intr)
  assert_true(
    @calib3d.reprojection_error(obj, img_pts, pa, intr) <=
    @calib3d.reprojection_error(obj, img_pts, pb, intr) + 1.0e-6,
  )
  let psq = @calib3d.solve_pnp_sqpnp(obj, img_pts, intr)
  assert_true(@calib3d.reprojection_error(obj, img_pts, psq, intr) < 1.0e-2)
  let tmat = @core.Mat::zeros(12, 12, channels=1, depth=@core.F64)
  for y in 0..<12 {
    for x in 0..<12 {
      tmat.set(y, x, (x * x + y * y).to_double())
    }
  }
  let (w, sc_aff) = @calib3d.align_ecc_affine(tmat, tmat, max_iters=3)
  assert_eq(w.length(), 6)
  assert_true(sc_aff > 0.99)
}

///|
test "calib3d calibrate_robot_world solves AX = ZB" {
  let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
  let rx = @calib3d.rodrigues(@math64.Vec3::new(0.4, 0.0, 0.0))
  let ry = @calib3d.rodrigues(@math64.Vec3::new(0.0, 0.5, 0.0))
  let rz = @calib3d.rodrigues(@math64.Vec3::new(0.0, 0.0, 0.6))
  let x_true = @calib3d.pose_from_rt(id, @math64.Vec3::new(1.0, 2.0, 3.0))
  let z_true = @calib3d.pose_from_rt(id, @math64.Vec3::new(0.5, -0.5, 1.0))
  let a_list = [
    @calib3d.pose_from_rt(rx, @math64.Vec3::new(0.2, 0.1, 0.3)),
    @calib3d.pose_from_rt(ry, @math64.Vec3::new(-0.3, 0.4, 0.1)),
    @calib3d.pose_from_rt(rz, @math64.Vec3::new(0.1, -0.2, 0.5)),
  ]
  let b_list : Array[@calib3d.Pose] = []
  let zi = @calib3d.pose_inverse(z_true)
  for a in a_list {
    // B = Z^-1 A X
    let bt = @math64.Vec3::new(
      a.rmat[0] * x_true.tvec.x +
      a.rmat[1] * x_true.tvec.y +
      a.rmat[2] * x_true.tvec.z +
      a.tvec.x +
      zi.tvec.x,
      a.rmat[3] * x_true.tvec.x +
      a.rmat[4] * x_true.tvec.y +
      a.rmat[5] * x_true.tvec.z +
      a.tvec.y +
      zi.tvec.y,
      a.rmat[6] * x_true.tvec.x +
      a.rmat[7] * x_true.tvec.y +
      a.rmat[8] * x_true.tvec.z +
      a.tvec.z +
      zi.tvec.z,
    )
    b_list.push(@calib3d.pose_from_rt(a.rmat, bt))
  }
  let (x_est, z_est) = @calib3d.calibrate_robot_world(a_list[:], b_list[:])
  assert_true((x_est.tvec.x - x_true.tvec.x).abs() < 1.0e-3)
  assert_true((z_est.tvec.y - z_true.tvec.y).abs() < 1.0e-3)
}
