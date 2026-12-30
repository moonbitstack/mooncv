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
}
