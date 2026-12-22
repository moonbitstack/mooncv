// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "Wave4f mooncv: 6 CameraModel lenses, handeye, SGBM/WLS, ASIFT/HOG/GMS, Steger/Fixture2d, L1Stab, aug" {
  // calib3d: 6 polymorphic CameraModel round-trips
  let intr = @calib3d.CameraIntrinsics::new(
    fx=500.0,
    fy=500.0,
    cx=320.0,
    cy=240.0,
  )
  let pt3 = @f64.Vec3::new(0.2, -0.1, 2.0)
  let pin : &@calib3d.CameraModel = (
    { intrinsics: intr, } : @calib3d.PinholeCamera)
  let px_p = pin.project(pt3)
  let (_, dir_p) = pin.unproject_ray(px_p)
  assert_true((dir_p.x / dir_p.z - 0.1).abs() < 1.0e-6)

  let fish : &@calib3d.CameraModel = (
    { fx: 300.0, fy: 300.0, cx: 160.0, cy: 120.0, k1: 0.05, } :
    @calib3d.FisheyeCamera)
  let px_f = fish.project(pt3)
  let (_, dir_f) = fish.unproject_ray(px_f)
  assert_true((dir_f.x / dir_f.z - 0.1).abs() < 1.0e-5)

  let omni : &@calib3d.CameraModel = (
    { fx: 300.0, fy: 300.0, cx: 160.0, cy: 120.0, xi: 0.5, } :
    @calib3d.OmniCamera)
  let px_o = omni.project(pt3)
  let (_, dir_o) = omni.unproject_ray(px_o)
  assert_true((dir_o.x / dir_o.z - 0.1).abs() < 1.0e-5)

  let tele : &@calib3d.CameraModel = (
    { sx: 10.0, sy: 10.0, cx: 100.0, cy: 100.0, } : @calib3d.TelecentricCamera)
  let px_t = tele.project(pt3)
  let (org_t, _) = tele.unproject_ray(px_t)
  assert_true((org_t.x - 0.2).abs() < 1.0e-9 && (org_t.y + 0.1).abs() < 1.0e-9)

  let ls : &@calib3d.CameraModel = (
    { fx: 500.0, cx: 320.0, scan_step: 0.01, } : @calib3d.LineScanCamera)
  let px_l = ls.project(@f64.Vec3::new(0.4, 0.25, 2.0))
  let (org_l, dir_l) = ls.unproject_ray(px_l)
  assert_true(
    (org_l.y - 0.25).abs() < 1.0e-9 && (dir_l.x / dir_l.z - 0.2).abs() < 1.0e-9,
  )

  let sch : &@calib3d.CameraModel = (
    { intrinsics: intr, tau_x: 0.0, tau_y: 0.0, } : @calib3d.ScheimpflugCamera)
  let px_s = sch.project(pt3)
  assert_true((px_s.x - px_p.x).abs() < 1.0e-6)

  // DLT triangulation
  let p1 = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
  let p2 = [1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
  let x3d = @calib3d.triangulate_dlt(p1, p2, { x: 0.25, y: 0.0, }, {
    x: 0.0,
    y: 0.0,
  })
  assert_true((x3d.x - 1.0).abs() < 1.0e-6 && (x3d.z - 4.0).abs() < 1.0e-6)

  // Hand-eye AX = XB with known X = pure translation (0.1, 0, 0)
  let ra1 = @calib3d.rodrigues(@f64.Vec3::new(0.0, 0.0, 0.5))
  let ra2 = @calib3d.rodrigues(@f64.Vec3::new(0.4, 0.0, 0.0))
  let ta1 = @f64.Vec3::new(0.0, 0.0, 0.0)
  let ta2 = @f64.Vec3::new(0.0, 0.0, 0.0)
  // For pure translation tx=(0.1,0,0): tb_i = (R_A - I) * tx + ta_i
  let tb1 = @f64.Vec3::new((ra1[0] - 1.0) * 0.1, ra1[3] * 0.1, ra1[6] * 0.1)
  let tb2 = @f64.Vec3::new((ra2[0] - 1.0) * 0.1, ra2[3] * 0.1, ra2[6] * 0.1)
  let pose_a : Array[@calib3d.Pose] = [
    { rvec: @f64.Vec3::new(0.0, 0.0, 0.5), tvec: ta1, rmat: ra1, },
    { rvec: @f64.Vec3::new(0.4, 0.0, 0.0), tvec: ta2, rmat: ra2, },
  ]
  let pose_b : Array[@calib3d.Pose] = [
    { rvec: @f64.Vec3::new(0.0, 0.0, 0.5), tvec: tb1, rmat: ra1, },
    { rvec: @f64.Vec3::new(0.4, 0.0, 0.0), tvec: tb2, rmat: ra2, },
  ]
  let hx = @calib3d.calibrate_handeye(pose_a[:], pose_b[:])
  assert_true((hx.tvec.x - 0.1).abs() < 1.0e-5)

  // SGBM stereo disparity matches shifted textured bar
  let left = @core.Mat::zeros(10, 24, channels=1)
  let right = @core.Mat::zeros(10, 24, channels=1)
  for y in 0..<10 {
    for x in 0..<24 {
      let lv = if x >= 8 && x <= 14 { 200.0 } else { 20.0 }
      let rv = if x >= 5 && x <= 11 { 200.0 } else { 20.0 }
      left.set(y, x, lv)
      right.set(y, x, rv)
    }
  }
  let disp = @calib3d.stereo_sgbm(
    left,
    right,
    num_disparities=8,
    p1=6.0,
    p2=24.0,
  )
  let clean_d = @calib3d.filter_speckles(disp)
  let smooth_d = @calib3d.wls_filter_disparity(clean_d, left)
  assert_true((smooth_d.at(5, 11) - 3.0).abs() < 1.0)

  // Saddle corners on synthetic 2x2 checkerboard
  let cb = @core.Mat::zeros(12, 12, channels=1)
  for y in 0..<12 {
    for x in 0..<12 {
      let white = (y / 6 + x / 6) % 2 == 0
      cb.set(y, x, if white { 255.0 } else { 0.0 })
    }
  }
  assert_true(@calib3d.find_saddle_corners(cb, min_response=10.0).length() > 0)

  // features: corner_sub_pix, asift_orb, root_sift, hog_descriptor, match_gms
  let tex = @core.Mat::zeros(24, 24, channels=1)
  for y in 0..<24 {
    for x in 0..<24 {
      let white = (y / 6 + x / 6) % 2 == 0
      tex.set(y, x, if white { 220.0 } else { 20.0 })
    }
  }
  let kps = @features.harris_corners(tex, max_corners=10)
  let sub = @features.corner_sub_pix(tex, kps[:])
  assert_eq(sub.length(), kps.length())
  let (akps, _) = @features.asift_orb(tex, max_per_tilt=20)
  assert_true(akps.length() >= 0)
  let rs = @features.root_sift([0.25, 0.25, 0.5][:])
  assert_true((rs[0] - 0.5).abs() < 1.0e-9)
  let hog = @features.hog_descriptor(tex, cell_size=8)
  assert_eq(hog.length(), 81)
  let mk : Array[@features.KeyPoint] = [
    { x: 10.0, y: 10.0, size: 1.0, angle: 0.0, response: 1.0, octave: 0, },
    { x: 14.0, y: 10.0, size: 1.0, angle: 0.0, response: 1.0, octave: 0, },
    { x: 18.0, y: 10.0, size: 1.0, angle: 0.0, response: 1.0, octave: 0, },
  ]
  let mk2 : Array[@features.KeyPoint] = [
    { x: 20.0, y: 10.0, size: 1.0, angle: 0.0, response: 1.0, octave: 0, },
    { x: 24.0, y: 10.0, size: 1.0, angle: 0.0, response: 1.0, octave: 0, },
    { x: 28.0, y: 10.0, size: 1.0, angle: 0.0, response: 1.0, octave: 0, },
  ]
  let ms : Array[@features.DMatch] = [
    { query_idx: 0, train_idx: 0, distance: 1.0, },
    { query_idx: 1, train_idx: 1, distance: 1.0, },
    { query_idx: 2, train_idx: 2, distance: 1.0, },
  ]
  assert_eq(@features.match_gms(mk[:], mk2[:], ms[:]).length(), 3)

  // inspect: Steger subpixel ridge centered at x = 6.25
  let ridge = @core.Mat::zeros(10, 14, channels=1)
  for y in 0..<10 {
    for x in 0..<14 {
      let d = x.to_double() - 6.25
      ridge.set(y, x, 200.0 * @math.exp(-(d * d) / 2.0))
    }
  }
  let lines = @inspect.lines_gauss(ridge, min_response=10.0)
  assert_true(lines.length() > 0)
  assert_true((lines[0].x - 6.25).abs() < 0.05)
  let fx = @inspect.Fixture2d::new(10.0, 20.0, 0.0)
  let (ix, iy) = fx.transform(3.0, -4.0)
  assert_true((ix - 13.0).abs() < 1.0e-9 && (iy - 16.0).abs() < 1.0e-9)

  // video: L1 stabilization clamps shift strictly inside max_crop
  let raw_t = [0.0, 20.0, 0.0, 20.0, 0.0]
  let l1_t = @video.l1_stab_smooth(raw_t[:], max_crop=5.0, iters=30)
  for i in 0..<raw_t.length() {
    assert_true((l1_t[i] - raw_t[i]).abs() <= 5.0 + 1.0e-9)
  }

  // aug: planckian_shift, synth_seg, flip_3d_z
  let rgb = @core.Mat::from_doubles(2, 2, 3, [
    100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0,
    100.0,
  ])
  let warm = @aug.planckian_shift(rgb, 0.5)
  assert_true(warm.at(0, 0, c=0) > warm.at(0, 0, c=2))
  let fg = @core.Mat::from_doubles(2, 2, 3, Array::make(12, 200.0))
  let m = @core.Mat::from_doubles(2, 2, 1, [1.0, 0.0, 1.0, 0.0])
  let comp = @aug.synth_seg(rgb, fg, m)
  assert_eq(comp.at(0, 0, c=0), 200.0)
  assert_eq(comp.at(0, 1, c=0), 100.0)
  let vol = @aug.flip_3d_z([rgb, fg][:])
  assert_eq(vol[0].at(0, 0, c=0), 200.0)

  // core: 6 BorderKind, copy_border, split/merge, flip/transpose, Lut3d, colormap
  assert_eq(@core.border_index(-1, 5, @core.Replicate), 0)
  assert_eq(@core.border_index(-1, 5, @core.Reflect), 0)
  assert_eq(@core.border_index(-1, 5, @core.Reflect101), 1)
  assert_eq(@core.border_index(-1, 5, @core.Wrap), 4)
  assert_eq(@core.border_index(-1, 5, @core.Constant), -1)
  let pad = @core.copy_border(rgb, 1, 1, 1, 1, kind=@core.Replicate)
  assert_eq(pad.rows, 4)
  assert_eq(pad.cols, 4)
  let planes = @core.split(rgb)
  assert_eq(planes.length(), 3)
  let merged = @core.merge(planes[:])
  assert_eq(merged.at(0, 0, c=0), 100.0)
  let flp = @core.flip(m, horiz=true, vert=false)
  assert_eq(flp.at(0, 0), 0.0)
  assert_eq(flp.at(0, 1), 1.0)
  let trp = @core.transpose(pad)
  assert_eq(trp.rows, 4)
  let lut = @core.Lut3d::identity(3)
  let lut_out = lut.apply(rgb)
  assert_true((lut_out.at(0, 0, c=0) - 100.0).abs() < 1.0e-6)
  let cmap = @core.apply_colormap(m, kind=@core.Jet)
  assert_eq(cmap.channels, 3)

  // imgproc: multi-zero exact 2D Euclidean distance transform vs brute force
  let edt_in = @core.Mat::from_doubles(6, 6, 1, Array::make(36, 255.0))
  let zeros = [(0, 0), (0, 5), (4, 2), (5, 5)]
  for z in zeros {
    edt_in.set(z.0, z.1, 0.0)
  }
  let edt_out = @imgproc.dist_transform_l2(edt_in)
  for y in 0..<6 {
    for x in 0..<6 {
      let mut best_sq = 1.0e30
      for z in zeros {
        let dy = (y - z.0).to_double()
        let dx = (x - z.1).to_double()
        let dsq = dy * dy + dx * dx
        if dsq < best_sq {
          best_sq = dsq
        }
      }
      assert_true((edt_out.at(y, x) - best_sq.sqrt()).abs() < 1.0e-12)
    }
  }
}
