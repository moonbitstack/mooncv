// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "Wave4e mooncv: matting, stitch, aug policies, recon, detect, segment, vision" {
  // core/config presets
  assert_eq(@core.ClaheConfig::default().grid_x, 8)
  assert_eq(@core.SauvolaConfig::default().window_size, 15)
  assert_eq(@core.SgbmConfig::default().num_disp, 64)
  assert_eq(@core.ByteTrackConfig::default().track_buffer, 30)

  // photo: closed-form & info-flow matting recover crisp foreground/background + smooth boundary
  let mat_img = @core.Mat::zeros(6, 6, channels=3, depth=@core.F64)
  let trimap = @core.Mat::zeros(6, 6, channels=1, depth=@core.F64)
  for y in 0..<6 {
    for x in 0..<6 {
      let val = if x >= 3 { 240.0 } else { 15.0 }
      mat_img.set(y, x, val, c=0)
      mat_img.set(y, x, val, c=1)
      mat_img.set(y, x, val, c=2)
      let tv = if x <= 1 { 0.0 } else if x >= 4 { 255.0 } else { 128.0 }
      trimap.set(y, x, tv, c=0)
    }
  }
  let alpha_cf = @photo.closed_form_matting(mat_img, trimap, max_iter=300)
  assert_true(alpha_cf.at(2, 0) < 0.05)
  assert_true(alpha_cf.at(2, 5) > 0.95)
  assert_true(alpha_cf.at(2, 3) > alpha_cf.at(2, 2))
  let alpha_if = @photo.info_flow_matting(mat_img, trimap, max_iter=300)
  assert_true(alpha_if.at(2, 0) < 0.05)
  assert_true(alpha_if.at(2, 5) > 0.95)
  assert_true(alpha_if.at(2, 3) > alpha_if.at(2, 2))

  // stitch: 10 warpers, Voronoi/DP/graphcut seams, gain comp, multi-band blend, wave_correct, Timelapser
  let (px, py) = @stitch.warp_point(
    @stitch.Panini,
    120.0,
    100.0,
    100.0,
    100.0,
    200.0,
  )
  assert_true(px > 100.0 && (py - 100.0).abs() < 1.0e-9)
  let (cx, _) = @stitch.warp_point(
    @stitch.Cubic,
    150.0,
    100.0,
    100.0,
    100.0,
    200.0,
  )
  assert_true(cx > 100.0)
  let sl = @core.Mat::zeros(6, 6, channels=1)
  let sr = @core.Mat::zeros(6, 6, channels=1)
  for y in 0..<6 {
    for x in 0..<6 {
      sl.set(y, x, 100.0)
      sr.set(y, x, 50.0)
    }
  }
  let (_, sr_gain) = @stitch.compensate_gain(sl, sr, 3)
  assert_true((sr_gain.at(0, 0) - 100.0).abs() < 1.0e-3)
  let vor = @stitch.find_seam_voronoi(6, 4)
  assert_eq(vor[0], 2)
  let dp = @stitch.find_seam_dp(sl, sr_gain, 3)
  assert_eq(dp.length(), 6)
  let gc = @stitch.find_seam_graphcut(sl, sr_gain, 3)
  assert_eq(gc.length(), 6)
  let mb = @stitch.multi_band_blend_x(sl, sr_gain, 3, bands=2)
  assert_eq(mb.cols, 9)
  assert_true((mb.at(2, 4) - 100.0).abs() < 1.0)
  let leveled = @stitch.wave_correct([
    (0.0, 1.0),
    (1.0, 2.0),
    (2.0, 3.0),
    (3.0, 4.0),
  ])
  assert_true(leveled[0].1.abs() < 1.0e-9 && leveled[3].1.abs() < 1.0e-9)
  let tl = @stitch.Timelapser::new(10, 10, channels=1)
  let placed = tl.process(sl, 2, 3)
  assert_eq(placed.at(2, 3), 100.0)
  assert_eq(placed.at(0, 0), 0.0)

  // aug policies deterministic
  let sample = @aug.Sample::new(sl)
  let seed : Bytes = b"\x01\x03\x05\x07\x09\x0b\x0d"
  let ra1 = @aug.rand_aug(sample, 2, 0.5, seed[:])
  let ra2 = @aug.rand_aug(sample, 2, 0.5, seed[:])
  assert_eq(ra1.image.at(2, 2), ra2.image.at(2, 2))
  let ta = @aug.trivial_aug(sample, seed[:])
  assert_eq(ta.image.rows, 6)
  let aa = @aug.auto_aug(sample, seed[:])
  assert_eq(aa.image.cols, 6)
  let am = @aug.aug_mix(sl, width=2, depth=2, seed[:])
  assert_eq(am.rows, 6)

  // recon: TSDF fusion + depth cleaner + Linemod + sparse BA + LaserProfiler + deflectometry
  let vol = @recon.TsdfVolume::new(
    6,
    6,
    6,
    voxel_size=0.2,
    trunc_dist=0.5,
    origin=@recon.Point3d::new(-0.6, -0.6, 0.5),
  )
  let depth = @core.Mat::zeros(10, 10, channels=1)
  for y in 0..<10 {
    for x in 0..<10 {
      depth.set(y, x, 1.0)
    }
  }
  let cleaned = @recon.clean_depth(depth)
  assert_true((cleaned.at(5, 5) - 1.0).abs() < 1.0e-6)
  vol.integrate_depth(cleaned, 10.0, 10.0, 5.0, 5.0)
  assert_true(vol.extract_surface(iso_tol=0.5).len() > 0)

  let lm_patch = @core.Mat::zeros(5, 5, channels=1)
  for y in 0..<5 {
    for x in 0..<5 {
      lm_patch.set(y, x, if x >= 2 { 200.0 } else { 20.0 })
    }
  }
  let lm_scene = @core.Mat::zeros(9, 9, channels=1)
  for y in 0..<9 {
    for x in 0..<9 {
      lm_scene.set(y, x, if x >= 4 { 200.0 } else { 20.0 })
    }
  }
  let tmpl = @recon.LinemodTemplate::create(lm_patch)
  let hit = tmpl.match_image(lm_scene)
  assert_true(hit.score > 0.9)

  let cams : Array[@recon.SfmCamera] = [
    { fx: 100.0, fy: 100.0, cx: 50.0, cy: 50.0, tx: -1.0, ty: 0.0, tz: 0.0, },
    { fx: 100.0, fy: 100.0, cx: 50.0, cy: 50.0, tx: 1.0, ty: 0.0, tz: 0.0, },
  ]
  let gt = @recon.Point3d::new(0.2, -0.3, 5.0)
  let obs : Array[@recon.SfmObs] = [
    {
      cam_idx: 0,
      pt_idx: 0,
      u: 100.0 * (gt.x - cams[0].tx) / gt.z + 50.0,
      v: 100.0 * gt.y / gt.z + 50.0,
    },
    {
      cam_idx: 1,
      pt_idx: 0,
      u: 100.0 * (gt.x - cams[1].tx) / gt.z + 50.0,
      v: 100.0 * gt.y / gt.z + 50.0,
    },
  ]
  let init_pt = [@recon.Point3d::new(0.6, 0.2, 6.0)]
  let err0 = @recon.sfm_reprojection_rmse(cams[:], init_pt[:], obs[:])
  let refined = @recon.bundle_adjust_points(cams[:], init_pt, obs[:], iters=12)
  let err1 = @recon.sfm_reprojection_rmse(cams[:], refined[:], obs[:])
  assert_true(err1 < err0 * 0.05)

  let laser = @recon.LaserProfiler::new(
    fx=100.0,
    cx=5.0,
    cy=5.0,
    baseline=1.0,
    angle_rad=-0.7853981633974483,
  )
  let lframe = @core.Mat::zeros(11, 10, channels=1)
  for x in 0..<10 {
    lframe.set(5, x, 200.0)
  }
  let lpts = laser.profile(lframe)
  assert_eq(lpts.length(), 10)
  assert_true((lpts[0].z - 1.0).abs() < 1.0e-3)
  let (dsx, dsy) = @recon.deflectometry_slopes(lframe, lframe)
  assert_eq(dsx.rows, 11)
  assert_eq(dsy.cols, 10)

  // detect: barcode/grade/marker, EAR/gaze/horizon/cutout, XY-Cut markdown/OCV
  let bar = [255.0, 255.0, 0.0, 0.0, 255.0, 0.0, 255.0, 255.0]
  let rep = @detect.grade_code(bar[:])
  assert_eq(rep.overall, @detect.A)
  let runs = @detect.barcode_runs(bar[:])
  assert_eq(runs, [2, 2, 1, 1, 2])
  let obs_bits = [true, false, false, false]
  let exp_bits = [false, true, false, false]
  let (_, mdist) = @detect.match_marker_rot(obs_bits[:], exp_bits[:], 2)
  assert_eq(mdist, 0)
  let eye = [
    (0.0, 0.0),
    (2.0, 1.0),
    (4.0, 1.0),
    (6.0, 0.0),
    (4.0, -1.0),
    (2.0, -1.0),
  ]
  assert_true(@detect.ear_score(eye[:]) > 0.3)
  let (gx, gy) = @detect.iris_gaze((3.0, 0.0), (0.0, 0.0), (6.0, 0.0), 2.0)
  assert_true(gx.abs() < 1.0e-9 && gy.abs() < 1.0e-9)
  let hor = @detect.detect_horizon(lm_scene)
  assert_true(hor.abs() < 0.1 || (hor.abs() - 1.5707963267948966).abs() < 0.1)
  let cut = @detect.subject_cutout(mat_img, alpha_cf)
  assert_eq(cut.channels, 4)
  let md = @detect.xy_cut_markdown([
    { box_: @core.DetBox::new(100.0, 20.0, 150.0, 30.0), text: "C", },
    { box_: @core.DetBox::new(0.0, 30.0, 40.0, 40.0), text: "B", },
    { box_: @core.DetBox::new(0.0, 10.0, 40.0, 20.0), text: "A", },
  ])
  assert_eq(md, "A\n\nB\n\nC")
  assert_true((@detect.ocv_verify(lm_patch, lm_patch) - 1.0).abs() < 1.0e-9)

  // imgproc: grab_cut, random_walker, slic_labels
  let seed_m = @core.Mat::zeros(6, 6, channels=1)
  for y in 0..<6 {
    seed_m.set(y, 0, -1.0)
    seed_m.set(y, 5, 1.0)
  }
  let gcut = @imgproc.grab_cut(mat_img, seed_m)
  assert_eq(gcut.at(2, 0), 0.0)
  assert_eq(gcut.at(2, 5), 255.0)
  let rw = @imgproc.random_walker(mat_img, seed_m, max_iter=300)
  assert_true(rw.at(2, 0) < 0.1 && rw.at(2, 5) > 0.9)
  let sl_lbls = @imgproc.slic_labels(mat_img, step=3, iters=3)
  assert_eq(sl_lbls.length(), 36)

  // vision: softmax, top1_class, l2_normalize
  let probs = @vision.softmax([0.0, 2.0, 1.0])
  let (cls, p1) = @vision.top1_class(probs[:])
  assert_eq(cls, 1)
  assert_true(p1 > 0.6)
  let emb = @vision.l2_normalize([3.0, 4.0])
  assert_true((emb[0] - 0.6).abs() < 1.0e-9 && (emb[1] - 0.8).abs() < 1.0e-9)
}
