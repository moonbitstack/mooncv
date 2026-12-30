// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Unit tests covering Wave A1 SOTA upgrades: zero-copy NDArray Mat/view,
// moonknob presets, TileOp VisionGraph, annotators/PolyZone, guided/FGS/L0
// smoothing, CLAHE/match_hist, Hu moments, essential matrix, RS error
// correction, 6-DoF Kabsch ICP, and stateless moonrand/key augmentation.

///|
test "wavea1: zero-copy Mat roi mutates backing NDArray directly" {
  let m = @core.Mat::zeros(6, 6, channels=1)
  let r = m.roi(2, 2, 2, 2)
  r.set(0, 1, 42.5)
  assert_eq(m.at(2, 3), 42.5)
  let arr = m.to_ndarray()
  assert_eq(arr.at([2, 3, 0]).to_double(), 42.5)
}

///|
test "wavea1: hconcat vconcat rotate_90" {
  let a = @core.Mat::from_doubles(2, 2, 1, [1.0, 2.0, 3.0, 4.0])
  let b = @core.Mat::from_doubles(2, 2, 1, [5.0, 6.0, 7.0, 8.0])
  let hc = @core.hconcat([a, b][:])
  assert_eq(hc.rows, 2)
  assert_eq(hc.cols, 4)
  assert_eq(hc.at(0, 2), 5.0)
  let vc = @core.vconcat([a, b][:])
  assert_eq(vc.rows, 4)
  assert_eq(vc.cols, 2)
  assert_eq(vc.at(2, 1), 6.0)
  let rot = @core.rotate_90(a, k=1)
  assert_eq(rot.at(0, 0), 3.0)
  assert_eq(rot.at(0, 1), 1.0)
  assert_eq(rot.at(1, 1), 2.0)
}

///|
test "wavea1: all moonknob Config::resolve presets override cleanly" {
  let s = @core.SauvolaConfig::resolve(window_size=11, k=0.15)
  assert_eq(s.window_size, 11)
  assert_eq(s.k, 0.15)
  let l0 = @core.L0SmoothConfig::resolve(lambda=0.05)
  assert_eq(l0.lambda, 0.05)
  let bm = @core.Bm3dConfig::resolve(sigma=15.0)
  assert_eq(bm.sigma, 15.0)
  let sf = @core.SiftConfig::resolve(octave_layers=4)
  assert_eq(sf.octave_layers, 4)
  let ob = @core.OrbConfig::resolve(max_features=256)
  assert_eq(ob.max_features, 256)
  let af = @core.AsiftConfig::resolve(num_tilts=5)
  assert_eq(af.num_tilts, 5)
  let sg = @core.SgbmConfig::resolve(num_disp=32)
  assert_eq(sg.num_disp, 32)
  let st = @core.StegerConfig::resolve(sigma=1.5)
  assert_eq(st.sigma, 1.5)
  let sm = @core.ShapeModelConfig::resolve(levels=3)
  assert_eq(sm.levels, 3)
  let sl = @core.SlicerConfig::resolve(slice_w=512)
  assert_eq(sl.slice_w, 512)
  let bt = @core.ByteTrackConfig::resolve(track_buffer=45)
  assert_eq(bt.track_buffer, 45)
  let ev = @core.EventConfig::resolve(bins=8)
  assert_eq(ev.bins, 8)
  let pr = @core.PromptConfig::resolve(max_memory=10)
  assert_eq(pr.max_memory, 10)
}

///|
struct IdentityFilter {}

///|
impl @core.CustomFilter for IdentityFilter with fn apply(_self, m) {
  m.clone()
}

///|
test "wavea1: VisionGraph valid_region and annotators/PolyZone" {
  let g = @core.VisionGraph::new()
    .add("a", IdentityFilter::{ }, halo=1)
    .add("b", IdentityFilter::{ }, halo=2)
  assert_eq(g.total_halo(), 3)
  let vr = g.valid_region(16, 20)
  assert_eq(vr.y0, 3)
  assert_eq(vr.x0, 3)
  assert_eq(vr.h, 10)
  assert_eq(vr.w, 14)
  let img = @core.Mat::zeros(20, 20, channels=3)
  let dets = [@core.DetBox::new(4.0, 4.0, 14.0, 14.0)]
  let out = @core.Annotator::annotate(
    @core.CornerAnnotator::new(tick=4),
    img,
    dets[:],
  )
  assert_eq(out.at(4, 4, c=0), 240.0)
  let halo = @core.Annotator::annotate(
    @core.HaloAnnotator::new(alpha=0.5),
    img,
    dets[:],
  )
  assert_eq(halo.at(8, 8, c=0), 120.0)
  let blur = @core.Annotator::annotate(
    @core.BlurAnnotator::new(radius=2),
    halo,
    dets[:],
  )
  assert_true(blur.at(8, 8, c=0) > 100.0)
  let pz = @core.PolyZone::new([
    (0.0, 0.0),
    (20.0, 0.0),
    (20.0, 20.0),
    (0.0, 20.0),
  ])
  assert_eq(pz.trigger(dets[:]), 1)
}

///|
test "wavea1: guided_filter fgs_smooth l0_smooth preserve step edge" {
  let h = 16
  let w = 16
  let src = @core.Mat::zeros(h, w, channels=1)
  for y in 0..<h {
    for x in 0..<w {
      src.set(y, x, if x < 8 { 20.0 } else { 220.0 })
    }
  }
  let gf = @imgproc.guided_filter(src, src, radius=2, eps=1.0)
  assert_true(gf.at(8, 12) - gf.at(8, 3) > 180.0)
  let fgs = @imgproc.fgs_smooth(src, lambda=40.0, sigma_color=10.0, iters=2)
  assert_true(fgs.at(8, 12) - fgs.at(8, 3) > 180.0)
  let l0 = @imgproc.l0_smooth(src, max_iters=4)
  assert_true(l0.at(8, 12) - l0.at(8, 3) > 150.0)
}

///|
test "wavea1: clahe and match_hist" {
  let src = @core.Mat::zeros(16, 16, channels=1)
  let ref_ = @core.Mat::zeros(16, 16, channels=1)
  for y in 0..<16 {
    for x in 0..<16 {
      src.set(y, x, ((x + y) * 2).to_double())
      ref_.set(y, x, 100.0 + ((x + y) * 4).to_double())
    }
  }
  let c = @imgproc.clahe(
    src,
    config=@core.ClaheConfig::resolve(grid_y=2, grid_x=2),
  )
  assert_true(c.at(15, 15) > c.at(0, 0))
  let mh = @imgproc.match_hist(src, ref_)
  assert_true(mh.at(8, 8) > 120.0)
}

///|
test "wavea1: moments hu_moments match_shapes point_in_poly" {
  let sq = @core.Mat::zeros(20, 20, channels=1)
  for y in 4..<12 {
    for x in 4..<12 {
      sq.set(y, x, 1.0)
    }
  }
  let sq_shift = @core.Mat::zeros(20, 20, channels=1)
  for y in 8..<16 {
    for x in 10..<18 {
      sq_shift.set(y, x, 1.0)
    }
  }
  let m1 = @imgproc.moments(sq, binary=true)
  let m2 = @imgproc.moments(sq_shift, binary=true)
  assert_eq(m1.m00, 64.0)
  let h1 = @imgproc.hu_moments(m1)
  let h2 = @imgproc.hu_moments(m2)
  assert_true((h1[0] - h2[0]).abs() < 1.0e-9)
  assert_true(@imgproc.match_shapes(m1, m2) < 1.0e-6)
  let poly : Array[@imgproc.Point2f] = [
    { x: 0.0, y: 0.0, },
    { x: 10.0, y: 0.0, },
    { x: 10.0, y: 10.0, },
    { x: 0.0, y: 10.0, },
  ]
  assert_true(@imgproc.point_in_poly(poly[:], 5.0, 5.0))
  assert_false(@imgproc.point_in_poly(poly[:], 15.0, 5.0))
}

///|
test "wavea1: rs_decode corrects 2 corrupted bytes" {
  let msg : Array[Byte] = b"BakerSt!".to_array()
  let ec_len = 6
  let cw = @detect.rs_encode(msg[:], ec_len)
  assert_true(@detect.rs_verify(cw[:], ec_len))
  // Corrupt 2 distinct bytes (max correctable = ec_len / 2 = 3)
  let bad = cw.copy()
  bad[1] = (bad[1].to_int() ^ 0x5A).to_byte()
  bad[5] = (bad[5].to_int() ^ 0xA3).to_byte()
  assert_false(@detect.rs_verify(bad[:], ec_len))
  let fixed = @detect.rs_decode(bad[:], ec_len)
  assert_true(@detect.rs_verify(fixed[:], ec_len))
  assert_eq(fixed, cw)
}

///|
test "wavea1: 6-DoF Kabsch ICP recovers rotation and translation" {
  let pts : Array[@recon.Point3d] = [
    @recon.Point3d::new(0.0, 0.0, 0.0),
    @recon.Point3d::new(1.0, 0.0, 0.0),
    @recon.Point3d::new(0.0, 2.0, 0.0),
    @recon.Point3d::new(0.0, 0.0, 3.0),
    @recon.Point3d::new(1.0, 2.0, 1.0),
  ]
  let ang = 0.25
  let c = @math.cos(ang)
  let s = @math.sin(ang)
  let dst_pts : Array[@recon.Point3d] = []
  for p in pts {
    dst_pts.push(
      @recon.Point3d::new(
        c * p.x - s * p.y + 0.5,
        s * p.x + c * p.y - 0.3,
        p.z + 1.0,
      ),
    )
  }
  let res = @recon.icp_align(
    @recon.PointCloud::new(pts),
    @recon.PointCloud::new(dst_pts),
    max_iters=30,
  )
  assert_true(res.rmse < 1.0e-5)
  assert_true((res.translation.x - 0.5).abs() < 1.0e-4)
  assert_true((res.translation.y + 0.3).abs() < 1.0e-4)
  assert_true((res.translation.z - 1.0).abs() < 1.0e-4)
  assert_true((res.rotation[0] - c).abs() < 1.0e-4)
}

///|
test "wavea1: add_gaussian_noise_key determinism and Replay json" {
  let src = @core.Mat::zeros(4, 4, channels=1, depth=@core.U8)
  for y in 0..<4 {
    for x in 0..<4 {
      src.set(y, x, 128.0)
    }
  }
  let k = @key.Key::new(42UL)
  let a = @aug.add_gaussian_noise_key(src, 10.0, k)
  let b = @aug.add_gaussian_noise_key(src, 10.0, k)
  assert_eq(a.to_doubles(), b.to_doubles())
  assert_true(a.at(0, 0) != 128.0)
  let rep : @aug.Replay = {
    flip_h: true,
    flip_v: false,
    crop: Some((1, 2, 3, 4)),
  }
  let j = rep.to_json().stringify()
  assert_true(j.contains("flip_h"))
}
