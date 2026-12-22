// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "wave4d: imgproc ridge/subdiv, features line, calib3d usac/reg" {
  // Frangi vesselness peaks on a bright horizontal ridge
  let ridge = @core.Mat::zeros(7, 7, channels=1, depth=@core.F64)
  for x in 0..<7 {
    ridge.set(3, x, 100.0)
  }
  let v = @imgproc.frangi_vesselness(ridge, beta=0.5, c=15.0)
  assert_true(v.at(3, 3) > v.at(1, 3))

  // Bowyer-Watson Delaunay 2D triangulation on unit square (2 triangles)
  let sq : Array[@imgproc.Point2f] = [
    { x: 0.0, y: 0.0, },
    { x: 1.0, y: 0.0, },
    { x: 1.0, y: 1.0, },
    { x: 0.0, y: 1.0, },
  ]
  let tris = @imgproc.delaunay_2d(sq)
  assert_eq(tris.length(), 2)
  assert_true(
    @imgproc.in_circumcircle(
      { x: 0.0, y: 0.0, },
      { x: 1.0, y: 0.0, },
      { x: 0.0, y: 1.0, },
      { x: 0.2, y: 0.2, },
    ),
  )

  // Segment extraction and binary descriptor
  let box_img = @core.Mat::zeros(12, 12, channels=1, depth=@core.F64)
  for y in 4..<8 {
    for x in 2..<10 {
      box_img.set(y, x, 200.0)
    }
  }
  let segs = @features.detect_segments(box_img, min_len=4, grad_thresh=20.0)
  assert_true(segs.length() >= 1)
  let _ = @features.line_descriptor(box_img, segs[0])

  // USAC robust line fit under 2 gross outliers
  let pts = [
    (0.0, 0.0),
    (1.0, 1.0),
    (2.0, 2.0),
    (3.0, 3.0),
    (4.0, 4.0),
    (5.0, 5.0),
    (1.0, 10.0),
    (4.0, -8.0),
  ]
  let (model, inliers) = @calib3d.fit_line_usac(
    pts,
    cfg=@calib3d.UsacConfig::default(threshold=0.2, max_iters=120),
  )
  let mut cnt = 0
  for ok in inliers {
    if ok {
      cnt = cnt + 1
    }
  }
  assert_eq(cnt, 6)
  assert_true((model.0 + model.1).abs() < 1.0e-6)

  // ECC illumination-invariant registration
  let tmpl = @core.Mat::zeros(6, 6, channels=1, depth=@core.F64)
  tmpl.set(2, 2, 100.0)
  tmpl.set(2, 3, 200.0)
  let mov = @core.Mat::zeros(6, 6, channels=1, depth=@core.F64)
  mov.set(2, 3, 50.0)
  mov.set(2, 4, 100.0)
  let (dx, dy, sc) = @calib3d.align_ecc_shift(tmpl, mov, max_shift=2)
  assert_eq(dx, -1)
  assert_eq(dy, 0)
  assert_true(sc > 0.99)
}

///|
test "wave4d: inspect model/anomaly, video bg, vision prep/superres" {
  // NccModel & polarity-invariant ShapeModel
  let tmpl = @core.Mat::zeros(5, 5, channels=1, depth=@core.F64)
  tmpl.set(2, 2, 200.0)
  tmpl.set(2, 3, 200.0)
  tmpl.set(3, 2, 200.0)
  let scene = @core.Mat::zeros(10, 10, channels=1, depth=@core.F64)
  scene.set(5, 6, 200.0)
  scene.set(5, 7, 200.0)
  scene.set(6, 6, 200.0)
  let ncc = @inspect.NccModel::create(tmpl)
  let hit = ncc.find(scene)
  assert_eq(hit.x, 4)
  assert_eq(hit.y, 3)
  assert_true(hit.score > 0.99)

  // Inverted polarity scene still matches ShapeModel cleanly
  let inv_scene = @core.Mat::zeros(10, 10, channels=1, depth=@core.F64)
  for y in 0..<10 {
    for x in 0..<10 {
      inv_scene.set(y, x, 255.0 - scene.at(y, x))
    }
  }
  let sm = @inspect.ShapeModel::create(tmpl, min_mag=10.0)
  let shit = sm.find(inv_scene)
  assert_eq(shit.x, 4)
  assert_eq(shit.y, 3)
  assert_true(shit.score > 0.95)

  // VariationModel catches surface defect pixel
  let golden = @core.Mat::zeros(4, 4, channels=1, depth=@core.F64)
  for y in 0..<4 {
    for x in 0..<4 {
      golden.set(y, x, 100.0)
    }
  }
  let vm = @inspect.VariationModel::new(4, 4)
  vm.train(golden)
  vm.train(golden)
  let bad = golden.clone()
  bad.set(2, 1, 180.0)
  let defect = vm.compare(bad, abs_tol=10.0)
  assert_eq(defect.at(2, 1), 255.0)
  assert_eq(defect.at(0, 0), 0.0)

  // Adaptive Gaussian background subtractor
  let bg = @video.BgModel::new(4, 4)
  let _ = bg.apply(golden)
  let mask = bg.apply(bad)
  assert_eq(mask.at(2, 1), 255.0)
  assert_eq(mask.at(0, 0), 0.0)

  // Letterbox / unletterbox round-trip
  let wide = @core.Mat::zeros(100, 200, channels=1, depth=@core.F64)
  let (lb, meta) = @vision.letterbox(wide, 100, 100)
  assert_eq(lb.rows, 100)
  assert_eq(lb.cols, 100)
  let (ux1, uy1, ux2, uy2) = @vision.unletterbox_box(
    meta, 0.0, 25.0, 100.0, 75.0,
  )
  assert_true((ux1 - 0.0).abs() < 1.0e-6)
  assert_true((uy1 - 0.0).abs() < 1.0e-6)
  assert_true((ux2 - 200.0).abs() < 1.0e-6)
  assert_true((uy2 - 100.0).abs() < 1.0e-6)

  // Seamless Hann tile blending of constant tiles preserves constant intensity
  let tile = @core.Mat::zeros(4, 4, channels=1, depth=@core.F64)
  for y in 0..<4 {
    for x in 0..<4 {
      tile.set(y, x, 42.0)
    }
  }
  let merged = @vision.blend_tiles(4, 6, 1, [(0, 0, tile), (2, 0, tile)])
  assert_true((merged.at(2, 3) - 42.0).abs() < 1.0e-9)

  // D13 delegations produce exact results
  let sat = @vision.integral_image(golden)
  assert_true((sat.at(4, 4) - 1600.0).abs() < 1.0e-9)
}
