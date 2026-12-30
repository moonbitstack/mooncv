// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "Region boolean lattice, connection, moments, dilate, and gray_stats" {
  let mask = @core.Mat::zeros(10, 10, channels=1, depth=@core.U8)
  for y in 1..<=3 {
    for x in 1..<=3 {
      mask.set(y, x, 255.0)
    }
  }
  for y in 6..<=8 {
    for x in 6..<=8 {
      mask.set(y, x, 255.0)
    }
  }
  let r = Region::from_mask(mask)
  assert_eq(r.area(), 18)
  assert_true(r.contains(2, 2))
  assert_true(!r.contains(4, 4))
  let comp = r.complement(10, 10)
  assert_eq(comp.area(), 82)
  assert_eq(r.sym_diff(r).area(), 0)
  let comps = r.connection()
  assert_eq(comps.length(), 2)
  let filtered = Region::select_shape(comps[:], min_area=5, max_area=12)
  assert_eq(filtered.length(), 2)
  assert_true(comps[0].circularity() > 0.4)
  assert_true(comps[0].eccentricity() < 0.2)
  assert_eq(comps[0].dilate_rect(1, 1).area(), 25)
  let gs = r.gray_stats(mask)
  assert_eq(gs.count, 18)
  assert_true((gs.mean - 255.0).abs() < 1.0e-9)
}

///|
test "Xld geometry and robust Huber line/circle fitting" {
  let sq : Xld = {
    points: [
      { x: 0.0, y: 0.0, response: 1.0, },
      { x: 4.0, y: 0.0, response: 1.0, },
      { x: 4.0, y: 3.0, response: 1.0, },
      { x: 0.0, y: 3.0, response: 1.0, },
    ],
    closed: true,
  }
  assert_true((sq.length() - 14.0).abs() < 1.0e-9)
  assert_true((sq.area() - 12.0).abs() < 1.0e-9)
  let (cx, cy) = sq.centroid()
  assert_true((cx - 2.0).abs() < 1.0e-9 && (cy - 1.5).abs() < 1.0e-9)
  let line_pts : Array[SubpixPoint] = [
    { x: 0.0, y: 2.0, response: 1.0, },
    { x: 1.0, y: 2.0, response: 1.0, },
    { x: 2.0, y: 2.0, response: 1.0, },
    { x: 3.0, y: 2.0, response: 1.0, },
    { x: 4.0, y: 2.0, response: 1.0, },
    { x: 2.0, y: 12.0, response: 1.0, },
  ]
  let lf = fit_line_huber(line_pts[:], delta=1.0, iters=10)
  assert_true(lf.vy.abs() < 0.08)
  let circ_pts : Array[SubpixPoint] = []
  for i in 0..<16 {
    let a = i.to_double() * 6.283185307179586 / 16.0
    circ_pts.push({
      x: 5.0 + 3.0 * @math.cos(a),
      y: 7.0 + 3.0 * @math.sin(a),
      response: 1.0,
    })
  }
  let cf = fit_circle_huber(circ_pts[:])
  assert_true((cf.cx - 5.0).abs() < 1.0e-4)
  assert_true((cf.cy - 7.0).abs() < 1.0e-4)
  assert_true((cf.radius - 3.0).abs() < 1.0e-4)
}

///|
test "PatternModel implementations find translated template" {
  let scene = @core.Mat::zeros(16, 16, channels=1, depth=@core.F64)
  let tmpl = @core.Mat::zeros(6, 6, channels=1, depth=@core.F64)
  for y in 1..<5 {
    for x in 1..<5 {
      tmpl.set(y, x, 200.0)
      scene.set(y + 4, x + 5, 200.0)
    }
  }
  let ncc = NccModel::create(tmpl)
  let p_ncc = PatternModel::find_pose(ncc, scene)
  assert_eq(p_ncc.x.to_int(), 5)
  assert_eq(p_ncc.y.to_int(), 4)
  assert_true(p_ncc.score > 0.99)
  let shp = ShapeModel::create(tmpl)
  let p_shp = PatternModel::find_pose(shp, scene)
  assert_eq(p_shp.x.to_int(), 5)
  assert_eq(p_shp.y.to_int(), 4)
  let def = DeformModel::create(tmpl, max_shift=1)
  let p_def = PatternModel::find_pose(def, scene)
  assert_true(p_def.score > 0.95)
  let comp = CompModel::create([shp])
  let p_comp = PatternModel::find_pose(comp, scene)
  assert_true(p_comp.score > 0.95)
}

///|
test "2D caliper, MetrologyModel, and inspect_bead" {
  let img = @core.Mat::zeros(20, 24, channels=1, depth=@core.F64)
  for y in 0..<20 {
    for x in 8..<=13 {
      img.set(y, x, 200.0)
    }
  }
  let rect : CaliperRect = {
    cx: 10.5,
    cy: 10.0,
    angle: 0.0,
    length1: 8.0,
    length2: 1.0,
  }
  let pairs = measure_caliper_2d(img, rect, min_amp=20.0)
  assert_eq(pairs.length(), 1)
  assert_true((pairs[0].width - 6.0).abs() < 0.8)
  let metro = MetrologyModel::new().add_caliper({
    cx: 0.0,
    cy: 0.0,
    angle: 0.0,
    length1: 8.0,
    length2: 1.0,
  })
  let fx = Fixture2d::new(10.5, 10.0, 0.0)
  let res = metro.measure(img, fx, min_amp=20.0)
  assert_eq(res.length(), 1)
  assert_eq(res[0].length(), 1)
  let bead = inspect_bead(
    img,
    [(10.5, 4.0), (10.5, 10.0), (10.5, 16.0)][:],
    half_width=8.0,
    min_width=4.0,
    max_width=8.0,
    min_amp=20.0,
  )
  assert_eq(bead.length(), 3)
  assert_true(bead[1].ok)
}

///|
test "VariationModel hysteresis, periodic_notch_residual, and PatchMemory" {
  let clean = @core.Mat::zeros(8, 8, channels=1, depth=@core.F64)
  for y in 0..<8 {
    for x in 0..<8 {
      clean.set(y, x, 100.0)
    }
  }
  let vm = VariationModel::new(8, 8)
  vm.train(clean)
  vm.train(clean)
  let defect = clean.clone()
  defect.set(4, 4, 150.0)
  defect.set(4, 5, 106.0)
  let hm = vm.hysteresis_defects(defect, low_tol=4.0, high_tol=20.0)
  assert_true(hm.at(4, 4) > 127.0)
  assert_true(hm.at(4, 5) > 127.0)
  let grid = @core.Mat::zeros(8, 8, channels=1, depth=@core.F64)
  for y in 0..<8 {
    for x in 0..<8 {
      grid.set(y, x, (y % 2).to_double() * 20.0 + (x % 2).to_double() * 10.0)
    }
  }
  let resid = periodic_notch_residual(grid)
  assert_true(resid.at(2, 2) < 1.0e-6)
  let pm = PatchMemory::new(patch_size=3, stride=1)
  pm.fit([clean][:])
  let amap = pm.anomaly_map(defect)
  assert_true(amap.at(4, 4) > 40.0)
  assert_true(amap.at(1, 1) < 1.0e-6)
  let hm2 = vm.detect_defects(defect, low_tol=4.0, high_tol=20.0)
  assert_true(hm2.at(4, 4) > 127.0)
  let fft_bin = fft_texture_defect(grid, thresh=1.0)
  assert_eq(fft_bin.at(2, 2), 0.0)
  let pci = PatchCoreIndex::new(patch_size=3, stride=1)
  pci.fit([clean][:])
  let pmap = pci.anomaly_map(defect)
  assert_true(pmap.at(4, 4) > 40.0)
}

///|
test "Region fill_up, erode/dilate helpers, fit_circle_irls, and BeadModel" {
  let ring = @core.Mat::zeros(7, 7, channels=1, depth=@core.U8)
  for y in 1..<=5 {
    for x in 1..<=5 {
      if !(y == 3 && x == 3) {
        ring.set(y, x, 255.0)
      }
    }
  }
  let r = Region::from_mask(ring)
  assert_eq(r.area(), 24)
  let filled = r.fill_up()
  assert_eq(filled.area(), 25)
  assert_eq(region_erode(filled, 1, 1).area(), 9)
  assert_eq(region_dilate(region_erode(filled, 1, 1), 1, 1).area(), 25)
  let circ_pts : Array[SubpixPoint] = []
  for i in 0..<12 {
    let a = i.to_double() * 6.283185307179586 / 12.0
    circ_pts.push({
      x: 4.0 + 2.5 * @math.cos(a),
      y: 6.0 + 2.5 * @math.sin(a),
      response: 1.0,
    })
  }
  let cf = fit_circle_irls(circ_pts[:])
  assert_true((cf.cx - 4.0).abs() < 1.0e-4)
  assert_true((cf.radius - 2.5).abs() < 1.0e-4)
  let img = @core.Mat::zeros(20, 24, channels=1, depth=@core.F64)
  for y in 0..<20 {
    for x in 8..<=13 {
      img.set(y, x, 200.0)
    }
  }
  let bm = BeadModel::new(
    [(10.5, 4.0), (10.5, 10.0), (10.5, 16.0)],
    half_width=8.0,
    min_width=4.0,
    max_width=8.0,
    min_amp=20.0,
  )
  let res = bm.inspect(img)
  assert_eq(res.length(), 3)
  assert_true(res[1].ok)
}
