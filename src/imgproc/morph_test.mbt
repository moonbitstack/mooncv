// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "morph top_hat/black_hat/geodesic_recon/skeleton_thin" {
  let img = @core.Mat::zeros(7, 7, channels=1, depth=@core.F64)
  img.set(3, 3, 255.0)
  let th = @imgproc.top_hat(img, ksize=3)
  assert_eq(th.at(3, 3), 255.0)
  let bh_src = @core.Mat::from_doubles(
    7,
    7,
    1,
    Array::make(49, 255.0),
    depth=@core.F64,
  )
  bh_src.set(3, 3, 0.0)
  let bh = @imgproc.black_hat(bh_src, ksize=3)
  assert_eq(bh.at(3, 3), 255.0)
  let mask = @core.Mat::zeros(5, 5, channels=1, depth=@core.F64)
  for x in 1..<4 {
    mask.set(2, x, 100.0)
  }
  let marker = @core.Mat::zeros(5, 5, channels=1, depth=@core.F64)
  marker.set(2, 1, 100.0)
  let rec = @imgproc.geodesic_recon(marker, mask)
  assert_eq(rec.at(2, 3), 100.0)
  assert_eq(rec.at(0, 0), 0.0)
  let thick = @core.Mat::zeros(9, 9, channels=1, depth=@core.U8)
  for y in 2..<7 {
    for x in 3..<6 {
      thick.set(y, x, 255.0)
    }
  }
  let skel = @imgproc.skeleton_thin(thick)
  let mut cnt = 0
  for y in 0..<9 {
    for x in 0..<9 {
      if skel.at(y, x) > 0.0 {
        cnt = cnt + 1
      }
    }
  }
  assert_true(cnt > 0 && cnt < 15)
}

///|
test "ridge/integral3/hist extras" {
  let img = @core.Mat::zeros(9, 9, channels=1, depth=@core.F64)
  for y in 1..<8 {
    img.set(y, 4, 200.0)
  }
  let sato = @imgproc.sato_tubeness(img, black_ridges=false)
  let meij = @imgproc.meijering_neuriteness(img)
  let hess = @imgproc.hessian_response(img)
  assert_true(sato.at(4, 4) > 0.0)
  assert_true(meij.at(4, 4) > 0.0)
  assert_eq(hess.rows, 9)
  let (sat, sq, tilted) = @imgproc.integral3(img)
  assert_eq(sat.rows, 10)
  assert_eq(sq.rows, 10)
  assert_eq(tilted.rows, 10)
  let sq_acc = @core.Mat::zeros(9, 9, channels=1, depth=@core.F64)
  @imgproc.accumulate_square(img, sq_acc)
  assert_eq(sq_acc.at(4, 4), 40000.0)
  let p_acc = @core.Mat::zeros(9, 9, channels=1, depth=@core.F64)
  @imgproc.accumulate_product(img, img, p_acc)
  assert_eq(p_acc.at(4, 4), 40000.0)
  let h1 : Array[Double] = [0.2, 0.5, 0.3]
  assert_true(
    (@imgproc.hist_distance(h1, h1, metric=Corr) - 1.0).abs() < 1.0e-9,
  )
  assert_true(@imgproc.hist_distance(h1, h1, metric=ChiSqr).abs() < 1.0e-9)
  assert_true(
    (@imgproc.hist_distance(h1, h1, metric=Intersect) - 1.0).abs() < 1.0e-9,
  )
  assert_true(
    @imgproc.hist_distance(h1, h1, metric=Bhattacharyya).abs() < 1.0e-9,
  )
  let lt = @imgproc.log_transform(img)
  assert_true((lt.at(4, 4) - @math.ln(201.0)).abs() < 1.0e-9)
  let bp = @imgproc.back_project(img, [0.1, 0.9], bins=2)
  assert_true((bp.at(4, 4) - 0.9).abs() < 1.0e-9)
}
