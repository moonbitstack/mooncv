// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "arith mul/div/scale_abs/bitwise/compare" {
  let a = @core.Mat::from_doubles(2, 2, 1, [10.0, 20.0, 30.0, 40.0], depth=U8)
  let b = @core.Mat::from_doubles(2, 2, 1, [2.0, 4.0, 5.0, 8.0], depth=U8)
  let m = @core.mul_mat(a, b)
  assert_eq(m.at(0, 0), 20.0)
  assert_eq(m.at(1, 1), 255.0)
  let d = @core.div_mat(a, b)
  assert_eq(d.at(0, 0), 5.0)
  assert_eq(d.at(1, 1), 5.0)
  let z = @core.Mat::zeros(2, 2, channels=1, depth=U8)
  assert_eq(@core.div_mat(a, z).at(0, 0), 0.0)
  let sa = @core.scale_abs(a, alpha=-2.0, beta=5.0)
  assert_eq(sa.at(0, 0), 15.0)
  let bn = @core.bitwise_not(@core.Mat::from_doubles(1, 1, 1, [0.0], depth=U8))
  assert_eq(bn.at(0, 0), 255.0)
  let ba = @core.bitwise_and(
    @core.Mat::from_doubles(1, 1, 1, [12.0], depth=U8),
    @core.Mat::from_doubles(1, 1, 1, [10.0], depth=U8),
  )
  assert_eq(ba.at(0, 0), 8.0)
  let bo = @core.bitwise_or(
    @core.Mat::from_doubles(1, 1, 1, [12.0], depth=U8),
    @core.Mat::from_doubles(1, 1, 1, [10.0], depth=U8),
  )
  assert_eq(bo.at(0, 0), 14.0)
  let bx = @core.bitwise_xor(
    @core.Mat::from_doubles(1, 1, 1, [12.0], depth=U8),
    @core.Mat::from_doubles(1, 1, 1, [10.0], depth=U8),
  )
  assert_eq(bx.at(0, 0), 6.0)
  let cmp = @core.compare_mat(
    a,
    @core.Mat::from_doubles(2, 2, 1, [10.0, 25.0, 20.0, 40.0], depth=U8),
    Gt,
  )
  assert_eq(cmp.at(0, 0), 0.0)
  assert_eq(cmp.at(1, 0), 255.0)
}

///|
test "stat norm/normalize/find_nonzero/reduce/magnitude/phase" {
  let m = @core.Mat::from_doubles(2, 2, 1, [3.0, 4.0, 0.0, 0.0], depth=F64)
  assert_true((@core.norm(m, kind=L1) - 7.0).abs() < 1.0e-9)
  assert_true((@core.norm(m, kind=L2) - 5.0).abs() < 1.0e-9)
  assert_true((@core.norm(m, kind=Inf) - 4.0).abs() < 1.0e-9)
  let nm = @core.normalize_mat(m, alpha=1.0, kind=L2)
  assert_true((@core.norm(nm, kind=L2) - 1.0).abs() < 1.0e-9)
  assert_eq(@core.find_nonzero(m).length(), 2)
  let rr = @core.reduce_rows(m)
  assert_true((rr.at(0, 0) - 3.5).abs() < 1.0e-9)
  assert_true((rr.at(1, 0) - 0.0).abs() < 1.0e-9)
  let rc = @core.reduce_cols(m)
  assert_true((rc.at(0, 0) - 1.5).abs() < 1.0e-9)
  let gx = @core.Mat::from_doubles(1, 1, 1, [3.0], depth=F64)
  let gy = @core.Mat::from_doubles(1, 1, 1, [4.0], depth=F64)
  assert_true((@core.magnitude(gx, gy).at(0, 0) - 5.0).abs() < 1.0e-9)
  assert_true(
    (@core.phase(gx, gy).at(0, 0) - @math.atan2(4.0, 3.0)).abs() < 1.0e-9,
  )
}

///|
test "raw nv21/yv12/uyvy/bayer_ea" {
  let buf = Bytes::from_array([
    b'\x80', b'\x80', b'\x80', b'\x80', b'\x80', b'\x80',
  ])
  let nv21 = @core.nv21_to_rgb(buf, 2, 2)
  let yv12 = @core.yv12_to_rgb(buf, 2, 2)
  assert_eq(nv21.channels, 3)
  assert_eq(yv12.channels, 3)
  assert_true((nv21.at(0, 0, c=0) - yv12.at(0, 0, c=0)).abs() < 1.0e-9)
  let uyvy_buf = Bytes::from_array([
    b'\x80', b'\x80', b'\x80', b'\x80', b'\x80', b'\x80', b'\x80', b'\x80',
  ])
  let uyvy = @core.uyvy_to_rgb(uyvy_buf, 2, 2)
  assert_eq(uyvy.rows, 2)
  assert_eq(uyvy.cols, 2)
  let raw = @core.Mat::from_doubles(6, 6, 1, Array::make(36, 100.0), depth=U8)
  let rgb = @core.bayer_rggb_to_rgb_ea(raw)
  assert_true((rgb.at(3, 3, c=0) - 100.0).abs() < 1.0e-6)
  assert_true((rgb.at(3, 3, c=1) - 100.0).abs() < 1.0e-6)
  assert_true((rgb.at(3, 3, c=2) - 100.0).abs() < 1.0e-6)
}

///|
test "mat row/iter_rows, stat covar/pca, color Lut1d" {
  let m = @core.Mat::from_doubles(
    2,
    3,
    1,
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    depth=F64,
  )
  assert_eq(m[1][2], 6.0)
  let mut row_cnt = 0
  for _r in m.iter_rows() {
    row_cnt = row_cnt + 1
  }
  assert_eq(row_cnt, 2)
  let samples : Array[Array[Double]] = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
  let (mean, cov) = @core.covar(samples)
  assert_true((mean[0] - 3.0).abs() < 1.0e-9)
  assert_true((cov[0] - 4.0).abs() < 1.0e-9)
  let (pm, pcs) = @core.pca(samples, 1)
  assert_true((pm[1] - 4.0).abs() < 1.0e-9)
  assert_eq(pcs.length(), 1)
  assert_true((pcs[0][0].abs() - pcs[0][1].abs()).abs() < 1.0e-6)
  let lut = @core.Lut1d::identity()
  let out = lut.apply(@core.Mat::from_doubles(1, 2, 1, [12.0, 240.0], depth=U8))
  assert_eq(out.at(0, 0), 12.0)
  assert_eq(out.at(0, 1), 240.0)
}
