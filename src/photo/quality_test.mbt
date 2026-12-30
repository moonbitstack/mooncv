// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "inpaint_telea and ftrans_inpaint fill masked hole" {
  let src = @core.Mat::from_doubles(
    7,
    7,
    1,
    Array::make(49, 120.0),
    depth=@core.F64,
  )
  src.set(3, 3, 0.0)
  let mask = @core.Mat::zeros(7, 7, channels=1, depth=@core.U8)
  mask.set(3, 3, 255.0)
  let t = @photo.inpaint_telea(src, mask, radius=2)
  assert_true((t.at(3, 3) - 120.0).abs() < 1.0e-6)
  let f = @photo.ftrans_inpaint(src, mask, radius=2)
  assert_true((f.at(3, 3) - 120.0).abs() < 1.0e-6)
}

///|
test "quality gmsd/ms_ssim/retina_split" {
  let a = @core.Mat::from_doubles(
    8,
    8,
    1,
    Array::makei(64, fn(i) { (i * 4).to_double() }),
    depth=@core.F64,
  )
  let b = a.clone()
  assert_true(@photo.gmsd(a, b).abs() < 1.0e-9)
  assert_true((@photo.ms_ssim(a, b) - 1.0).abs() < 1.0e-6)
  let (parvo, magno) = @photo.retina_split(a)
  assert_eq(parvo.rows, 8)
  assert_eq(magno.cols, 8)
}

///|
test "dct_denoise, wiener_deconv, debevec_crf, tonemap_mantiuk, seamless_clone" {
  let flat = @core.Mat::from_doubles(
    8,
    8,
    1,
    Array::make(64, 100.0),
    depth=@core.F64,
  )
  let dn = @photo.dct_denoise(flat, sigma=10.0)
  assert_true((dn.at(4, 4) - 100.0).abs() < 1.0e-4)
  let psf = @core.Mat::from_doubles(1, 1, 1, [1.0], depth=@core.F64)
  let wd = @photo.wiener_deconv(flat, psf, balance=0.01, iters=10)
  assert_true((wd.at(4, 4) - 100.0).abs() < 5.0)
  let f1 = @core.Mat::from_doubles(
    4,
    4,
    1,
    Array::make(16, 60.0),
    depth=@core.U8,
  )
  let f2 = @core.Mat::from_doubles(
    4,
    4,
    1,
    Array::make(16, 120.0),
    depth=@core.U8,
  )
  let crf = @photo.debevec_crf([f1, f2], [-1.0, 0.0], lambda=10.0)
  assert_eq(crf.length(), 256)
  let tm = @photo.tonemap_mantiuk(flat, scale=0.7)
  assert_eq(tm.rows, 8)
  let src = @core.Mat::from_doubles(
    5,
    5,
    3,
    Array::make(75, 200.0),
    depth=@core.F64,
  )
  let dst = @core.Mat::from_doubles(
    9,
    9,
    3,
    Array::make(243, 50.0),
    depth=@core.F64,
  )
  let mask = @core.Mat::zeros(5, 5, channels=1, depth=@core.U8)
  for y in 1..<4 {
    for x in 1..<4 {
      mask.set(y, x, 255.0)
    }
  }
  let cloned = @photo.seamless_clone(src, dst, mask, 4, 4, iters=40)
  assert_true((cloned.at(0, 0, c=0) - 50.0).abs() < 1.0e-9)
}
