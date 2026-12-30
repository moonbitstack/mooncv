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
