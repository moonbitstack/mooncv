// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "rle mask roundtrip and boolean algebra" {
  let a = @core.Mat::zeros(4, 4, channels=1, depth=@core.F64)
  let b = @core.Mat::zeros(4, 4, channels=1, depth=@core.F64)
  for y in 0..<2 {
    for x in 0..<2 {
      a.set(y, x, 1.0, c=0)
    }
  }
  for y in 1..<3 {
    for x in 1..<3 {
      b.set(y, x, 1.0, c=0)
    }
  }
  let ra = @vision.RleMask::from_mat(a)
  let rb = @vision.RleMask::from_mat(b)
  assert_eq(ra.area(), 4)
  assert_eq(rb.area(), 4)
  let rt = ra.to_mat()
  for y in 0..<4 {
    for x in 0..<4 {
      assert_eq(rt.at(y, x, c=0), a.at(y, x, c=0))
    }
  }
  assert_eq(ra.intersect(rb).area(), 1)
  assert_eq(ra.union(rb).area(), 7)
  assert_eq(ra.subtract(rb).area(), 3)
  assert_true((ra.iou(rb) - 1.0 / 7.0).abs() < 1.0e-9)
  match ra.to_bbox() {
    Some(box_) => {
      assert_eq(box_.x1, 0.0)
      assert_eq(box_.y1, 0.0)
      assert_eq(box_.x2, 2.0)
      assert_eq(box_.y2, 2.0)
    }
    None => assert_true(false)
  }
}

///|
test "stability score and memory bank occlusion recovery" {
  let logits = @core.Mat::zeros(2, 2, channels=1, depth=@core.F64)
  logits.set(0, 0, 2.0, c=0)
  logits.set(0, 1, 2.0, c=0)
  logits.set(1, 0, 0.5, c=0)
  logits.set(1, 1, -2.0, c=0)
  let st = @vision.mask_stability_score(logits, mask_thresh=0.0, offset=1.0)
  assert_true((st - 2.0 / 3.0).abs() < 1.0e-9)
  let m1 = @vision.RleMask::from_mat(logits, thresh=0.0)
  let empty = @vision.RleMask::from_mat(
    @core.Mat::zeros(2, 2, channels=1, depth=@core.F64),
  )
  let bank = @vision.MaskMemoryBank::new(max_memory=3)
  bank.push(0, m1, 0.95)
  bank.push(1, empty, 0.0, occluded=true)
  match bank.latest_visible() {
    Some(e) => assert_eq(e.frame_idx, 0)
    None => assert_true(false)
  }
  match bank.best_match(m1) {
    Some((e, score)) => {
      assert_eq(e.frame_idx, 0)
      assert_true((score - 1.0).abs() < 1.0e-9)
    }
    None => assert_true(false)
  }
}

///|
test "prepost spec and tile grid" {
  let img = @core.Mat::zeros(10, 20, channels=1, depth=@core.F64)
  img.set(5, 10, 255.0, c=0)
  let spec = @vision.PrePostSpec::new(16, 16)
    .with_norm([0.0], [1.0], scale=1.0 / 255.0)
    .with_nchw(true)
  let (data, meta) = spec.preprocess(img)
  assert_eq(data.length(), 256)
  let pts = @vision.unletterbox_point(meta, 8.0, 8.0)
  assert_true((pts.0 - 10.0).abs() < 1.0)
  assert_true((pts.1 - 5.0).abs() < 1.0)
  let grid = @vision.tile_grid(100, 100, 64, overlap=0.25)
  assert_true(grid.length() >= 4)
}
