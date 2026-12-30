// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "features p_hash, block_mean_hash, dedup, lbp, liop, flann, vlad" {
  let img = @core.Mat::zeros(32, 32, channels=1, depth=@core.F64)
  for y in 0..<32 {
    for x in 0..<32 {
      img.set(y, x, ((x * 7 + y * 13) % 256).to_double())
    }
  }
  let ph = @features.p_hash(img)
  let bm = @features.block_mean_hash(img)
  assert_eq(@features.hash_distance(ph, ph), 0)
  assert_eq(@features.hash_distance(bm, bm), 0)
  let clusters = @features.dedup_images([ph, ph, bm ^ 0xFFFFFFFFFFFFFFFFUL][:])
  assert_true(clusters.length() >= 1)
  let lbp = @features.lbp_histogram(img)
  assert_eq(lbp.length(), 256)
  let liop = @features.liop_descriptor(img, 16, 16)
  assert_true(liop.length() > 0)
  let fm = @features.FlannMatcher::build([[0.0, 0.0], [10.0, 10.0]])
  let matches = fm.query([[0.1, 0.0]])
  assert_eq(matches.length(), 1)
  assert_eq(matches[0].train_idx, 0)
  let v = @features.vlad_encode([[1.0, 2.0]][:], [[0.0, 0.0], [5.0, 5.0]][:])
  assert_eq(v.length(), 4)
  let h = @features.bovw_hist(
    [[0.1, 0.2], [4.9, 5.1], [0.0, 0.0]][:],
    [[0.0, 0.0], [5.0, 5.0]][:],
  )
  assert_eq(h.length(), 2)
  assert_true(h[0] > h[1])
  let (bkps, bdescs) = @features.brisk_detect_and_compute(img, fast_thresh=5.0)
  assert_eq(bkps.length(), bdescs.length())
}

///|
struct FastDetStub {}

///|
impl @features.KeypointDetector for FastDetStub with fn detect(_self, src) {
  @features.fast_detect(src, threshold=10.0, max_corners=32)
}

///|
struct BriefExtStub {}

///|
impl @features.DescriptorExtractor for BriefExtStub with fn compute(
  _self,
  src,
  kps,
) {
  let (_, d) = @features.brief_compute(src, kps)
  @features.Binary(bits=256, data=d)
}

///|
test "features AffineFeat::wrap lifts detector and extractor" {
  let img = @core.Mat::zeros(32, 32, channels=1, depth=@core.F64)
  for y in 0..<32 {
    for x in 0..<32 {
      let v = if (x / 4 + y / 4) % 2 == 0 { 220.0 } else { 20.0 }
      img.set(y, x, v)
    }
  }
  let af = @features.AffineFeat::wrap(
    FastDetStub::{ },
    BriefExtStub::{ },
    tilts=[1.0, 1.4][:],
  )
  let (kps, batch) = af.detect_and_compute(img)
  match batch {
    @features.Binary(bits~, data~) => {
      assert_eq(bits, 256)
      assert_true(data.length() <= kps.length())
    }
    @features.Float(..) => assert_true(false)
  }
}
