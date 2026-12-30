// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "stitch find_connected_subsets, warp_image, stitch_panorama" {
  let groups = @stitch.find_connected_subsets(5, [(0, 1), (1, 2), (3, 4)][:])
  assert_eq(groups.length(), 2)
  let img = @core.Mat::zeros(16, 16, channels=1, depth=@core.F64)
  for y in 0..<16 {
    for x in 0..<16 {
      img.set(y, x, (x + y).to_double())
    }
  }
  let wp = @stitch.warp_image(img, @stitch.Plane, 20.0)
  assert_eq(wp.rows, 16)
  assert_eq(wp.at(5, 5), 10.0)
  let wc = @stitch.warp_image(img, @stitch.Cylindrical, 20.0)
  assert_eq(wc.rows, 16)
  let ws = @stitch.warp_image(img, @stitch.Spherical, 20.0)
  assert_eq(ws.rows, 16)
  let pano = @stitch.stitch_panorama([img, img, img][:], [4, 4][:])
  assert_true(pano.cols > 16)
  let pgroups = @stitch.find_panorama_groups(6, [(0, 1), (1, 2), (3, 4)][:])
  assert_eq(pgroups.length(), 2)
  let ww = @stitch.warper_warp(img, @stitch.Cylindrical, 20.0)
  assert_eq(ww.cols, 16)
}
