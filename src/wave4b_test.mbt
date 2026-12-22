// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "Wave4b mooncv: recon ICP/PLY/fringe, stitch warp/blend, video flo/ByteTrack/stab, inspect subpix/caliper, detect RS/COCO/YOLO, imgproc hist/EDT" {
  // recon: PointCloud centroid, voxel downsample, PLY ASCII, ICP alignment
  let c1 = @recon.PointCloud::new([
    @recon.Point3d::new(0.0, 0.0, 0.0),
    @recon.Point3d::new(0.1, 0.0, 0.0),
    @recon.Point3d::new(2.0, 0.0, 0.0),
  ])
  assert_eq(c1.voxel_downsample(1.0).len(), 2)
  assert_true(c1.to_ply_ascii().contains("element vertex 3"))
  let c2 = @recon.PointCloud::new([
    @recon.Point3d::new(1.0, 2.0, 3.0),
    @recon.Point3d::new(1.1, 2.0, 3.0),
    @recon.Point3d::new(3.0, 2.0, 3.0),
  ])
  let icp = @recon.icp_align(c1, c2, max_iters=10)
  assert_true((icp.translation.x - 1.0).abs() < 1.0e-5)
  assert_true((icp.translation.y - 2.0).abs() < 1.0e-5)
  assert_true((icp.translation.z - 3.0).abs() < 1.0e-5)
  assert_true(icp.rmse < 1.0e-5)
  let unwrapped = @recon.unwrap_phase_1d([
    0.0, 2.0, -2.283185307179586, -0.283185307179586,
  ])
  assert_true((unwrapped[2] - 4.0).abs() < 1.0e-5)
  let (nrm, alb) = @recon.photometric_normal(0.0, 0.0, 2.0)
  assert_true((alb - 2.0).abs() < 1.0e-9)
  assert_true((nrm.z - 1.0).abs() < 1.0e-9)

  // stitch: cylindrical/spherical warp & horizontal feather blend
  let (wx, wy) = @stitch.warp_cylindrical(100.0, 100.0, 100.0, 100.0, 200.0)
  assert_true((wx - 100.0).abs() < 1.0e-9 && (wy - 100.0).abs() < 1.0e-9)
  let (sx, sy) = @stitch.warp_spherical(100.0, 100.0, 100.0, 100.0, 200.0)
  assert_true((sx - 100.0).abs() < 1.0e-9 && (sy - 100.0).abs() < 1.0e-9)
  let left = @core.Mat::from_doubles(2, 4, 1, [
    0.0, 0.0, 100.0, 100.0, 0.0, 0.0, 100.0, 100.0,
  ])
  let right = @core.Mat::from_doubles(2, 4, 1, [
    200.0, 200.0, 255.0, 255.0, 200.0, 200.0, 255.0, 255.0,
  ])
  let blended = @stitch.feather_blend_x(left, right, 2)
  assert_eq(blended.cols, 6)
  assert_true(blended.at(0, 2) > 100.0 && blended.at(0, 3) < 200.0)

  // video: .flo codec round-trip, ByteTracker low-score survival, trajectory smooth
  let flow = @core.Mat::from_doubles(2, 2, 2, [
    1.5, -2.0, 0.25, 3.0, 0.0, 0.0, -1.0, 4.5,
  ])
  let flo_bytes = @video.encode_flo(flow)
  let flow_back = @video.decode_flo(flo_bytes[:])
  assert_true((flow_back.at(0, 0, c=0) - 1.5).abs() < 1.0e-6)
  assert_true((flow_back.at(0, 0, c=1) + 2.0).abs() < 1.0e-6)
  let bt = @video.ByteTracker::new(
    high_thresh=0.6,
    low_thresh=0.1,
    iou_thresh=0.3,
  )
  let t0 = bt.update([@core.DetBox::new(0.0, 0.0, 10.0, 10.0, score=0.9)])
  assert_eq(t0.length(), 1)
  let id0 = t0[0].tracker_id.unwrap()
  // Confidence dip to 0.2 stays linked via second stage!
  let t1 = bt.update([@core.DetBox::new(0.5, 0.5, 10.5, 10.5, score=0.2)])
  assert_eq(t1.length(), 1)
  assert_eq(t1[0].tracker_id.unwrap(), id0)
  let sm = @video.smooth_trajectory([0.0, 10.0, 0.0, 10.0, 0.0], radius=1)
  assert_true(sm[1] < 10.0 && sm[2] > 0.0)

  // inspect: subpixel peak/edge localization & 1D caliper edge pair
  let prof = [0.0, 0.0, 50.0, 100.0, 100.0, 100.0, 50.0, 0.0, 0.0]
  let pairs = @inspect.measure_edge_pairs(prof[:], min_amp=10.0)
  assert_eq(pairs.length(), 1)
  assert_true((pairs[0].width - 4.0).abs() < 0.2)

  // detect: GF(256) Reed-Solomon encode/syndrome verify + corruption detection
  let msg : Array[Byte] = [b'H', b'e', b'l', b'l', b'o']
  let cw = @detect.rs_encode(msg[:], 4)
  assert_true(@detect.rs_verify(cw[:], 4))
  cw[1] = (cw[1].to_int() ^ 0x5A).to_byte()
  assert_false(@detect.rs_verify(cw[:], 4))
  let db = @core.DetBox::new(10.0, 20.0, 50.0, 80.0, score=0.8, class_id=2)
  let (cx, cy, w, h) = @detect.xyxy_to_yolo(db, 100.0, 100.0)
  let back = @detect.yolo_to_xyxy(
    cx,
    cy,
    w,
    h,
    100.0,
    100.0,
    score=0.8,
    class_id=2,
  )
  assert_true(
    (back.x1 - 10.0).abs() < 1.0e-9 && (back.y2 - 80.0).abs() < 1.0e-9,
  )

  // imgproc: calc_hist, equalize_hist, emd_1d, exact O(N) Euclidean dist_transform_l2
  let img = @core.Mat::from_doubles(1, 4, 1, [0.0, 100.0, 100.0, 255.0])
  let h_arr = @imgproc.calc_hist(img, bins=4)
  assert_eq(h_arr[0] + h_arr[1] + h_arr[2] + h_arr[3], 4)
  let eq = @imgproc.equalize_hist(img)
  assert_eq(eq.at(0, 0), 0.0)
  assert_eq(eq.at(0, 3), 255.0)
  assert_true(
    (@imgproc.emd_1d([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]) - 2.0).abs() < 1.0e-9,
  )
  let bin = @core.Mat::zeros(5, 5, channels=1)
  for y in 0..<5 {
    for x in 0..<5 {
      bin.set(y, x, 255.0)
    }
  }
  bin.set(0, 0, 0.0)
  let edt = @imgproc.dist_transform_l2(bin)
  assert_eq(edt.at(0, 0), 0.0)
  assert_true((edt.at(3, 4) - 5.0).abs() < 1.0e-9) // exact 3-4-5 right triangle!

  // photo inpaint, features perceptual hashes, imgproc Sauvola/Niblack
  let hole = @core.Mat::from_doubles(3, 3, 1, [
    100.0, 100.0, 100.0, 100.0, 0.0, 100.0, 100.0, 100.0, 100.0,
  ])
  let mask = @core.Mat::zeros(3, 3, channels=1)
  mask.set(1, 1, 255.0)
  let filled = @photo.inpaint_diffuse(hole, mask, iters=8)
  assert_true((filled.at(1, 1) - 100.0).abs() < 1.0e-3)
  let ah1 = @features.avg_hash(hole)
  let ah2 = @features.avg_hash(filled)
  assert_eq(@features.hash_distance(ah1, ah1), 0)
  assert_eq(@features.hash_distance(ah1, ah2), 9)
  assert_eq(@features.d_hash(filled), 0UL)
  assert_true(@features.d_hash(hole) != 0UL)
  let sau = @imgproc.sauvola_threshold(hole, radius=1)
  assert_eq(sau.rows, 3)
  let nib = @imgproc.niblack_threshold(hole, radius=1)
  assert_eq(nib.cols, 3)
}
