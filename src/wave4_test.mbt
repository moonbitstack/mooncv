// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
struct GainFilter {
  gain : Double
}

///|
impl @core.CustomFilter for GainFilter with fn apply(self, src) {
  @core.add_weighted(src, self.gain, src, 0.0)
}

///|
test "Wave4 mooncv: core arith/stat/raw/draw/annot/graph, photo IQA, detect NMS/NMM, inspect RLE Region, aug" {
  // core arith
  let a = @core.Mat::from_doubles(
    2,
    2,
    1,
    [200.0, 10.0, 50.0, 100.0],
    depth=@core.U8,
  )
  let b = @core.Mat::from_doubles(
    2,
    2,
    1,
    [100.0, 30.0, 50.0, 50.0],
    depth=@core.U8,
  )
  assert_eq(@core.add_mat(a, b).to_doubles(), [255.0, 40.0, 100.0, 150.0])
  assert_eq(@core.sub_mat(a, b).to_doubles(), [100.0, 0.0, 0.0, 50.0])
  assert_eq(@core.absdiff(a, b).to_doubles(), [100.0, 20.0, 0.0, 50.0])
  let ac = @core.autocontrast(b)
  assert_eq(ac.at(0, 1), 0.0)
  assert_eq(ac.at(0, 0), 255.0)
  assert_eq(@core.count_nonzero(@core.in_range(b, [40.0], [100.0])), 3)

  // core stat & polar
  assert_eq(@core.sum_elems(b), 230.0)
  let (lo, hi, _, _, _, _) = @core.min_max_loc(b)
  assert_eq((lo, hi), (30.0, 100.0))
  let gx = @core.Mat::from_doubles(1, 2, 1, [3.0, 0.0])
  let gy = @core.Mat::from_doubles(1, 2, 1, [4.0, 5.0])
  let (mag, ang) = @core.cart_to_polar(gx, gy)
  assert_true((mag.at(0, 0) - 5.0).abs() < 1.0e-9)
  let (rx, ry) = @core.polar_to_cart(mag, ang)
  assert_true((rx.at(0, 0) - 3.0).abs() < 1.0e-9)
  assert_true((ry.at(0, 1) - 5.0).abs() < 1.0e-9)
  let (labels, _) = @core.kmeans(
    [[0.0, 0.0], [0.1, 0.0], [10.0, 10.0], [10.1, 10.0]],
    2,
  )
  assert_eq(labels[0], labels[1])
  assert_eq(labels[2], labels[3])
  assert_true(labels[0] != labels[2])

  // core raw YUV & Bayer
  let nv12 = Bytes::from_array([16, 16, 16, 16, 128, 128])
  let rgb = @core.nv12_to_rgb(nv12[:], 2, 2)
  assert_eq(rgb.at(0, 0, c=0), 0.0)
  let raw_bayer = @core.Mat::from_doubles(2, 2, 1, [100.0, 50.0, 50.0, 200.0])
  let dem = @core.bayer_rggb_to_rgb(raw_bayer)
  assert_eq(dem.at(0, 0, c=0), 100.0)
  assert_eq(dem.at(1, 1, c=2), 200.0)

  // core draw, annot, LineZone, VisionGraph + DebugTap
  let canvas = @core.Mat::zeros(16, 16, channels=3, depth=@core.U8)
  let dets = [
    @core.DetBox::new(2.0, 2.0, 10.0, 10.0, score=0.9, class_id=0, tracker_id=1),
  ]
  let ann = @core.Annotator::annotate(
    @core.BoxAnnotator::new(),
    canvas,
    dets[:],
  )
  assert_eq(ann.at(2, 2, c=0), 255.0)
  let lz = @core.LineZone::new(0.0, 5.0, 20.0, 5.0)
  let _ = lz.trigger([@core.DetBox::new(4.0, 0.0, 6.0, 2.0, tracker_id=7)])
  let (inc, outc) = lz.trigger([
    @core.DetBox::new(4.0, 8.0, 6.0, 10.0, tracker_id=7),
  ])
  assert_eq(inc + outc, 1)
  let tap = @core.StageRecorder::new()
  let vg = @core.VisionGraph::new().add("double", GainFilter::{ gain: 2.0, })
  let gout = vg.run(b, tap~)
  assert_eq(gout.at(0, 0), 200.0)
  assert_eq(tap.names(), ["double"])

  // photo IQA
  assert_eq(@photo.psnr(a, a), 100.0)
  assert_true((@photo.ssim(a, a) - 1.0).abs() < 1.0e-9)
  assert_true(@photo.psnr(a, b) > 0.0)

  // detect IoU / NMS / NMM
  let b0 = @core.DetBox::new(0.0, 0.0, 10.0, 10.0, score=0.9, class_id=0)
  let b1 = @core.DetBox::new(1.0, 1.0, 11.0, 11.0, score=0.7, class_id=0)
  let b2 = @core.DetBox::new(20.0, 20.0, 30.0, 30.0, score=0.8, class_id=0)
  assert_true(@detect.iou_xyxy(b0, b1) > 0.6)
  assert_eq(@detect.nms_xyxy([b0, b1, b2], iou_thresh=0.5), [0, 2])
  let merged = @detect.merge_nmm([b0, b1, b2], iou_thresh=0.5)
  assert_eq(merged.length(), 2)

  // inspect RLE Region boolean lattice (inclusion-exclusion law)
  let m1 = @core.Mat::zeros(4, 6, channels=1)
  let m2 = @core.Mat::zeros(4, 6, channels=1)
  for x in 0..<4 {
    m1.set(1, x, 255.0)
  }
  for x in 2..<6 {
    m2.set(1, x, 255.0)
  }
  let r1 = @inspect.Region::from_mask(m1)
  let r2 = @inspect.Region::from_mask(m2)
  assert_eq(r1.area(), 4)
  assert_eq(r1.intersect(r2).area(), 2)
  assert_eq(r1.union(r2).area(), 6)
  assert_eq(r1.subtract(r2).area(), 2)
  assert_eq(
    r1.area() + r2.area(),
    r1.union(r2).area() + r1.intersect(r2).area(),
  )

  // aug deterministic mixup, cutmix & noise
  let mixed = @aug.mixup(a, b, 0.5)
  assert_eq(mixed.at(0, 1), 20.0)
  let cm = @aug.cutmix(a, b, 0, 0, 1, 1)
  assert_eq(cm.at(0, 0), 100.0)
  assert_eq(cm.at(0, 1), 10.0)
  let seed = Bytes::from_array(FixedArray::make(32, b'\x03'))
  let n1 = @aug.add_gaussian_noise(b, 2.0, seed[:])
  let n2 = @aug.add_gaussian_noise(b, 2.0, seed[:])
  assert_eq(n1.to_doubles(), n2.to_doubles())
}
