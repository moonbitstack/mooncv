// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "soft nms and wbf merge" {
  let boxes = [
    @core.DetBox::new(10.0, 10.0, 50.0, 50.0, score=0.9, class_id=1),
    @core.DetBox::new(12.0, 12.0, 52.0, 52.0, score=0.8, class_id=1),
    @core.DetBox::new(100.0, 100.0, 140.0, 140.0, score=0.7, class_id=2),
  ]
  let kept = @detect.soft_nms_xyxy(boxes[:], sigma=0.5, score_thresh=0.05)
  assert_eq(kept.length(), 3)
  assert_eq(kept[0].0, 0)
  let fused = @detect.wbf_xyxy(boxes[:], iou_thresh=0.5)
  assert_eq(fused.length(), 2)
}

///|
test "yolo and voc xml roundtrip" {
  let boxes = [
    @core.DetBox::new(20.0, 40.0, 120.0, 140.0, score=1.0, class_id=0),
    @core.DetBox::new(10.0, 10.0, 60.0, 80.0, score=1.0, class_id=2),
  ]
  let yolo = @detect.boxes_to_yolo_txt(boxes[:], 200, 200)
  let back = @detect.boxes_from_yolo_txt(yolo, 200, 200)
  assert_eq(back.length(), 2)
  assert_true((back[0].x1 - 20.0).abs() < 1.0e-6)
  assert_true((back[1].y2 - 80.0).abs() < 1.0e-6)
  let xml = @detect.boxes_to_voc_xml(boxes[:], 200, 200)
  let parsed = @detect.boxes_from_voc_xml(xml)
  assert_eq(parsed.length(), 2)
  assert_true((parsed[0].x2 - 120.0).abs() < 1.0e-6)
}

///|
test "detections container and eval_map" {
  let preds = [
    @core.DetBox::new(0.0, 0.0, 10.0, 10.0, score=0.95, class_id=0),
    @core.DetBox::new(1.0, 1.0, 11.0, 11.0, score=0.4, class_id=0),
    @core.DetBox::new(50.0, 50.0, 60.0, 60.0, score=0.8, class_id=1),
  ]
  let gts = [
    @core.DetBox::new(0.0, 0.0, 10.0, 10.0, score=1.0, class_id=0),
    @core.DetBox::new(50.0, 50.0, 60.0, 60.0, score=1.0, class_id=1),
  ]
  let dets = @detect.Detections::new(preds).filter_score(0.5).nms()
  assert_eq(dets.len(), 2)
  assert_eq(dets.filter_class(1).len(), 1)
  let map50 = @detect.eval_map(preds[:], gts[:], iou_thresh=0.5)
  assert_true((map50 - 1.0).abs() < 1.0e-9)
}

///|
test "reed solomon decode corrects corrupted bytes" {
  let msg : Array[Byte] = [b'H', b'E', b'L', b'L', b'O', b'!', b'C', b'V']
  let ec_len = 6
  let cw = @detect.rs_encode(msg[:], ec_len)
  assert_true(@detect.rs_verify(cw[:], ec_len))
  let bad = cw.copy()
  bad[1] = (bad[1].to_int() ^ 0x5A).to_byte()
  bad[4] = (bad[4].to_int() ^ 0xA5).to_byte()
  bad[10] = (bad[10].to_int() ^ 0x33).to_byte()
  assert_true(!@detect.rs_verify(bad[:], ec_len))
  let fixed = @detect.rs_decode(bad[:], ec_len)
  assert_true(@detect.rs_verify(fixed[:], ec_len))
  for i in 0..<cw.length() {
    assert_eq(fixed[i], cw[i])
  }
}

///|
test "grade_iso ocv_model and scan_doc" {
  let line1 = [240.0, 240.0, 10.0, 10.0, 240.0, 10.0]
  let line2 = [235.0, 235.0, 15.0, 15.0, 235.0, 15.0]
  let rep = @detect.grade_iso([line1[:], line2[:]][:])
  assert_eq(rep.overall, @detect.A)
  let g = @core.Mat::zeros(4, 4, channels=1, depth=@core.F64)
  g.set(1, 1, 255.0, c=0)
  g.set(2, 2, 255.0, c=0)
  let model = @detect.OcvModel::train(g, min_score=0.9)
  let (sc, ok) = model.verify(g)
  assert_true(ok && (sc - 1.0).abs() < 1.0e-9)
  let doc = @core.Mat::zeros(8, 8, channels=1, depth=@core.F64)
  for y in 0..<8 {
    for x in 0..<8 {
      doc.set(y, x, 200.0, c=0)
    }
  }
  doc.set(4, 4, 20.0, c=0)
  let bin = @detect.scan_doc(doc, radius=2, c_offset=10.0)
  assert_eq(bin.at(4, 4, c=0), 0.0)
  assert_eq(bin.at(0, 0, c=0), 255.0)
}
