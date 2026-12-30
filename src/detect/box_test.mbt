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
