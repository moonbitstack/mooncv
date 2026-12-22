// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Lossless bounding-box coordinate format converters between XYXY, COCO XYWH,
// and normalized YOLO `(cx, cy, w, h)`.

///|
/// Converts an absolute `DetBox` `(x1, y1, x2, y2)` to COCO `(x, y, w, h)`.
pub fn xyxy_to_coco(box_ : @core.DetBox) -> (Double, Double, Double, Double) {
  (box_.x1, box_.y1, box_.x2 - box_.x1, box_.y2 - box_.y1)
}

///|
/// Converts COCO `(x, y, w, h)` back to a `DetBox`.
pub fn coco_to_xyxy(
  x : Double,
  y : Double,
  w : Double,
  h : Double,
  score~ : Double = 1.0,
  class_id~ : Int32 = 0,
) -> @core.DetBox {
  @core.DetBox::new(x, y, x + w, y + h, score~, class_id~)
}

///|
/// Converts an absolute `DetBox` to normalized YOLO `(cx, cy, w, h)` in `[0, 1]`.
pub fn xyxy_to_yolo(
  box_ : @core.DetBox,
  img_w : Double,
  img_h : Double,
) -> (Double, Double, Double, Double) {
  let w = box_.x2 - box_.x1
  let h = box_.y2 - box_.y1
  let cx = box_.x1 + 0.5 * w
  let cy = box_.y1 + 0.5 * h
  (cx / img_w, cy / img_h, w / img_w, h / img_h)
}

///|
/// Converts normalized YOLO `(cx, cy, w, h)` back to an absolute `DetBox`.
pub fn yolo_to_xyxy(
  cx : Double,
  cy : Double,
  w : Double,
  h : Double,
  img_w : Double,
  img_h : Double,
  score~ : Double = 1.0,
  class_id~ : Int32 = 0,
) -> @core.DetBox {
  let bw = w * img_w
  let bh = h * img_h
  let x1 = cx * img_w - 0.5 * bw
  let y1 = cy * img_h - 0.5 * bh
  @core.DetBox::new(x1, y1, x1 + bw, y1 + bh, score~, class_id~)
}
