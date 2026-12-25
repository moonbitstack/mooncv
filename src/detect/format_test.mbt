///|
test "boxes_to_coco_json and boxes_from_coco_json round-trip via moonjson" {
  let boxes = [
    @core.DetBox::new(10.0, 20.0, 50.0, 80.0, score=0.95, class_id=3),
    @core.DetBox::new(100.0, 120.0, 140.0, 180.0, score=0.75, class_id=7),
  ]
  let raw = @detect.boxes_to_coco_json(boxes[:], 640, 480)
  let back = @detect.boxes_from_coco_json(raw)
  assert_eq(back.length(), 2)
  assert_eq(back[0].x1, 10.0)
  assert_eq(back[0].x2, 50.0)
  assert_eq(back[0].class_id, 3)
  assert_eq(back[1].y2, 180.0)
  assert_eq(back[1].class_id, 7)
}

///|
test "boxes_from_voc_xml parses Pascal VOC bndbox annotations via moonxml" {
  let xml = "<annotation><object><name>car</name><bndbox><xmin>12</xmin><ymin>24</ymin><xmax>112</xmax><ymax>224</ymax></bndbox></object><object><name>dog</name><bndbox><xmin>5</xmin><ymin>10</ymin><xmax>45</xmax><ymax>60</ymax></bndbox></object></annotation>"
  let boxes = @detect.boxes_from_voc_xml(xml)
  assert_eq(boxes.length(), 2)
  assert_eq(boxes[0].x1, 12.0)
  assert_eq(boxes[0].y1, 24.0)
  assert_eq(boxes[0].x2, 112.0)
  assert_eq(boxes[0].y2, 224.0)
  assert_eq(boxes[1].x2, 45.0)
  assert_eq(boxes[1].y2, 60.0)
}
