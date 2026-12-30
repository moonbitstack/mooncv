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

///|
/// Serialize detection boxes into a minimal COCO JSON annotation string via `moonjson`.
pub fn boxes_to_coco_json(
  boxes : ArrayView[@core.DetBox],
  img_w : Int32,
  img_h : Int32,
) -> String {
  let anns : Array[Json] = []
  for i = 0; i < boxes.length(); i = i + 1 {
    let b = boxes[i]
    let (x, y, w, h) = xyxy_to_coco(b)
    anns.push(
      Json::object({
        "id": Json::number((i + 1).to_double()),
        "category_id": Json::number(b.class_id.to_double()),
        "score": Json::number(b.score),
        "bbox": Json::array([
          Json::number(x),
          Json::number(y),
          Json::number(w),
          Json::number(h),
        ]),
      }),
    )
  }
  let doc = Json::object({
    "width": Json::number(img_w.to_double()),
    "height": Json::number(img_h.to_double()),
    "annotations": Json::array(anns),
  })
  @moonjson.dumps(doc)
}

///|
/// Parse detection boxes from a COCO JSON annotation string via `moonjson`.
pub fn boxes_from_coco_json(
  json_text : String,
) -> Array[@core.DetBox] raise @core.Refused {
  let doc = @moonjson.loads(json_text, flavor=@moonjson.strict) catch {
    e => raise @core.Runtime("invalid COCO JSON: \{@debug.to_string(e)}")
  }
  let anns = match @moonjson.get_array(doc, "annotations") {
    Some(xs) => xs
    None => raise @core.Shape("COCO JSON missing `annotations` array")
  }
  let out : Array[@core.DetBox] = []
  for item in anns {
    let bbox = match @moonjson.get_array(item, "bbox") {
      Some(b) if b.length() == 4 => b
      _ => raise @core.Shape("COCO annotation requires 4-element `bbox`")
    }
    let x = @moonjson.as_double(bbox[0]).unwrap_or(0.0)
    let y = @moonjson.as_double(bbox[1]).unwrap_or(0.0)
    let w = @moonjson.as_double(bbox[2]).unwrap_or(0.0)
    let h = @moonjson.as_double(bbox[3]).unwrap_or(0.0)
    let score = @moonjson.get_double(item, "score").unwrap_or(1.0)
    let class_id = @moonjson.get_int(item, "category_id").unwrap_or(0)
    out.push(coco_to_xyxy(x, y, w, h, score~, class_id~))
  }
  out
}

///|
fn parse_xml_double(s : String) -> Double raise @core.Refused {
  let t = s.trim().to_owned()
  @moonjson.as_double(
    @moonjson.loads(t, flavor=@moonjson.strict) catch {
      _ => raise @core.Shape("invalid numeric coordinate in VOC XML: \{t}")
    },
  ).unwrap_or_else(() => 0.0)
}

///|
/// Parse Pascal VOC XML `<object><bndbox>` records into `DetBox` entries via `moonxml`.
pub fn boxes_from_voc_xml(
  xml_text : String,
) -> Array[@core.DetBox] raise @core.Refused {
  let doc = @xml.loads(xml_text) catch {
    e => raise @core.Runtime("invalid VOC XML: \{e}")
  }
  let objs = doc.by_tag("object")
  let out : Array[@core.DetBox] = []
  for i = 0; i < objs.length(); i = i + 1 {
    let obj = objs[i]
    let x1 = parse_xml_double(obj.by_tag("xmin").text())
    let y1 = parse_xml_double(obj.by_tag("ymin").text())
    let x2 = parse_xml_double(obj.by_tag("xmax").text())
    let y2 = parse_xml_double(obj.by_tag("ymax").text())
    out.push(@core.DetBox::new(x1, y1, x2, y2, score=1.0, class_id=i))
  }
  out
}
