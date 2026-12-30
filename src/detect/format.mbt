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

///|
/// Open contract for lossless Sans-I/O detection annotation format codecs.
pub(open) trait DatasetFormat {
  fn encode(Self, ArrayView[@core.DetBox], Int32, Int32) -> String
  fn decode(Self, String, Int32, Int32) -> Array[@core.DetBox] raise @core.Refused
}

///|
/// Serializes `DetBox` entries to normalized YOLO label lines
/// (`class_id cx cy w h`).
pub fn boxes_to_yolo_txt(
  boxes : ArrayView[@core.DetBox],
  img_w : Int32,
  img_h : Int32,
) -> String {
  let wf = img_w.to_double()
  let hf = img_h.to_double()
  let buf = StringBuilder()
  for i in 0..<boxes.length() {
    let b = boxes[i]
    let (cx, cy, w, h) = xyxy_to_yolo(b, wf, hf)
    if i > 0 {
      buf.write_string("\n")
    }
    buf.write_string("\{b.class_id} \{cx} \{cy} \{w} \{h}")
  }
  buf.to_string()
}

///|
/// Parses normalized YOLO label lines (`class_id cx cy w h`) into `DetBox` entries.
pub fn boxes_from_yolo_txt(
  text : String,
  img_w : Int32,
  img_h : Int32,
) -> Array[@core.DetBox] raise @core.Refused {
  let wf = img_w.to_double()
  let hf = img_h.to_double()
  let out : Array[@core.DetBox] = []
  for raw in text.split("\n") {
    let line = raw.trim().to_owned()
    if line.is_empty() {
      continue
    }
    let parts : Array[String] = []
    for tok in line.split(" ") {
      let t = tok.trim().to_owned()
      if !t.is_empty() {
        parts.push(t)
      }
    }
    if parts.length() < 5 {
      raise @core.Shape("YOLO line requires 5 fields: class cx cy w h")
    }
    let cid = parse_xml_double(parts[0]).to_int()
    let cx = parse_xml_double(parts[1])
    let cy = parse_xml_double(parts[2])
    let w = parse_xml_double(parts[3])
    let h = parse_xml_double(parts[4])
    out.push(yolo_to_xyxy(cx, cy, w, h, wf, hf, score=1.0, class_id=cid))
  }
  out
}

///|
/// Serializes `DetBox` entries into a Pascal VOC XML `<annotation>` document.
pub fn boxes_to_voc_xml(
  boxes : ArrayView[@core.DetBox],
  img_w : Int32,
  img_h : Int32,
) -> String {
  let buf = StringBuilder()
  buf.write_string(
    "<annotation><size><width>\{img_w}</width><height>\{img_h}</height></size>",
  )
  for b in boxes {
    buf.write_string(
      "<object><name>cls_\{b.class_id}</name><bndbox><xmin>\{b.x1}</xmin><ymin>\{b.y1}</ymin><xmax>\{b.x2}</xmax><ymax>\{b.y2}</ymax></bndbox></object>",
    )
  }
  buf.write_string("</annotation>")
  buf.to_string()
}
