// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Multi-modal atomic augmentation container (`Sample`), open `AugOp` trait,
// and replayable transform record (`Replay`) synchronizing image, mask,
// bounding boxes, and keypoints.

///|
/// Synchronized multi-modal vision sample for atomic data augmentation.
pub(all) struct Sample {
  image : @core.Mat
  mask : @core.Mat?
  boxes : Array[@core.DetBox]
  keypoints : Array[(Double, Double)]
}

///|
/// Constructs a `Sample` wrapping an image with optional mask, boxes, and keypoints.
pub fn Sample::new(
  image : @core.Mat,
  mask? : @core.Mat,
  boxes~ : Array[@core.DetBox] = [],
  keypoints~ : Array[(Double, Double)] = [],
) -> Sample {
  { image, mask, boxes, keypoints, }
}

///|
/// Deterministic record of applied augmentation choices for exact replay.
#derive(Debug)
pub(all) struct Replay {
  flip_h : Bool
  flip_v : Bool
  crop : (Int32, Int32, Int32, Int32)?
}

///|
/// Empty identity replay record.
pub fn Replay::identity() -> Replay {
  { flip_h: false, flip_v: false, crop: None, }
}

///|
/// Open contract for deterministic, replayable multi-modal augmentation ops
/// driven by stateless `@moonrand/key.Key`.
pub(open) trait AugOp {
  fn apply_sample(Self, Sample, @key.Key) -> (Sample, Replay) raise @core.Refused
}

///|
/// Serializes a `Replay` record to JSON for deterministic cross-run reproduction.
pub fn Replay::to_json(self : Replay) -> Json {
  let crop_json = match self.crop {
    Some((y, x, h, w)) =>
      Json::array([
        Json::number(y.to_double()),
        Json::number(x.to_double()),
        Json::number(h.to_double()),
        Json::number(w.to_double()),
      ])
    None => Json::null()
  }
  Json::object({
    "flip_h": Json::boolean(self.flip_h),
    "flip_v": Json::boolean(self.flip_v),
    "crop": crop_json,
  })
}

///|
/// Bounding-box coordinate encoding formats supported by `convert_box`.
#derive(Eq, @debug.Debug)
pub(all) enum BoxFormat {
  Xyxy
  Xywh
  Cxcywh
  Yolo
}

///|
/// Converts a `DetBox` between `Xyxy`, `Xywh`, `Cxcywh`, and normalized `Yolo`.
pub fn convert_box(
  box : @core.DetBox,
  from : BoxFormat,
  to : BoxFormat,
  img_w~ : Double = 1.0,
  img_h~ : Double = 1.0,
) -> (Double, Double, Double, Double) {
  let w_inv = if img_w > 0.0 { 1.0 / img_w } else { 1.0 }
  let h_inv = if img_h > 0.0 { 1.0 / img_h } else { 1.0 }
  let (x1, y1, x2, y2) = match from {
    Xyxy => (box.x1, box.y1, box.x2, box.y2)
    Xywh => (box.x1, box.y1, box.x1 + box.x2, box.y1 + box.y2)
    Cxcywh =>
      (
        box.x1 - 0.5 * box.x2,
        box.y1 - 0.5 * box.y2,
        box.x1 + 0.5 * box.x2,
        box.y1 + 0.5 * box.y2,
      )
    Yolo => {
      let cx = box.x1 * img_w
      let cy = box.y1 * img_h
      let bw = box.x2 * img_w
      let bh = box.y2 * img_h
      (cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh)
    }
  }
  let bw = x2 - x1
  let bh = y2 - y1
  let cx = x1 + 0.5 * bw
  let cy = y1 + 0.5 * bh
  match to {
    Xyxy => (x1, y1, x2, y2)
    Xywh => (x1, y1, bw, bh)
    Cxcywh => (cx, cy, bw, bh)
    Yolo => (cx * w_inv, cy * h_inv, bw * w_inv, bh * h_inv)
  }
}

///|
/// Restores a `Replay` record from its JSON representation.
pub fn Replay::from_json(json : Json) -> Replay raise @core.Refused {
  match json {
    Object(map) => {
      let fh = match map.get("flip_h") {
        Some(True) => true
        _ => false
      }
      let fv = match map.get("flip_v") {
        Some(True) => true
        _ => false
      }
      let crop = match map.get("crop") {
        Some(Array(arr)) if arr.length() == 4 =>
          match (arr[0], arr[1], arr[2], arr[3]) {
            (Number(y, ..), Number(x, ..), Number(h, ..), Number(w, ..)) =>
              Some((y.to_int(), x.to_int(), h.to_int(), w.to_int()))
            _ => None
          }
        _ => None
      }
      { flip_h: fh, flip_v: fv, crop, }
    }
    _ => raise @core.Shape("Replay::from_json expected JSON object")
  }
}

///|
/// Hierarchical replay node capturing nested `Compose`/`OneOf` pipelines.
#derive(Debug)
pub(all) struct ReplayNode {
  op : String
  params : Json
  children : Array[ReplayNode]
}

///|
/// Serializes a `ReplayNode` tree to JSON.
pub fn ReplayNode::to_json(self : ReplayNode) -> Json {
  Json::object({
    "op": Json::string(self.op),
    "params": self.params,
    "children": Json::array(self.children.map(fn(c) { c.to_json() })),
  })
}

///|
/// Deterministically splits a `@moonrand/key.Key` into `count` independent
/// per-sample keys for order-independent augmentation.
pub fn split_sample_key(rng_key : @key.Key, count : Int32) -> Array[@key.Key] {
  let n = count.to_int()
  if n <= 0 {
    return []
  }
  rng_key.split_n(n)
}

///|
/// Applies a sequence of `AugOp` stages deterministically by splitting `rng_key`.
pub fn compose_ops(
  ops : ArrayView[&AugOp],
  sample : Sample,
  rng_key : @key.Key,
) -> (Sample, Array[Replay]) raise @core.Refused {
  let n = ops.length()
  if n == 0 {
    return (sample, [])
  }
  let keys = rng_key.split_n(n)
  let mut cur = sample
  let replays : Array[Replay] = []
  for i in 0..<n {
    let (next_s, r) = ops[i].apply_sample(cur, keys[i])
    cur = next_s
    replays.push(r)
  }
  (cur, replays)
}
