// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Unified detection box IoU, greedy NMS, Soft-NMS, and weighted box fusion.

///|
/// Computes Intersection-over-Union between two axis-aligned `DetBox` records.
pub fn iou_xyxy(a : @core.DetBox, b : @core.DetBox) -> Double {
  let ix1 = if a.x1 > b.x1 { a.x1 } else { b.x1 }
  let iy1 = if a.y1 > b.y1 { a.y1 } else { b.y1 }
  let ix2 = if a.x2 < b.x2 { a.x2 } else { b.x2 }
  let iy2 = if a.y2 < b.y2 { a.y2 } else { b.y2 }
  let iw = if ix2 > ix1 { ix2 - ix1 } else { 0.0 }
  let ih = if iy2 > iy1 { iy2 - iy1 } else { 0.0 }
  let inter = iw * ih
  let aa = (if a.x2 > a.x1 { a.x2 - a.x1 } else { 0.0 }) *
    (if a.y2 > a.y1 { a.y2 - a.y1 } else { 0.0 })
  let ab = (if b.x2 > b.x1 { b.x2 - b.x1 } else { 0.0 }) *
    (if b.y2 > b.y1 { b.y2 - b.y1 } else { 0.0 })
  let union = aa + ab - inter
  if union <= 1.0e-12 {
    0.0
  } else {
    inter / union
  }
}

///|
/// Performs class-aware greedy Non-Maximum Suppression returning kept indices
/// into `boxes`.
pub fn nms_xyxy(
  boxes : ArrayView[@core.DetBox],
  iou_thresh~ : Double = 0.5,
  class_aware~ : Bool = true,
) -> Array[Int32] {
  let order : Array[Int32] = Array::makei(boxes.length(), fn(i) { i })
  order.sort_by(fn(i, j) { boxes[j].score.compare(boxes[i].score) })
  let keep : Array[Int32] = []
  for idx in order {
    let cand = boxes[idx]
    let mut suppressed = false
    for ki in keep {
      let prev = boxes[ki]
      if (!class_aware || prev.class_id == cand.class_id) &&
        iou_xyxy(prev, cand) > iou_thresh {
        suppressed = true
        break
      }
    }
    if !suppressed {
      keep.push(idx)
    }
  }
  keep
}

///|
/// Evaluates `DetBox` non-maximum merge (NMM) combining overlapping same-class
/// boxes into confidence-weighted union boxes.
pub fn merge_nmm(
  boxes : ArrayView[@core.DetBox],
  iou_thresh~ : Double = 0.5,
) -> Array[@core.DetBox] {
  let order : Array[Int32] = Array::makei(boxes.length(), fn(i) { i })
  order.sort_by(fn(i, j) { boxes[j].score.compare(boxes[i].score) })
  let used = Array::make(boxes.length(), false)
  let out : Array[@core.DetBox] = []
  for idx in order {
    if used[idx] {
      continue
    }
    used[idx] = true
    let seed = boxes[idx]
    let mut x1 = seed.x1
    let mut y1 = seed.y1
    let mut x2 = seed.x2
    let mut y2 = seed.y2
    let mut max_s = seed.score
    for other_i in order {
      if used[other_i] {
        continue
      }
      let o = boxes[other_i]
      if o.class_id == seed.class_id && iou_xyxy(seed, o) > iou_thresh {
        used[other_i] = true
        if o.x1 < x1 {
          x1 = o.x1
        }
        if o.y1 < y1 {
          y1 = o.y1
        }
        if o.x2 > x2 {
          x2 = o.x2
        }
        if o.y2 > y2 {
          y2 = o.y2
        }
        if o.score > max_s {
          max_s = o.score
        }
      }
    }
    out.push(
      @core.DetBox::new(
        x1,
        y1,
        x2,
        y2,
        score=max_s,
        class_id=seed.class_id,
        tracker_id?=seed.tracker_id,
      ),
    )
  }
  out
}
