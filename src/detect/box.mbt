// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Unified detection box IoU, greedy NMS, NMM, Soft-NMS, and weighted box fusion.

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

///|
/// Applies Gaussian Soft-NMS returning `(index, decayed_score)` pairs sorted
/// by decayed score for entries remaining above `score_thresh`.
pub fn soft_nms_xyxy(
  boxes : ArrayView[@core.DetBox],
  sigma~ : Double = 0.5,
  score_thresh~ : Double = 0.05,
  class_aware~ : Bool = true,
) -> Array[(Int32, Double)] {
  let n = boxes.length()
  let scores = Array::makei(n, fn(i) { boxes[i].score })
  let used = Array::make(n, false)
  let kept : Array[(Int32, Double)] = []
  for _ in 0..<n {
    let mut best = -1
    let mut best_s = -1.0
    for i in 0..<n {
      if !used[i] && scores[i] > best_s {
        best = i
        best_s = scores[i]
      }
    }
    if best < 0 || best_s < score_thresh {
      break
    }
    used[best] = true
    kept.push((best, best_s))
    let ref_b = boxes[best]
    for i in 0..<n {
      if used[i] {
        continue
      }
      if class_aware && boxes[i].class_id != ref_b.class_id {
        continue
      }
      let iou = iou_xyxy(ref_b, boxes[i])
      if iou > 0.0 {
        let decay = @math.exp(-(iou * iou) / sigma)
        scores[i] = scores[i] * decay
      }
    }
  }
  kept
}

///|
/// Weighted Box Fusion (WBF) merging overlapping same-class detections by
/// confidence-weighted coordinate averaging.
pub fn wbf_xyxy(
  boxes : ArrayView[@core.DetBox],
  iou_thresh~ : Double = 0.55,
) -> Array[@core.DetBox] {
  let order : Array[Int32] = Array::makei(boxes.length(), fn(i) { i })
  order.sort_by(fn(i, j) { boxes[j].score.compare(boxes[i].score) })
  let clusters : Array[(Double, Double, Double, Double, Double, Int32, Int32)] = []
  for idx in order {
    let b = boxes[idx]
    let mut matched = -1
    let mut best_iou = iou_thresh
    for ci in 0..<clusters.length() {
      let (sx1, sy1, sx2, sy2, ws, cid, _) = clusters[ci]
      if cid != b.class_id {
        continue
      }
      let inv = if ws > 1.0e-12 { 1.0 / ws } else { 1.0 }
      let rep = @core.DetBox::new(
        sx1 * inv,
        sy1 * inv,
        sx2 * inv,
        sy2 * inv,
        score=ws,
        class_id=cid,
      )
      let ov = iou_xyxy(rep, b)
      if ov > best_iou {
        best_iou = ov
        matched = ci
      }
    }
    if matched >= 0 {
      let (sx1, sy1, sx2, sy2, ws, cid, cnt) = clusters[matched]
      let w = b.score
      clusters[matched] = (
        sx1 + b.x1 * w,
        sy1 + b.y1 * w,
        sx2 + b.x2 * w,
        sy2 + b.y2 * w,
        ws + w,
        cid,
        cnt + 1,
      )
    } else {
      let w = b.score
      clusters.push((b.x1 * w, b.y1 * w, b.x2 * w, b.y2 * w, w, b.class_id, 1))
    }
  }
  let out : Array[@core.DetBox] = []
  for c in clusters {
    let (sx1, sy1, sx2, sy2, ws, cid, cnt) = c
    let inv = if ws > 1.0e-12 { 1.0 / ws } else { 1.0 }
    out.push(
      @core.DetBox::new(
        sx1 * inv,
        sy1 * inv,
        sx2 * inv,
        sy2 * inv,
        score=ws / cnt.to_double(),
        class_id=cid,
      ),
    )
  }
  out
}
