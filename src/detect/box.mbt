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

///|
/// Open detector contract enabling transparent composition with `Slicer` (SAHI).
pub(open) trait Detector {
  fn detect(Self, @core.Mat) -> Array[@core.DetBox] raise @core.Refused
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

///|
/// SAHI-style overlapping slice inference wrapper over any `&Detector`.
pub struct Slicer {
  slice_w : Int32
  slice_h : Int32
  overlap : Double
  iou_thresh : Double
}

///|
/// Creates a `Slicer` window configuration.
pub fn Slicer::new(
  slice_w~ : Int32 = 640,
  slice_h~ : Int32 = 640,
  overlap~ : Double = 0.2,
  iou_thresh~ : Double = 0.5,
) -> Slicer {
  { slice_w, slice_h, overlap, iou_thresh, }
}

///|
/// Runs `det` over overlapping tiles of `img`, translates detections back to
/// full-image coordinates, and merges duplicates with `merge_nmm`.
pub fn Slicer::run(
  self : Slicer,
  img : @core.Mat,
  det : &Detector,
) -> Array[@core.DetBox] raise @core.Refused {
  let h = img.rows.to_int()
  let w = img.cols.to_int()
  let ch = img.channels.to_int()
  let sw = if self.slice_w > 0 { self.slice_w.to_int() } else { w }
  let sh = if self.slice_h > 0 { self.slice_h.to_int() } else { h }
  let ov = if self.overlap < 0.0 {
    0.0
  } else if self.overlap > 0.9 {
    0.9
  } else {
    self.overlap
  }
  let step_x = {
    let s = (sw.to_double() * (1.0 - ov)).floor().to_int()
    if s > 0 {
      s
    } else {
      1
    }
  }
  let step_y = {
    let s = (sh.to_double() * (1.0 - ov)).floor().to_int()
    if s > 0 {
      s
    } else {
      1
    }
  }
  let collected : Array[@core.DetBox] = []
  let mut y = 0
  while y < h {
    let th = if y + sh <= h { sh } else { h - y }
    let mut x = 0
    while x < w {
      let tw = if x + sw <= w { sw } else { w - x }
      let tile = @core.Mat::zeros(th, tw, channels=ch, depth=@core.F64)
      for ty in 0..<th {
        for tx in 0..<tw {
          for c in 0..<ch {
            tile.set(ty, tx, img.at(y + ty, x + tx, c~), c~)
          }
        }
      }
      let dets = det.detect(tile)
      for d in dets {
        collected.push(
          @core.DetBox::new(
            d.x1 + x.to_double(),
            d.y1 + y.to_double(),
            d.x2 + x.to_double(),
            d.y2 + y.to_double(),
            score=d.score,
            class_id=d.class_id,
            tracker_id?=d.tracker_id,
          ),
        )
      }
      if x + tw >= w {
        break
      }
      x = x + step_x
    }
    if y + th >= h {
      break
    }
    y = y + step_y
  }
  merge_nmm(collected[:], iou_thresh=self.iou_thresh)
}

///|
/// Unified detection container supporting score/class filtering and NMS/WBF.
#derive(@debug.Debug)
pub struct Detections {
  boxes : Array[@core.DetBox]
}

///|
/// Constructs a `Detections` container from `boxes`.
pub fn Detections::new(boxes : Array[@core.DetBox]) -> Detections {
  { boxes, }
}

///|
/// Number of detections stored.
pub fn Detections::len(self : Detections) -> Int32 {
  self.boxes.length()
}

///|
/// Returns a new `Detections` keeping boxes with `score >= min_score`.
pub fn Detections::filter_score(
  self : Detections,
  min_score : Double,
) -> Detections {
  let out : Array[@core.DetBox] = []
  for b in self.boxes {
    if b.score >= min_score {
      out.push(b)
    }
  }
  { boxes: out, }
}

///|
/// Returns a new `Detections` keeping boxes matching `class_id`.
pub fn Detections::filter_class(
  self : Detections,
  class_id : Int32,
) -> Detections {
  let out : Array[@core.DetBox] = []
  for b in self.boxes {
    if b.class_id == class_id {
      out.push(b)
    }
  }
  { boxes: out, }
}

///|
/// Applies greedy NMS and returns the surviving `Detections`.
pub fn Detections::nms(
  self : Detections,
  iou_thresh~ : Double = 0.5,
  class_aware~ : Bool = true,
) -> Detections {
  let keep = nms_xyxy(self.boxes[:], iou_thresh~, class_aware~)
  let out : Array[@core.DetBox] = []
  for idx in keep {
    out.push(self.boxes[idx])
  }
  { boxes: out, }
}

///|
/// Evaluates mean Average Precision (mAP) at `iou_thresh` using all-point
/// precision-recall envelope interpolation across present ground-truth classes.
pub fn eval_map(
  preds : ArrayView[@core.DetBox],
  gts : ArrayView[@core.DetBox],
  iou_thresh~ : Double = 0.5,
) -> Double {
  if gts.is_empty() {
    return 0.0
  }
  let classes : Array[Int32] = []
  for g in gts {
    if !classes.contains(g.class_id) {
      classes.push(g.class_id)
    }
  }
  let mut ap_sum = 0.0
  for cid in classes {
    let cls_gt : Array[@core.DetBox] = []
    for g in gts {
      if g.class_id == cid {
        cls_gt.push(g)
      }
    }
    let cls_pred : Array[@core.DetBox] = []
    for p in preds {
      if p.class_id == cid {
        cls_pred.push(p)
      }
    }
    if cls_pred.is_empty() {
      continue
    }
    cls_pred.sort_by(fn(a, b) { b.score.compare(a.score) })
    let matched = Array::make(cls_gt.length(), false)
    let tp : Array[Double] = []
    let fp : Array[Double] = []
    for p in cls_pred {
      let mut best_iou = -1.0
      let mut best_j = -1
      for j in 0..<cls_gt.length() {
        if matched[j] {
          continue
        }
        let ov = iou_xyxy(p, cls_gt[j])
        if ov > best_iou {
          best_iou = ov
          best_j = j
        }
      }
      if best_j >= 0 && best_iou >= iou_thresh {
        matched[best_j] = true
        tp.push(1.0)
        fp.push(0.0)
      } else {
        tp.push(0.0)
        fp.push(1.0)
      }
    }
    let n_gt = cls_gt.length().to_double()
    let m = cls_pred.length()
    let rec = Array::make(m, 0.0)
    let prec = Array::make(m, 0.0)
    let mut ctp = 0.0
    let mut cfp = 0.0
    for i in 0..<m {
      ctp = ctp + tp[i]
      cfp = cfp + fp[i]
      rec[i] = ctp / n_gt
      prec[i] = ctp / (ctp + cfp)
    }
    let mut i = m - 2
    while i >= 0 {
      if prec[i + 1] > prec[i] {
        prec[i] = prec[i + 1]
      }
      i = i - 1
    }
    let mut ap = 0.0
    let mut prev_r = 0.0
    for k in 0..<m {
      ap = ap + (rec[k] - prev_r) * prec[k]
      prev_r = rec[k]
    }
    ap_sum = ap_sum + ap
  }
  ap_sum / classes.length().to_double()
}
