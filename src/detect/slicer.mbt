// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Open detector trait, SAHI-style overlapping slicer, detection container, and
// mean Average Precision (mAP) evaluator.

///|
/// Open detector contract enabling transparent composition with `Slicer` (SAHI).
pub(open) trait Detector {
  fn detect(Self, @core.Mat) -> Array[@core.DetBox] raise @core.Refused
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
