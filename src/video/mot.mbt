// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Two-stage IoU multi-object tracker (`ByteTrack`-style high/low threshold
// association keeping persistent tracker ids across brief confidence dips).

///|
/// Stateful two-stage IoU multi-object tracker.
pub struct ByteTracker {
  high_thresh : Double
  low_thresh : Double
  iou_thresh : Double
  max_age : Int32
  mut next_id : Int32
  tracks : Array[(Int32, @core.DetBox, Int32)]
}

///|
/// Creates a `ByteTracker` with standard confidence and IoU association thresholds.
pub fn ByteTracker::new(
  high_thresh~ : Double = 0.6,
  low_thresh~ : Double = 0.1,
  iou_thresh~ : Double = 0.3,
  max_age~ : Int32 = 30,
) -> ByteTracker {
  { high_thresh, low_thresh, iou_thresh, max_age, next_id: 1, tracks: [], }
}

///|
fn ByteTracker::match_stage(
  self : ByteTracker,
  cands : Array[@core.DetBox],
  matched_tracks : Array[Bool],
  out : Array[@core.DetBox],
) -> Array[Bool] {
  let used_det = Array::make(cands.length(), false)
  for ti in 0..<self.tracks.length() {
    if matched_tracks[ti] {
      continue
    }
    let mut best_di = -1
    let mut best_iou = self.iou_thresh
    for di in 0..<cands.length() {
      if used_det[di] {
        continue
      }
      let iou = @detect.iou_xyxy(self.tracks[ti].1, cands[di])
      if iou >= best_iou {
        best_iou = iou
        best_di = di
      }
    }
    if best_di >= 0 {
      used_det[best_di] = true
      matched_tracks[ti] = true
      let d = cands[best_di]
      let tid = self.tracks[ti].0
      let assigned = @core.DetBox::new(
        d.x1,
        d.y1,
        d.x2,
        d.y2,
        score=d.score,
        class_id=d.class_id,
        tracker_id=tid,
      )
      self.tracks[ti] = (tid, assigned, 0)
      out.push(assigned)
    }
  }
  used_det
}

///|
/// Advances tracks with one frame of detections, returning detections tagged
/// with persistent `tracker_id`.
pub fn ByteTracker::update(
  self : ByteTracker,
  dets : ArrayView[@core.DetBox],
) -> Array[@core.DetBox] {
  let highs : Array[@core.DetBox] = []
  let lows : Array[@core.DetBox] = []
  for d in dets {
    if d.score >= self.high_thresh {
      highs.push(d)
    } else if d.score >= self.low_thresh {
      lows.push(d)
    }
  }
  let matched = Array::make(self.tracks.length(), false)
  let out : Array[@core.DetBox] = []
  let used_high = self.match_stage(highs, matched, out)
  let _ = self.match_stage(lows, matched, out)
  let kept : Array[(Int32, @core.DetBox, Int32)] = []
  for ti in 0..<self.tracks.length() {
    let t = self.tracks[ti]
    if matched[ti] {
      kept.push(t)
    } else {
      let next_age = t.2 + 1
      if next_age <= self.max_age {
        kept.push((t.0, t.1, next_age))
      }
    }
  }
  self.tracks.clear()
  for t in kept {
    self.tracks.push(t)
  }
  for di in 0..<highs.length() {
    if !used_high[di] {
      let d = highs[di]
      let id = self.next_id
      self.next_id = self.next_id + 1
      let assigned = @core.DetBox::new(
        d.x1,
        d.y1,
        d.x2,
        d.y2,
        score=d.score,
        class_id=d.class_id,
        tracker_id=id,
      )
      self.tracks.push((id, assigned, 0))
      out.push(assigned)
    }
  }
  out
}
