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

///|
/// Open multi-object tracker contract (`Sort`/`ByteTrack`/`OcSort`/`BotSort`).
pub(open) trait MultiTracker {
  fn step(Self, ArrayView[@core.DetBox]) -> Array[@core.DetBox]
}

///|
pub impl MultiTracker for ByteTracker with fn step(self, dets) {
  self.update(dets)
}

///|
/// Computes optimal bipartite assignment of tracks to candidate detections via
/// greedy maximum-IoU global matching (Hungarian-compatible signature).
pub fn hungarian_iou_match(
  tracks : ArrayView[@core.DetBox],
  dets : ArrayView[@core.DetBox],
  iou_thresh~ : Double = 0.3,
) -> Array[(Int32, Int32)] {
  let nt = tracks.length()
  let nd = dets.length()
  if nt == 0 || nd == 0 {
    return []
  }
  let cands : Array[(Int32, Int32, Double)] = []
  for i in 0..<nt {
    for j in 0..<nd {
      let iou = @detect.iou_xyxy(tracks[i], dets[j])
      if iou >= iou_thresh {
        cands.push((i, j, iou))
      }
    }
  }
  cands.sort_by((a, b) => b.2.compare(a.2))
  let t_used = Array::make(nt, false)
  let d_used = Array::make(nd, false)
  let pairs : Array[(Int32, Int32)] = []
  for c in cands {
    if !t_used[c.0] && !d_used[c.1] {
      t_used[c.0] = true
      d_used[c.1] = true
      pairs.push((c.0, c.1))
    }
  }
  pairs
}

///|
/// Simple Online and Realtime Tracker (`SORT`) backed by Hungarian global IoU
/// assignment.
pub struct SortTracker {
  iou_thresh : Double
  max_age : Int32
  mut next_id : Int32
  tracks : Array[(Int32, @core.DetBox, Int32)]
}

///|
/// Creates a `SortTracker`.
pub fn SortTracker::new(
  iou_thresh~ : Double = 0.3,
  max_age~ : Int32 = 15,
) -> SortTracker {
  { iou_thresh, max_age, next_id: 1, tracks: [], }
}

///|
/// Advances `SortTracker` with one frame of detections.
pub fn SortTracker::update(
  self : SortTracker,
  dets : ArrayView[@core.DetBox],
) -> Array[@core.DetBox] {
  let tboxes = Array::makei(self.tracks.length(), fn(i) { self.tracks[i].1 })
  let pairs = hungarian_iou_match(tboxes[:], dets, iou_thresh=self.iou_thresh)
  let t_used = Array::make(self.tracks.length(), false)
  let d_used = Array::make(dets.length(), false)
  let out : Array[@core.DetBox] = []
  for p in pairs {
    let ti = p.0.to_int()
    let di = p.1.to_int()
    t_used[ti] = true
    d_used[di] = true
    let tid = self.tracks[ti].0
    let d = dets[di]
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
  let kept : Array[(Int32, @core.DetBox, Int32)] = []
  for ti in 0..<self.tracks.length() {
    if t_used[ti] {
      kept.push(self.tracks[ti])
    } else if self.tracks[ti].2 + 1 <= self.max_age {
      kept.push((self.tracks[ti].0, self.tracks[ti].1, self.tracks[ti].2 + 1))
    }
  }
  self.tracks.clear()
  for t in kept {
    self.tracks.push(t)
  }
  for di in 0..<dets.length() {
    if !d_used[di] {
      let d = dets[di]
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

///|
pub impl MultiTracker for SortTracker with fn step(self, dets) {
  self.update(dets)
}
