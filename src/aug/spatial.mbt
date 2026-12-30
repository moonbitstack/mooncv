// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Atomic 2D spatial augmentation transforms synchronizing image, mask, boxes,
// and keypoints under exact replay records.

///|
/// Horizontally mirrors a `Sample` (image, optional mask, boxes, and keypoints).
pub fn flip_h(s : Sample) -> Sample raise @core.Refused {
  let h = s.image.rows.to_int()
  let w = s.image.cols.to_int()
  let ch = s.image.channels.to_int()
  let img = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        img.set(y, w - 1 - x, s.image.at(y, x, c~), c~)
      }
    }
  }
  let mask = match s.mask {
    None => None
    Some(m) => {
      let mm = @core.Mat::zeros(h, w, channels=m.channels, depth=@core.F64)
      for y in 0..<h {
        for x in 0..<w {
          for c in 0..<m.channels.to_int() {
            mm.set(y, w - 1 - x, m.at(y, x, c~), c~)
          }
        }
      }
      Some(mm)
    }
  }
  let wf = w.to_double()
  let boxes = s.boxes.map(fn(b) -> @core.DetBox {
    {
      x1: wf - b.x2,
      y1: b.y1,
      x2: wf - b.x1,
      y2: b.y2,
      score: b.score,
      class_id: b.class_id,
      tracker_id: b.tracker_id,
    }
  })
  let keypoints = s.keypoints.map(fn(k) { (wf - 1.0 - k.0, k.1) })
  { image: img, mask, boxes, keypoints, }
}

///|
/// Vertically mirrors a `Sample` (image, optional mask, boxes, and keypoints).
pub fn flip_v(s : Sample) -> Sample raise @core.Refused {
  let h = s.image.rows.to_int()
  let w = s.image.cols.to_int()
  let ch = s.image.channels.to_int()
  let img = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        img.set(h - 1 - y, x, s.image.at(y, x, c~), c~)
      }
    }
  }
  let mask = match s.mask {
    None => None
    Some(m) => {
      let mm = @core.Mat::zeros(h, w, channels=m.channels, depth=@core.F64)
      for y in 0..<h {
        for x in 0..<w {
          for c in 0..<m.channels.to_int() {
            mm.set(h - 1 - y, x, m.at(y, x, c~), c~)
          }
        }
      }
      Some(mm)
    }
  }
  let hf = h.to_double()
  let boxes = s.boxes.map(fn(b) -> @core.DetBox {
    {
      x1: b.x1,
      y1: hf - b.y2,
      x2: b.x2,
      y2: hf - b.y1,
      score: b.score,
      class_id: b.class_id,
      tracker_id: b.tracker_id,
    }
  })
  let keypoints = s.keypoints.map(fn(k) { (k.0, hf - 1.0 - k.1) })
  { image: img, mask, boxes, keypoints, }
}

///|
/// Crops a `Sample` to `[y0, y0+ch) x [x0, x0+cw)` and clips boxes/keypoints.
pub fn crop_sample(
  s : Sample,
  x0 : Int32,
  y0 : Int32,
  cw : Int32,
  ch : Int32,
) -> Sample raise @core.Refused {
  let c = s.image.channels.to_int()
  let out_img = @core.Mat::zeros(ch, cw, channels=c, depth=@core.F64)
  for y in 0..<ch.to_int() {
    for x in 0..<cw.to_int() {
      for k in 0..<c {
        out_img.set(
          y,
          x,
          s.image.at(y0.to_int() + y, x0.to_int() + x, c=k),
          c=k,
        )
      }
    }
  }
  let mask = match s.mask {
    None => None
    Some(m) => {
      let mm = @core.Mat::zeros(ch, cw, channels=m.channels, depth=@core.F64)
      for y in 0..<ch.to_int() {
        for x in 0..<cw.to_int() {
          for k in 0..<m.channels.to_int() {
            mm.set(y, x, m.at(y0.to_int() + y, x0.to_int() + x, c=k), c=k)
          }
        }
      }
      Some(mm)
    }
  }
  let ox = x0.to_double()
  let oy = y0.to_double()
  let cwf = cw.to_double()
  let chf = ch.to_double()
  let clamp = fn(v : Double, hi : Double) -> Double {
    if v < 0.0 {
      0.0
    } else if v > hi {
      hi
    } else {
      v
    }
  }
  let boxes : Array[@core.DetBox] = []
  for b in s.boxes {
    let x1 = clamp(b.x1 - ox, cwf)
    let y1 = clamp(b.y1 - oy, chf)
    let x2 = clamp(b.x2 - ox, cwf)
    let y2 = clamp(b.y2 - oy, chf)
    if x2 > x1 && y2 > y1 {
      boxes.push({
        x1,
        y1,
        x2,
        y2,
        score: b.score,
        class_id: b.class_id,
        tracker_id: b.tracker_id,
      })
    }
  }
  let keypoints : Array[(Double, Double)] = []
  for k in s.keypoints {
    let kx = k.0 - ox
    let ky = k.1 - oy
    if kx >= 0.0 && kx < cwf && ky >= 0.0 && ky < chf {
      keypoints.push((kx, ky))
    }
  }
  { image: out_img, mask, boxes, keypoints, }
}

///|
/// Replays a previously recorded `Replay` transformation deterministically.
pub fn replay_sample(s : Sample, r : Replay) -> Sample raise @core.Refused {
  let mut cur = s
  if r.flip_h {
    cur = flip_h(cur)
  }
  if r.flip_v {
    cur = flip_v(cur)
  }
  match r.crop {
    Some((x, y, w, h)) => cur = crop_sample(cur, x, y, w, h)
    None => ()
  }
  cur
}

///|
/// Horizontally mirrors a `Sample` and swaps symmetric keypoint index pairs
/// (e.g., left/right shoulders or eyes) to preserve semantic correspondence.
pub fn flip_h_swap(
  s : Sample,
  swap_pairs : ArrayView[(Int32, Int32)],
) -> Sample raise @core.Refused {
  let flipped = flip_h(s)
  let kps = flipped.keypoints.copy()
  let n = kps.length()
  for p in swap_pairs {
    let a = p.0.to_int()
    let b = p.1.to_int()
    if a >= 0 && a < n && b >= 0 && b < n {
      let tmp = kps[a]
      kps[a] = kps[b]
      kps[b] = tmp
    }
  }
  {
    image: flipped.image,
    mask: flipped.mask,
    boxes: flipped.boxes,
    keypoints: kps,
  }
}
