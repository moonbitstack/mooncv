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

///|
fn sample_bilinear(
  src : @core.Mat,
  y : Double,
  x : Double,
  c : Int32,
) -> Double raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  if y < 0.0 || x < 0.0 || y > (h - 1).to_double() || x > (w - 1).to_double() {
    return 0.0
  }
  let y0 = y.floor().to_int()
  let x0 = x.floor().to_int()
  let y1 = if y0 + 1 < h { y0 + 1 } else { y0 }
  let x1 = if x0 + 1 < w { x0 + 1 } else { x0 }
  let fy = y - y0.to_double()
  let fx = x - x0.to_double()
  let v00 = src.at(y0, x0, c~)
  let v01 = src.at(y0, x1, c~)
  let v10 = src.at(y1, x0, c~)
  let v11 = src.at(y1, x1, c~)
  (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) +
  fy * ((1.0 - fx) * v10 + fx * v11)
}

///|
/// Rotates a `Sample` about its image center by `angle_rad`, synchronizing
/// image (bilinear), optional mask (nearest), bounding boxes, and keypoints.
pub fn rotate_sample(
  s : Sample,
  angle_rad : Double,
) -> Sample raise @core.Refused {
  let h = s.image.rows.to_int()
  let w = s.image.cols.to_int()
  let ch = s.image.channels.to_int()
  let cx = 0.5 * (w - 1).to_double()
  let cy = 0.5 * (h - 1).to_double()
  let ca = @math.cos(angle_rad)
  let sa = @math.sin(angle_rad)
  let img = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let dx = x.to_double() - cx
      let dy = y.to_double() - cy
      let sx = ca * dx + sa * dy + cx
      let sy = -sa * dx + ca * dy + cy
      for c in 0..<ch {
        img.set(y, x, sample_bilinear(s.image, sy, sx, c), c~)
      }
    }
  }
  let mask = match s.mask {
    None => None
    Some(m) => {
      let mm = @core.Mat::zeros(h, w, channels=m.channels, depth=@core.F64)
      for y in 0..<h {
        for x in 0..<w {
          let dx = x.to_double() - cx
          let dy = y.to_double() - cy
          let sx = (ca * dx + sa * dy + cx).round().to_int()
          let sy = (-sa * dx + ca * dy + cy).round().to_int()
          if sx >= 0 && sx < w && sy >= 0 && sy < h {
            for c in 0..<m.channels.to_int() {
              mm.set(y, x, m.at(sy, sx, c~), c~)
            }
          }
        }
      }
      Some(mm)
    }
  }
  let fwd = fn(px : Double, py : Double) -> (Double, Double) {
    let dx = px - cx
    let dy = py - cy
    (ca * dx - sa * dy + cx, sa * dx + ca * dy + cy)
  }
  let wf = w.to_double()
  let hf = h.to_double()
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
    let c0 = fwd(b.x1, b.y1)
    let c1 = fwd(b.x2, b.y1)
    let c2 = fwd(b.x2, b.y2)
    let c3 = fwd(b.x1, b.y2)
    let min_x = clamp(min4(c0.0, c1.0, c2.0, c3.0), wf)
    let max_x = clamp(max4(c0.0, c1.0, c2.0, c3.0), wf)
    let min_y = clamp(min4(c0.1, c1.1, c2.1, c3.1), hf)
    let max_y = clamp(max4(c0.1, c1.1, c2.1, c3.1), hf)
    if max_x > min_x && max_y > min_y {
      boxes.push({
        x1: min_x,
        y1: min_y,
        x2: max_x,
        y2: max_y,
        score: b.score,
        class_id: b.class_id,
        tracker_id: b.tracker_id,
      })
    }
  }
  {
    image: img,
    mask,
    boxes,
    keypoints: s.keypoints.map(fn(k) { fwd(k.0, k.1) }),
  }
}

///|
fn min4(a : Double, b : Double, c : Double, d : Double) -> Double {
  let m1 = if a < b { a } else { b }
  let m2 = if c < d { c } else { d }
  if m1 < m2 {
    m1
  } else {
    m2
  }
}

///|
fn max4(a : Double, b : Double, c : Double, d : Double) -> Double {
  let m1 = if a > b { a } else { b }
  let m2 = if c > d { c } else { d }
  if m1 > m2 {
    m1
  } else {
    m2
  }
}

///|
/// Resizes a `Sample` to `new_w x new_h` (bilinear image, nearest mask, scaled annotations).
pub fn resize_sample(
  s : Sample,
  new_w : Int32,
  new_h : Int32,
) -> Sample raise @core.Refused {
  if new_w <= 0 || new_h <= 0 {
    raise @core.Shape("resize_sample dimensions must be positive")
  }
  let h = s.image.rows.to_int()
  let w = s.image.cols.to_int()
  let nw = new_w.to_int()
  let nh = new_h.to_int()
  let ch = s.image.channels.to_int()
  let sx_ratio = w.to_double() / nw.to_double()
  let sy_ratio = h.to_double() / nh.to_double()
  let img = @core.Mat::zeros(nh, nw, channels=ch, depth=@core.F64)
  for y in 0..<nh {
    let sy = (y.to_double() + 0.5) * sy_ratio - 0.5
    let syc = if sy < 0.0 {
      0.0
    } else if sy > (h - 1).to_double() {
      (h - 1).to_double()
    } else {
      sy
    }
    for x in 0..<nw {
      let sx = (x.to_double() + 0.5) * sx_ratio - 0.5
      let sxc = if sx < 0.0 {
        0.0
      } else if sx > (w - 1).to_double() {
        (w - 1).to_double()
      } else {
        sx
      }
      for c in 0..<ch {
        img.set(y, x, sample_bilinear(s.image, syc, sxc, c), c~)
      }
    }
  }
  let mask = match s.mask {
    None => None
    Some(m) => {
      let mm = @core.Mat::zeros(nh, nw, channels=m.channels, depth=@core.F64)
      for y in 0..<nh {
        let sy = (y.to_double() * sy_ratio).to_int()
        let syc = if sy >= h { h - 1 } else { sy }
        for x in 0..<nw {
          let sx = (x.to_double() * sx_ratio).to_int()
          let sxc = if sx >= w { w - 1 } else { sx }
          for c in 0..<m.channels.to_int() {
            mm.set(y, x, m.at(syc, sxc, c~), c~)
          }
        }
      }
      Some(mm)
    }
  }
  let fx = nw.to_double() / w.to_double()
  let fy = nh.to_double() / h.to_double()
  let boxes = s.boxes.map(fn(b) -> @core.DetBox {
    {
      x1: b.x1 * fx,
      y1: b.y1 * fy,
      x2: b.x2 * fx,
      y2: b.y2 * fy,
      score: b.score,
      class_id: b.class_id,
      tracker_id: b.tracker_id,
    }
  })
  let keypoints = s.keypoints.map(fn(k) { (k.0 * fx, k.1 * fy) })
  { image: img, mask, boxes, keypoints, }
}

///|
/// Randomly masks up to `max_holes` rectangular patches using stateless `rng_key`.
pub fn coarse_dropout(
  s : Sample,
  rng_key : @key.Key,
  max_holes~ : Int32 = 4,
  hole_h~ : Int32 = 4,
  hole_w~ : Int32 = 4,
  fill~ : Double = 0.0,
) -> Sample raise @core.Refused {
  let out = s.image.clone()
  let h = out.rows.to_int()
  let w = out.cols.to_int()
  let ch = out.channels.to_int()
  let n = if max_holes > 0 { max_holes.to_int() } else { 0 }
  for i in 0..<n {
    let idx = i.to_uint64()
    let cy = (rng_key.uniform_f64(idx * 2UL) * h.to_double()).to_int()
    let cx = (rng_key.uniform_f64(idx * 2UL + 1UL) * w.to_double()).to_int()
    let hh = hole_h.to_int() / 2
    let hw = hole_w.to_int() / 2
    let y0 = if cy - hh < 0 { 0 } else { cy - hh }
    let y1 = if cy + hh >= h { h } else { cy + hh + 1 }
    let x0 = if cx - hw < 0 { 0 } else { cx - hw }
    let x1 = if cx + hw >= w { w } else { cx + hw + 1 }
    for y in y0..<y1 {
      for x in x0..<x1 {
        for c in 0..<ch {
          out.set(y, x, fill, c~)
        }
      }
    }
  }
  { image: out, mask: s.mask, boxes: s.boxes, keypoints: s.keypoints, }
}

///|
/// Crops a 3D volume (`ArrayView[@core.Mat]`) to `[z0..z0+dz, y0..y0+dy, x0..x0+dx)`.
pub fn crop_3d(
  vol : ArrayView[@core.Mat],
  z0 : Int32,
  y0 : Int32,
  x0 : Int32,
  dz : Int32,
  dy : Int32,
  dx : Int32,
) -> Array[@core.Mat] raise @core.Refused {
  if z0 < 0 || dz <= 0 || z0.to_int() + dz.to_int() > vol.length() {
    raise @core.Bounds("crop_3d z range out of bounds")
  }
  let out : Array[@core.Mat] = []
  for z in 0..<dz.to_int() {
    let s = crop_sample(Sample::new(vol[z0.to_int() + z]), x0, y0, dx, dy)
    out.push(s.image)
  }
  out
}

///|
/// Horizontally mirrors every slice of a 3D volume.
pub fn flip_3d_h(
  vol : ArrayView[@core.Mat],
) -> Array[@core.Mat] raise @core.Refused {
  let out : Array[@core.Mat] = []
  for slice in vol {
    out.push(@core.flip(slice, horiz=true))
  }
  out
}
