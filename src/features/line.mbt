// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Gradient-aligned line segment extraction and compact binary line-band
// descriptor (LBD-style) for structural matching in low-texture scenes.

///|
/// Extracted 2D line segment with midpoint, angle (radians), and length.
#derive(Debug)
pub(all) struct LineSeg {
  x1 : Double
  y1 : Double
  x2 : Double
  y2 : Double
  length : Double
  angle : Double
}

///|
/// Computes a 64-bit binary gradient-band descriptor along segment `seg` by
/// comparing perpendicular-band mean gradient magnitudes.
pub fn line_descriptor(
  grad : @core.Mat,
  seg : LineSeg,
) -> UInt64 raise @core.Refused {
  let h = grad.rows.to_int()
  let w = grad.cols.to_int()
  let dx = seg.x2 - seg.x1
  let dy = seg.y2 - seg.y1
  let len = if seg.length > 1.0e-6 { seg.length } else { 1.0 }
  let nx = -dy / len
  let ny = dx / len
  let bands : Array[Double] = []
  for b in 0..<8 {
    let t = (b.to_double() + 0.5) / 8.0
    let mx = seg.x1 + dx * t
    let my = seg.y1 + dy * t
    for s in 0..<8 {
      let off = s.to_double() - 3.5
      let px = (mx + nx * off).round().to_int()
      let py = (my + ny * off).round().to_int()
      let v = if px >= 0 && px < w && py >= 0 && py < h {
        grad.at(py, px, c=0)
      } else {
        0.0
      }
      bands.push(v)
    }
  }
  let mut bits = 0UL
  for i in 0..<64 {
    let next = if i + 1 < 64 { bands[i + 1] } else { bands[0] }
    if bands[i] > next {
      bits = bits | (1UL << i)
    }
  }
  bits
}

///|
/// Extracts axis-aligned strong-edge line segments via run-length grouping of
/// thresholded gradient magnitudes.
pub fn detect_segments(
  gray : @core.Mat,
  min_len~ : Int32 = 4,
  grad_thresh~ : Double = 20.0,
) -> Array[LineSeg] raise @core.Refused {
  let gx = @imgproc.sobel(gray, 1, 0)
  let gy = @imgproc.sobel(gray, 0, 1)
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let ml = min_len.to_int()
  let out : Array[LineSeg] = []
  // Horizontal edge runs
  for y in 0..<h {
    let mut start = -1
    for x in 0..<=w {
      let strong = if x < w {
        let ax = gx.at(y, x).abs()
        let ay = gy.at(y, x).abs()
        ay >= grad_thresh && ay >= ax
      } else {
        false
      }
      if strong && start < 0 {
        start = x
      } else if !strong && start >= 0 {
        let len = x - start
        if len >= ml {
          out.push({
            x1: start.to_double(),
            y1: y.to_double(),
            x2: (x - 1).to_double(),
            y2: y.to_double(),
            length: (len - 1).to_double(),
            angle: 0.0,
          })
        }
        start = -1
      }
    }
  }
  // Vertical edge runs
  for x in 0..<w {
    let mut start = -1
    for y in 0..<=h {
      let strong = if y < h {
        let ax = gx.at(y, x).abs()
        let ay = gy.at(y, x).abs()
        ax >= grad_thresh && ax > ay
      } else {
        false
      }
      if strong && start < 0 {
        start = y
      } else if !strong && start >= 0 {
        let len = y - start
        if len >= ml {
          out.push({
            x1: x.to_double(),
            y1: start.to_double(),
            x2: x.to_double(),
            y2: (y - 1).to_double(),
            length: (len - 1).to_double(),
            angle: 1.5707963267948966,
          })
        }
        start = -1
      }
    }
  }
  out
}

///|
/// Computes a 256-bit multi-scale Line Band Descriptor (LBD) for segment `seg`.
pub fn lbd_descriptor(
  grad : @core.Mat,
  seg : LineSeg,
) -> Array[Byte] raise @core.Refused {
  let h = grad.rows.to_int()
  let w = grad.cols.to_int()
  let dx = seg.x2 - seg.x1
  let dy = seg.y2 - seg.y1
  let len = if seg.length > 1.0e-6 { seg.length } else { 1.0 }
  let nx = -dy / len
  let ny = dx / len
  let means = Array::make(16, 0.0)
  for b in 0..<16 {
    let off = b.to_double() - 7.5
    let mut sum = 0.0
    for t_i in 0..<8 {
      let t = (t_i.to_double() + 0.5) / 8.0
      let px = (seg.x1 + dx * t + nx * off).round().to_int()
      let py = (seg.y1 + dy * t + ny * off).round().to_int()
      if px >= 0 && px < w && py >= 0 && py < h {
        sum = sum + grad.at(py, px, c=0)
      }
    }
    means[b] = sum / 8.0
  }
  let desc = Array::make(32, b'\x00')
  let mut bit = 0
  for i in 0..<16 {
    for j in 0..<16 {
      if bit >= 256 {
        break
      }
      if means[i] > means[j] {
        let bi = bit / 8
        let mask = 1 << (bit % 8)
        desc[bi] = (desc[bi].to_int() | mask).to_byte()
      }
      bit = bit + 1
    }
  }
  desc
}

///|
/// Matches line segments by 64-bit descriptor Hamming distance with optional
/// angle consistency tolerance (radians).
pub fn match_line_segments(
  segs1 : ArrayView[LineSeg],
  descs1 : ArrayView[UInt64],
  segs2 : ArrayView[LineSeg],
  descs2 : ArrayView[UInt64],
  max_dist~ : Int32 = 16,
  max_angle~ : Double = 0.5,
) -> Array[DMatch] {
  let out : Array[DMatch] = []
  let n1 = if segs1.length() < descs1.length() {
    segs1.length()
  } else {
    descs1.length()
  }
  let n2 = if segs2.length() < descs2.length() {
    segs2.length()
  } else {
    descs2.length()
  }
  for i in 0..<n1 {
    let mut best_j = -1
    let mut best_d = max_dist + 1
    for j in 0..<n2 {
      let da = (segs1[i].angle - segs2[j].angle).abs()
      if da > max_angle {
        continue
      }
      let d = hash_distance(descs1[i], descs2[j])
      if d < best_d {
        best_d = d
        best_j = j
      }
    }
    if best_j >= 0 && best_d <= max_dist {
      out.push({
        query_idx: i,
        train_idx: best_j,
        distance: best_d.to_double(),
      })
    }
  }
  out.sort_by((a, b) => a.distance.compare(b.distance))
  out
}
