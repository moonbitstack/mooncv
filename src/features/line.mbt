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
