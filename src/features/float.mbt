// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Float local & texture descriptors (`sift_detect_and_compute`, `root_sift`, `hog_descriptor`).

///|
/// Detects Shi-Tomasi keypoints and computes 128-D SIFT gradient-orientation histograms.
pub fn sift_detect_and_compute(
  src : @core.Mat,
  max_features~ : Int32 = 200,
) -> (Array[KeyPoint], Array[Array[Double]]) raise @core.Refused {
  let gray = to_gray(src)
  let gx = @imgproc.sobel(gray, 1, 0)
  let gy = @imgproc.sobel(gray, 0, 1)
  let raw_kps = shi_tomasi_corners(gray, max_corners=max_features)
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let kps : Array[KeyPoint] = []
  let descs : Array[Array[Double]] = []
  for kp in raw_kps {
    let cx = kp.x.to_int()
    let cy = kp.y.to_int()
    if cx < 8 || cx >= w - 8 || cy < 8 || cy >= h - 8 {
      continue
    }
    let vec128 = Array::make(128, 0.0)
    for py = -8; py < 8; py = py + 1 {
      let cell_y = (py + 8) / 4
      for px = -8; px < 8; px = px + 1 {
        let cell_x = (px + 8) / 4
        let vx = gx.at(cy + py, cx + px)
        let vy = gy.at(cy + py, cx + px)
        let mag = (vx * vx + vy * vy).sqrt()
        let mut ang = @math.atan2(vy, vx)
        if ang < 0.0 {
          ang = ang + 2.0 * @math.PI
        }
        let bin = (ang * 8.0 / (2.0 * @math.PI)).to_int() % 8
        let idx = (cell_y * 4 + cell_x) * 8 + bin
        vec128[idx] = vec128[idx] + mag
      }
    }
    let mut norm2 = 0.0
    for v in vec128 {
      norm2 = norm2 + v * v
    }
    let norm = norm2.sqrt()
    if norm > 1.0e-12 {
      for i = 0; i < 128; i = i + 1 {
        vec128[i] = vec128[i] / norm
      }
    }
    kps.push(kp)
    descs.push(vec128)
  }
  (kps, descs)
}

///|
/// Converts an L2-normalized SIFT descriptor into RootSIFT (Hellinger kernel mapping).
pub fn root_sift(desc : ArrayView[Double]) -> Array[Double] {
  let mut l1 = 0.0
  for v in desc {
    l1 = l1 + v.abs()
  }
  let inv = if l1 > 1.0e-12 { 1.0 / l1 } else { 1.0 }
  let out : Array[Double] = []
  for v in desc {
    let nv = if v > 0.0 { v * inv } else { 0.0 }
    out.push(nv.sqrt())
  }
  out
}

///|
/// Extracts an unsigned 9-bin Histogram of Oriented Gradients (HOG) cell vector.
pub fn hog_descriptor(
  src : @core.Mat,
  cell_size~ : Int32 = 8,
  bins~ : Int32 = 9,
) -> Array[Double] raise @core.Refused {
  let gray = to_gray(src)
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let cs = if cell_size > 1 { cell_size.to_int() } else { 4 }
  let nb = if bins > 1 { bins.to_int() } else { 9 }
  let cy_n = h / cs
  let cx_n = w / cs
  if cy_n == 0 || cx_n == 0 {
    return []
  }
  let out = Array::make(cy_n * cx_n * nb, 0.0)
  for cy in 0..<cy_n {
    for cx in 0..<cx_n {
      let base = (cy * cx_n + cx) * nb
      for dy in 0..<cs {
        let y = cy * cs + dy
        if y == 0 || y >= h - 1 {
          continue
        }
        for dx in 0..<cs {
          let x = cx * cs + dx
          if x == 0 || x >= w - 1 {
            continue
          }
          let gx = gray.at(y, x + 1) - gray.at(y, x - 1)
          let gy = gray.at(y + 1, x) - gray.at(y - 1, x)
          let mag = (gx * gx + gy * gy).sqrt()
          let mut ang = @math.atan2(gy, gx)
          if ang < 0.0 {
            ang = ang + @math.PI
          }
          if ang >= @math.PI {
            ang = ang - @math.PI
          }
          let b = (ang / @math.PI * nb.to_double()).floor().to_int() % nb
          out[base + b] = out[base + b] + mag
        }
      }
      let mut n2 = 0.0
      for b in 0..<nb {
        n2 = n2 + out[base + b] * out[base + b]
      }
      let norm = (n2 + 1.0e-6).sqrt()
      for b in 0..<nb {
        out[base + b] = out[base + b] / norm
      }
    }
  }
  out
}
