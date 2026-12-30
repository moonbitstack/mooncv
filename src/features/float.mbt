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

///|
/// Computes a normalized 256-bin Local Binary Pattern (LBP) texture histogram
/// over a grayscale image.
pub fn lbp_histogram(src : @core.Mat) -> Array[Double] raise @core.Refused {
  let gray = to_gray(src)
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let hist = Array::make(256, 0.0)
  if h < 3 || w < 3 {
    return hist
  }
  let mut total = 0.0
  for y in 1..<(h - 1) {
    for x in 1..<(w - 1) {
      let c = gray.at(y, x)
      let mut code = 0
      if gray.at(y - 1, x - 1) >= c {
        code = code | 1
      }
      if gray.at(y - 1, x) >= c {
        code = code | 2
      }
      if gray.at(y - 1, x + 1) >= c {
        code = code | 4
      }
      if gray.at(y, x + 1) >= c {
        code = code | 8
      }
      if gray.at(y + 1, x + 1) >= c {
        code = code | 16
      }
      if gray.at(y + 1, x) >= c {
        code = code | 32
      }
      if gray.at(y + 1, x - 1) >= c {
        code = code | 64
      }
      if gray.at(y, x - 1) >= c {
        code = code | 128
      }
      hist[code] = hist[code] + 1.0
      total = total + 1.0
    }
  }
  if total > 0.0 {
    for i in 0..<256 {
      hist[i] = hist[i] / total
    }
  }
  hist
}

///|
/// Computes a Local Intensity Order Pattern (LIOP) histogram over a circular
/// patch centered at `(cx, cy)`. Because only pairwise intensity rankings are
/// used, the descriptor is invariant to strictly monotonic intensity changes
/// (e.g. arbitrary gamma shifts).
pub fn liop_descriptor(
  src : @core.Mat,
  cx : Int32,
  cy : Int32,
  radius~ : Int32 = 4,
  bins~ : Int32 = 6,
) -> Array[Double] raise @core.Refused {
  let gray = to_gray(src)
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let r = if radius < 2 { 2 } else { radius.to_int() }
  let nb = if bins < 2 { 2 } else { bins.to_int() }
  let n_perm = 24 // 4-sample ordinal pattern (4! = 24)
  let out = Array::make(nb * n_perm, 0.0)
  let ci = cx.to_int()
  let cj = cy.to_int()
  if ci - r - 1 < 0 || ci + r + 1 >= w || cj - r - 1 < 0 || cj + r + 1 >= h {
    return out
  }
  let samples : Array[(Double, Double, Double)] = []
  for dy = -r; dy <= r; dy = dy + 1 {
    for dx = -r; dx <= r; dx = dx + 1 {
      if dx * dx + dy * dy <= r * r {
        let v = gray.at(cj + dy, ci + dx)
        samples.push((v, dx.to_double(), dy.to_double()))
      }
    }
  }
  let n = samples.length()
  if n == 0 {
    return out
  }
  // Sort intensities to assign quantile bin.
  let vals = Array::makei(n, fn(i) { samples[i].0 })
  vals.sort_by((a, b) => a.compare(b))
  for s in samples {
    let v = s.0
    let px = ci + s.1.to_int()
    let py = cj + s.2.to_int()
    // Ordinal rank of 4 neighbors around (px, py)
    let nbrs = [
      gray.at(py - 1, px),
      gray.at(py, px + 1),
      gray.at(py + 1, px),
      gray.at(py, px - 1),
    ]
    // Lehmer code for 4-element permutation in [0, 23]
    let mut code = 0
    let fact = [6, 2, 1, 1]
    for i in 0..<4 {
      let mut inv = 0
      for j in (i + 1)..<4 {
        if nbrs[j] < nbrs[i] {
          inv = inv + 1
        }
      }
      code = code + inv * fact[i]
    }
    let mut rank = 0
    for k in 0..<n {
      if vals[k] < v {
        rank = rank + 1
      } else {
        break
      }
    }
    let b = rank * nb / n
    let bi = if b >= nb { nb - 1 } else { b }
    out[bi * n_perm + code] = out[bi * n_perm + code] + 1.0
  }
  let mut norm2 = 0.0
  for v in out {
    norm2 = norm2 + v * v
  }
  let norm = norm2.sqrt()
  if norm > 1.0e-12 {
    for i in 0..<out.length() {
      out[i] = out[i] / norm
    }
  }
  out
}
