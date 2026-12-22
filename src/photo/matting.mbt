// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Closed-form alpha matting (Levin et al. 2008) and information-flow matting
// solved directly via `@moonvec/sparse` conjugate gradient.

///|
fn invert_3x3(m : Array[Double]) -> Array[Double] {
  let a = m[0]
  let b = m[1]
  let c = m[2]
  let d = m[3]
  let e = m[4]
  let f = m[5]
  let g = m[6]
  let h = m[7]
  let i = m[8]
  let c00 = e * i - f * h
  let c01 = -(d * i - f * g)
  let c02 = d * h - e * g
  let c10 = -(b * i - c * h)
  let c11 = a * i - c * g
  let c12 = -(a * h - b * g)
  let c20 = b * f - c * e
  let c21 = -(a * f - c * d)
  let c22 = a * e - b * d
  let det = a * c00 + b * c01 + c * c02
  if det.abs() < 1.0e-18 {
    return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
  }
  let inv = 1.0 / det
  [
    c00 * inv,
    c10 * inv,
    c20 * inv,
    c01 * inv,
    c11 * inv,
    c21 * inv,
    c02 * inv,
    c12 * inv,
    c22 * inv,
  ]
}

///|
fn clamp01(v : Double) -> Double {
  if v < 0.0 {
    0.0
  } else if v > 1.0 {
    1.0
  } else {
    v
  }
}

///|
fn read_norm_rgb(
  src : @core.Mat,
  y : Int32,
  x : Int32,
) -> (Double, Double, Double) raise @core.Refused {
  if src.channels >= 3 {
    (
      src.at(y, x, c=0) / 255.0,
      src.at(y, x, c=1) / 255.0,
      src.at(y, x, c=2) / 255.0,
    )
  } else {
    let g = src.at(y, x, c=0) / 255.0
    (g, g, g)
  }
}

///|
/// Closed-form natural image matting using the 3x3 color-line matting Laplacian
/// and sparse conjugate gradient solve via `@moonvec/sparse`.
/// `trimap` uses values `<= 25` for definite background, `>= 230` for definite
/// foreground, and intermediate values for unknown pixels.
pub fn closed_form_matting(
  src : @core.Mat,
  trimap : @core.Mat,
  eps~ : Double = 1.0e-5,
  lambda~ : Double = 100.0,
  tol~ : Double = 1.0e-6,
  max_iter~ : Int32 = 500,
) -> @core.Mat raise @core.Refused {
  if src.rows != trimap.rows || src.cols != trimap.cols {
    raise @core.Shape("closed_form_matting requires matching image and trimap")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let n = h * w
  let r_arr = Array::make(n, 0.0)
  let g_arr = Array::make(n, 0.0)
  let b_arr = Array::make(n, 0.0)
  let rhs = Array::make(n, 0.0)
  let coo = @sparse.Coo::new(n, n)
  for y in 0..<h {
    for x in 0..<w {
      let idx = y * w + x
      let (rr, gg, bb) = read_norm_rgb(src, y, x)
      r_arr[idx] = rr
      g_arr[idx] = gg
      b_arr[idx] = bb
      let tv = trimap.at(y, x, c=0)
      if tv <= 25.0 {
        coo.push(idx, idx, lambda)
      } else if tv >= 230.0 {
        coo.push(idx, idx, lambda)
        rhs[idx] = lambda
      }
    }
  }
  // 3x3 local windows for color-line matting Laplacian
  for cy in 1..<(h - 1) {
    for cx in 1..<(w - 1) {
      let win : Array[Int32] = []
      let mut mr = 0.0
      let mut mg = 0.0
      let mut mb = 0.0
      for dy = -1; dy <= 1; dy = dy + 1 {
        for dx = -1; dx <= 1; dx = dx + 1 {
          let p = (cy + dy) * w + (cx + dx)
          win.push(p)
          mr = mr + r_arr[p]
          mg = mg + g_arr[p]
          mb = mb + b_arr[p]
        }
      }
      let inv_k = 1.0 / 9.0
      mr = mr * inv_k
      mg = mg * inv_k
      mb = mb * inv_k
      let cov = Array::make(9, 0.0)
      for p in win {
        let dr = r_arr[p] - mr
        let dg = g_arr[p] - mg
        let db = b_arr[p] - mb
        cov[0] = cov[0] + dr * dr
        cov[1] = cov[1] + dr * dg
        cov[2] = cov[2] + dr * db
        cov[4] = cov[4] + dg * dg
        cov[5] = cov[5] + dg * db
        cov[8] = cov[8] + db * db
      }
      cov[3] = cov[1]
      cov[6] = cov[2]
      cov[7] = cov[5]
      for k in 0..<9 {
        cov[k] = cov[k] * inv_k
      }
      let reg = eps * inv_k
      cov[0] = cov[0] + reg
      cov[4] = cov[4] + reg
      cov[8] = cov[8] + reg
      let inv_cov = invert_3x3(cov)
      for i in 0..<9 {
        let pi = win[i]
        let dri = r_arr[pi] - mr
        let dgi = g_arr[pi] - mg
        let dbi = b_arr[pi] - mb
        let xr = inv_cov[0] * dri + inv_cov[1] * dgi + inv_cov[2] * dbi
        let xg = inv_cov[3] * dri + inv_cov[4] * dgi + inv_cov[5] * dbi
        let xb = inv_cov[6] * dri + inv_cov[7] * dgi + inv_cov[8] * dbi
        for j in 0..<9 {
          let pj = win[j]
          let drj = r_arr[pj] - mr
          let dgj = g_arr[pj] - mg
          let dbj = b_arr[pj] - mb
          let dot = xr * drj + xg * dgj + xb * dbj
          let w_ij = inv_k * (1.0 + dot)
          if i == j {
            coo.push(pi, pi, 1.0 - w_ij)
          } else {
            coo.push(pi, pj, -w_ij)
          }
        }
      }
    }
  }
  let mat_a = coo.to_csr()
  let alpha = @sparse.cg(mat_a, rhs[:], tol~, max_iter~)
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let tv = trimap.at(y, x, c=0)
      let v = if tv <= 25.0 {
        0.0
      } else if tv >= 230.0 {
        1.0
      } else {
        clamp01(alpha[y * w + x])
      }
      out.set(y, x, v, c=0)
    }
  }
  out
}

///|
/// Information-flow alpha matting combining local color-spatial affinity with
/// known trimap foreground/background boundary confidence via `@moonvec/sparse`.
pub fn info_flow_matting(
  src : @core.Mat,
  trimap : @core.Mat,
  sigma_color~ : Double = 0.1,
  sigma_space~ : Double = 2.0,
  lambda~ : Double = 100.0,
  tol~ : Double = 1.0e-6,
  max_iter~ : Int32 = 500,
) -> @core.Mat raise @core.Refused {
  if src.rows != trimap.rows || src.cols != trimap.cols {
    raise @core.Shape("info_flow_matting requires matching image and trimap")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let n = h * w
  let inv_sc = 1.0 / (2.0 * sigma_color * sigma_color)
  let inv_ss = 1.0 / (2.0 * sigma_space * sigma_space)
  let r_arr = Array::make(n, 0.0)
  let g_arr = Array::make(n, 0.0)
  let b_arr = Array::make(n, 0.0)
  let rhs = Array::make(n, 0.0)
  let coo = @sparse.Coo::new(n, n)
  for y in 0..<h {
    for x in 0..<w {
      let idx = y * w + x
      let (rr, gg, bb) = read_norm_rgb(src, y, x)
      r_arr[idx] = rr
      g_arr[idx] = gg
      b_arr[idx] = bb
      let tv = trimap.at(y, x, c=0)
      if tv <= 25.0 {
        coo.push(idx, idx, lambda)
      } else if tv >= 230.0 {
        coo.push(idx, idx, lambda)
        rhs[idx] = lambda
      }
    }
  }
  for y in 0..<h {
    for x in 0..<w {
      let p = y * w + x
      let mut wsum = 0.0
      for dy = -1; dy <= 1; dy = dy + 1 {
        let yy = y + dy
        if yy < 0 || yy >= h {
          continue
        }
        for dx = -1; dx <= 1; dx = dx + 1 {
          if dy == 0 && dx == 0 {
            continue
          }
          let xx = x + dx
          if xx < 0 || xx >= w {
            continue
          }
          let q = yy * w + xx
          let dr = r_arr[p] - r_arr[q]
          let dg = g_arr[p] - g_arr[q]
          let db = b_arr[p] - b_arr[q]
          let dcol2 = dr * dr + dg * dg + db * db
          let dspa2 = (dy * dy + dx * dx).to_double()
          let wt = @math.exp(-dcol2 * inv_sc - dspa2 * inv_ss)
          coo.push(p, q, -wt)
          wsum = wsum + wt
        }
      }
      coo.push(p, p, wsum)
    }
  }
  let mat_a = coo.to_csr()
  let alpha = @sparse.cg(mat_a, rhs[:], tol~, max_iter~)
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let tv = trimap.at(y, x, c=0)
      let v = if tv <= 25.0 {
        0.0
      } else if tv >= 230.0 {
        1.0
      } else {
        clamp01(alpha[y * w + x])
      }
      out.set(y, x, v, c=0)
    }
  }
  out
}
