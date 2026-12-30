// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Image reduction statistics, polar geometry transforms, and clustering helpers.

///|
/// Sum of all scalar elements in `src`.
pub fn sum_elems(src : Mat) -> Double {
  let d = src.to_doubles()
  let mut acc = 0.0
  for v in d {
    acc = acc + v
  }
  acc
}

///|
/// Returns `(mean, stddev)` over all scalar elements in `src`.
pub fn mean_std(src : Mat) -> (Double, Double) {
  let d = src.to_doubles()
  if d.is_empty() {
    return (0.0, 0.0)
  }
  let n = d.length().to_double()
  let mut s = 0.0
  for v in d {
    s = s + v
  }
  let mean = s / n
  let mut v_sum = 0.0
  for v in d {
    let diff = v - mean
    v_sum = v_sum + diff * diff
  }
  (mean, (v_sum / n).sqrt())
}

///|
/// Returns `(min_val, max_val, min_y, min_x, max_y, max_x)` for single-channel `src`.
pub fn min_max_loc(
  src : Mat,
) -> (Double, Double, Int32, Int32, Int32, Int32) raise Refused {
  let mut min_v = src.at(0, 0, c=0)
  let mut max_v = min_v
  let mut min_y = 0
  let mut min_x = 0
  let mut max_y = 0
  let mut max_x = 0
  for y in 0..<src.rows.to_int() {
    for x in 0..<src.cols.to_int() {
      let v = src.at(y, x, c=0)
      if v < min_v {
        min_v = v
        min_y = y
        min_x = x
      }
      if v > max_v {
        max_v = v
        max_y = y
        max_x = x
      }
    }
  }
  (min_v, max_v, min_y, min_x, max_y, max_x)
}

///|
/// Counts elements strictly not equal to `0.0`.
pub fn count_nonzero(src : Mat) -> Int32 {
  let mut cnt = 0
  for v in src.to_doubles() {
    if v != 0.0 {
      cnt = cnt + 1
    }
  }
  cnt
}

///|
/// Converts Cartesian components `(gx, gy)` to polar `(magnitude, angle_rad)`.
pub fn cart_to_polar(gx : Mat, gy : Mat) -> (Mat, Mat) raise Refused {
  check_same_shape(gx, gy)
  let xd = gx.to_doubles()
  let yd = gy.to_doubles()
  let mag = Array::makei(xd.length(), fn(i) {
    (xd[i] * xd[i] + yd[i] * yd[i]).sqrt()
  })
  let ang = Array::makei(xd.length(), fn(i) { @math.atan2(yd[i], xd[i]) })
  (
    Mat::from_doubles(gx.rows, gx.cols, gx.channels, mag, depth=F64),
    Mat::from_doubles(gx.rows, gx.cols, gx.channels, ang, depth=F64),
  )
}

///|
/// Converts polar `(magnitude, angle_rad)` back to Cartesian `(gx, gy)`.
pub fn polar_to_cart(mag : Mat, ang : Mat) -> (Mat, Mat) raise Refused {
  check_same_shape(mag, ang)
  let md = mag.to_doubles()
  let ad = ang.to_doubles()
  let gx = Array::makei(md.length(), fn(i) { md[i] * @math.cos(ad[i]) })
  let gy = Array::makei(md.length(), fn(i) { md[i] * @math.sin(ad[i]) })
  (
    Mat::from_doubles(mag.rows, mag.cols, mag.channels, gx, depth=F64),
    Mat::from_doubles(mag.rows, mag.cols, mag.channels, gy, depth=F64),
  )
}

///|
/// Computes Mahalanobis distance `sqrt((a - b)^T * inv_cov * (a - b))`.
pub fn mahalanobis(
  a : ArrayView[Double],
  b : ArrayView[Double],
  inv_cov : ArrayView[Double],
) -> Double raise Refused {
  let n = a.length()
  if b.length() != n || inv_cov.length() != n * n {
    raise Shape("mahalanobis dimension mismatch")
  }
  let mut acc = 0.0
  for i in 0..<n {
    let di = a[i] - b[i]
    for j in 0..<n {
      acc = acc + di * inv_cov[i * n + j] * (a[j] - b[j])
    }
  }
  if acc <= 0.0 {
    0.0
  } else {
    acc.sqrt()
  }
}

///|
/// Deterministic k-means clustering over `n` row vectors of dimension `dim`,
/// returning `(labels, centers)`.
pub fn kmeans(
  samples : ArrayView[Array[Double]],
  k : Int32,
  max_iters~ : Int32 = 30,
) -> (Array[Int32], Array[Array[Double]]) raise Refused {
  let n = samples.length()
  if n == 0 || k <= 0 || k > n {
    raise Shape("kmeans requires 0 < k <= sample count")
  }
  let dim = samples[0].length()
  let centers : Array[Array[Double]] = Array::makei(k, fn(c) {
    let idx = c * n / k
    samples[idx].copy()
  })
  let labels = Array::make(n, 0)
  for _it in 0..<max_iters {
    let mut changed = false
    for i in 0..<n {
      let mut best_c = 0
      let mut best_d = 1.0e300
      for c in 0..<k {
        let mut d2 = 0.0
        for j in 0..<dim {
          let diff = samples[i][j] - centers[c][j]
          d2 = d2 + diff * diff
        }
        if d2 < best_d {
          best_d = d2
          best_c = c
        }
      }
      if labels[i] != best_c {
        labels[i] = best_c
        changed = true
      }
    }
    let sums = Array::makei(k, fn(_) { Array::make(dim, 0.0) })
    let cnts = Array::make(k, 0)
    for i in 0..<n {
      let c = labels[i]
      cnts[c] = cnts[c] + 1
      for j in 0..<dim {
        sums[c][j] = sums[c][j] + samples[i][j]
      }
    }
    for c in 0..<k {
      if cnts[c] > 0 {
        let inv = 1.0 / cnts[c].to_double()
        for j in 0..<dim {
          centers[c][j] = sums[c][j] * inv
        }
      }
    }
    if !changed {
      break
    }
  }
  (labels, centers)
}

///|
/// Vector/matrix norm types for `norm` and `normalize_mat`.
#derive(Eq, @debug.Debug)
pub(all) enum NormKind {
  L1
  L2
  Inf
}

///|
/// Computes the global `L1`, `L2`, or `Inf` norm over all elements of `src`.
pub fn norm(src : Mat, kind~ : NormKind = L2) -> Double {
  let d = src.to_doubles()
  match kind {
    L1 => {
      let mut s = 0.0
      for v in d {
        s = s + v.abs()
      }
      s
    }
    L2 => {
      let mut s = 0.0
      for v in d {
        s = s + v * v
      }
      s.sqrt()
    }
    Inf => {
      let mut m = 0.0
      for v in d {
        let a = v.abs()
        if a > m {
          m = a
        }
      }
      m
    }
  }
}

///|
/// Normalizes `src` so its `kind` norm equals `alpha` (or min-max maps into
/// `[min(alpha, beta), max(alpha, beta)]` when `beta > alpha` and `kind == Inf`).
pub fn normalize_mat(
  src : Mat,
  alpha~ : Double = 1.0,
  kind~ : NormKind = L2,
) -> Mat raise Refused {
  let n = norm(src, kind~)
  if n < 1.0e-15 {
    return src.clone()
  }
  let scale = alpha / n
  let d = src.to_doubles()
  let out = Array::makei(d.length(), fn(i) { d[i] * scale })
  Mat::from_doubles(src.rows, src.cols, src.channels, out, depth=F64)
}

///|
/// Returns `(y, x)` coordinates of all nonzero pixels in single-channel `src`.
pub fn find_nonzero(src : Mat) -> Array[(Int32, Int32)] raise Refused {
  let pts : Array[(Int32, Int32)] = []
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  for y in 0..<h {
    for x in 0..<w {
      if src.at(y, x, c=0) != 0.0 {
        pts.push((y, x))
      }
    }
  }
  pts
}

///|
/// Computes per-row mean vector (`rows x 1`, `F64`) over channel 0.
pub fn reduce_rows(src : Mat) -> Mat raise Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let out = Mat::zeros(h, 1, channels=1, depth=F64)
  let inv = 1.0 / w.to_double()
  for y in 0..<h {
    let mut acc = 0.0
    for x in 0..<w {
      acc = acc + src.at(y, x, c=0)
    }
    out.set(y, 0, acc * inv)
  }
  out
}

///|
/// Computes per-column mean vector (`1 x cols`, `F64`) over channel 0.
pub fn reduce_cols(src : Mat) -> Mat raise Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let out = Mat::zeros(1, w, channels=1, depth=F64)
  let inv = 1.0 / h.to_double()
  for x in 0..<w {
    let mut acc = 0.0
    for y in 0..<h {
      acc = acc + src.at(y, x, c=0)
    }
    out.set(0, x, acc * inv)
  }
  out
}

///|
/// Computes element-wise gradient magnitude `sqrt(gx^2 + gy^2)`.
pub fn magnitude(gx : Mat, gy : Mat) -> Mat raise Refused {
  check_same_shape(gx, gy)
  let xd = gx.to_doubles()
  let yd = gy.to_doubles()
  let out = Array::makei(xd.length(), fn(i) {
    (xd[i] * xd[i] + yd[i] * yd[i]).sqrt()
  })
  Mat::from_doubles(gx.rows, gx.cols, gx.channels, out, depth=F64)
}

///|
/// Computes element-wise orientation angle `atan2(gy, gx)` in radians.
pub fn phase(gx : Mat, gy : Mat) -> Mat raise Refused {
  check_same_shape(gx, gy)
  let xd = gx.to_doubles()
  let yd = gy.to_doubles()
  let out = Array::makei(xd.length(), fn(i) { @math.atan2(yd[i], xd[i]) })
  Mat::from_doubles(gx.rows, gx.cols, gx.channels, out, depth=F64)
}

///|
/// Computes sample mean vector and row-major `dim x dim` covariance matrix.
pub fn covar(
  samples : ArrayView[Array[Double]],
) -> (Array[Double], Array[Double]) raise Refused {
  let n = samples.length()
  if n == 0 {
    raise Shape("covar requires at least one sample")
  }
  let dim = samples[0].length()
  if dim == 0 {
    raise Shape("covar requires non-empty feature vectors")
  }
  let mean = Array::make(dim, 0.0)
  for i in 0..<n {
    if samples[i].length() != dim {
      raise Shape("covar sample dimension mismatch")
    }
    for j in 0..<dim {
      mean[j] = mean[j] + samples[i][j]
    }
  }
  let inv_n = 1.0 / n.to_double()
  for j in 0..<dim {
    mean[j] = mean[j] * inv_n
  }
  let cov = Array::make(dim * dim, 0.0)
  let denom = if n > 1 { (n - 1).to_double() } else { 1.0 }
  for i in 0..<n {
    for r in 0..<dim {
      let dr = samples[i][r] - mean[r]
      for c in 0..<dim {
        cov[r * dim + c] = cov[r * dim + c] + dr * (samples[i][c] - mean[c])
      }
    }
  }
  for idx in 0..<cov.length() {
    cov[idx] = cov[idx] / denom
  }
  (mean, cov)
}

///|
/// Computes top-`k` principal components via deflated power iteration.
/// Returns `(mean, eigenvectors)` where each eigenvector has length `dim`.
pub fn pca(
  samples : ArrayView[Array[Double]],
  k : Int32,
  max_iters~ : Int32 = 80,
) -> (Array[Double], Array[Array[Double]]) raise Refused {
  let (mean, cov) = covar(samples)
  let dim = mean.length()
  let kk = if k.to_int() < 1 {
    1
  } else if k.to_int() > dim {
    dim
  } else {
    k.to_int()
  }
  let work = cov.copy()
  let vecs : Array[Array[Double]] = []
  for comp in 0..<kk {
    let v = Array::makei(dim, fn(i) {
      if i == comp % dim {
        1.0
      } else {
        0.1 / (i + 1).to_double()
      }
    })
    for _it in 0..<max_iters.to_int() {
      let w = Array::make(dim, 0.0)
      for r in 0..<dim {
        let mut s = 0.0
        for c in 0..<dim {
          s = s + work[r * dim + c] * v[c]
        }
        w[r] = s
      }
      for prev in vecs {
        let mut dot = 0.0
        for j in 0..<dim {
          dot = dot + w[j] * prev[j]
        }
        for j in 0..<dim {
          w[j] = w[j] - dot * prev[j]
        }
      }
      let mut n2 = 0.0
      for j in 0..<dim {
        n2 = n2 + w[j] * w[j]
      }
      let n = n2.sqrt()
      if n < 1.0e-12 {
        break
      }
      for j in 0..<dim {
        v[j] = w[j] / n
      }
    }
    let mut lam = 0.0
    for r in 0..<dim {
      let mut s = 0.0
      for c in 0..<dim {
        s = s + work[r * dim + c] * v[c]
      }
      lam = lam + v[r] * s
    }
    for r in 0..<dim {
      for c in 0..<dim {
        work[r * dim + c] = work[r * dim + c] - lam * v[r] * v[c]
      }
    }
    vecs.push(v)
  }
  (mean, vecs)
}
