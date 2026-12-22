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
