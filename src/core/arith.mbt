// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Saturated pixel arithmetic, blending, range masking, and tone enhancement ops.

///|
fn sat_depth(v : Double, depth : Depth) -> Double {
  match depth {
    U8 => if v < 0.0 { 0.0 } else if v > 255.0 { 255.0 } else { v }
    U16 => if v < 0.0 { 0.0 } else if v > 65535.0 { 65535.0 } else { v }
    _ => v
  }
}

///|
fn check_same_shape(a : Mat, b : Mat) -> Unit raise Refused {
  if a.rows != b.rows || a.cols != b.cols || a.channels != b.channels {
    raise Shape("Mat dimensions must match")
  }
}

///|
/// Element-wise saturated addition `dst = sat(a + b)`.
pub fn add_mat(a : Mat, b : Mat) -> Mat raise Refused {
  check_same_shape(a, b)
  let ad = a.to_doubles()
  let bd = b.to_doubles()
  let out = Array::makei(ad.length(), fn(i) {
    sat_depth(ad[i] + bd[i], a.depth)
  })
  Mat::from_doubles(a.rows, a.cols, a.channels, out, depth=a.depth)
}

///|
/// Element-wise saturated subtraction `dst = sat(a - b)`.
pub fn sub_mat(a : Mat, b : Mat) -> Mat raise Refused {
  check_same_shape(a, b)
  let ad = a.to_doubles()
  let bd = b.to_doubles()
  let out = Array::makei(ad.length(), fn(i) {
    sat_depth(ad[i] - bd[i], a.depth)
  })
  Mat::from_doubles(a.rows, a.cols, a.channels, out, depth=a.depth)
}

///|
/// Element-wise absolute difference `dst = |a - b|`.
pub fn absdiff(a : Mat, b : Mat) -> Mat raise Refused {
  check_same_shape(a, b)
  let ad = a.to_doubles()
  let bd = b.to_doubles()
  let out = Array::makei(ad.length(), fn(i) { (ad[i] - bd[i]).abs() })
  Mat::from_doubles(a.rows, a.cols, a.channels, out, depth=a.depth)
}

///|
/// Weighted linear blend `dst = sat(alpha * a + beta * b + gamma)`.
pub fn add_weighted(
  a : Mat,
  alpha : Double,
  b : Mat,
  beta : Double,
  gamma~ : Double = 0.0,
) -> Mat raise Refused {
  check_same_shape(a, b)
  let ad = a.to_doubles()
  let bd = b.to_doubles()
  let out = Array::makei(ad.length(), fn(i) {
    sat_depth(alpha * ad[i] + beta * bd[i] + gamma, a.depth)
  })
  Mat::from_doubles(a.rows, a.cols, a.channels, out, depth=a.depth)
}

///|
/// Replaces NaN pixels in `src` with `val`.
pub fn patch_nans(src : Mat, val~ : Double = 0.0) -> Mat raise Refused {
  let d = src.to_doubles()
  let out = Array::makei(d.length(), fn(i) {
    if d[i].is_nan() {
      val
    } else {
      d[i]
    }
  })
  Mat::from_doubles(src.rows, src.cols, src.channels, out, depth=src.depth)
}

///|
/// Produces a single-channel mask (`255.0` where every channel is within
/// `[low[c], high[c]]`, `0.0` otherwise).
pub fn in_range(
  src : Mat,
  low : ArrayView[Double],
  high : ArrayView[Double],
) -> Mat raise Refused {
  let ch = src.channels.to_int()
  if low.length() != ch || high.length() != ch {
    raise Channel("in_range bound length must equal channel count")
  }
  let out = Mat::zeros(src.rows, src.cols, channels=1, depth=U8)
  for y in 0..<src.rows.to_int() {
    for x in 0..<src.cols.to_int() {
      let mut ok = true
      for c in 0..<ch {
        let v = src.at(y, x, c~)
        if v < low[c] || v > high[c] {
          ok = false
          break
        }
      }
      out.set(y, x, if ok { 255.0 } else { 0.0 })
    }
  }
  out
}

///|
/// Applies gamma correction `255 * (v / 255)^gamma` (clamped for `U8`).
pub fn adjust_gamma(src : Mat, gamma : Double) -> Mat raise Refused {
  let d = src.to_doubles()
  let out = Array::makei(d.length(), fn(i) {
    let n = d[i] / 255.0
    let c = if n < 0.0 { 0.0 } else if n > 1.0 { 1.0 } else { n }
    sat_depth(@math.pow(c, gamma) * 255.0, src.depth)
  })
  Mat::from_doubles(src.rows, src.cols, src.channels, out, depth=src.depth)
}

///|
/// Stretches intensity range linearly from `[min_v, max_v]` to `[0, 255]`.
pub fn autocontrast(src : Mat) -> Mat raise Refused {
  let d = src.to_doubles()
  if d.is_empty() {
    return src.clone()
  }
  let mut lo = d[0]
  let mut hi = d[0]
  for v in d {
    if v < lo {
      lo = v
    }
    if v > hi {
      hi = v
    }
  }
  let span = hi - lo
  if span < 1.0e-12 {
    return src.clone()
  }
  let out = Array::makei(d.length(), fn(i) { (d[i] - lo) * 255.0 / span })
  Mat::from_doubles(src.rows, src.cols, src.channels, out, depth=src.depth)
}

///|
/// Inverts all pixels above `thresh` (`255 - v`).
pub fn solarize(src : Mat, thresh~ : Double = 128.0) -> Mat raise Refused {
  let d = src.to_doubles()
  let out = Array::makei(d.length(), fn(i) {
    if d[i] >= thresh {
      255.0 - d[i]
    } else {
      d[i]
    }
  })
  Mat::from_doubles(src.rows, src.cols, src.channels, out, depth=src.depth)
}

///|
/// Quantizes pixel values to the top `bits` bits (1..8).
pub fn posterize(src : Mat, bits : Int32) -> Mat raise Refused {
  let b = if bits < 1 { 1 } else if bits > 8 { 8 } else { bits }
  let shift = 8 - b
  let mask = 0xFF ^ ((1 << shift) - 1)
  let d = src.to_doubles()
  let out = Array::makei(d.length(), fn(i) {
    let v = d[i].round().to_int()
    let c = if v < 0 { 0 } else if v > 255 { 255 } else { v }
    (c & mask).to_double()
  })
  Mat::from_doubles(src.rows, src.cols, src.channels, out, depth=src.depth)
}
