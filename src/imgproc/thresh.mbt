// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Adaptive local document binarization thresholds: Niblack and Sauvola.

///|
/// Applies Sauvola adaptive local thresholding for uneven illumination documents:
/// `T(x, y) = mean * (1 + k * (std / r - 1))`.
pub fn sauvola_threshold(
  gray : @core.Mat,
  radius~ : Int32 = 7,
  k~ : Double = 0.2,
  r~ : Double = 128.0,
) -> @core.Mat raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let rad = if radius < 1 { 1 } else { radius.to_int() }
  let out = @core.Mat::zeros(gray.rows, gray.cols, channels=1, depth=@core.U8)
  for y in 0..<h {
    let y0 = if y - rad < 0 { 0 } else { y - rad }
    let y1 = if y + rad >= h { h - 1 } else { y + rad }
    for x in 0..<w {
      let x0 = if x - rad < 0 { 0 } else { x - rad }
      let x1 = if x + rad >= w { w - 1 } else { x + rad }
      let mut sum = 0.0
      let mut sum2 = 0.0
      let mut cnt = 0.0
      for yy in y0..<=y1 {
        for xx in x0..<=x1 {
          let v = gray.at(yy, xx, c=0)
          sum = sum + v
          sum2 = sum2 + v * v
          cnt = cnt + 1.0
        }
      }
      let mean = sum / cnt
      let variance = sum2 / cnt - mean * mean
      let std = if variance > 0.0 { variance.sqrt() } else { 0.0 }
      let th = mean * (1.0 + k * (std / r - 1.0))
      out.set(y, x, if gray.at(y, x, c=0) > th { 255.0 } else { 0.0 })
    }
  }
  out
}

///|
/// Applies Niblack adaptive local thresholding: `T(x, y) = mean + k * std`.
pub fn niblack_threshold(
  gray : @core.Mat,
  radius~ : Int32 = 7,
  k~ : Double = -0.2,
) -> @core.Mat raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let rad = if radius < 1 { 1 } else { radius.to_int() }
  let out = @core.Mat::zeros(gray.rows, gray.cols, channels=1, depth=@core.U8)
  for y in 0..<h {
    let y0 = if y - rad < 0 { 0 } else { y - rad }
    let y1 = if y + rad >= h { h - 1 } else { y + rad }
    for x in 0..<w {
      let x0 = if x - rad < 0 { 0 } else { x - rad }
      let x1 = if x + rad >= w { w - 1 } else { x + rad }
      let mut sum = 0.0
      let mut sum2 = 0.0
      let mut cnt = 0.0
      for yy in y0..<=y1 {
        for xx in x0..<=x1 {
          let v = gray.at(yy, xx, c=0)
          sum = sum + v
          sum2 = sum2 + v * v
          cnt = cnt + 1.0
        }
      }
      let mean = sum / cnt
      let variance = sum2 / cnt - mean * mean
      let std = if variance > 0.0 { variance.sqrt() } else { 0.0 }
      let th = mean + k * std
      out.set(y, x, if gray.at(y, x, c=0) > th { 255.0 } else { 0.0 })
    }
  }
  out
}

///|
/// Thresholds a grayscale image returning `(chosen_threshold, binary_mask)`.
pub fn threshold(
  src : @core.Mat,
  thresh : Double,
  max_val~ : Double = 255.0,
  kind~ : ThreshKind = Binary,
  block_size~ : Int32 = 11,
  c_offset~ : Double = 2.0,
) -> (Double, @core.Mat) raise @core.Refused {
  let gray = if src.channels == 1 {
    src
  } else {
    @core.cvt_color(src, @core.Rgb, @core.Gray)
  }
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let dst = @core.Mat::zeros(gray.rows, gray.cols, channels=1, depth=@core.U8)
  match kind {
    Binary => {
      for y = 0; y < h; y = y + 1 {
        for x = 0; x < w; x = x + 1 {
          dst.set(y, x, if gray.at(y, x) > thresh { max_val } else { 0.0 })
        }
      }
      (thresh, dst)
    }
    BinaryInv => {
      for y = 0; y < h; y = y + 1 {
        for x = 0; x < w; x = x + 1 {
          dst.set(y, x, if gray.at(y, x) > thresh { 0.0 } else { max_val })
        }
      }
      (thresh, dst)
    }
    Otsu => {
      let hist = Array::make(256, 0.0)
      let total = (h * w).to_double()
      for y = 0; y < h; y = y + 1 {
        for x = 0; x < w; x = x + 1 {
          let b = clamp_i(gray.at(y, x).round().to_int(), 256)
          hist[b] = hist[b] + 1.0
        }
      }
      let mut sum_all = 0.0
      for t = 0; t < 256; t = t + 1 {
        sum_all = sum_all + t.to_double() * hist[t]
      }
      let mut sum_b = 0.0
      let mut w_b = 0.0
      let mut best_var = -1.0
      let mut best_t = 0
      for t = 0; t < 256; t = t + 1 {
        w_b = w_b + hist[t]
        if w_b == 0.0 {
          continue
        }
        let w_f = total - w_b
        if w_f == 0.0 {
          break
        }
        sum_b = sum_b + t.to_double() * hist[t]
        let m_b = sum_b / w_b
        let m_f = (sum_all - sum_b) / w_f
        let v = w_b * w_f * (m_b - m_f) * (m_b - m_f)
        if v > best_var {
          best_var = v
          best_t = t
        }
      }
      let bt = best_t.to_double()
      for y = 0; y < h; y = y + 1 {
        for x = 0; x < w; x = x + 1 {
          dst.set(y, x, if gray.at(y, x) > bt { max_val } else { 0.0 })
        }
      }
      (bt, dst)
    }
    AdaptiveMean => {
      let half = block_size.to_int() / 2
      for y = 0; y < h; y = y + 1 {
        for x = 0; x < w; x = x + 1 {
          let mut s = 0.0
          let mut cnt = 0
          for ky = -half; ky <= half; ky = ky + 1 {
            let sy = clamp_i(y + ky, h)
            for kx = -half; kx <= half; kx = kx + 1 {
              let sx = clamp_i(x + kx, w)
              s = s + gray.at(sy, sx)
              cnt = cnt + 1
            }
          }
          let mean = s / cnt.to_double()
          dst.set(
            y,
            x,
            if gray.at(y, x) > mean - c_offset {
              max_val
            } else {
              0.0
            },
          )
        }
      }
      (0.0, dst)
    }
  }
}

///|
/// Multi-level Otsu thresholding partitioning grayscale intensities into
/// `classes` (2, 3, or 4) regions maximizing between-class variance.
pub fn multi_otsu(
  src : @core.Mat,
  classes~ : Int32 = 3,
) -> (Array[Double], @core.Mat) raise @core.Refused {
  let gray = if src.channels == 1 {
    src
  } else {
    @core.cvt_color(src, @core.Rgb, @core.Gray)
  }
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let k = if classes < 2 {
    2
  } else if classes > 4 {
    4
  } else {
    classes.to_int()
  }
  if k == 2 {
    let (t, mask) = threshold(gray, 0.0, kind=Otsu)
    return ([t], mask)
  }
  let hist = Array::make(256, 0.0)
  let total = (h * w).to_double()
  for y in 0..<h {
    for x in 0..<w {
      let b = clamp_i(gray.at(y, x).round().to_int(), 256)
      hist[b] = hist[b] + 1.0
    }
  }
  let p = Array::make(256, 0.0)
  let mu = Array::make(256, 0.0)
  let mut p_acc = 0.0
  let mut m_acc = 0.0
  for i in 0..<256 {
    let pi = if total > 0.0 { hist[i] / total } else { 0.0 }
    p_acc = p_acc + pi
    m_acc = m_acc + i.to_double() * pi
    p[i] = p_acc
    mu[i] = m_acc
  }
  let mu_t = mu[255]
  let mut best_var = -1.0
  let mut bt1 = 85
  let mut bt2 = 170
  let mut bt3 = 212
  if k == 3 {
    for t1 in 0..<254 {
      let w0 = p[t1]
      if w0 <= 1.0e-12 {
        continue
      }
      let m0 = mu[t1] / w0
      for t2 in (t1 + 1)..<255 {
        let w1 = p[t2] - w0
        let w2 = 1.0 - p[t2]
        if w1 <= 1.0e-12 || w2 <= 1.0e-12 {
          continue
        }
        let m1 = (mu[t2] - mu[t1]) / w1
        let m2 = (mu_t - mu[t2]) / w2
        let v = w0 * (m0 - mu_t) * (m0 - mu_t) +
          w1 * (m1 - mu_t) * (m1 - mu_t) +
          w2 * (m2 - mu_t) * (m2 - mu_t)
        if v > best_var {
          best_var = v
          bt1 = t1
          bt2 = t2
        }
      }
    }
  } else {
    for t1 in 0..<253 {
      if t1 % 2 != 0 {
        continue
      }
      let w0 = p[t1]
      if w0 <= 1.0e-12 {
        continue
      }
      let m0 = mu[t1] / w0
      for t2 in (t1 + 1)..<254 {
        if t2 % 2 != 0 {
          continue
        }
        let w1 = p[t2] - w0
        if w1 <= 1.0e-12 {
          continue
        }
        let m1 = (mu[t2] - mu[t1]) / w1
        for t3 in (t2 + 1)..<255 {
          if t3 % 2 != 0 {
            continue
          }
          let w2 = p[t3] - p[t2]
          let w3 = 1.0 - p[t3]
          if w2 <= 1.0e-12 || w3 <= 1.0e-12 {
            continue
          }
          let m2 = (mu[t3] - mu[t2]) / w2
          let m3 = (mu_t - mu[t3]) / w3
          let v = w0 * (m0 - mu_t) * (m0 - mu_t) +
            w1 * (m1 - mu_t) * (m1 - mu_t) +
            w2 * (m2 - mu_t) * (m2 - mu_t) +
            w3 * (m3 - mu_t) * (m3 - mu_t)
          if v > best_var {
            best_var = v
            bt1 = t1
            bt2 = t2
            bt3 = t3
          }
        }
      }
    }
  }
  let ths : Array[Double] = if k == 3 {
    [bt1.to_double(), bt2.to_double()]
  } else {
    [bt1.to_double(), bt2.to_double(), bt3.to_double()]
  }
  let dst = @core.Mat::zeros(gray.rows, gray.cols, channels=1, depth=@core.U8)
  for y in 0..<h {
    for x in 0..<w {
      let v = gray.at(y, x)
      let mut cls = 0
      for t in ths {
        if v > t {
          cls = cls + 1
        }
      }
      dst.set(y, x, cls.to_double())
    }
  }
  (ths, dst)
}
