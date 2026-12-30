// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Full-reference and no-reference image quality assessment (MSE, PSNR, SSIM,
// Laplacian focus variance) and Retinex/color utilities.

///|
/// Computes mean squared error between two same-shaped images.
pub fn mse(a : @core.Mat, b : @core.Mat) -> Double raise @core.Refused {
  if a.rows != b.rows || a.cols != b.cols || a.channels != b.channels {
    raise @core.Shape("mse requires matching image shapes")
  }
  let ad = a.to_doubles()
  let bd = b.to_doubles()
  if ad.is_empty() {
    return 0.0
  }
  let mut sum = 0.0
  for i in 0..<ad.length() {
    let d = ad[i] - bd[i]
    sum = sum + d * d
  }
  sum / ad.length().to_double()
}

///|
/// Computes Peak Signal-to-Noise Ratio (dB) with dynamic range `peak` (default 255.0).
pub fn psnr(
  a : @core.Mat,
  b : @core.Mat,
  peak~ : Double = 255.0,
) -> Double raise @core.Refused {
  let err = mse(a, b)
  if err <= 1.0e-12 {
    return 100.0
  }
  20.0 * @math.log10(peak) - 10.0 * @math.log10(err)
}

///|
/// Computes global Structural Similarity Index (`SSIM`) between two images.
pub fn ssim(
  a : @core.Mat,
  b : @core.Mat,
  peak~ : Double = 255.0,
) -> Double raise @core.Refused {
  if a.rows != b.rows || a.cols != b.cols || a.channels != b.channels {
    raise @core.Shape("ssim requires matching image shapes")
  }
  let ad = a.to_doubles()
  let bd = b.to_doubles()
  let n = ad.length().to_double()
  if n == 0.0 {
    return 1.0
  }
  let mut ma = 0.0
  let mut mb = 0.0
  for i in 0..<ad.length() {
    ma = ma + ad[i]
    mb = mb + bd[i]
  }
  ma = ma / n
  mb = mb / n
  let mut va = 0.0
  let mut vb = 0.0
  let mut cov = 0.0
  for i in 0..<ad.length() {
    let da = ad[i] - ma
    let db = bd[i] - mb
    va = va + da * da
    vb = vb + db * db
    cov = cov + da * db
  }
  va = va / n
  vb = vb / n
  cov = cov / n
  let c1 = 0.01 * peak * (0.01 * peak)
  let c2 = 0.03 * peak * (0.03 * peak)
  (2.0 * ma * mb + c1) *
  (2.0 * cov + c2) /
  ((ma * ma + mb * mb + c1) * (va + vb + c2))
}

///|
/// Computes variance of the discrete 3x3 Laplacian as a no-reference focus metric.
pub fn focus_score(gray : @core.Mat) -> Double raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  if h < 3 || w < 3 {
    return 0.0
  }
  let vals : Array[Double] = []
  let mut sum = 0.0
  for y in 1..<(h - 1) {
    for x in 1..<(w - 1) {
      let lap = gray.at(y - 1, x) +
        gray.at(y + 1, x) +
        gray.at(y, x - 1) +
        gray.at(y, x + 1) -
        4.0 * gray.at(y, x)
      vals.push(lap)
      sum = sum + lap
    }
  }
  let n = vals.length().to_double()
  let mean = sum / n
  let mut v = 0.0
  for val in vals {
    let d = val - mean
    v = v + d * d
  }
  v / n
}

///|
/// Gradient Magnitude Similarity Deviation (Xue et al., IEEE TIP 2014).
/// Lower values indicate higher perceptual similarity (0.0 for identical images).
pub fn gmsd(
  a : @core.Mat,
  b : @core.Mat,
  c~ : Double = 170.0,
) -> Double raise @core.Refused {
  if a.rows != b.rows || a.cols != b.cols {
    raise @core.Shape("gmsd requires matching image dimensions")
  }
  let h = a.rows.to_int()
  let w = a.cols.to_int()
  if h < 3 || w < 3 {
    return 0.0
  }
  let gms : Array[Double] = []
  let mut sum = 0.0
  for y in 1..<(h - 1) {
    for x in 1..<(w - 1) {
      let ax = (
          a.at(y - 1, x + 1) +
          a.at(y, x + 1) +
          a.at(y + 1, x + 1) -
          a.at(y - 1, x - 1) -
          a.at(y, x - 1) -
          a.at(y + 1, x - 1)
        ) /
        3.0
      let ay = (
          a.at(y + 1, x - 1) +
          a.at(y + 1, x) +
          a.at(y + 1, x + 1) -
          a.at(y - 1, x - 1) -
          a.at(y - 1, x) -
          a.at(y - 1, x + 1)
        ) /
        3.0
      let bx = (
          b.at(y - 1, x + 1) +
          b.at(y, x + 1) +
          b.at(y + 1, x + 1) -
          b.at(y - 1, x - 1) -
          b.at(y, x - 1) -
          b.at(y + 1, x - 1)
        ) /
        3.0
      let by = (
          b.at(y + 1, x - 1) +
          b.at(y + 1, x) +
          b.at(y + 1, x + 1) -
          b.at(y - 1, x - 1) -
          b.at(y - 1, x) -
          b.at(y - 1, x + 1)
        ) /
        3.0
      let ma = (ax * ax + ay * ay).sqrt()
      let mb = (bx * bx + by * by).sqrt()
      let g = (2.0 * ma * mb + c) / (ma * ma + mb * mb + c)
      gms.push(g)
      sum = sum + g
    }
  }
  let n = gms.length().to_double()
  let mean = sum / n
  let mut var_s = 0.0
  for g in gms {
    let d = g - mean
    var_s = var_s + d * d
  }
  (var_s / n).sqrt()
}

///|
fn downsample2(src : @core.Mat) -> @core.Mat raise @core.Refused {
  let oh = src.rows.to_int() / 2
  let ow = src.cols.to_int() / 2
  let ch = src.channels.to_int()
  let dst = @core.Mat::zeros(oh, ow, channels=ch, depth=@core.F64)
  for y in 0..<oh {
    for x in 0..<ow {
      for c in 0..<ch {
        let v = 0.25 *
          (
            src.at(y * 2, x * 2, c~) +
            src.at(y * 2, x * 2 + 1, c~) +
            src.at(y * 2 + 1, x * 2, c~) +
            src.at(y * 2 + 1, x * 2 + 1, c~)
          )
        dst.set(y, x, v, c~)
      }
    }
  }
  dst
}

///|
/// Multi-scale SSIM over `levels` dyadic downsampling scales.
pub fn ms_ssim(
  a : @core.Mat,
  b : @core.Mat,
  peak~ : Double = 255.0,
  levels~ : Int32 = 3,
) -> Double raise @core.Refused {
  let mut cur_a = a
  let mut cur_b = b
  let mut prod = 1.0
  let mut used = 0
  for _lv in 0..<levels.to_int() {
    if cur_a.rows < 2 || cur_a.cols < 2 {
      break
    }
    let s = ssim(cur_a, cur_b, peak~)
    prod = prod * (if s < 0.0 { 0.0 } else { s })
    used = used + 1
    if cur_a.rows >= 4 && cur_a.cols >= 4 {
      cur_a = downsample2(cur_a)
      cur_b = downsample2(cur_b)
    }
  }
  if used == 0 {
    return ssim(a, b, peak~)
  }
  @math.pow(prod, 1.0 / used.to_double())
}

///|
/// Splits grayscale input into Parvo (detail-enhanced) and Magno (high-pass
/// transient) bio-inspired retina channels.
pub fn retina_split(
  gray : @core.Mat,
  alpha~ : Double = 0.5,
) -> (@core.Mat, @core.Mat) raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let parvo = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  let magno = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let mut sum = 0.0
      let mut cnt = 0.0
      for dy in -1..<=1 {
        let ny = y + dy
        if ny < 0 || ny >= h {
          continue
        }
        for dx in -1..<=1 {
          let nx = x + dx
          if nx < 0 || nx >= w {
            continue
          }
          sum = sum + gray.at(ny, nx, c=0)
          cnt = cnt + 1.0
        }
      }
      let local_mean = sum / cnt
      let c = gray.at(y, x, c=0)
      let hp = c - local_mean
      parvo.set(y, x, c + alpha * hp)
      magno.set(y, x, hp.abs())
    }
  }
  (parvo, magno)
}
