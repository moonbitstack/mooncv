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
