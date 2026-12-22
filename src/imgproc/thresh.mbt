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
