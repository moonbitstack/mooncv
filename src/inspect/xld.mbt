// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Subpixel 1D/2D profile edge & ridge peak localization (`edges_sub_pix`) using
// quadratic Taylor zero-crossing interpolation.

///|
/// Subpixel edge or ridge point with position `(x, y)` and gradient response.
#derive(Eq, @debug.Debug)
pub(all) struct SubpixPoint {
  x : Double
  y : Double
  response : Double
}

///|
/// Localizes a subpixel peak index in a 1D signal via three-point quadratic fit.
pub fn subpix_peak_1d(signal : ArrayView[Double], index : Int32) -> Double {
  let i = index.to_int()
  if i <= 0 || i >= signal.length() - 1 {
    return i.to_double()
  }
  let y0 = signal[i - 1]
  let y1 = signal[i]
  let y2 = signal[i + 1]
  let denom = y0 - 2.0 * y1 + y2
  if denom.abs() < 1.0e-12 {
    return i.to_double()
  }
  let shift = 0.5 * (y0 - y2) / denom
  let clamped = if shift < -0.5 {
    -0.5
  } else if shift > 0.5 {
    0.5
  } else {
    shift
  }
  i.to_double() + clamped
}

///|
/// Extracts horizontal subpixel edge locations along every row of `gray` where
/// the absolute finite-difference gradient exceeds `thresh` and forms a local max.
pub fn edges_sub_pix(
  gray : @core.Mat,
  thresh~ : Double = 20.0,
) -> Array[SubpixPoint] raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let out : Array[SubpixPoint] = []
  if w < 5 {
    return out
  }
  let grad = Array::make(w, 0.0)
  for y in 0..<h {
    for x in 1..<(w - 1) {
      grad[x] = (0.5 * (gray.at(y, x + 1) - gray.at(y, x - 1))).abs()
    }
    for x in 2..<(w - 2) {
      let g = grad[x]
      if g >= thresh && g >= grad[x - 1] && g > grad[x + 1] {
        let sx = subpix_peak_1d(grad[:], x)
        out.push({ x: sx, y: y.to_double(), response: g, })
      }
    }
  }
  out
}
