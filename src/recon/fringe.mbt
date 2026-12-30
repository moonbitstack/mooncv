// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Structured-light 1D phase unwrapping (removing 2*pi wraps) and 3-light
// Woodham photometric stereo surface normal estimation.

///|
/// Unwraps a 1D wrapped phase sequence (radians in `[-pi, pi]`) by removing
/// step discontinuities larger than `pi`.
pub fn unwrap_phase_1d(wrapped : ArrayView[Double]) -> Array[Double] {
  let n = wrapped.length()
  if n == 0 {
    return []
  }
  let pi = 3.141592653589793
  let two_pi = 6.283185307179586
  let out = Array::make(n, wrapped[0])
  let mut offset = 0.0
  for i in 1..<n {
    let diff = wrapped[i] - wrapped[i - 1]
    if diff > pi {
      offset = offset - two_pi
    } else if diff < -pi {
      offset = offset + two_pi
    }
    out[i] = wrapped[i] + offset
  }
  out
}

///|
/// Estimates unit surface normal `(nx, ny, nz)` and albedo from 3 intensity
/// observations under orthogonal unit light directions `L = I_3` (Woodham).
pub fn photometric_normal(
  i_x : Double,
  i_y : Double,
  i_z : Double,
) -> (Point3d, Double) {
  let albedo = (i_x * i_x + i_y * i_y + i_z * i_z).sqrt()
  if albedo < 1.0e-12 {
    (Point3d::new(0.0, 0.0, 1.0), 0.0)
  } else {
    let inv = 1.0 / albedo
    (Point3d::new(i_x * inv, i_y * inv, i_z * inv), albedo)
  }
}

///|
/// Unwraps a 2D wrapped phase map (`[-pi, pi]`) using separable row-then-column
/// discontinuity removal so neighboring samples differ by at most `pi`.
pub fn unwrap_phase_2d(wrapped : @core.Mat) -> @core.Mat raise @core.Refused {
  let h = wrapped.rows.to_int()
  let w = wrapped.cols.to_int()
  let out = @core.Mat::zeros(
    wrapped.rows,
    wrapped.cols,
    channels=1,
    depth=@core.F64,
  )
  for y in 0..<h {
    let row = Array::makei(w, x => wrapped.at(y, x, c=0))
    let uw = unwrap_phase_1d(row[:])
    for x in 0..<w {
      out.set(y, x, uw[x], c=0)
    }
  }
  for x in 0..<w {
    let col = Array::makei(h, y => out.at(y, x, c=0))
    let uw = unwrap_phase_1d(col[:])
    for y in 0..<h {
      out.set(y, x, uw[y], c=0)
    }
  }
  out
}
