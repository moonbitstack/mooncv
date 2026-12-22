// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Spherical and cylindrical panorama coordinate warpers.

///|
/// Maps image coordinates `(x, y)` onto a unit-radius cylindrical panorama
/// projection centered at `(cx, cy)` with focal length `f`.
pub fn warp_cylindrical(
  x : Double,
  y : Double,
  cx : Double,
  cy : Double,
  f : Double,
) -> (Double, Double) {
  let dx = x - cx
  let dy = y - cy
  let theta = @math.atan2(dx, f)
  let h = dy / (dx * dx + f * f).sqrt()
  (f * theta + cx, f * h + cy)
}

///|
/// Maps image coordinates `(x, y)` onto a spherical equirectangular projection
/// centered at `(cx, cy)` with focal length `f`.
pub fn warp_spherical(
  x : Double,
  y : Double,
  cx : Double,
  cy : Double,
  f : Double,
) -> (Double, Double) {
  let dx = x - cx
  let dy = y - cy
  let theta = @math.atan2(dx, f)
  let phi = @math.atan2(dy, (dx * dx + f * f).sqrt())
  (f * theta + cx, f * phi + cy)
}
