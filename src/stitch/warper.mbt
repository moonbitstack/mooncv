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

///|
/// Ten supported panorama surface projection warpers.
#derive(Eq, @debug.Debug)
pub(all) enum WarperKind {
  Plane
  Cylindrical
  Spherical
  Fisheye
  Stereographic
  Mercator
  TransverseMercator
  CompressedRectilinear
  Panini
  Cubic
}

///|
/// Projects `(x, y)` using any of the ten `WarperKind` surfaces centered at
/// `(cx, cy)` with focal length `f`.
pub fn warp_point(
  kind : WarperKind,
  x : Double,
  y : Double,
  cx : Double,
  cy : Double,
  f : Double,
) -> (Double, Double) {
  let dx = x - cx
  let dy = y - cy
  let r2 = dx * dx + dy * dy
  let n = (r2 + f * f).sqrt()
  match kind {
    Plane => (x, y)
    Cylindrical => warp_cylindrical(x, y, cx, cy, f)
    Spherical => warp_spherical(x, y, cx, cy, f)
    Fisheye => {
      let r = r2.sqrt()
      if r < 1.0e-12 {
        (cx, cy)
      } else {
        let th = @math.atan2(r, f)
        (cx + f * th * dx / r, cy + f * th * dy / r)
      }
    }
    Stereographic => {
      let denom = n + f
      if denom < 1.0e-12 {
        (cx, cy)
      } else {
        (cx + 2.0 * f * dx / denom, cy + 2.0 * f * dy / denom)
      }
    }
    Mercator => {
      let theta = @math.atan2(dx, f)
      let sin_phi = dy / n
      let s_clamped = if sin_phi > 0.999 {
        0.999
      } else if sin_phi < -0.999 {
        -0.999
      } else {
        sin_phi
      }
      (
        cx + f * theta,
        cy + 0.5 * f * @math.ln((1.0 + s_clamped) / (1.0 - s_clamped)),
      )
    }
    TransverseMercator => {
      let phi = @math.atan2(dy, f)
      let sin_th = dx / n
      let s_clamped = if sin_th > 0.999 {
        0.999
      } else if sin_th < -0.999 {
        -0.999
      } else {
        sin_th
      }
      (
        cx + 0.5 * f * @math.ln((1.0 + s_clamped) / (1.0 - s_clamped)),
        cy + f * phi,
      )
    }
    CompressedRectilinear => {
      let a = 1.5
      let d = (dx * dx + f * f).sqrt()
      (cx + f * dx / (d + f / a), cy + f * dy / (d + f / a))
    }
    Panini => {
      let d_param = 1.0
      let denom = n + d_param * f
      if denom < 1.0e-12 {
        (cx, cy)
      } else {
        (
          cx + (d_param + 1.0) * f * dx / denom,
          cy + (d_param + 1.0) * f * dy / denom,
        )
      }
    }
    Cubic => {
      let ax = dx.abs()
      let ay = dy.abs()
      let max_c = if ax >= ay && ax >= f {
        ax
      } else if ay >= f {
        ay
      } else {
        f
      }
      (cx + f * dx / max_c, cy + f * dy / max_c)
    }
  }
}

///|
/// Warps a full `Mat` onto a `WarperKind` surface centered at image midpoint
/// with focal length `f` using inverse bilinear mapping for cylindrical and
/// spherical surfaces (and forward mapping fallback otherwise).
pub fn warp_image(
  src : @core.Mat,
  kind : WarperKind,
  f : Double,
) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let cx = w.to_double() * 0.5
  let cy = h.to_double() * 0.5
  let dst = @core.Mat::zeros(
    src.rows,
    src.cols,
    channels=src.channels,
    depth=src.depth,
  )
  let inv_f = if f > 1.0e-6 { 1.0 / f } else { 1.0 }
  match kind {
    Plane => {
      for y in 0..<h {
        for x in 0..<w {
          for c in 0..<ch {
            dst.set(y, x, src.at(y, x, c~), c~)
          }
        }
      }
      dst
    }
    Cylindrical => {
      for y in 0..<h {
        for x in 0..<w {
          let theta = (x.to_double() - cx) * inv_f
          let hy = (y.to_double() - cy) * inv_f
          let cos_t = @math.cos(theta)
          if cos_t <= 1.0e-6 {
            continue
          }
          let sx = f * @math.sin(theta) / cos_t + cx
          let sy = f * hy / cos_t + cy
          let ix = sx.floor().to_int()
          let iy = sy.floor().to_int()
          if ix >= 0 && ix < w - 1 && iy >= 0 && iy < h - 1 {
            let fx = sx - ix.to_double()
            let fy = sy - iy.to_double()
            for c in 0..<ch {
              let v = (1.0 - fx) * (1.0 - fy) * src.at(iy, ix, c~) +
                fx * (1.0 - fy) * src.at(iy, ix + 1, c~) +
                (1.0 - fx) * fy * src.at(iy + 1, ix, c~) +
                fx * fy * src.at(iy + 1, ix + 1, c~)
              dst.set(y, x, v, c~)
            }
          }
        }
      }
      dst
    }
    Spherical => {
      for y in 0..<h {
        for x in 0..<w {
          let theta = (x.to_double() - cx) * inv_f
          let phi = (y.to_double() - cy) * inv_f
          let cos_p = @math.cos(phi)
          let cos_t = @math.cos(theta)
          let z = cos_p * cos_t
          if z <= 1.0e-6 {
            continue
          }
          let sx = f * (cos_p * @math.sin(theta)) / z + cx
          let sy = f * @math.sin(phi) / z + cy
          let ix = sx.floor().to_int()
          let iy = sy.floor().to_int()
          if ix >= 0 && ix < w - 1 && iy >= 0 && iy < h - 1 {
            let fx = sx - ix.to_double()
            let fy = sy - iy.to_double()
            for c in 0..<ch {
              let v = (1.0 - fx) * (1.0 - fy) * src.at(iy, ix, c~) +
                fx * (1.0 - fy) * src.at(iy, ix + 1, c~) +
                (1.0 - fx) * fy * src.at(iy + 1, ix, c~) +
                fx * fy * src.at(iy + 1, ix + 1, c~)
              dst.set(y, x, v, c~)
            }
          }
        }
      }
      dst
    }
    _ => {
      for y in 0..<h {
        for x in 0..<w {
          let (dx, dy) = warp_point(
            kind,
            x.to_double(),
            y.to_double(),
            cx,
            cy,
            f,
          )
          let ix = dx.round().to_int()
          let iy = dy.round().to_int()
          if ix >= 0 && ix < w && iy >= 0 && iy < h {
            for c in 0..<ch {
              dst.set(iy, ix, src.at(y, x, c~), c~)
            }
          }
        }
      }
      dst
    }
  }
}

///|
/// Convenience wrapper projecting a `Mat` onto a `WarperKind` surface with
/// focal length `f`.
pub fn warper_warp(
  src : @core.Mat,
  kind : WarperKind,
  f : Double,
) -> @core.Mat raise @core.Refused {
  warp_image(src, kind, f)
}
