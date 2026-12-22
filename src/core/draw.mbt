// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Raster drawing primitives (line, rectangle, circle) and image montage grid.

///|
fn put_pixel(
  dst : Mat,
  y : Int32,
  x : Int32,
  color : ArrayView[Double],
) -> Unit raise Refused {
  if y >= 0 && y < dst.rows && x >= 0 && x < dst.cols {
    let ch = dst.channels.to_int()
    for c in 0..<ch {
      if c < color.length() {
        dst.set(y, x, color[c], c~)
      }
    }
  }
}

///|
/// Draws a Bresenham line from `(x0, y0)` to `(x1, y1)` onto `dst` in place.
pub fn draw_line(
  dst : Mat,
  x0 : Int32,
  y0 : Int32,
  x1 : Int32,
  y1 : Int32,
  color : ArrayView[Double],
) -> Unit raise Refused {
  let dx = (x1 - x0).abs()
  let dy = -(y1 - y0).abs()
  let sx = if x0 < x1 { 1 } else { -1 }
  let sy = if y0 < y1 { 1 } else { -1 }
  let mut err = dx + dy
  let mut x = x0
  let mut y = y0
  for _step in 0..<(dst.rows + dst.cols + 8) {
    put_pixel(dst, y, x, color)
    if x == x1 && y == y1 {
      break
    }
    let e2 = 2 * err
    if e2 >= dy {
      err = err + dy
      x = x + sx
    }
    if e2 <= dx {
      err = err + dx
      y = y + sy
    }
  }
}

///|
/// Draws an axis-aligned rectangle outline `(x, y, w, h)` onto `dst` in place.
pub fn draw_rect(
  dst : Mat,
  x : Int32,
  y : Int32,
  w : Int32,
  h : Int32,
  color : ArrayView[Double],
) -> Unit raise Refused {
  let x1 = x + w - 1
  let y1 = y + h - 1
  draw_line(dst, x, y, x1, y, color)
  draw_line(dst, x1, y, x1, y1, color)
  draw_line(dst, x1, y1, x, y1, color)
  draw_line(dst, x, y1, x, y, color)
}

///|
/// Draws a circle outline (or filled disk when `fill=true`) centered at `(cx, cy)`.
pub fn draw_circle(
  dst : Mat,
  cx : Int32,
  cy : Int32,
  radius : Int32,
  color : ArrayView[Double],
  fill~ : Bool = false,
) -> Unit raise Refused {
  let r2 = radius * radius
  for dy in -radius..<=radius {
    for dx in -radius..<=radius {
      let d2 = dx * dx + dy * dy
      if fill {
        if d2 <= r2 {
          put_pixel(dst, cy + dy, cx + dx, color)
        }
      } else if (d2 - r2).abs() <= radius {
        put_pixel(dst, cy + dy, cx + dx, color)
      }
    }
  }
}

///|
/// Arranges equal-sized images into a `grid_rows x grid_cols` contact sheet.
pub fn montage(
  images : ArrayView[Mat],
  grid_rows : Int32,
  grid_cols : Int32,
) -> Mat raise Refused {
  if images.is_empty() || grid_rows <= 0 || grid_cols <= 0 {
    raise Shape("montage requires non-empty images and positive grid dims")
  }
  let th = images[0].rows
  let tw = images[0].cols
  let ch = images[0].channels
  let out = Mat::zeros(
    th * grid_rows,
    tw * grid_cols,
    channels=ch,
    depth=images[0].depth,
  )
  for idx in 0..<images.length() {
    let gr = idx / grid_cols
    let gc = idx % grid_cols
    if gr >= grid_rows {
      break
    }
    let img = images[idx]
    for y in 0..<th.to_int() {
      for x in 0..<tw.to_int() {
        for c in 0..<ch.to_int() {
          out.set(gr * th + y, gc * tw + x, img.at(y, x, c~), c~)
        }
      }
    }
  }
  out
}
