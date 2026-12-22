// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn cubic_weight(d : Double) -> Double {
  let a = -0.75
  let x = d.abs()
  if x <= 1.0 {
    ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
  } else if x < 2.0 {
    ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
  } else {
    0.0
  }
}

///|
fn lanczos_weight(x : Double) -> Double {
  let ax = x.abs()
  if ax < 1.0e-12 {
    1.0
  } else if ax < 4.0 {
    let px = @math.PI * ax
    4.0 * @math.sin(px) * @math.sin(px / 4.0) / (px * px)
  } else {
    0.0
  }
}

///|
fn sample_at(
  src : @core.Mat,
  sy : Double,
  sx : Double,
  c : Int32,
  interp : Interp,
) -> Double raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  match interp {
    Nearest => {
      let iy = clamp_i(sy.round().to_int(), h)
      let ix = clamp_i(sx.round().to_int(), w)
      src.at(iy, ix, c~)
    }
    Bilinear => {
      let y0f = sy.floor()
      let x0f = sx.floor()
      let y0 = y0f.to_int()
      let x0 = x0f.to_int()
      let wy = sy - y0f
      let wx = sx - x0f
      let cy0 = clamp_i(y0, h)
      let cy1 = clamp_i(y0 + 1, h)
      let cx0 = clamp_i(x0, w)
      let cx1 = clamp_i(x0 + 1, w)
      let v00 = src.at(cy0, cx0, c~)
      let v01 = src.at(cy0, cx1, c~)
      let v10 = src.at(cy1, cx0, c~)
      let v11 = src.at(cy1, cx1, c~)
      (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) +
      wy * ((1.0 - wx) * v10 + wx * v11)
    }
    Bicubic => {
      let y0 = sy.floor().to_int()
      let x0 = sx.floor().to_int()
      let mut acc = 0.0
      let mut wsum = 0.0
      for dy = -1; dy <= 2; dy = dy + 1 {
        let wy = cubic_weight(sy - (y0 + dy).to_double())
        let iy = clamp_i(y0 + dy, h)
        for dx = -1; dx <= 2; dx = dx + 1 {
          let wx = cubic_weight(sx - (x0 + dx).to_double())
          let wt = wy * wx
          acc = acc + wt * src.at(iy, clamp_i(x0 + dx, w), c~)
          wsum = wsum + wt
        }
      }
      if wsum.abs() < 1.0e-12 {
        0.0
      } else {
        acc / wsum
      }
    }
    Lanczos4 => {
      let y0 = sy.floor().to_int()
      let x0 = sx.floor().to_int()
      let mut acc = 0.0
      let mut wsum = 0.0
      for dy = -3; dy <= 4; dy = dy + 1 {
        let wy = lanczos_weight(sy - (y0 + dy).to_double())
        let iy = clamp_i(y0 + dy, h)
        for dx = -3; dx <= 4; dx = dx + 1 {
          let wx = lanczos_weight(sx - (x0 + dx).to_double())
          let wt = wy * wx
          acc = acc + wt * src.at(iy, clamp_i(x0 + dx, w), c~)
          wsum = wsum + wt
        }
      }
      if wsum.abs() < 1.0e-12 {
        0.0
      } else {
        acc / wsum
      }
    }
  }
}

///|
/// Resizes `src` to `(dst_h, dst_w)` using interpolation mode `interp`.
pub fn resize(
  src : @core.Mat,
  dst_h : Int32,
  dst_w : Int32,
  interp~ : Interp = Bilinear,
) -> @core.Mat raise @core.Refused {
  if dst_h <= 0 || dst_w <= 0 {
    raise @core.Shape("resize requires positive dst dimensions")
  }
  let dst = @core.Mat::zeros(
    dst_h,
    dst_w,
    channels=src.channels,
    depth=src.depth,
  )
  let scale_y = src.rows.to_double() / dst_h.to_double()
  let scale_x = src.cols.to_double() / dst_w.to_double()
  let ch = src.channels.to_int()
  for y = 0; y < dst_h.to_int(); y = y + 1 {
    let sy = if interp == Nearest {
      (y.to_double() + 0.5) * scale_y - 0.5
    } else {
      (y.to_double() + 0.5) * scale_y - 0.5
    }
    for x = 0; x < dst_w.to_int(); x = x + 1 {
      let sx = (x.to_double() + 0.5) * scale_x - 0.5
      for c = 0; c < ch; c = c + 1 {
        dst.set(y, x, sample_at(src, sy, sx, c, interp), c~)
      }
    }
  }
  dst
}

///|
/// Applies a 2x3 affine warp matrix into a `(dst_h, dst_w)` image.
pub fn warp_affine(
  src : @core.Mat,
  m23 : Array[Double],
  dst_h : Int32,
  dst_w : Int32,
  interp~ : Interp = Bilinear,
) -> @core.Mat raise @core.Refused {
  if m23.length() != 6 {
    raise @core.Shape("warp_affine expects 6-element 2x3 matrix")
  }
  // Invert 2x2 linear part
  let a = m23[0]
  let b = m23[1]
  let tx = m23[2]
  let c = m23[3]
  let d = m23[4]
  let ty = m23[5]
  let det = a * d - b * c
  if det.abs() < 1.0e-12 {
    raise @core.Singular("singular affine matrix")
  }
  let ia = d / det
  let ib = -b / det
  let ic = -c / det
  let id = a / det
  let dst = @core.Mat::zeros(
    dst_h,
    dst_w,
    channels=src.channels,
    depth=src.depth,
  )
  let ch = src.channels.to_int()
  for y = 0; y < dst_h.to_int(); y = y + 1 {
    for x = 0; x < dst_w.to_int(); x = x + 1 {
      let dx = x.to_double() - tx
      let dy = y.to_double() - ty
      let sx = ia * dx + ib * dy
      let sy = ic * dx + id * dy
      if sx >= -0.5 &&
        sx <= src.cols.to_double() - 0.5 &&
        sy >= -0.5 &&
        sy <= src.rows.to_double() - 0.5 {
        for k = 0; k < ch; k = k + 1 {
          dst.set(y, x, sample_at(src, sy, sx, k, interp), c=k)
        }
      }
    }
  }
  dst
}

///|
fn invert_3x3(h : Array[Double]) -> Array[Double] raise @core.Refused {
  let a = h[0]
  let b = h[1]
  let c = h[2]
  let d = h[3]
  let e = h[4]
  let f = h[5]
  let g = h[6]
  let hv = h[7]
  let i = h[8]
  let c00 = e * i - f * hv
  let c01 = -(d * i - f * g)
  let c02 = d * hv - e * g
  let c10 = -(b * i - c * hv)
  let c11 = a * i - c * g
  let c12 = -(a * hv - b * g)
  let c20 = b * f - c * e
  let c21 = -(a * f - c * d)
  let c22 = a * e - b * d
  let det = a * c00 + b * c01 + c * c02
  if det.abs() < 1.0e-12 {
    raise @core.Singular("singular homography")
  }
  [
    c00 / det,
    c10 / det,
    c20 / det,
    c01 / det,
    c11 / det,
    c21 / det,
    c02 / det,
    c12 / det,
    c22 / det,
  ]
}

///|
/// Applies a 3x3 perspective homography warp into a `(dst_h, dst_w)` image.
pub fn warp_perspective(
  src : @core.Mat,
  h33 : Array[Double],
  dst_h : Int32,
  dst_w : Int32,
  interp~ : Interp = Bilinear,
) -> @core.Mat raise @core.Refused {
  if h33.length() != 9 {
    raise @core.Shape("warp_perspective expects 9-element 3x3 matrix")
  }
  let inv = invert_3x3(h33)
  let dst = @core.Mat::zeros(
    dst_h,
    dst_w,
    channels=src.channels,
    depth=src.depth,
  )
  let ch = src.channels.to_int()
  for y = 0; y < dst_h.to_int(); y = y + 1 {
    for x = 0; x < dst_w.to_int(); x = x + 1 {
      let fx = x.to_double()
      let fy = y.to_double()
      let denom = inv[6] * fx + inv[7] * fy + inv[8]
      if denom.abs() > 1.0e-12 {
        let sx = (inv[0] * fx + inv[1] * fy + inv[2]) / denom
        let sy = (inv[3] * fx + inv[4] * fy + inv[5]) / denom
        if sx >= 0.0 &&
          sx <= (src.cols - 1).to_double() &&
          sy >= 0.0 &&
          sy <= (src.rows - 1).to_double() {
          for k = 0; k < ch; k = k + 1 {
            dst.set(y, x, sample_at(src, sy, sx, k, interp), c=k)
          }
        }
      }
    }
  }
  dst
}

///|
/// Remaps pixels from `src` according to coordinate maps `map_x`, `map_y`.
pub fn remap(
  src : @core.Mat,
  map_x : @core.Mat,
  map_y : @core.Mat,
  interp~ : Interp = Bilinear,
) -> @core.Mat raise @core.Refused {
  if map_x.rows != map_y.rows || map_x.cols != map_y.cols {
    raise @core.Shape("map_x and map_y shape mismatch")
  }
  let h = map_x.rows
  let w = map_x.cols
  let dst = @core.Mat::zeros(h, w, channels=src.channels, depth=src.depth)
  let ch = src.channels.to_int()
  for y = 0; y < h.to_int(); y = y + 1 {
    for x = 0; x < w.to_int(); x = x + 1 {
      let sx = map_x.at(y, x)
      let sy = map_y.at(y, x)
      if sx >= 0.0 &&
        sx <= (src.cols - 1).to_double() &&
        sy >= 0.0 &&
        sy <= (src.rows - 1).to_double() {
        for k = 0; k < ch; k = k + 1 {
          dst.set(y, x, sample_at(src, sy, sx, k, interp), c=k)
        }
      }
    }
  }
  dst
}

///|
/// Order 4 quad corners as `[top_left, top_right, bottom_right, bottom_left]`.
pub fn order_quad_points(
  pts : Array[Point2f],
) -> Array[Point2f] raise @core.Refused {
  if pts.length() != 4 {
    raise @core.Shape("order_quad_points requires 4 points")
  }
  let mut tl = pts[0]
  let mut br = pts[0]
  let mut tr = pts[0]
  let mut bl = pts[0]
  let mut min_sum = pts[0].x + pts[0].y
  let mut max_sum = min_sum
  let mut min_diff = pts[0].y - pts[0].x
  let mut max_diff = min_diff
  for p in pts {
    let s = p.x + p.y
    let d = p.y - p.x
    if s < min_sum {
      min_sum = s
      tl = p
    }
    if s > max_sum {
      max_sum = s
      br = p
    }
    if d < min_diff {
      min_diff = d
      tr = p
    }
    if d > max_diff {
      max_diff = d
      bl = p
    }
  }
  [tl, tr, br, bl]
}

///|
/// Perspective-rectify a quadrilateral region into an `(out_h, out_w)` document image.
pub fn rectify_document(
  src : @core.Mat,
  quad : Array[Point2f],
  out_h : Int32,
  out_w : Int32,
) -> @core.Mat raise @core.Refused {
  let ordered = order_quad_points(quad)
  let dst_pts : Array[Point2f] = [
    { x: 0.0, y: 0.0, },
    { x: (out_w - 1).to_double(), y: 0.0, },
    { x: (out_w - 1).to_double(), y: (out_h - 1).to_double(), },
    { x: 0.0, y: (out_h - 1).to_double(), },
  ]
  // Solve 8x8 homography mapping src -> dst
  let a_vals : Array[Double] = []
  let b_vals : Array[Double] = []
  for i = 0; i < 4; i = i + 1 {
    let sx = ordered[i].x
    let sy = ordered[i].y
    let dx = dst_pts[i].x
    let dy = dst_pts[i].y
    a_vals.push(sx)
    a_vals.push(sy)
    a_vals.push(1.0)
    a_vals.push(0.0)
    a_vals.push(0.0)
    a_vals.push(0.0)
    a_vals.push(-dx * sx)
    a_vals.push(-dx * sy)
    b_vals.push(dx)
    a_vals.push(0.0)
    a_vals.push(0.0)
    a_vals.push(0.0)
    a_vals.push(sx)
    a_vals.push(sy)
    a_vals.push(1.0)
    a_vals.push(-dy * sx)
    a_vals.push(-dy * sy)
    b_vals.push(dy)
  }
  let a_mat = @moonvec.from_doubles(a_vals, [8, 8]) catch {
    _ => raise @core.Runtime("moonvec::from_doubles failed")
  }
  let b_vec = @moonvec.from_doubles(b_vals, [8]) catch {
    _ => raise @core.Runtime("moonvec::from_doubles failed")
  }
  let h_sol = @linalg.solve(a_mat, b_vec) catch {
    _ => raise @core.Singular("rectify_document homography solve failed")
  }
  let hv = h_sol.to_doubles() catch {
    _ => raise @core.Runtime("to_doubles failed")
  }
  let h33 = [hv[0], hv[1], hv[2], hv[3], hv[4], hv[5], hv[6], hv[7], 1.0]
  warp_perspective(src, h33, out_h, out_w)
}
