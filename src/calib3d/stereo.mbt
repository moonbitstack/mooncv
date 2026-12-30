// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Dense stereo disparity matching: Block Matching (`stereo_disparity_bm`),
// 4-path Semi-Global Block Matching (`stereo_sgbm`), speckle filtering, and
// edge-preserving WLS disparity smoothing.

///|
/// Block-matching stereo disparity map (SAD).
pub fn stereo_disparity_bm(
  left : @core.Mat,
  right : @core.Mat,
  num_disparities~ : Int32 = 16,
  block_size~ : Int32 = 5,
) -> @core.Mat raise @core.Refused {
  if left.rows != right.rows || left.cols != right.cols {
    raise @core.Shape("left and right images must match")
  }
  let h = left.rows.to_int()
  let w = left.cols.to_int()
  let half = block_size.to_int() / 2
  let disp = @core.Mat::zeros(left.rows, left.cols, channels=1, depth=@core.F64)
  for y = half; y < h - half; y = y + 1 {
    for x = half + num_disparities.to_int(); x < w - half; x = x + 1 {
      let mut best_d = 0
      let mut best_sad = 1.0e18
      for d = 0; d < num_disparities.to_int(); d = d + 1 {
        let mut sad = 0.0
        for ky = -half; ky <= half; ky = ky + 1 {
          for kx = -half; kx <= half; kx = kx + 1 {
            let lv = left.at(y + ky, x + kx)
            let rv = right.at(y + ky, x + kx - d)
            sad = sad + (lv - rv).abs()
          }
        }
        if sad < best_sad {
          best_sad = sad
          best_d = d
        }
      }
      disp.set(y, x, best_d.to_double())
    }
  }
  disp
}

///|
/// 4-path Semi-Global Block Matching (SGBM) minimizing unary SAD plus smooth
/// disparity jump penalties `p1` (step `+/-1`) and `p2` (larger jumps).
pub fn stereo_sgbm(
  left : @core.Mat,
  right : @core.Mat,
  num_disparities~ : Int32 = 16,
  p1~ : Double = 8.0,
  p2~ : Double = 32.0,
) -> @core.Mat raise @core.Refused {
  if left.rows != right.rows || left.cols != right.cols {
    raise @core.Shape("stereo_sgbm requires matching left/right dimensions")
  }
  let h = left.rows.to_int()
  let w = left.cols.to_int()
  let nd = num_disparities.to_int()
  let cost = Array::make(h * w * nd, 0.0)
  let agg = Array::make(h * w * nd, 0.0)
  for y in 0..<h {
    for x in 0..<w {
      let lv = left.at(y, x)
      for d in 0..<nd {
        let rx = x - d
        let c = if rx >= 0 { (lv - right.at(y, rx)).abs() } else { 255.0 }
        cost[(y * w + x) * nd + d] = c
      }
    }
  }
  let dirs = [(0, 1), (0, -1), (1, 0), (-1, 0)]
  for dir in dirs {
    let dy = dir.0
    let dx = dir.1
    let buf = Array::make(h * w * nd, 0.0)
    let y_start = if dy >= 0 { 0 } else { h - 1 }
    let y_end = if dy >= 0 { h } else { -1 }
    let y_step = if dy >= 0 { 1 } else { -1 }
    let x_start = if dx >= 0 { 0 } else { w - 1 }
    let x_end = if dx >= 0 { w } else { -1 }
    let x_step = if dx >= 0 { 1 } else { -1 }
    let mut y = y_start
    while y != y_end {
      let mut x = x_start
      while x != x_end {
        let py = y - dy
        let px = x - dx
        let base = (y * w + x) * nd
        if py < 0 || py >= h || px < 0 || px >= w {
          for d in 0..<nd {
            buf[base + d] = cost[base + d]
            agg[base + d] = agg[base + d] + cost[base + d]
          }
        } else {
          let pbase = (py * w + px) * nd
          let mut min_prev = buf[pbase]
          for d in 1..<nd {
            if buf[pbase + d] < min_prev {
              min_prev = buf[pbase + d]
            }
          }
          for d in 0..<nd {
            let mut best = buf[pbase + d]
            if d > 0 && buf[pbase + d - 1] + p1 < best {
              best = buf[pbase + d - 1] + p1
            }
            if d + 1 < nd && buf[pbase + d + 1] + p1 < best {
              best = buf[pbase + d + 1] + p1
            }
            if min_prev + p2 < best {
              best = min_prev + p2
            }
            let val = cost[base + d] + best - min_prev
            buf[base + d] = val
            agg[base + d] = agg[base + d] + val
          }
        }
        x = x + x_step
      }
      y = y + y_step
    }
  }
  let disp = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let base = (y * w + x) * nd
      let mut best_d = 0
      let mut best_c = agg[base]
      for d in 1..<nd {
        if agg[base + d] < best_c {
          best_c = agg[base + d]
          best_d = d
        }
      }
      disp.set(y, x, best_d.to_double())
    }
  }
  disp
}

///|
/// Removes isolated disparity speckles smaller than `min_neighbors` agreeing
/// within `max_diff` inside a 3x3 window.
pub fn filter_speckles(
  disp : @core.Mat,
  max_diff~ : Double = 1.5,
  min_neighbors~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  let h = disp.rows.to_int()
  let w = disp.cols.to_int()
  let out = disp.clone()
  for y in 1..<(h - 1) {
    for x in 1..<(w - 1) {
      let v = disp.at(y, x)
      let mut agree = 0
      for dy = -1; dy <= 1; dy = dy + 1 {
        for dx = -1; dx <= 1; dx = dx + 1 {
          if dy == 0 && dx == 0 {
            continue
          }
          if (disp.at(y + dy, x + dx) - v).abs() <= max_diff {
            agree = agree + 1
          }
        }
      }
      if agree < min_neighbors.to_int() {
        out.set(y, x, 0.0)
      }
    }
  }
  out
}

///|
/// Edge-preserving joint-bilateral disparity refinement approximating WLS smoothing.
pub fn wls_filter_disparity(
  disp : @core.Mat,
  guide : @core.Mat,
  radius~ : Int32 = 2,
  sigma_color~ : Double = 20.0,
) -> @core.Mat raise @core.Refused {
  if disp.rows != guide.rows || disp.cols != guide.cols {
    raise @core.Shape("wls_filter_disparity requires matching dimensions")
  }
  let h = disp.rows.to_int()
  let w = disp.cols.to_int()
  let r = if radius > 0 { radius.to_int() } else { 1 }
  let inv_c = 1.0 / (2.0 * sigma_color * sigma_color)
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let g0 = guide.at(y, x)
      let mut num = 0.0
      let mut den = 0.0
      for dy = -r; dy <= r; dy = dy + 1 {
        let yy = y + dy
        if yy < 0 || yy >= h {
          continue
        }
        for dx = -r; dx <= r; dx = dx + 1 {
          let xx = x + dx
          if xx < 0 || xx >= w {
            continue
          }
          let dg = guide.at(yy, xx) - g0
          let wt = @math.exp(-(dg * dg) * inv_c)
          num = num + wt * disp.at(yy, xx)
          den = den + wt
        }
      }
      out.set(y, x, if den > 0.0 { num / den } else { disp.at(y, x) })
    }
  }
  out
}

///|
/// Validates left-to-right disparity consistency, setting occluded/inconsistent
/// pixels to `-1.0`.
pub fn validate_disp(
  disp_l : @core.Mat,
  disp_r : @core.Mat,
  max_diff~ : Double = 1.0,
) -> @core.Mat raise @core.Refused {
  if disp_l.rows != disp_r.rows || disp_l.cols != disp_r.cols {
    raise @core.Shape("validate_disp requires matching dimensions")
  }
  let h = disp_l.rows.to_int()
  let w = disp_l.cols.to_int()
  let out = disp_l.clone()
  for y in 0..<h {
    for x in 0..<w {
      let dl = disp_l.at(y, x)
      let rx = (x.to_double() - dl).round().to_int()
      if rx < 0 || rx >= w {
        out.set(y, x, -1.0)
      } else {
        let dr = disp_r.at(y, rx)
        if (dl - dr).abs() > max_diff {
          out.set(y, x, -1.0)
        }
      }
    }
  }
  out
}

///|
/// Reprojects a dense disparity map into 3D camera coordinates `(X, Y, Z)` stored
/// in a 3-channel `F64` `Mat` given pinhole intrinsics and stereo `baseline`.
pub fn reproject_3d(
  disp : @core.Mat,
  cam : CameraIntrinsics,
  baseline : Double,
) -> @core.Mat raise @core.Refused {
  let h = disp.rows.to_int()
  let w = disp.cols.to_int()
  let out = @core.Mat::zeros(h, w, channels=3, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let d = disp.at(y, x)
      if d > 1.0e-6 {
        let z = cam.fx * baseline / d
        let px = (x.to_double() - cam.cx) * z / cam.fx
        let py = (y.to_double() - cam.cy) * z / cam.fy
        out.set(y, x, px, c=0)
        out.set(y, x, py, c=1)
        out.set(y, x, z, c=2)
      }
    }
  }
  out
}
