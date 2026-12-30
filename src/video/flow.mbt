// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Sparse Lucas-Kanade optical flow, forward-backward consistency check, and
// motion history image (MHI) updates.

///|
/// Sparse Lucas-Kanade optical flow for tracked 2D points.
pub fn flow_lk(
  prev : @core.Mat,
  next : @core.Mat,
  pts : Array[@imgproc.Point2f],
  win_size~ : Int32 = 5,
) -> Array[(@imgproc.Point2f, Bool)] raise @core.Refused {
  if prev.rows != next.rows || prev.cols != next.cols {
    raise @core.Shape("prev and next frames must have identical dimensions")
  }
  let g0 = if prev.channels == 1 {
    prev
  } else {
    @core.cvt_color(prev, @core.Rgb, @core.Gray)
  }
  let g1 = if next.channels == 1 {
    next
  } else {
    @core.cvt_color(next, @core.Rgb, @core.Gray)
  }
  let ix = @imgproc.sobel(g0, 1, 0)
  let iy = @imgproc.sobel(g0, 0, 1)
  let half = win_size.to_int() / 2
  let h = g0.rows.to_int()
  let w = g0.cols.to_int()
  let out : Array[(@imgproc.Point2f, Bool)] = []
  for p in pts {
    let cx = p.x.round().to_int()
    let cy = p.y.round().to_int()
    if cx - half < 0 || cx + half >= w || cy - half < 0 || cy + half >= h {
      out.push((p, false))
      continue
    }
    let mut sxx = 0.0
    let mut syy = 0.0
    let mut sxy = 0.0
    let mut sxt = 0.0
    let mut syt = 0.0
    for dy = -half; dy <= half; dy = dy + 1 {
      for dx = -half; dx <= half; dx = dx + 1 {
        let vx = ix.at(cy + dy, cx + dx)
        let vy = iy.at(cy + dy, cx + dx)
        let vt = g1.at(cy + dy, cx + dx) - g0.at(cy + dy, cx + dx)
        sxx = sxx + vx * vx
        syy = syy + vy * vy
        sxy = sxy + vx * vy
        sxt = sxt + vx * vt
        syt = syt + vy * vt
      }
    }
    let det = sxx * syy - sxy * sxy
    if det.abs() < 1.0e-6 {
      out.push((p, false))
    } else {
      let u = (-syy * sxt + sxy * syt) / det
      let v = (sxy * sxt - sxx * syt) / det
      out.push(({ x: p.x + u, y: p.y + v, }, true))
    }
  }
  out
}

///|
/// Updates a floating-point motion history image (MHI) in place from a binary
/// motion silhouette mask and current timestamp.
pub fn update_mhi(
  silhouette : @core.Mat,
  mhi : @core.Mat,
  timestamp~ : Double,
  duration~ : Double = 1.0,
) -> Unit raise @core.Refused {
  if silhouette.rows != mhi.rows || silhouette.cols != mhi.cols {
    raise @core.Shape("update_mhi requires matching dimensions")
  }
  let h = silhouette.rows.to_int()
  let w = silhouette.cols.to_int()
  let cutoff = timestamp - duration
  for y in 0..<h {
    for x in 0..<w {
      if silhouette.at(y, x, c=0) > 0.0 {
        mhi.set(y, x, timestamp, c=0)
      } else if mhi.at(y, x, c=0) < cutoff {
        mhi.set(y, x, 0.0, c=0)
      }
    }
  }
}

///|
/// Dense block-correlation motion field returning a 2-channel `(u, v)` flow `Mat`
/// in pixels/frame (directly compatible with `encode_flo`).
pub fn flow_block(
  prev : @core.Mat,
  next : @core.Mat,
  radius~ : Int32 = 2,
  patch~ : Int32 = 1,
) -> @core.Mat raise @core.Refused {
  if prev.rows != next.rows || prev.cols != next.cols {
    raise @core.Shape("flow_block requires matching dimensions")
  }
  let h = prev.rows.to_int()
  let w = prev.cols.to_int()
  let flow = @core.Mat::zeros(h, w, channels=2, depth=@core.F64)
  let rad = radius.to_int()
  let pr = patch.to_int()
  for y in 0..<h {
    for x in 0..<w {
      let mut best_err = 1.0e30
      let mut best_dx = 0
      let mut best_dy = 0
      for dy = -rad; dy <= rad; dy = dy + 1 {
        for dx = -rad; dx <= rad; dx = dx + 1 {
          let mut err = 0.0
          let mut cnt = 0
          for py = -pr; py <= pr; py = py + 1 {
            let y0 = y + py
            let y1 = y0 + dy
            if y0 < 0 || y0 >= h || y1 < 0 || y1 >= h {
              continue
            }
            for px = -pr; px <= pr; px = px + 1 {
              let x0 = x + px
              let x1 = x0 + dx
              if x0 < 0 || x0 >= w || x1 < 0 || x1 >= w {
                continue
              }
              let d = prev.at(y0, x0, c=0) - next.at(y1, x1, c=0)
              err = err + d * d
              cnt = cnt + 1
            }
          }
          if cnt > 0 && err < best_err {
            best_err = err
            best_dx = dx
            best_dy = dy
          }
        }
      }
      flow.set(y, x, best_dx.to_double(), c=0)
      flow.set(y, x, best_dy.to_double(), c=1)
    }
  }
  flow
}

///|
/// Computes per-pixel flow magnitude and orientation (radians) from a 2-channel
/// `(u, v)` flow field.
pub fn flow_mag_angle(
  flow : @core.Mat,
) -> (@core.Mat, @core.Mat) raise @core.Refused {
  if flow.channels != 2 {
    raise @core.Channel("flow_mag_angle requires a 2-channel flow Mat")
  }
  let h = flow.rows.to_int()
  let w = flow.cols.to_int()
  let mag = @core.Mat::zeros(flow.rows, flow.cols, channels=1, depth=@core.F64)
  let ang = @core.Mat::zeros(flow.rows, flow.cols, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let u = flow.at(y, x, c=0)
      let v = flow.at(y, x, c=1)
      mag.set(y, x, (u * u + v * v).sqrt(), c=0)
      ang.set(y, x, @math.atan2(v, u), c=0)
    }
  }
  (mag, ang)
}

///|
/// Multi-scale pyramidal Lucas-Kanade optical flow with optional
/// forward-backward consistency check (`fb_thresh > 0`).
pub fn flow_lk_pyr(
  prev : @core.Mat,
  next : @core.Mat,
  pts : Array[@imgproc.Point2f],
  win_size~ : Int32 = 5,
  levels~ : Int32 = 3,
  fb_thresh~ : Double = 1.5,
) -> Array[(@imgproc.Point2f, Bool)] raise @core.Refused {
  if prev.rows != next.rows || prev.cols != next.cols {
    raise @core.Shape("flow_lk_pyr requires matching dimensions")
  }
  let nlev = if levels < 1 { 1 } else { levels.to_int() }
  let g0 = if prev.channels == 1 {
    prev
  } else {
    @core.cvt_color(prev, @core.Rgb, @core.Gray)
  }
  let g1 = if next.channels == 1 {
    next
  } else {
    @core.cvt_color(next, @core.Rgb, @core.Gray)
  }
  // Build coarse-to-fine pyramid by factor-2 downsampling.
  let pyr0 : Array[@core.Mat] = [g0]
  let pyr1 : Array[@core.Mat] = [g1]
  for l in 1..<nlev {
    let p0 = pyr0[l - 1]
    let p1 = pyr1[l - 1]
    let nw = p0.cols.to_int() / 2
    let nh = p0.rows.to_int() / 2
    if nw < 8 || nh < 8 {
      break
    }
    pyr0.push(@imgproc.resize(p0, nh, nw))
    pyr1.push(@imgproc.resize(p1, nh, nw))
  }
  let top = pyr0.length() - 1
  let scale_top = (1 << top).to_double()
  let cur : Array[@imgproc.Point2f] = Array::makei(pts.length(), fn(i) {
    { x: pts[i].x / scale_top, y: pts[i].y / scale_top, }
  })
  let ok = Array::make(pts.length(), true)
  for lev = top; lev >= 0; lev = lev - 1 {
    let res = flow_lk(pyr0[lev], pyr1[lev], cur, win_size~)
    for i in 0..<pts.length() {
      if ok[i] && res[i].1 {
        cur[i] = res[i].0
      } else if !res[i].1 {
        ok[i] = false
      }
    }
    if lev > 0 {
      for i in 0..<pts.length() {
        cur[i] = { x: cur[i].x * 2.0, y: cur[i].y * 2.0, }
      }
    }
  }
  if fb_thresh > 0.0 {
    let back = flow_lk(g1, g0, cur, win_size~)
    for i in 0..<pts.length() {
      if ok[i] && back[i].1 {
        let dx = back[i].0.x - pts[i].x
        let dy = back[i].0.y - pts[i].y
        if (dx * dx + dy * dy).sqrt() > fb_thresh {
          ok[i] = false
        }
      } else {
        ok[i] = false
      }
    }
  }
  Array::makei(pts.length(), fn(i) { (cur[i], ok[i]) })
}
