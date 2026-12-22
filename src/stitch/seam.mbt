// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Voronoi, dynamic-programming, and graph-cut seam finding plus global and
// block gain exposure compensation.

///|
fn pixel_diff_sq(
  left : @core.Mat,
  right : @core.Mat,
  y : Int32,
  lx : Int32,
  rx : Int32,
) -> Double raise @core.Refused {
  let ch = left.channels.to_int()
  let mut s = 0.0
  for c in 0..<ch {
    let d = left.at(y, lx, c~) - right.at(y, rx, c~)
    s = s + d * d
  }
  s
}

///|
/// Voronoi seam cutting straight down the center of the overlap band.
pub fn find_seam_voronoi(rows : Int32, overlap : Int32) -> Array[Int32] {
  let mid : Int32 = if overlap > 0 { overlap / 2 } else { 0 }
  Array::make(rows.to_int(), mid)
}

///|
/// Dynamic-programming minimum-error vertical seam inside an overlap band of
/// width `overlap` between `left` (right edge) and `right` (left edge).
pub fn find_seam_dp(
  left : @core.Mat,
  right : @core.Mat,
  overlap : Int32,
) -> Array[Int32] raise @core.Refused {
  if left.rows != right.rows || left.channels != right.channels {
    raise @core.Shape("find_seam_dp requires matching height and channels")
  }
  let h = left.rows.to_int()
  let ov = overlap.to_int()
  if ov <= 1 || ov > left.cols.to_int() || ov > right.cols.to_int() {
    return Array::make(h, 0)
  }
  let lw = left.cols.to_int()
  let cost = Array::make(h * ov, 0.0)
  let prev = Array::make(h * ov, 0)
  for x in 0..<ov {
    cost[x] = pixel_diff_sq(left, right, 0, lw - ov + x, x)
  }
  for y in 1..<h {
    for x in 0..<ov {
      let mut best_p = x
      let mut best_c = cost[(y - 1) * ov + x]
      if x > 0 && cost[(y - 1) * ov + x - 1] < best_c {
        best_c = cost[(y - 1) * ov + x - 1]
        best_p = x - 1
      }
      if x + 1 < ov && cost[(y - 1) * ov + x + 1] < best_c {
        best_c = cost[(y - 1) * ov + x + 1]
        best_p = x + 1
      }
      let e = pixel_diff_sq(left, right, y, lw - ov + x, x)
      cost[y * ov + x] = best_c + e
      prev[y * ov + x] = best_p
    }
  }
  let mut best_x = 0
  let mut best_end = cost[(h - 1) * ov]
  for x in 1..<ov {
    let v = cost[(h - 1) * ov + x]
    if v < best_end {
      best_end = v
      best_x = x
    }
  }
  let seam = Array::make(h, 0)
  let mut cur = best_x
  for y = h - 1; y >= 0; y = y - 1 {
    seam[y] = cur
    cur = prev[y * ov + cur]
  }
  seam
}

///|
/// Graph-cut minimum-energy vertical seam using `@moongraph/flow` min-cut
/// (Boykov-Kolmogorov). Returns one overlap column index per row.
pub fn find_seam_graphcut(
  left : @core.Mat,
  right : @core.Mat,
  overlap : Int32,
) -> Array[Int32] raise @core.Refused {
  if left.rows != right.rows || left.channels != right.channels {
    raise @core.Shape(
      "find_seam_graphcut requires matching height and channels",
    )
  }
  let h = left.rows.to_int()
  let ov = overlap.to_int()
  if ov <= 1 || ov > left.cols.to_int() || ov > right.cols.to_int() {
    return Array::make(h, 0)
  }
  let lw = left.cols.to_int()
  let n_pix = h * ov
  let src = n_pix
  let snk = n_pix + 1
  let g : @moongraph.Graph[Unit, Double] = @moongraph.Graph::new(directed=true)
  for _ in 0..<(n_pix + 2) {
    let _ = g.add_node(())
  }
  let inf = 1.0e12
  for y in 0..<h {
    let row_l = y * ov
    let _ = g.add_edge(src, row_l, inf)
    let row_r = y * ov + ov - 1
    let _ = g.add_edge(row_r, snk, inf)
    for x in 0..<(ov - 1) {
      let u = y * ov + x
      let v = u + 1
      let e = pixel_diff_sq(left, right, y, lw - ov + x, x) +
        pixel_diff_sq(left, right, y, lw - ov + x + 1, x + 1) +
        1.0e-3
      let _ = g.add_edge(u, v, e)
      let _ = g.add_edge(v, u, e)
    }
    if y + 1 < h {
      for x in 0..<ov {
        let u = y * ov + x
        let v = (y + 1) * ov + x
        let e = pixel_diff_sq(left, right, y, lw - ov + x, x) +
          pixel_diff_sq(left, right, y + 1, lw - ov + x, x) +
          1.0e-3
        let _ = g.add_edge(u, v, e)
        let _ = g.add_edge(v, u, e)
      }
    }
  }
  let net = @flow.Network::build(g, fn(eid) { g.edge_data(eid) })
  net.boykov_kolmogorov(src, snk)
  let on_left = net.source_side(src)
  let seam = Array::make(h, 0)
  for y in 0..<h {
    let mut cut_x = 0
    for x in 0..<ov {
      if on_left[y * ov + x] {
        cut_x = x
      }
    }
    seam[y] = cut_x
  }
  seam
}

///|
/// Global multiplicative gain exposure compensation matching `right` luminance
/// to `left` across the overlap band.
pub fn compensate_gain(
  left : @core.Mat,
  right : @core.Mat,
  overlap : Int32,
) -> (@core.Mat, @core.Mat) raise @core.Refused {
  if left.rows != right.rows || left.channels != right.channels {
    raise @core.Shape("compensate_gain requires matching height and channels")
  }
  let ov = overlap.to_int()
  if ov <= 0 || ov > left.cols.to_int() || ov > right.cols.to_int() {
    return (left.clone(), right.clone())
  }
  let h = left.rows.to_int()
  let lw = left.cols.to_int()
  let ch = left.channels.to_int()
  let mut sum_l = 0.0
  let mut sum_r = 0.0
  for y in 0..<h {
    for k in 0..<ov {
      for c in 0..<ch {
        sum_l = sum_l + left.at(y, lw - ov + k, c~)
        sum_r = sum_r + right.at(y, k, c~)
      }
    }
  }
  let gain = if sum_r > 1.0e-6 { sum_l / sum_r } else { 1.0 }
  let g_clamped = if gain < 0.25 {
    0.25
  } else if gain > 4.0 {
    4.0
  } else {
    gain
  }
  let out_r = @core.Mat::zeros(right.rows, right.cols, channels=right.channels)
  for y in 0..<h {
    for x in 0..<right.cols.to_int() {
      for c in 0..<ch {
        let v = right.at(y, x, c~) * g_clamped
        let cl = if v < 0.0 { 0.0 } else if v > 255.0 { 255.0 } else { v }
        out_r.set(y, x, cl, c~)
      }
    }
  }
  (left.clone(), out_r)
}

///|
/// Block-wise gain compensation estimating local multiplicative gain per
/// vertical strip across the overlap band and smoothly applying it to `right`.
pub fn compensate_gain_blocks(
  left : @core.Mat,
  right : @core.Mat,
  overlap : Int32,
  block_h~ : Int32 = 16,
) -> (@core.Mat, @core.Mat) raise @core.Refused {
  if left.rows != right.rows || left.channels != right.channels {
    raise @core.Shape(
      "compensate_gain_blocks requires matching height and channels",
    )
  }
  let ov = overlap.to_int()
  if ov <= 0 || ov > left.cols.to_int() || ov > right.cols.to_int() {
    return (left.clone(), right.clone())
  }
  let h = left.rows.to_int()
  let lw = left.cols.to_int()
  let ch = left.channels.to_int()
  let bh = if block_h > 0 { block_h.to_int() } else { 16 }
  let out_r = @core.Mat::zeros(right.rows, right.cols, channels=right.channels)
  let mut y0 = 0
  while y0 < h {
    let y1 = if y0 + bh < h { y0 + bh } else { h }
    let mut sum_l = 0.0
    let mut sum_r = 0.0
    for y in y0..<y1 {
      for k in 0..<ov {
        for c in 0..<ch {
          sum_l = sum_l + left.at(y, lw - ov + k, c~)
          sum_r = sum_r + right.at(y, k, c~)
        }
      }
    }
    let g = if sum_r > 1.0e-6 { sum_l / sum_r } else { 1.0 }
    let gc = if g < 0.25 { 0.25 } else if g > 4.0 { 4.0 } else { g }
    for y in y0..<y1 {
      for x in 0..<right.cols.to_int() {
        for c in 0..<ch {
          let v = right.at(y, x, c~) * gc
          let cl = if v < 0.0 { 0.0 } else if v > 255.0 { 255.0 } else { v }
          out_r.set(y, x, cl, c~)
        }
      }
    }
    y0 = y1
  }
  (left.clone(), out_r)
}

///|
/// Hard-blends two horizontally adjacent frames along a per-row seam array.
pub fn blend_along_seam_x(
  left : @core.Mat,
  right : @core.Mat,
  overlap : Int32,
  seam : ArrayView[Int32],
) -> @core.Mat raise @core.Refused {
  if left.rows != right.rows || left.channels != right.channels {
    raise @core.Shape(
      "blend_along_seam_x requires matching height and channels",
    )
  }
  let ov = if overlap < 0 {
    0
  } else if overlap > left.cols {
    left.cols
  } else if overlap > right.cols {
    right.cols
  } else {
    overlap
  }
  let lw = left.cols.to_int()
  let rw = right.cols.to_int()
  let ovi = ov.to_int()
  let ch = left.channels.to_int()
  let out = @core.Mat::zeros(
    left.rows,
    left.cols + right.cols - ov,
    channels=left.channels,
  )
  for y in 0..<left.rows.to_int() {
    let sx = if y < seam.length() { seam[y].to_int() } else { ovi / 2 }
    for x in 0..<(lw - ovi) {
      for c in 0..<ch {
        out.set(y, x, left.at(y, x, c~), c~)
      }
    }
    for k in 0..<ovi {
      let ox = lw - ovi + k
      for c in 0..<ch {
        let v = if k < sx { left.at(y, ox, c~) } else { right.at(y, k, c~) }
        out.set(y, ox, v, c~)
      }
    }
    for x in ovi..<rw {
      let ox = lw - ovi + x
      for c in 0..<ch {
        out.set(y, ox, right.at(y, x, c~), c~)
      }
    }
  }
  out
}
