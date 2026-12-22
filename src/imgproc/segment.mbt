// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Graph-cut foreground segmentation (`grab_cut`), sparse random-walker
// segmentation (`random_walker`), and compact SLIC superpixels (`slic_labels`).

///|
fn pix_sq_dist(
  src : @core.Mat,
  y1 : Int32,
  x1 : Int32,
  y2 : Int32,
  x2 : Int32,
) -> Double raise @core.Refused {
  let ch = src.channels.to_int()
  let mut s = 0.0
  for c in 0..<ch {
    let d = src.at(y1, x1, c~) - src.at(y2, x2, c~)
    s = s + d * d
  }
  s
}

///|
/// Binary graph-cut segmentation backed by `@moongraph/flow` (Boykov-Kolmogorov).
/// `seed_mask` marks definite background (`< 0`), definite foreground (`> 0`),
/// and unknown pixels (`0`). Returns a single-channel mask of `{0.0, 255.0}`.
pub fn grab_cut(
  src : @core.Mat,
  seed_mask : @core.Mat,
  sigma~ : Double = 30.0,
  lambda~ : Double = 1000.0,
) -> @core.Mat raise @core.Refused {
  if src.rows != seed_mask.rows || src.cols != seed_mask.cols {
    raise @core.Shape("grab_cut requires matching image and seed_mask sizes")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let n = h * w
  let s_node = n
  let t_node = n + 1
  let inv_2s2 = 1.0 / (2.0 * sigma * sigma)
  let g : @moongraph.Graph[Unit, Double] = @moongraph.Graph::new(directed=true)
  for _ in 0..<(n + 2) {
    let _ = g.add_node(())
  }
  for y in 0..<h {
    for x in 0..<w {
      let u = y * w + x
      let sv = seed_mask.at(y, x, c=0)
      if sv > 0.0 {
        let _ = g.add_edge(s_node, u, lambda)
      } else if sv < 0.0 {
        let _ = g.add_edge(u, t_node, lambda)
      }
      if x + 1 < w {
        let v = u + 1
        let cap = @math.exp(-pix_sq_dist(src, y, x, y, x + 1) * inv_2s2) +
          1.0e-4
        let _ = g.add_edge(u, v, cap)
        let _ = g.add_edge(v, u, cap)
      }
      if y + 1 < h {
        let v = (y + 1) * w + x
        let cap = @math.exp(-pix_sq_dist(src, y, x, y + 1, x) * inv_2s2) +
          1.0e-4
        let _ = g.add_edge(u, v, cap)
        let _ = g.add_edge(v, u, cap)
      }
    }
  }
  let net = @flow.Network::build(g, fn(eid) { g.edge_data(eid) })
  net.boykov_kolmogorov(s_node, t_node)
  let fg = net.source_side(s_node)
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.U8)
  for y in 0..<h {
    for x in 0..<w {
      out.set(y, x, if fg[y * w + x] { 255.0 } else { 0.0 }, c=0)
    }
  }
  out
}

///|
/// Sparse random-walker foreground probability solver backed by `@moonvec/sparse`.
/// `seed_mask` marks background (`< 0`), foreground (`> 0`), and unknown (`0`).
/// Returns probability map in `[0.0, 1.0]`.
pub fn random_walker(
  src : @core.Mat,
  seed_mask : @core.Mat,
  beta~ : Double = 0.002,
  lambda~ : Double = 100.0,
  tol~ : Double = 1.0e-6,
  max_iter~ : Int32 = 500,
) -> @core.Mat raise @core.Refused {
  if src.rows != seed_mask.rows || src.cols != seed_mask.cols {
    raise @core.Shape(
      "random_walker requires matching image and seed_mask sizes",
    )
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let n = h * w
  let coo = @sparse.Coo::new(n, n)
  let rhs = Array::make(n, 0.0)
  for y in 0..<h {
    for x in 0..<w {
      let u = y * w + x
      let sv = seed_mask.at(y, x, c=0)
      let mut deg = 0.0
      if sv > 0.0 {
        coo.push(u, u, lambda)
        rhs[u] = lambda
      } else if sv < 0.0 {
        coo.push(u, u, lambda)
      }
      if x > 0 {
        let wt = @math.exp(-beta * pix_sq_dist(src, y, x, y, x - 1)) + 1.0e-5
        coo.push(u, u - 1, -wt)
        deg = deg + wt
      }
      if x + 1 < w {
        let wt = @math.exp(-beta * pix_sq_dist(src, y, x, y, x + 1)) + 1.0e-5
        coo.push(u, u + 1, -wt)
        deg = deg + wt
      }
      if y > 0 {
        let wt = @math.exp(-beta * pix_sq_dist(src, y, x, y - 1, x)) + 1.0e-5
        coo.push(u, u - w, -wt)
        deg = deg + wt
      }
      if y + 1 < h {
        let wt = @math.exp(-beta * pix_sq_dist(src, y, x, y + 1, x)) + 1.0e-5
        coo.push(u, u + w, -wt)
        deg = deg + wt
      }
      coo.push(u, u, deg)
    }
  }
  let probs = @sparse.cg(coo.to_csr(), rhs[:], tol~, max_iter~)
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let p = probs[y * w + x]
      let pc = if p < 0.0 { 0.0 } else if p > 1.0 { 1.0 } else { p }
      out.set(y, x, pc, c=0)
    }
  }
  out
}

///|
/// Compact SLIC superpixel clustering returning integer cluster label per pixel.
pub fn slic_labels(
  src : @core.Mat,
  step~ : Int32 = 8,
  compactness~ : Double = 10.0,
  iters~ : Int32 = 5,
) -> Array[Int32] raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let s = if step > 1 { step.to_int() } else { 2 }
  let centers_y : Array[Double] = []
  let centers_x : Array[Double] = []
  let centers_c : Array[Array[Double]] = []
  let mut gy = s / 2
  while gy < h {
    let mut gx = s / 2
    while gx < w {
      centers_y.push(gy.to_double())
      centers_x.push(gx.to_double())
      let cv : Array[Double] = []
      for c in 0..<ch {
        cv.push(src.at(gy, gx, c~))
      }
      centers_c.push(cv)
      gx = gx + s
    }
    gy = gy + s
  }
  let k = centers_y.length()
  let labels = Array::make(h * w, 0)
  let dists = Array::make(h * w, 1.0e30)
  let sp_scale = compactness / s.to_double() * (compactness / s.to_double())
  for _ in 0..<iters.to_int() {
    for i in 0..<(h * w) {
      dists[i] = 1.0e30
    }
    for ci in 0..<k {
      let cy = centers_y[ci]
      let cx = centers_x[ci]
      let cc = centers_c[ci]
      let y0 = (cy - s.to_double()).floor().to_int()
      let y1 = (cy + s.to_double()).ceil().to_int()
      let x0 = (cx - s.to_double()).floor().to_int()
      let x1 = (cx + s.to_double()).ceil().to_int()
      let ys = if y0 < 0 { 0 } else { y0 }
      let ye = if y1 >= h { h - 1 } else { y1 }
      let xs = if x0 < 0 { 0 } else { x0 }
      let xe = if x1 >= w { w - 1 } else { x1 }
      for y in ys..<=ye {
        let dy = y.to_double() - cy
        for x in xs..<=xe {
          let dx = x.to_double() - cx
          let mut dc2 = 0.0
          for c in 0..<ch {
            let d = src.at(y, x, c~) - cc[c]
            dc2 = dc2 + d * d
          }
          let ds2 = dy * dy + dx * dx
          let d = dc2 + sp_scale * ds2
          let idx = y * w + x
          if d < dists[idx] {
            dists[idx] = d
            labels[idx] = ci
          }
        }
      }
    }
    let sum_y = Array::make(k, 0.0)
    let sum_x = Array::make(k, 0.0)
    let cnt = Array::make(k, 0.0)
    let sum_c : Array[Array[Double]] = []
    for _ in 0..<k {
      sum_c.push(Array::make(ch, 0.0))
    }
    for y in 0..<h {
      for x in 0..<w {
        let ci = labels[y * w + x].to_int()
        sum_y[ci] = sum_y[ci] + y.to_double()
        sum_x[ci] = sum_x[ci] + x.to_double()
        cnt[ci] = cnt[ci] + 1.0
        for c in 0..<ch {
          sum_c[ci][c] = sum_c[ci][c] + src.at(y, x, c~)
        }
      }
    }
    for ci in 0..<k {
      if cnt[ci] > 0.0 {
        let inv = 1.0 / cnt[ci]
        centers_y[ci] = sum_y[ci] * inv
        centers_x[ci] = sum_x[ci] * inv
        for c in 0..<ch {
          centers_c[ci][c] = sum_c[ci][c] * inv
        }
      }
    }
  }
  labels
}
