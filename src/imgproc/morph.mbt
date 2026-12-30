// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Exact O(N) Felzenszwalb-Huttenlocher Euclidean distance transform using
// parabolic lower envelopes (zero approximation error vs brute force).

///|
fn edt_1d_sq(f : Array[Double]) -> Array[Double] {
  let n = f.length()
  let d = Array::make(n, 0.0)
  let v = Array::make(n, 0)
  let z = Array::make(n + 1, 0.0)
  let mut k = 0
  v[0] = 0
  z[0] = -1.0e30
  z[1] = 1.0e30
  for q in 1..<n {
    let mut s = 0.0
    while true {
      let r = v[k]
      s = (f[q] + (q * q).to_double() - (f[r] + (r * r).to_double())) /
        (2.0 * (q - r).to_double())
      if s <= z[k] && k > 0 {
        k = k - 1
      } else {
        break
      }
    }
    k = k + 1
    v[k] = q
    z[k] = s
    z[k + 1] = 1.0e30
  }
  k = 0
  for q in 0..<n {
    while z[k + 1] < q.to_double() {
      k = k + 1
    }
    let dx = (q - v[k]).to_double()
    d[q] = dx * dx + f[v[k]]
  }
  d
}

///|
/// Computes the exact Euclidean distance from every non-zero pixel to the
/// nearest zero pixel in `binary` (`O(H * W)` separable parabolic envelopes).
pub fn dist_transform_l2(binary : @core.Mat) -> @core.Mat raise @core.Refused {
  let h = binary.rows.to_int()
  let w = binary.cols.to_int()
  let inf = 1.0e20
  let grid = Array::makei(h, fn(y) {
    Array::makei(w, fn(x) {
      let v = binary.at(y, x, c=0) catch { _ => 0.0 }
      if v == 0.0 {
        0.0
      } else {
        inf
      }
    })
  })
  // Pass 1: columns
  for x in 0..<w {
    let col = Array::makei(h, fn(y) { grid[y][x] })
    let out_col = edt_1d_sq(col)
    for y in 0..<h {
      grid[y][x] = out_col[y]
    }
  }
  // Pass 2: rows
  let dst = @core.Mat::zeros(
    binary.rows,
    binary.cols,
    channels=1,
    depth=@core.F64,
  )
  for y in 0..<h {
    let out_row = edt_1d_sq(grid[y])
    for x in 0..<w {
      dst.set(y, x, out_row[x].sqrt())
    }
  }
  dst
}

///|
fn morph_step(
  src : @core.Mat,
  ksize : Int32,
  is_dilate : Bool,
) -> @core.Mat raise @core.Refused {
  let half = ksize.to_int() / 2
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let dst = @core.Mat::zeros(
    src.rows,
    src.cols,
    channels=src.channels,
    depth=src.depth,
  )
  for c = 0; c < ch; c = c + 1 {
    for y = 0; y < h; y = y + 1 {
      for x = 0; x < w; x = x + 1 {
        let mut best = src.at(y, x, c~)
        for ky = -half; ky <= half; ky = ky + 1 {
          let sy = clamp_i(y + ky, h)
          for kx = -half; kx <= half; kx = kx + 1 {
            let sx = clamp_i(x + kx, w)
            let v = src.at(sy, sx, c~)
            if (is_dilate && v > best) || (!is_dilate && v < best) {
              best = v
            }
          }
        }
        dst.set(y, x, best, c~)
      }
    }
  }
  dst
}

///|
/// Runs morphological `op` with a square structuring element of size `ksize`.
pub fn morphology_ex(
  src : @core.Mat,
  op : MorphOp,
  ksize~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  if ksize <= 0 || ksize % 2 == 0 {
    raise @core.Shape("morphology_ex requires positive odd ksize")
  }
  match op {
    Erode => morph_step(src, ksize, false)
    Dilate => morph_step(src, ksize, true)
    Open => morph_step(morph_step(src, ksize, false), ksize, true)
    Close => morph_step(morph_step(src, ksize, true), ksize, false)
    Gradient => {
      let dil = morph_step(src, ksize, true)
      let ero = morph_step(src, ksize, false)
      let h = src.rows.to_int()
      let w = src.cols.to_int()
      let ch = src.channels.to_int()
      let dst = @core.Mat::zeros(
        src.rows,
        src.cols,
        channels=src.channels,
        depth=src.depth,
      )
      for c = 0; c < ch; c = c + 1 {
        for y = 0; y < h; y = y + 1 {
          for x = 0; x < w; x = x + 1 {
            dst.set(y, x, dil.at(y, x, c~) - ero.at(y, x, c~), c~)
          }
        }
      }
      dst
    }
  }
}

///|
/// Morphological white top-hat transform: `src - open(src)`.
pub fn top_hat(
  src : @core.Mat,
  ksize~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  let opened = morphology_ex(src, Open, ksize~)
  @core.sub_mat(src, opened)
}

///|
/// Morphological black-hat transform: `close(src) - src`.
pub fn black_hat(
  src : @core.Mat,
  ksize~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  let closed = morphology_ex(src, Close, ksize~)
  @core.sub_mat(closed, src)
}

///|
/// Geodesic reconstruction by dilation of `marker` under `mask` until convergence.
pub fn geodesic_recon(
  marker : @core.Mat,
  mask : @core.Mat,
  max_iters~ : Int32 = 128,
) -> @core.Mat raise @core.Refused {
  if marker.rows != mask.rows ||
    marker.cols != mask.cols ||
    marker.channels != mask.channels {
    raise @core.Shape("geodesic_recon requires matching image dimensions")
  }
  let h = marker.rows.to_int()
  let w = marker.cols.to_int()
  let ch = marker.channels.to_int()
  let mut cur = marker.clone()
  for _it in 0..<max_iters {
    let dil = morph_step(cur, 3, true)
    let mut changed = false
    for y in 0..<h {
      for x in 0..<w {
        for c in 0..<ch {
          let m = mask.at(y, x, c~)
          let dv = dil.at(y, x, c~)
          let nv = if dv < m { dv } else { m }
          if (nv - cur.at(y, x, c~)).abs() > 1.0e-12 {
            changed = true
          }
          dil.set(y, x, nv, c~)
        }
      }
    }
    cur = dil
    if !changed {
      break
    }
  }
  cur
}

///|
/// Zhang-Suen binary morphological thinning skeletonization (`> 0` foreground).
pub fn skeleton_thin(
  binary : @core.Mat,
  max_iters~ : Int32 = 64,
) -> @core.Mat raise @core.Refused {
  let h = binary.rows.to_int()
  let w = binary.cols.to_int()
  let grid = Array::makei(h * w, fn(i) {
    let v = binary.at(i / w, i % w, c=0) catch { _ => 0.0 }
    if v > 0.0 {
      1
    } else {
      0
    }
  })
  let to_clear : Array[Int32] = []
  for _it in 0..<max_iters {
    let mut any_changed = false
    for sub in 0..<2 {
      to_clear.clear()
      for y in 1..<(h - 1) {
        for x in 1..<(w - 1) {
          let idx = y * w + x
          if grid[idx] == 0 {
            continue
          }
          let p2 = grid[(y - 1) * w + x]
          let p3 = grid[(y - 1) * w + x + 1]
          let p4 = grid[y * w + x + 1]
          let p5 = grid[(y + 1) * w + x + 1]
          let p6 = grid[(y + 1) * w + x]
          let p7 = grid[(y + 1) * w + x - 1]
          let p8 = grid[y * w + x - 1]
          let p9 = grid[(y - 1) * w + x - 1]
          let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
          if b < 2 || b > 6 {
            continue
          }
          let mut a = 0
          if p2 == 0 && p3 == 1 {
            a = a + 1
          }
          if p3 == 0 && p4 == 1 {
            a = a + 1
          }
          if p4 == 0 && p5 == 1 {
            a = a + 1
          }
          if p5 == 0 && p6 == 1 {
            a = a + 1
          }
          if p6 == 0 && p7 == 1 {
            a = a + 1
          }
          if p7 == 0 && p8 == 1 {
            a = a + 1
          }
          if p8 == 0 && p9 == 1 {
            a = a + 1
          }
          if p9 == 0 && p2 == 1 {
            a = a + 1
          }
          if a != 1 {
            continue
          }
          let ok = if sub == 0 {
            p2 * p4 * p6 == 0 && p4 * p6 * p8 == 0
          } else {
            p2 * p4 * p8 == 0 && p2 * p6 * p8 == 0
          }
          if ok {
            to_clear.push(idx)
          }
        }
      }
      if !to_clear.is_empty() {
        any_changed = true
        for idx in to_clear {
          grid[idx] = 0
        }
      }
    }
    if !any_changed {
      break
    }
  }
  let out = @core.Mat::zeros(
    binary.rows,
    binary.cols,
    channels=1,
    depth=@core.U8,
  )
  for y in 0..<h {
    for x in 0..<w {
      out.set(y, x, if grid[y * w + x] == 1 { 255.0 } else { 0.0 })
    }
  }
  out
}
