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
