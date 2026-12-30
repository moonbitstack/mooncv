// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Edge-preserving smoothing suite: bilateral filter, O(N) box-filter guided
// filter, fast global smoother (FGS), and L0 gradient minimization.

///|
/// Edge-preserving bilateral spatial/range smoothing filter.
pub fn bilateral_filter(
  src : @core.Mat,
  d~ : Int32 = 5,
  sigma_color~ : Double = 25.0,
  sigma_space~ : Double = 25.0,
) -> @core.Mat raise @core.Refused {
  let half = if d <= 1 { 1 } else { d.to_int() / 2 }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let dst = @core.Mat::zeros(
    src.rows,
    src.cols,
    channels=src.channels,
    depth=src.depth,
  )
  let sc2 = 2.0 * sigma_color * sigma_color
  let ss2 = 2.0 * sigma_space * sigma_space
  for y = 0; y < h; y = y + 1 {
    for x = 0; x < w; x = x + 1 {
      for c = 0; c < ch; c = c + 1 {
        let center = src.at(y, x, c~)
        let mut wsum = 0.0
        let mut vsum = 0.0
        for ky = -half; ky <= half; ky = ky + 1 {
          let sy = reflect101(y + ky, h)
          for kx = -half; kx <= half; kx = kx + 1 {
            let sx = reflect101(x + kx, w)
            let val = src.at(sy, sx, c~)
            let ds2 = (ky * ky + kx * kx).to_double()
            let dc = val - center
            let wt = @math.exp(-ds2 / ss2 - dc * dc / sc2)
            wsum = wsum + wt
            vsum = vsum + wt * val
          }
        }
        dst.set(y, x, vsum / wsum, c~)
      }
    }
  }
  dst
}

///|
fn box_mean_plane(
  plane : Array[Double],
  h : Int32,
  w : Int32,
  r : Int32,
) -> Array[Double] {
  let hi = h.to_int()
  let wi = w.to_int()
  let ri = if r < 1 { 1 } else { r.to_int() }
  let tmp = Array::make(hi * wi, 0.0)
  for y in 0..<hi {
    let row = y * wi
    for x in 0..<wi {
      let x0 = if x - ri < 0 { 0 } else { x - ri }
      let x1 = if x + ri >= wi { wi - 1 } else { x + ri }
      let mut s = 0.0
      for xx in x0..<=x1 {
        s = s + plane[row + xx]
      }
      tmp[row + x] = s / (x1 - x0 + 1).to_double()
    }
  }
  let out = Array::make(hi * wi, 0.0)
  for y in 0..<hi {
    let y0 = if y - ri < 0 { 0 } else { y - ri }
    let y1 = if y + ri >= hi { hi - 1 } else { y + ri }
    let inv = 1.0 / (y1 - y0 + 1).to_double()
    for x in 0..<wi {
      let mut s = 0.0
      for yy in y0..<=y1 {
        s = s + tmp[yy * wi + x]
      }
      out[y * wi + x] = s * inv
    }
  }
  out
}

///|
/// Edge-preserving guided image filter (He et al., TPAMI 2013) per channel.
pub fn guided_filter(
  guide : @core.Mat,
  src : @core.Mat,
  radius~ : Int32 = 4,
  eps~ : Double = 0.01,
) -> @core.Mat raise @core.Refused {
  if guide.rows != src.rows || guide.cols != src.cols {
    raise @core.Shape("guided_filter requires matching spatial sizes")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let n = h * w
  let ch = src.channels.to_int()
  let out = @core.Mat::zeros(
    src.rows,
    src.cols,
    channels=src.channels,
    depth=src.depth,
  )
  for c in 0..<ch {
    let gc = if c < guide.channels.to_int() { c } else { 0 }
    let i_arr = Array::make(n, 0.0)
    let p_arr = Array::make(n, 0.0)
    let ii_arr = Array::make(n, 0.0)
    let ip_arr = Array::make(n, 0.0)
    for y in 0..<h {
      for x in 0..<w {
        let idx = y * w + x
        let iv = guide.at(y, x, c=gc)
        let pv = src.at(y, x, c~)
        i_arr[idx] = iv
        p_arr[idx] = pv
        ii_arr[idx] = iv * iv
        ip_arr[idx] = iv * pv
      }
    }
    let mean_i = box_mean_plane(i_arr, src.rows, src.cols, radius)
    let mean_p = box_mean_plane(p_arr, src.rows, src.cols, radius)
    let corr_i = box_mean_plane(ii_arr, src.rows, src.cols, radius)
    let corr_ip = box_mean_plane(ip_arr, src.rows, src.cols, radius)
    let a_arr = Array::make(n, 0.0)
    let b_arr = Array::make(n, 0.0)
    for idx in 0..<n {
      let var_i = corr_i[idx] - mean_i[idx] * mean_i[idx]
      let cov_ip = corr_ip[idx] - mean_i[idx] * mean_p[idx]
      let a = cov_ip / (var_i + eps)
      a_arr[idx] = a
      b_arr[idx] = mean_p[idx] - a * mean_i[idx]
    }
    let mean_a = box_mean_plane(a_arr, src.rows, src.cols, radius)
    let mean_b = box_mean_plane(b_arr, src.rows, src.cols, radius)
    for y in 0..<h {
      for x in 0..<w {
        let idx = y * w + x
        out.set(y, x, mean_a[idx] * i_arr[idx] + mean_b[idx], c~)
      }
    }
  }
  out
}

///|
/// Fast global edge-preserving smoother via alternating horizontal/vertical
/// weighted tridiagonal sweeps (Min et al., TIP 2014).
pub fn fgs_smooth(
  src : @core.Mat,
  lambda~ : Double = 100.0,
  sigma_color~ : Double = 15.0,
  iters~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = src.clone()
  let inv_s = 1.0 / (if sigma_color > 1.0e-6 { sigma_color } else { 1.0 })
  for it in 0..<iters.to_int() {
    let decay = if it == 0 { 1.0 } else { 0.25 }
    let lam = lambda * decay
    for c in 0..<ch {
      for y in 0..<h {
        let a = Array::make(w, 0.0)
        let b = Array::make(w, 1.0)
        let cv = Array::make(w, 0.0)
        let d = Array::make(w, 0.0)
        for x in 0..<w {
          d[x] = out.at(y, x, c~)
          if x + 1 < w {
            let diff = (src.at(y, x + 1, c~) - src.at(y, x, c~)).abs() * inv_s
            let wt = lam * @math.exp(-diff)
            cv[x] = -wt
            b[x] = b[x] + wt
            a[x + 1] = -wt
            b[x + 1] = b[x + 1] + wt
          }
        }
        for x in 1..<w {
          let m = a[x] / b[x - 1]
          b[x] = b[x] - m * cv[x - 1]
          d[x] = d[x] - m * d[x - 1]
        }
        let sol = Array::make(w, 0.0)
        sol[w - 1] = d[w - 1] / b[w - 1]
        for x = w - 2; x >= 0; x = x - 1 {
          sol[x] = (d[x] - cv[x] * sol[x + 1]) / b[x]
        }
        for x in 0..<w {
          out.set(y, x, sol[x], c~)
        }
      }
      for x in 0..<w {
        let a = Array::make(h, 0.0)
        let b = Array::make(h, 1.0)
        let cv = Array::make(h, 0.0)
        let d = Array::make(h, 0.0)
        for y in 0..<h {
          d[y] = out.at(y, x, c~)
          if y + 1 < h {
            let diff = (src.at(y + 1, x, c~) - src.at(y, x, c~)).abs() * inv_s
            let wt = lam * @math.exp(-diff)
            cv[y] = -wt
            b[y] = b[y] + wt
            a[y + 1] = -wt
            b[y + 1] = b[y + 1] + wt
          }
        }
        for y in 1..<h {
          let m = a[y] / b[y - 1]
          b[y] = b[y] - m * cv[y - 1]
          d[y] = d[y] - m * d[y - 1]
        }
        let sol = Array::make(h, 0.0)
        sol[h - 1] = d[h - 1] / b[h - 1]
        for y = h - 2; y >= 0; y = y - 1 {
          sol[y] = (d[y] - cv[y] * sol[y + 1]) / b[y]
        }
        for y in 0..<h {
          out.set(y, x, sol[y], c~)
        }
      }
    }
  }
  out
}

///|
/// L0 gradient minimization smoothing via half-quadratic splitting (Xu et al., TOG 2011).
pub fn l0_smooth(
  src : @core.Mat,
  config~ : @core.L0SmoothConfig = @core.L0SmoothConfig::default(),
  max_iters~ : Int32 = 8,
) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let s = src.clone()
  let mut beta = 2.0 * config.lambda
  for _it in 0..<max_iters.to_int() {
    let thresh = config.lambda / beta
    let hx = Array::make(h * w * ch, 0.0)
    let hy = Array::make(h * w * ch, 0.0)
    for y in 0..<h {
      let ny = if y + 1 < h { y + 1 } else { 0 }
      for x in 0..<w {
        let nx = if x + 1 < w { x + 1 } else { 0 }
        let mut mag2 = 0.0
        for c in 0..<ch {
          let gx = s.at(y, nx, c~) - s.at(y, x, c~)
          let gy = s.at(ny, x, c~) - s.at(y, x, c~)
          mag2 = mag2 + gx * gx + gy * gy
        }
        if mag2 >= thresh {
          for c in 0..<ch {
            let idx = (y * w + x) * ch + c
            hx[idx] = s.at(y, nx, c~) - s.at(y, x, c~)
            hy[idx] = s.at(ny, x, c~) - s.at(y, x, c~)
          }
        }
      }
    }
    let denom = 1.0 + 4.0 * beta
    let next = s.clone()
    for y in 0..<h {
      let py = if y > 0 { y - 1 } else { h - 1 }
      let ny = if y + 1 < h { y + 1 } else { 0 }
      for x in 0..<w {
        let px = if x > 0 { x - 1 } else { w - 1 }
        let nx = if x + 1 < w { x + 1 } else { 0 }
        for c in 0..<ch {
          let div_h = hx[(y * w + px) * ch + c] -
            hx[(y * w + x) * ch + c] +
            hy[(py * w + x) * ch + c] -
            hy[(y * w + x) * ch + c]
          let nbr = s.at(y, px, c~) +
            s.at(y, nx, c~) +
            s.at(py, x, c~) +
            s.at(ny, x, c~)
          let val = (src.at(y, x, c~) + beta * (nbr + div_h)) / denom
          next.set(y, x, val, c~)
        }
      }
    }
    for y in 0..<h {
      for x in 0..<w {
        for c in 0..<ch {
          s.set(y, x, next.at(y, x, c~), c~)
        }
      }
    }
    beta = beta * config.kappa
  }
  s
}
