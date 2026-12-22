// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Edge-preserving image denoising, background rolling-ball subtraction, and
// iterative Richardson-Lucy deconvolution.

///|
/// Non-local means denoising over a grayscale or multi-channel `Mat`.
pub fn nl_means(
  src : @core.Mat,
  h_param~ : Double = 10.0,
  patch_radius~ : Int32 = 1,
  search_radius~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  let h2 = if h_param > 1.0e-6 { h_param * h_param } else { 1.0 }
  let pr = patch_radius.to_int()
  let sr = search_radius.to_int()
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        let mut sum_w = 0.0
        let mut sum_v = 0.0
        for dy = -sr; dy <= sr; dy = dy + 1 {
          let qy = y + dy
          if qy < 0 || qy >= h {
            continue
          }
          for dx = -sr; dx <= sr; dx = dx + 1 {
            let qx = x + dx
            if qx < 0 || qx >= w {
              continue
            }
            let mut dist = 0.0
            let mut cnt = 0.0
            for py = -pr; py <= pr; py = py + 1 {
              let y0 = y + py
              let y1 = qy + py
              if y0 < 0 || y0 >= h || y1 < 0 || y1 >= h {
                continue
              }
              for px = -pr; px <= pr; px = px + 1 {
                let x0 = x + px
                let x1 = qx + px
                if x0 < 0 || x0 >= w || x1 < 0 || x1 >= w {
                  continue
                }
                let d = src.at(y0, x0, c~) - src.at(y1, x1, c~)
                dist = dist + d * d
                cnt = cnt + 1.0
              }
            }
            let mean_d = if cnt > 0.0 { dist / cnt } else { 0.0 }
            let weight = @math.exp(-mean_d / h2)
            sum_w = sum_w + weight
            sum_v = sum_v + weight * src.at(qy, qx, c~)
          }
        }
        out.set(
          y,
          x,
          if sum_w > 0.0 {
            sum_v / sum_w
          } else {
            src.at(y, x, c~)
          },
          c~,
        )
      }
    }
  }
  out
}

///|
/// Total-variation Chambolle denoising minimizing `0.5 ||u - f||^2 + weight * TV(u)`.
pub fn tv_denoise(
  src : @core.Mat,
  weight~ : Double = 10.0,
  iters~ : Int32 = 25,
) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  let tau = 0.125
  let lam = if weight > 1.0e-6 { weight } else { 1.0 }
  for c in 0..<ch {
    let px = Array::make(h * w, 0.0)
    let py = Array::make(h * w, 0.0)
    for _it in 0..<iters {
      let u = Array::make(h * w, 0.0)
      for y in 0..<h {
        for x in 0..<w {
          let i = y * w + x
          let dx = px[i] - (if x > 0 { px[i - 1] } else { 0.0 })
          let dy = py[i] - (if y > 0 { py[i - w] } else { 0.0 })
          u[i] = src.at(y, x, c~) - lam * (dx + dy)
        }
      }
      for y in 0..<h {
        for x in 0..<w {
          let i = y * w + x
          let gx = if x + 1 < w { u[i + 1] - u[i] } else { 0.0 }
          let gy = if y + 1 < h { u[i + w] - u[i] } else { 0.0 }
          let norm = (gx * gx + gy * gy).sqrt()
          let denom = 1.0 + tau * norm / lam
          px[i] = (px[i] - tau * gx / lam) / denom
          py[i] = (py[i] - tau * gy / lam) / denom
        }
      }
    }
    for y in 0..<h {
      for x in 0..<w {
        let i = y * w + x
        let dx = px[i] - (if x > 0 { px[i - 1] } else { 0.0 })
        let dy = py[i] - (if y > 0 { py[i - w] } else { 0.0 })
        out.set(y, x, src.at(y, x, c~) - lam * (dx + dy), c~)
      }
    }
  }
  out
}

///|
/// Rolling-ball uneven background estimation and subtraction.
pub fn rolling_ball(
  src : @core.Mat,
  radius~ : Int32 = 3,
) -> (@core.Mat, @core.Mat) raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let bg = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  let fg = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  let r = radius.to_int()
  for y in 0..<h {
    for x in 0..<w {
      let mut min_v = 1.0e30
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
          if dx * dx + dy * dy <= r * r {
            let v = src.at(yy, xx, c=0)
            if v < min_v {
              min_v = v
            }
          }
        }
      }
      bg.set(y, x, min_v, c=0)
    }
  }
  for y in 0..<h {
    for x in 0..<w {
      let v = src.at(y, x, c=0) - bg.at(y, x, c=0)
      fg.set(y, x, if v > 0.0 { v } else { 0.0 }, c=0)
    }
  }
  (fg, bg)
}

///|
/// Iterative spatial Richardson-Lucy deconvolution with point-spread kernel `psf`.
pub fn richardson_lucy(
  observed : @core.Mat,
  psf : @core.Mat,
  iters~ : Int32 = 10,
) -> @core.Mat raise @core.Refused {
  let h = observed.rows.to_int()
  let w = observed.cols.to_int()
  let kh = psf.rows.to_int()
  let kw = psf.cols.to_int()
  let cy = kh / 2
  let cx = kw / 2
  let mut est = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let v = observed.at(y, x, c=0)
      est.set(y, x, if v > 1.0e-6 { v } else { 1.0e-6 }, c=0)
    }
  }
  let conv = fn(img : @core.Mat, flip : Bool) -> @core.Mat raise @core.Refused {
    let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
    for y in 0..<h {
      for x in 0..<w {
        let mut s = 0.0
        for ky in 0..<kh {
          let sy = y + (if flip { cy - ky } else { ky - cy })
          if sy < 0 || sy >= h {
            continue
          }
          for kx in 0..<kw {
            let sx = x + (if flip { cx - kx } else { kx - cx })
            if sx < 0 || sx >= w {
              continue
            }
            s = s + img.at(sy, sx, c=0) * psf.at(ky, kx, c=0)
          }
        }
        out.set(y, x, s, c=0)
      }
    }
    out
  }
  for _it in 0..<iters {
    let blurred = conv(est, false)
    let ratio = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
    for y in 0..<h {
      for x in 0..<w {
        let b = blurred.at(y, x, c=0)
        ratio.set(
          y,
          x,
          if b > 1.0e-9 {
            observed.at(y, x, c=0) / b
          } else {
            0.0
          },
          c=0,
        )
      }
    }
    let corr = conv(ratio, true)
    let next = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
    for y in 0..<h {
      for x in 0..<w {
        let v = est.at(y, x, c=0) * corr.at(y, x, c=0)
        next.set(y, x, if v > 0.0 { v } else { 0.0 }, c=0)
      }
    }
    est = next
  }
  est
}
