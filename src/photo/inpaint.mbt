// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Iterative neighbor-diffusion image hole inpainting for masked scratch and
// missing-region restoration.

///|
/// Fills masked pixels (`mask > 0`) by iterative weighted 4/8-neighbor diffusion
/// from known boundary pixels over `iters` sweeps.
pub fn inpaint_diffuse(
  src : @core.Mat,
  mask : @core.Mat,
  iters~ : Int32 = 24,
) -> @core.Mat raise @core.Refused {
  if src.rows != mask.rows || src.cols != mask.cols {
    raise @core.Shape("inpaint_diffuse requires matching image and mask dims")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = src.clone()
  let unknown = Array::makei(h * w, fn(i) {
    let y = i / w
    let x = i % w
    let m = mask.at(y, x, c=0) catch { _ => 0.0 }
    m > 0.0
  })
  let dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
  for _it in 0..<iters {
    for y in 0..<h {
      for x in 0..<w {
        if !unknown[y * w + x] {
          continue
        }
        let mut cnt = 0.0
        for c in 0..<ch {
          let mut sum = 0.0
          cnt = 0.0
          for d in dirs {
            let ny = y + d.0
            let nx = x + d.1
            if ny >= 0 && ny < h && nx >= 0 && nx < w {
              sum = sum + out.at(ny, nx, c~)
              cnt = cnt + 1.0
            }
          }
          if cnt > 0.0 {
            out.set(y, x, sum / cnt, c~)
          }
        }
      }
    }
  }
  out
}

///|
/// Fast-marching inspired boundary-band distance-weighted inpainting (Telea-style).
pub fn inpaint_telea(
  src : @core.Mat,
  mask : @core.Mat,
  radius~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  if src.rows != mask.rows || src.cols != mask.cols {
    raise @core.Shape("inpaint_telea requires matching image and mask dims")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let r = if radius < 1 { 1 } else { radius.to_int() }
  let out = src.clone()
  let known = Array::makei(h * w, fn(i) {
    let m = mask.at(i / w, i % w, c=0) catch { _ => 0.0 }
    m <= 0.0
  })
  let mut remaining = 0
  for k in known {
    if !k {
      remaining = remaining + 1
    }
  }
  let dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
  while remaining > 0 {
    let band : Array[(Int32, Int32)] = []
    for y in 0..<h {
      for x in 0..<w {
        if known[y * w + x] {
          continue
        }
        let mut touches_known = false
        for d in dirs {
          let ny = y + d.0
          let nx = x + d.1
          if ny >= 0 && ny < h && nx >= 0 && nx < w && known[ny * w + nx] {
            touches_known = true
            break
          }
        }
        if touches_known {
          band.push((y, x))
        }
      }
    }
    if band.is_empty() {
      break
    }
    for p in band {
      let y = p.0
      let x = p.1
      for c in 0..<ch {
        let mut num = 0.0
        let mut den = 0.0
        for dy in -r..<=r {
          let ny = y + dy
          if ny < 0 || ny >= h {
            continue
          }
          for dx in -r..<=r {
            let nx = x + dx
            if nx < 0 || nx >= w || !known[ny * w + nx] {
              continue
            }
            let d2 = (dy * dy + dx * dx).to_double()
            if d2 == 0.0 || d2 > (r * r).to_double() {
              continue
            }
            let wt = 1.0 / (d2 * d2.sqrt())
            num = num + wt * out.at(ny, nx, c~)
            den = den + wt
          }
        }
        if den > 0.0 {
          out.set(y, x, num / den, c~)
        }
      }
      known[y * w + x] = true
      remaining = remaining - 1
    }
  }
  out
}

///|
/// 2D fuzzy F-transform Gaussian-weighted hole reconstruction.
pub fn ftrans_inpaint(
  src : @core.Mat,
  mask : @core.Mat,
  radius~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  if src.rows != mask.rows || src.cols != mask.cols {
    raise @core.Shape("ftrans_inpaint requires matching image and mask dims")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let r = if radius < 1 { 1 } else { radius.to_int() }
  let sigma2 = 2.0 * (r.to_double() * 0.5) * (r.to_double() * 0.5)
  let out = src.clone()
  for y in 0..<h {
    for x in 0..<w {
      let m = mask.at(y, x, c=0) catch { _ => 0.0 }
      if m <= 0.0 {
        continue
      }
      for c in 0..<ch {
        let mut num = 0.0
        let mut den = 0.0
        for dy in -r..<=r {
          let ny = y + dy
          if ny < 0 || ny >= h {
            continue
          }
          for dx in -r..<=r {
            let nx = x + dx
            if nx < 0 || nx >= w {
              continue
            }
            let nm = mask.at(ny, nx, c=0) catch { _ => 0.0 }
            if nm > 0.0 {
              continue
            }
            let d2 = (dy * dy + dx * dx).to_double()
            let wt = @math.exp(-d2 / sigma2)
            num = num + wt * src.at(ny, nx, c~)
            den = den + wt
          }
        }
        if den > 0.0 {
          out.set(y, x, num / den, c~)
        }
      }
    }
  }
  out
}
