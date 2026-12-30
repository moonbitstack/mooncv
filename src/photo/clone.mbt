// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// White-balance normalization, contrast-preserving decolorization, and
// non-photorealistic oil-painting stylization.

///|
/// Gray-world automatic white balance scaling each channel toward the global mean.
pub fn grayworld_wb(src : @core.Mat) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  let n = (h * w).to_double()
  let means = Array::make(ch, 0.0)
  let mut global = 0.0
  for c in 0..<ch {
    let mut s = 0.0
    for y in 0..<h {
      for x in 0..<w {
        s = s + src.at(y, x, c~)
      }
    }
    means[c] = s / n
    global = global + means[c]
  }
  global = global / ch.to_double()
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        let gain = if means[c] > 1.0e-6 { global / means[c] } else { 1.0 }
        let v = src.at(y, x, c~) * gain
        let clamped = if v < 0.0 { 0.0 } else if v > 255.0 { 255.0 } else { v }
        out.set(y, x, clamped, c~)
      }
    }
  }
  out
}

///|
/// Simple per-channel min-max stretch white balance into `[0, 255]`.
pub fn simple_wb(src : @core.Mat) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  for c in 0..<ch {
    let mut lo = 1.0e30
    let mut hi = -1.0e30
    for y in 0..<h {
      for x in 0..<w {
        let v = src.at(y, x, c~)
        if v < lo {
          lo = v
        }
        if v > hi {
          hi = v
        }
      }
    }
    let span = hi - lo
    for y in 0..<h {
      for x in 0..<w {
        let v = if span > 1.0e-9 {
          (src.at(y, x, c~) - lo) * 255.0 / span
        } else {
          0.0
        }
        out.set(y, x, v, c~)
      }
    }
  }
  out
}

///|
/// Contrast-preserving decolorization blending luminance and chrominance spread.
pub fn decolor(src : @core.Mat) -> @core.Mat raise @core.Refused {
  if src.channels < 3 {
    return src.clone()
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let r = src.at(y, x, c=0)
      let g = src.at(y, x, c=1)
      let b = src.at(y, x, c=2)
      let lum = 0.299 * r + 0.587 * g + 0.114 * b
      let max_c = if r >= g && r >= b { r } else if g >= b { g } else { b }
      let min_c = if r <= g && r <= b { r } else if g <= b { g } else { b }
      let boost = 0.25 * (max_c - min_c) * (if r >= b { 1.0 } else { -1.0 })
      let v = lum + boost
      let clamped = if v < 0.0 { 0.0 } else if v > 255.0 { 255.0 } else { v }
      out.set(y, x, clamped, c=0)
    }
  }
  out
}

///|
/// Oil-painting stylization taking the average color of the dominant intensity bin.
pub fn oil_paint(
  src : @core.Mat,
  radius~ : Int32 = 2,
  levels~ : Int32 = 8,
) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  let r = radius.to_int()
  let lv = if levels > 1 { levels.to_int() } else { 2 }
  for y in 0..<h {
    for x in 0..<w {
      let cnt = Array::make(lv, 0)
      let sum_c = Array::make(lv * ch, 0.0)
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
          let mut lum = 0.0
          for c in 0..<ch {
            lum = lum + src.at(yy, xx, c~)
          }
          lum = lum / ch.to_double()
          let bin = (lum / 255.0 * (lv - 1).to_double()).round().to_int()
          let bi = if bin < 0 { 0 } else if bin >= lv { lv - 1 } else { bin }
          cnt[bi] = cnt[bi] + 1
          for c in 0..<ch {
            sum_c[bi * ch + c] = sum_c[bi * ch + c] + src.at(yy, xx, c~)
          }
        }
      }
      let mut best_b = 0
      for b = 1; b < lv; b = b + 1 {
        if cnt[b] > cnt[best_b] {
          best_b = b
        }
      }
      let n = cnt[best_b].to_double()
      for c in 0..<ch {
        out.set(
          y,
          x,
          if n > 0.0 {
            sum_c[best_b * ch + c] / n
          } else {
            0.0
          },
          c~,
        )
      }
    }
  }
  out
}

///|
/// Poisson gradient-domain seamless cloning (Pérez et al., 2003) placing `src`
/// onto `dst` centered at `(center_x, center_y)` within nonzero `mask`.
pub fn seamless_clone(
  src : @core.Mat,
  dst : @core.Mat,
  mask : @core.Mat,
  center_x : Int32,
  center_y : Int32,
  mixed~ : Bool = false,
  iters~ : Int32 = 80,
) -> @core.Mat raise @core.Refused {
  let sh = src.rows.to_int()
  let sw = src.cols.to_int()
  let dh = dst.rows.to_int()
  let dw = dst.cols.to_int()
  let ch = dst.channels.to_int()
  let ox = center_x.to_int() - sw / 2
  let oy = center_y.to_int() - sh / 2
  let out = dst.clone()
  let active : Array[(Int32, Int32)] = []
  let inside = Array::make(sh * sw, false)
  for sy in 0..<sh {
    let dy = oy + sy
    if dy <= 0 || dy >= dh - 1 {
      continue
    }
    for sx in 0..<sw {
      let dx = ox + sx
      if dx <= 0 || dx >= dw - 1 {
        continue
      }
      if mask.at(sy, sx, c=0) > 0.0 {
        inside[sy * sw + sx] = true
        active.push((sy, sx))
      }
    }
  }
  let dirs : Array[(Int32, Int32)] = [(-1, 0), (1, 0), (0, -1), (0, 1)]
  for c in 0..<ch {
    let sc = if c < src.channels.to_int() { c } else { 0 }
    let rhs = Array::make(active.length(), 0.0)
    for i in 0..<active.length() {
      let (sy, sx) = active[i]
      let dy = oy + sy
      let dx = ox + sx
      let p_src = src.at(sy, sx, c=sc)
      let p_dst = dst.at(dy, dx, c~)
      let mut div = 0.0
      for d in dirs {
        let nsy = sy + d.0
        let nsx = sx + d.1
        let ndy = dy + d.0
        let ndx = dx + d.1
        let g_src = if nsy >= 0 && nsy < sh && nsx >= 0 && nsx < sw {
          p_src - src.at(nsy, nsx, c=sc)
        } else {
          0.0
        }
        let g_dst = p_dst - dst.at(ndy, ndx, c~)
        let chosen = if mixed && g_dst.abs() > g_src.abs() {
          g_dst
        } else {
          g_src
        }
        div = div + chosen
        if nsy < 0 ||
          nsy >= sh ||
          nsx < 0 ||
          nsx >= sw ||
          !inside[nsy * sw + nsx] {
          div = div + dst.at(ndy, ndx, c~)
        }
      }
      rhs[i] = div
    }
    for _it in 0..<iters.to_int() {
      for i in 0..<active.length() {
        let (sy, sx) = active[i]
        let dy = oy + sy
        let dx = ox + sx
        let mut nb = 0.0
        for d in dirs {
          let nsy = sy + d.0
          let nsx = sx + d.1
          if nsy >= 0 &&
            nsy < sh &&
            nsx >= 0 &&
            nsx < sw &&
            inside[nsy * sw + nsx] {
            nb = nb + out.at(dy + d.0, dx + d.1, c~)
          }
        }
        let next_v = (rhs[i] + nb) * 0.25
        let clamped = if next_v < 0.0 {
          0.0
        } else if next_v > 255.0 {
          255.0
        } else {
          next_v
        }
        out.set(dy, dx, clamped, c~)
      }
    }
  }
  out
}
