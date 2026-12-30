// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Multi-exposure fusion (Mertens), median-threshold-bitmap alignment (AlignMTB),
// and global tone mapping operators (Reinhard, Drago).

///|
/// Shifts image `src` by integer offset `(dx, dy)` with clamped edges.
fn shift_mat(
  src : @core.Mat,
  dx : Int32,
  dy : Int32,
) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  for y in 0..<h {
    let sy = if y - dy < 0 { 0 } else if y - dy >= h { h - 1 } else { y - dy }
    for x in 0..<w {
      let sx = if x - dx < 0 { 0 } else if x - dx >= w { w - 1 } else { x - dx }
      for c in 0..<ch {
        out.set(y, x, src.at(sy, sx, c~), c~)
      }
    }
  }
  out
}

///|
/// Estimates integer translational shift `(dx, dy)` between two exposures by
/// minimizing median-threshold bitmap XOR error within `[-max_shift, max_shift]`.
pub fn align_mtb(
  base : @core.Mat,
  target : @core.Mat,
  max_shift~ : Int32 = 4,
) -> (Int32, Int32) raise @core.Refused {
  let h = base.rows.to_int()
  let w = base.cols.to_int()
  let med_bits = fn(img : @core.Mat) -> Array[Bool] raise @core.Refused {
    let vals : Array[Double] = []
    for y in 0..<h {
      for x in 0..<w {
        vals.push(img.at(y, x, c=0))
      }
    }
    vals.sort()
    let med = vals[vals.length() / 2]
    let bits = Array::make(h * w, false)
    for y in 0..<h {
      for x in 0..<w {
        bits[y * w + x] = img.at(y, x, c=0) > med
      }
    }
    bits
  }
  let b0 = med_bits(base)
  let b1 = med_bits(target)
  let mut best_err = h * w + 1
  let mut best_dx = 0
  let mut best_dy = 0
  let ms = max_shift.to_int()
  for dy = -ms; dy <= ms; dy = dy + 1 {
    for dx = -ms; dx <= ms; dx = dx + 1 {
      let mut err = 0
      for y in 0..<h {
        let sy = y - dy
        if sy < 0 || sy >= h {
          continue
        }
        for x in 0..<w {
          let sx = x - dx
          if sx < 0 || sx >= w {
            continue
          }
          if b0[y * w + x] != b1[sy * w + sx] {
            err = err + 1
          }
        }
      }
      if err < best_err {
        best_err = err
        best_dx = dx
        best_dy = dy
      }
    }
  }
  (best_dx, best_dy)
}

///|
/// Aligns a multi-exposure sequence to the first frame using `align_mtb`.
pub fn align_exposures(
  frames : Array[@core.Mat],
  max_shift~ : Int32 = 4,
) -> Array[@core.Mat] raise @core.Refused {
  if frames.length() == 0 {
    return []
  }
  let out : Array[@core.Mat] = [frames[0].clone()]
  for i = 1; i < frames.length(); i = i + 1 {
    let (dx, dy) = align_mtb(frames[0], frames[i], max_shift~)
    out.push(shift_mat(frames[i], dx, dy))
  }
  out
}

///|
/// Mertens exposure fusion weighting well-exposedness around mid-gray (0.5).
pub fn merge_mertens(
  frames : Array[@core.Mat],
  sigma~ : Double = 0.2,
) -> @core.Mat raise @core.Refused {
  if frames.length() == 0 {
    raise @core.Shape("merge_mertens requires at least one frame")
  }
  let h = frames[0].rows.to_int()
  let w = frames[0].cols.to_int()
  let ch = frames[0].channels.to_int()
  let out = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  let denom = 2.0 * sigma * sigma
  for y in 0..<h {
    for x in 0..<w {
      let mut w_sum = 0.0
      let acc = Array::make(ch, 0.0)
      for img in frames {
        let mut well = 1.0
        for c in 0..<ch {
          let v = img.at(y, x, c~) / 255.0
          let d = v - 0.5
          well = well * @math.exp(-(d * d) / denom)
        }
        w_sum = w_sum + well
        for c in 0..<ch {
          acc[c] = acc[c] + well * img.at(y, x, c~)
        }
      }
      for c in 0..<ch {
        out.set(y, x, if w_sum > 1.0e-12 { acc[c] / w_sum } else { 0.0 }, c~)
      }
    }
  }
  out
}

///|
/// Reinhard global photographic tone mapping `L_d = (L / (1 + L))^(1/gamma)`.
pub fn tonemap_reinhard(
  hdr : @core.Mat,
  gamma~ : Double = 1.0,
) -> @core.Mat raise @core.Refused {
  let h = hdr.rows.to_int()
  let w = hdr.cols.to_int()
  let ch = hdr.channels.to_int()
  let out = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  let inv_g = if gamma > 1.0e-6 { 1.0 / gamma } else { 1.0 }
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        let v = hdr.at(y, x, c~)
        let pos = if v > 0.0 { v } else { 0.0 }
        let mapped = @math.pow(pos / (1.0 + pos), inv_g)
        out.set(y, x, mapped, c~)
      }
    }
  }
  out
}

///|
/// Drago adaptive logarithmic tone mapping.
pub fn tonemap_drago(
  hdr : @core.Mat,
  bias~ : Double = 0.85,
) -> @core.Mat raise @core.Refused {
  let h = hdr.rows.to_int()
  let w = hdr.cols.to_int()
  let ch = hdr.channels.to_int()
  let out = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  let mut max_v = 1.0e-6
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        let v = hdr.at(y, x, c~)
        if v > max_v {
          max_v = v
        }
      }
    }
  }
  let p = @math.ln(bias) / @math.ln(0.5)
  let log10_max = @math.ln(max_v + 1.0) / @math.ln(10.0)
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        let v = hdr.at(y, x, c~)
        let pos = if v > 0.0 { v } else { 0.0 }
        let denom = @math.ln(2.0 + 8.0 * @math.pow(pos / max_v, p))
        let mapped = @math.ln(pos + 1.0) / (denom * log10_max)
        let clamped = if mapped < 0.0 {
          0.0
        } else if mapped > 1.0 {
          1.0
        } else {
          mapped
        }
        out.set(y, x, clamped, c~)
      }
    }
  }
  out
}

///|
/// Recovers the 256-entry log camera response curve `g(z)` via Debevec & Malik
/// (1997) regularized least squares given aligned 8-bit frames and `ln(exposure)`.
pub fn debevec_crf(
  frames : Array[@core.Mat],
  log_exposures : Array[Double],
  lambda~ : Double = 50.0,
) -> Array[Double] raise @core.Refused {
  let n_frames = frames.length()
  if n_frames == 0 || log_exposures.length() != n_frames {
    raise @core.Shape("debevec_crf requires matching frames and log_exposures")
  }
  let h = frames[0].rows.to_int()
  let w = frames[0].cols.to_int()
  let n_pix = h * w
  let g = Array::makei(256, fn(z) { (z.to_double() - 127.5) / 32.0 })
  let log_e = Array::make(n_pix, 0.0)
  let hat_w = fn(z : Int32) -> Double {
    let wt = if z <= 127 { z + 1 } else { 256 - z }
    wt.to_double()
  }
  for _it in 0..<20 {
    for p in 0..<n_pix {
      let y = p / w
      let x = p % w
      let mut num = 0.0
      let mut den = 0.0
      for j in 0..<n_frames {
        let z_raw = frames[j].at(y, x, c=0).round().to_int()
        let z = if z_raw < 0 { 0 } else if z_raw > 255 { 255 } else { z_raw }
        let wt = hat_w(z)
        num = num + wt * (g[z] - log_exposures[j])
        den = den + wt
      }
      if den > 0.0 {
        log_e[p] = num / den
      }
    }
    let data_num = Array::make(256, 0.0)
    let data_den = Array::make(256, 0.0)
    for j in 0..<n_frames {
      let dt = log_exposures[j]
      for p in 0..<n_pix {
        let y = p / w
        let x = p % w
        let z_raw = frames[j].at(y, x, c=0).round().to_int()
        let z = if z_raw < 0 { 0 } else if z_raw > 255 { 255 } else { z_raw }
        let wt = hat_w(z)
        data_num[z] = data_num[z] + wt * (log_e[p] + dt)
        data_den[z] = data_den[z] + wt
      }
    }
    let smooth = lambda * 0.01
    for z in 1..<255 {
      let wt = hat_w(z)
      let num = data_num[z] + smooth * wt * (g[z - 1] + g[z + 1])
      let den = data_den[z] + 2.0 * smooth * wt
      if den > 0.0 {
        g[z] = num / den
      }
    }
    let shift = g[128]
    for z in 0..<256 {
      g[z] = g[z] - shift
    }
  }
  g
}

///|
/// Mantiuk (2006) contrast-factor logarithmic tone mapping operator.
pub fn tonemap_mantiuk(
  hdr : @core.Mat,
  scale~ : Double = 0.7,
  saturation~ : Double = 1.0,
) -> @core.Mat raise @core.Refused {
  let h = hdr.rows.to_int()
  let w = hdr.cols.to_int()
  let ch = hdr.channels.to_int()
  let log_lum = Array::make(h * w, 0.0)
  let mut min_l = 1.0e30
  let mut max_l = -1.0e30
  for y in 0..<h {
    for x in 0..<w {
      let mut lum = 0.0
      for c in 0..<ch {
        let v = hdr.at(y, x, c~)
        lum = lum + (if v > 0.0 { v } else { 0.0 })
      }
      lum = lum / ch.to_double()
      let ll = @math.ln(1.0e-5 + lum)
      log_lum[y * w + x] = ll
      if ll < min_l {
        min_l = ll
      }
      if ll > max_l {
        max_l = ll
      }
    }
  }
  let span = if max_l - min_l > 1.0e-9 { max_l - min_l } else { 1.0 }
  let out = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let ll = log_lum[y * w + x]
      let orig_l = @math.exp(ll)
      let norm_l = (ll - min_l) / span
      let mapped_l = @math.pow(norm_l, scale)
      for c in 0..<ch {
        let v = hdr.at(y, x, c~)
        let ratio = if orig_l > 1.0e-6 { v / orig_l } else { 1.0 }
        let res = mapped_l *
          @math.pow(if ratio > 0.0 { ratio } else { 0.0 }, saturation)
        let clamped = if res < 0.0 {
          0.0
        } else if res > 1.0 {
          1.0
        } else {
          res
        }
        out.set(y, x, clamped, c~)
      }
    }
  }
  out
}
