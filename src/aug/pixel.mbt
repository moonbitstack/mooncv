// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Deterministic image augmentation primitives (MixUp, CutMix, Gaussian noise).

///|
/// Linearly mixes two same-shaped images: `lam * a + (1 - lam) * b`.
pub fn mixup(
  a : @core.Mat,
  b : @core.Mat,
  lam : Double,
) -> @core.Mat raise @core.Refused {
  @core.add_weighted(a, lam, b, 1.0 - lam)
}

///|
/// Pastes rectangular patch `[x0..x1, y0..y1)` from `b` onto a clone of `a`.
pub fn cutmix(
  a : @core.Mat,
  b : @core.Mat,
  x0 : Int32,
  y0 : Int32,
  x1 : Int32,
  y1 : Int32,
) -> @core.Mat raise @core.Refused {
  if a.rows != b.rows || a.cols != b.cols || a.channels != b.channels {
    raise @core.Shape("cutmix requires matching image shapes")
  }
  let out = a.clone()
  let sy = if y0 < 0 { 0 } else { y0.to_int() }
  let ey = if y1 > a.rows { a.rows.to_int() } else { y1.to_int() }
  let sx = if x0 < 0 { 0 } else { x0.to_int() }
  let ex = if x1 > a.cols { a.cols.to_int() } else { x1.to_int() }
  for y in sy..<ey {
    for x in sx..<ex {
      for c in 0..<a.channels.to_int() {
        out.set(y, x, b.at(y, x, c~), c~)
      }
    }
  }
  out
}

///|
/// Adds deterministic seeded Gaussian noise with standard deviation `sigma`.
pub fn add_gaussian_noise(
  src : @core.Mat,
  sigma : Double,
  seed : BytesView,
) -> @core.Mat raise @core.Refused {
  let rng = @moonrand.seeded(seed)
  let d = src.to_doubles()
  let out = Array::makei(d.length(), fn(i) {
    let n = @moonrand.gauss(rng, mu=0.0, sigma~)
    let v = d[i] + n
    if src.depth == @core.Depth::U8 {
      if v < 0.0 {
        0.0
      } else if v > 255.0 {
        255.0
      } else {
        v
      }
    } else {
      v
    }
  })
  @core.Mat::from_doubles(
    src.rows,
    src.cols,
    src.channels,
    out,
    depth=src.depth,
  )
}

///|
/// Adds stateless cross-target deterministic Gaussian noise using `@moonrand/key.Key`
/// (Box-Muller transform keyed by pixel index).
pub fn add_gaussian_noise_key(
  src : @core.Mat,
  sigma : Double,
  rng_key : @key.Key,
) -> @core.Mat raise @core.Refused {
  let d = src.to_doubles()
  let two_pi = 6.283185307179586
  let out = Array::makei(d.length(), fn(i) {
    let idx = i.to_uint64()
    let u1_raw = rng_key.uniform_f64(idx * 2UL)
    let u1 = if u1_raw < 1.0e-12 { 1.0e-12 } else { u1_raw }
    let u2 = rng_key.uniform_f64(idx * 2UL + 1UL)
    let z = (-2.0 * @math.ln(u1)).sqrt() * @math.cos(two_pi * u2)
    let v = d[i] + z * sigma
    if src.depth == @core.Depth::U8 {
      if v < 0.0 {
        0.0
      } else if v > 255.0 {
        255.0
      } else {
        v
      }
    } else {
      v
    }
  })
  @core.Mat::from_doubles(
    src.rows,
    src.cols,
    src.channels,
    out,
    depth=src.depth,
  )
}

///|
fn clamp_pixel(v : Double, depth : @core.Depth) -> Double {
  if depth == @core.Depth::U8 {
    if v < 0.0 {
      0.0
    } else if v > 255.0 {
      255.0
    } else {
      v
    }
  } else {
    v
  }
}

///|
/// Stateless deterministic brightness, contrast, and saturation jitter driven
/// by `@moonrand/key.Key`.
pub fn color_jitter(
  src : @core.Mat,
  rng_key : @key.Key,
  brightness~ : Double = 0.2,
  contrast~ : Double = 0.2,
  saturation~ : Double = 0.2,
) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let b_fac = 1.0 + (rng_key.uniform_f64(0UL) * 2.0 - 1.0) * brightness
  let c_fac = 1.0 + (rng_key.uniform_f64(1UL) * 2.0 - 1.0) * contrast
  let s_fac = 1.0 + (rng_key.uniform_f64(2UL) * 2.0 - 1.0) * saturation
  let (mean, _) = @core.mean_std(src)
  let out = @core.Mat::zeros(h, w, channels=ch, depth=src.depth)
  for y in 0..<h {
    for x in 0..<w {
      if ch >= 3 {
        let r = (src.at(y, x, c=0) * b_fac - mean) * c_fac + mean
        let g = (src.at(y, x, c=1) * b_fac - mean) * c_fac + mean
        let b = (src.at(y, x, c=2) * b_fac - mean) * c_fac + mean
        let luma = 0.299 * r + 0.587 * g + 0.114 * b
        out.set(y, x, clamp_pixel(luma + (r - luma) * s_fac, src.depth), c=0)
        out.set(y, x, clamp_pixel(luma + (g - luma) * s_fac, src.depth), c=1)
        out.set(y, x, clamp_pixel(luma + (b - luma) * s_fac, src.depth), c=2)
        for c in 3..<ch {
          out.set(y, x, src.at(y, x, c~), c~)
        }
      } else {
        for c in 0..<ch {
          let v = (src.at(y, x, c~) * b_fac - mean) * c_fac + mean
          out.set(y, x, clamp_pixel(v, src.depth), c~)
        }
      }
    }
  }
  out
}

///|
/// Fourier Domain Adaptation (`FDA`): swaps the low-frequency amplitude block
/// of `src` with `target` while preserving the phase spectrum of `src`.
pub fn fda_adapt(
  src : @core.Mat,
  target : @core.Mat,
  beta~ : Double = 0.05,
) -> @core.Mat raise @core.Refused {
  if src.rows != target.rows ||
    src.cols != target.cols ||
    src.channels != target.channels {
    raise @core.Shape("fda_adapt requires matching src and target shapes")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let b = if beta < 0.0 { 0.0 } else if beta > 0.5 { 0.5 } else { beta }
  let min_hw = if h < w { h } else { w }
  let bh = (min_hw.to_double() * b).floor().to_int()
  let two_pi = 6.283185307179586
  let out = @core.Mat::zeros(h, w, channels=ch, depth=src.depth)
  let s_re = Array::make(h * w, 0.0)
  let s_im = Array::make(h * w, 0.0)
  let t_re = Array::make(h * w, 0.0)
  let t_im = Array::make(h * w, 0.0)
  for c in 0..<ch {
    for u in 0..<h {
      for v in 0..<w {
        let mut sr = 0.0
        let mut si = 0.0
        let mut tr = 0.0
        let mut ti = 0.0
        for y in 0..<h {
          for x in 0..<w {
            let ang = -two_pi *
              (
                (u * y).to_double() / h.to_double() +
                (v * x).to_double() / w.to_double()
              )
            let ca = @math.cos(ang)
            let sa = @math.sin(ang)
            let sv = src.at(y, x, c~)
            let tv = target.at(y, x, c~)
            sr = sr + sv * ca
            si = si + sv * sa
            tr = tr + tv * ca
            ti = ti + tv * sa
          }
        }
        let idx = u * w + v
        let is_low = (u <= bh || u >= h - bh) && (v <= bh || v >= w - bh)
        if is_low {
          let s_mag = (sr * sr + si * si).sqrt()
          let t_mag = (tr * tr + ti * ti).sqrt()
          let scale = if s_mag > 1.0e-12 { t_mag / s_mag } else { 0.0 }
          s_re[idx] = sr * scale
          s_im[idx] = si * scale
          if s_mag <= 1.0e-12 {
            s_re[idx] = t_mag
          }
        } else {
          s_re[idx] = sr
          s_im[idx] = si
        }
        t_re[idx] = tr
        t_im[idx] = ti
      }
    }
    let inv_n = 1.0 / (h * w).to_double()
    for y in 0..<h {
      for x in 0..<w {
        let mut acc = 0.0
        for u in 0..<h {
          for v in 0..<w {
            let ang = two_pi *
              (
                (u * y).to_double() / h.to_double() +
                (v * x).to_double() / w.to_double()
              )
            let idx = u * w + v
            acc = acc + s_re[idx] * @math.cos(ang) - s_im[idx] * @math.sin(ang)
          }
        }
        out.set(y, x, clamp_pixel(acc * inv_n, src.depth), c~)
      }
    }
  }
  ignore(t_re)
  ignore(t_im)
  out
}

///|
/// Applies directional linear motion blur of kernel length `ksize` and angle `angle_rad`.
pub fn motion_blur(
  src : @core.Mat,
  ksize : Int32,
  angle_rad : Double,
) -> @core.Mat raise @core.Refused {
  let k = if ksize < 1 { 1 } else { ksize.to_int() }
  if k == 1 {
    return src.clone()
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let dx = @math.cos(angle_rad)
  let dy = @math.sin(angle_rad)
  let half = 0.5 * (k - 1).to_double()
  let inv_k = 1.0 / k.to_double()
  let out = @core.Mat::zeros(h, w, channels=ch, depth=src.depth)
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        let mut sum = 0.0
        for i in 0..<k {
          let t = i.to_double() - half
          let sx = @core.border_index(
            (x.to_double() + t * dx).round().to_int(),
            w,
            @core.Replicate,
          )
          let sy = @core.border_index(
            (y.to_double() + t * dy).round().to_int(),
            h,
            @core.Replicate,
          )
          sum = sum + src.at(sy, sx, c~)
        }
        out.set(y, x, clamp_pixel(sum * inv_k, src.depth), c~)
      }
    }
  }
  out
}

///|
/// Adds stateless deterministic shot (Poisson-approximated) noise using `rng_key`.
pub fn add_poisson_noise(
  src : @core.Mat,
  rng_key : @key.Key,
  scale~ : Double = 1.0,
) -> @core.Mat raise @core.Refused {
  let d = src.to_doubles()
  let two_pi = 6.283185307179586
  let s = if scale > 0.0 { scale } else { 1.0 }
  let out = Array::makei(d.length(), fn(i) {
    let lam = if d[i] > 0.0 { d[i] } else { 0.0 }
    let idx = i.to_uint64()
    let u1_raw = rng_key.uniform_f64(idx * 2UL)
    let u1 = if u1_raw < 1.0e-12 { 1.0e-12 } else { u1_raw }
    let u2 = rng_key.uniform_f64(idx * 2UL + 1UL)
    let z = (-2.0 * @math.ln(u1)).sqrt() * @math.cos(two_pi * u2)
    clamp_pixel(lam + z * lam.sqrt() * s, src.depth)
  })
  @core.Mat::from_doubles(
    src.rows,
    src.cols,
    src.channels,
    out,
    depth=src.depth,
  )
}

///|
/// Applies a soft directional shadow ramp parameterized by `rng_key`.
pub fn random_shadow(
  src : @core.Mat,
  rng_key : @key.Key,
  strength~ : Double = 0.4,
) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let split_x = (rng_key.uniform_f64(0UL) * w.to_double()).to_int()
  let slope = (rng_key.uniform_f64(1UL) - 0.5) * 0.5
  let dark = 1.0 -
    (if strength < 0.0 {
      0.0
    } else if strength > 0.95 {
      0.95
    } else {
      strength
    })
  let out = @core.Mat::zeros(h, w, channels=ch, depth=src.depth)
  for y in 0..<h {
    let bound = split_x.to_double() +
      slope * (y.to_double() - 0.5 * h.to_double())
    for x in 0..<w {
      let factor = if x.to_double() > bound { dark } else { 1.0 }
      for c in 0..<ch {
        out.set(y, x, clamp_pixel(src.at(y, x, c~) * factor, src.depth), c~)
      }
    }
  }
  out
}
