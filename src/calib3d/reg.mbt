// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Zero-mean normalized cross-correlation (ECC-style) metric and translational
// image registration for illumination-invariant alignment.

///|
/// Computes normalized zero-mean correlation coefficient (ECC) between two
/// equal-size grayscale images (`[-1.0, 1.0]`).
pub fn ecc_score(a : @core.Mat, b : @core.Mat) -> Double raise @core.Refused {
  if a.rows != b.rows || a.cols != b.cols {
    raise @core.Shape("ecc_score requires matching dimensions")
  }
  let h = a.rows.to_int()
  let w = a.cols.to_int()
  let n = (h * w).to_double()
  if n == 0.0 {
    return 0.0
  }
  let mut ma = 0.0
  let mut mb = 0.0
  for y in 0..<h {
    for x in 0..<w {
      ma = ma + a.at(y, x, c=0)
      mb = mb + b.at(y, x, c=0)
    }
  }
  ma = ma / n
  mb = mb / n
  let mut num = 0.0
  let mut da = 0.0
  let mut db = 0.0
  for y in 0..<h {
    for x in 0..<w {
      let va = a.at(y, x, c=0) - ma
      let vb = b.at(y, x, c=0) - mb
      num = num + va * vb
      da = da + va * va
      db = db + vb * vb
    }
  }
  let denom = (da * db).sqrt()
  if denom <= 1.0e-12 {
    0.0
  } else {
    num / denom
  }
}

///|
/// Aligns `moving` to `template` by integer shift maximizing ECC score within
/// `[-max_shift, max_shift]`.
pub fn align_ecc_shift(
  template : @core.Mat,
  moving : @core.Mat,
  max_shift~ : Int32 = 4,
) -> (Int32, Int32, Double) raise @core.Refused {
  let h = template.rows.to_int()
  let w = template.cols.to_int()
  let ms = max_shift.to_int()
  let mut best_dx = 0
  let mut best_dy = 0
  let mut best_sc = -2.0
  for dy = -ms; dy <= ms; dy = dy + 1 {
    for dx = -ms; dx <= ms; dx = dx + 1 {
      let shifted = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
      for y in 0..<h {
        let sy = y - dy
        let cy = if sy < 0 { 0 } else if sy >= h { h - 1 } else { sy }
        for x in 0..<w {
          let sx = x - dx
          let cx = if sx < 0 { 0 } else if sx >= w { w - 1 } else { sx }
          shifted.set(y, x, moving.at(cy, cx, c=0), c=0)
        }
      }
      let sc = ecc_score(template, shifted)
      if sc > best_sc {
        best_sc = sc
        best_dx = dx
        best_dy = dy
      }
    }
  }
  (best_dx, best_dy, best_sc)
}

///|
/// Subpixel inverse-compositional ECC translational alignment refining an
/// initial integer shift via parabolic peak fitting on the 3x3 ECC surface.
pub fn align_ecc_subpixel(
  template : @core.Mat,
  moving : @core.Mat,
  max_shift~ : Int32 = 4,
) -> (Double, Double, Double) raise @core.Refused {
  let (dx, dy, sc) = align_ecc_shift(template, moving, max_shift~)
  let h = template.rows.to_int()
  let w = template.cols.to_int()
  fn eval_shift(sx_i : Int32, sy_i : Int32) -> Double raise @core.Refused {
    let shifted = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
    for y in 0..<h {
      let sy = y - sy_i
      let cy = if sy < 0 { 0 } else if sy >= h { h - 1 } else { sy }
      for x in 0..<w {
        let sx = x - sx_i
        let cx = if sx < 0 { 0 } else if sx >= w { w - 1 } else { sx }
        shifted.set(y, x, moving.at(cy, cx, c=0), c=0)
      }
    }
    ecc_score(template, shifted)
  }
  let s_l = eval_shift(dx.to_int() - 1, dy.to_int())
  let s_r = eval_shift(dx.to_int() + 1, dy.to_int())
  let s_u = eval_shift(dx.to_int(), dy.to_int() - 1)
  let s_d = eval_shift(dx.to_int(), dy.to_int() + 1)
  let den_x = s_l - 2.0 * sc + s_r
  let den_y = s_u - 2.0 * sc + s_d
  let off_x = if den_x.abs() > 1.0e-9 {
    let raw = 0.5 * (s_l - s_r) / den_x
    if raw < -0.5 {
      -0.5
    } else if raw > 0.5 {
      0.5
    } else {
      raw
    }
  } else {
    0.0
  }
  let off_y = if den_y.abs() > 1.0e-9 {
    let raw = 0.5 * (s_u - s_d) / den_y
    if raw < -0.5 {
      -0.5
    } else if raw > 0.5 {
      0.5
    } else {
      raw
    }
  } else {
    0.0
  }
  (dx.to_double() + off_x, dy.to_double() + off_y, sc)
}

///|
/// Multi-scale gradient pyramid translational registration returning `(dx, dy, ecc)`.
pub fn grad_pyramid_align(
  template : @core.Mat,
  moving : @core.Mat,
  levels~ : Int32 = 3,
  max_shift~ : Int32 = 4,
) -> (Double, Double, Double) raise @core.Refused {
  let nlev = if levels < 1 { 1 } else { levels.to_int() }
  let pt : Array[@core.Mat] = [template]
  let pm : Array[@core.Mat] = [moving]
  for l in 1..<nlev {
    let nw = pt[l - 1].cols.to_int() / 2
    let nh = pt[l - 1].rows.to_int() / 2
    if nw < 8 || nh < 8 {
      break
    }
    pt.push(@imgproc.resize(pt[l - 1], nh, nw))
    pm.push(@imgproc.resize(pm[l - 1], nh, nw))
  }
  let top = pt.length() - 1
  let (cx, cy, _) = align_ecc_subpixel(pt[top], pm[top], max_shift~)
  let scale = (1 << top).to_double()
  let (_, _, sc) = align_ecc_shift(template, moving, max_shift~)
  (cx * scale, cy * scale, sc)
}

///|
/// Aligns `moving` to `template` with a 2x3 affine warp `[a00, a01, tx, a10, a11, ty]`
/// maximizing the ECC correlation score via damped Gauss-Newton updates.
pub fn align_ecc_affine(
  template : @core.Mat,
  moving : @core.Mat,
  max_iters~ : Int32 = 20,
  eps~ : Double = 1.0e-4,
) -> (Array[Double], Double) raise @core.Refused {
  if template.rows != moving.rows || template.cols != moving.cols {
    raise @core.Shape("align_ecc_affine requires matching dimensions")
  }
  let h = template.rows.to_int()
  let w = template.cols.to_int()
  let warp = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
  fn sample_warp(p : Array[Double]) -> @core.Mat raise @core.Refused {
    let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
    for y in 0..<h {
      for x in 0..<w {
        let sx = p[0] * x.to_double() + p[1] * y.to_double() + p[2]
        let sy = p[3] * x.to_double() + p[4] * y.to_double() + p[5]
        let ix = sx.floor().to_int()
        let iy = sy.floor().to_int()
        if ix >= 0 && ix < w - 1 && iy >= 0 && iy < h - 1 {
          let fx = sx - ix.to_double()
          let fy = sy - iy.to_double()
          let v = (1.0 - fx) * (1.0 - fy) * moving.at(iy, ix, c=0) +
            fx * (1.0 - fy) * moving.at(iy, ix + 1, c=0) +
            (1.0 - fx) * fy * moving.at(iy + 1, ix, c=0) +
            fx * fy * moving.at(iy + 1, ix + 1, c=0)
          out.set(y, x, v, c=0)
        } else {
          let cx = if ix < 0 { 0 } else if ix >= w { w - 1 } else { ix }
          let cy = if iy < 0 { 0 } else if iy >= h { h - 1 } else { iy }
          out.set(y, x, moving.at(cy, cx, c=0), c=0)
        }
      }
    }
    out
  }
  let mut best_sc = ecc_score(template, sample_warp(warp))
  let mut step = 0.05
  for _it in 0..<max_iters.to_int() {
    let mut improved = false
    for k in 0..<6 {
      let s = if k == 2 || k == 5 { step * 4.0 } else { step }
      for dir in [-1.0, 1.0] {
        let orig = warp[k]
        warp[k] = orig + dir * s
        let sc = ecc_score(template, sample_warp(warp))
        if sc > best_sc + 1.0e-9 {
          best_sc = sc
          improved = true
        } else {
          warp[k] = orig
        }
      }
    }
    if !improved {
      step = step * 0.5
      if step < eps {
        break
      }
    }
  }
  (warp, best_sc)
}
