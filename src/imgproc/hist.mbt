// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Histogram computation, global equalization, CLAHE (bilinear tile
// interpolation), histogram matching, and 1D Earth Mover's Distance.

///|
/// Computes a `bins`-bucket histogram over `[0, 256)` for single-channel `gray`.
pub fn calc_hist(
  gray : @core.Mat,
  bins~ : Int32 = 256,
) -> Array[Int32] raise @core.Refused {
  let b = if bins < 1 { 1 } else { bins.to_int() }
  let hist = Array::make(b, 0)
  for y in 0..<gray.rows.to_int() {
    for x in 0..<gray.cols.to_int() {
      let v = gray.at(y, x, c=0)
      let idx = (v * b.to_double() / 256.0).floor().to_int()
      let ci = if idx < 0 { 0 } else if idx >= b { b - 1 } else { idx }
      hist[ci] = hist[ci] + 1
    }
  }
  hist
}

///|
/// Applies global histogram equalization to a single-channel 8-bit scale `Mat`.
pub fn equalize_hist(gray : @core.Mat) -> @core.Mat raise @core.Refused {
  let hist = calc_hist(gray, bins=256)
  let total = (gray.rows * gray.cols).to_double()
  if total == 0.0 {
    return gray.clone()
  }
  let cdf = Array::make(256, 0.0)
  let mut acc = 0.0
  let mut cdf_min = -1.0
  for i in 0..<256 {
    acc = acc + hist[i].to_double()
    cdf[i] = acc
    if cdf_min < 0.0 && acc > 0.0 {
      cdf_min = acc
    }
  }
  let denom = total - cdf_min
  let out = @core.Mat::zeros(gray.rows, gray.cols, channels=1, depth=@core.U8)
  for y in 0..<gray.rows.to_int() {
    for x in 0..<gray.cols.to_int() {
      let v = gray.at(y, x, c=0).round().to_int()
      let ci = if v < 0 { 0 } else if v > 255 { 255 } else { v }
      let eq = if denom <= 0.0 {
        ci.to_double()
      } else {
        (cdf[ci] - cdf_min) * 255.0 / denom
      }
      out.set(y, x, eq)
    }
  }
  out
}

///|
/// Contrast-Limited Adaptive Histogram Equalization (CLAHE) with bilinear tile
/// interpolation (Zuiderveld, 1994).
pub fn clahe(
  gray : @core.Mat,
  config~ : @core.ClaheConfig = @core.ClaheConfig::default(),
) -> @core.Mat raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let gy = if config.grid_y.to_int() < 1 { 1 } else { config.grid_y.to_int() }
  let gx = if config.grid_x.to_int() < 1 { 1 } else { config.grid_x.to_int() }
  let bins = if config.bins.to_int() < 2 { 2 } else { config.bins.to_int() }
  let tile_h = (h + gy - 1) / gy
  let tile_w = (w + gx - 1) / gx
  let luts : Array[Array[Double]] = []
  for ty in 0..<gy {
    let y0 = ty * tile_h
    let y1 = if y0 + tile_h < h { y0 + tile_h } else { h }
    for tx in 0..<gx {
      let x0 = tx * tile_w
      let x1 = if x0 + tile_w < w { x0 + tile_w } else { w }
      let hist = Array::make(bins, 0.0)
      let mut cnt = 0.0
      for y in y0..<y1 {
        for x in x0..<x1 {
          let v = gray.at(y, x, c=0)
          let bi = (v * bins.to_double() / 256.0).floor().to_int()
          let ci = if bi < 0 { 0 } else if bi >= bins { bins - 1 } else { bi }
          hist[ci] = hist[ci] + 1.0
          cnt = cnt + 1.0
        }
      }
      if cnt > 0.0 {
        let clip = config.clip_limit * cnt / bins.to_double()
        let mut excess = 0.0
        for i in 0..<bins {
          if hist[i] > clip {
            excess = excess + (hist[i] - clip)
            hist[i] = clip
          }
        }
        let add = excess / bins.to_double()
        let lut = Array::make(bins, 0.0)
        let mut acc = 0.0
        for i in 0..<bins {
          acc = acc + hist[i] + add
          lut[i] = acc * 255.0 / cnt
        }
        luts.push(lut)
      } else {
        luts.push(Array::make(bins, 0.0))
      }
    }
  }
  let out = @core.Mat::zeros(gray.rows, gray.cols, channels=1, depth=@core.U8)
  for y in 0..<h {
    let fy = (y.to_double() + 0.5) / tile_h.to_double() - 0.5
    let ty0 = fy.floor().to_int()
    let wy = fy - ty0.to_double()
    let r0 = if ty0 < 0 { 0 } else if ty0 >= gy { gy - 1 } else { ty0 }
    let r1 = if ty0 + 1 < 0 {
      0
    } else if ty0 + 1 >= gy {
      gy - 1
    } else {
      ty0 + 1
    }
    for x in 0..<w {
      let fx = (x.to_double() + 0.5) / tile_w.to_double() - 0.5
      let tx0 = fx.floor().to_int()
      let wx = fx - tx0.to_double()
      let c0 = if tx0 < 0 { 0 } else if tx0 >= gx { gx - 1 } else { tx0 }
      let c1 = if tx0 + 1 < 0 {
        0
      } else if tx0 + 1 >= gx {
        gx - 1
      } else {
        tx0 + 1
      }
      let v = gray.at(y, x, c=0)
      let bi = (v * bins.to_double() / 256.0).floor().to_int()
      let ci = if bi < 0 { 0 } else if bi >= bins { bins - 1 } else { bi }
      let top = luts[r0 * gx + c0][ci] * (1.0 - wx) +
        luts[r0 * gx + c1][ci] * wx
      let bot = luts[r1 * gx + c0][ci] * (1.0 - wx) +
        luts[r1 * gx + c1][ci] * wx
      out.set(y, x, top * (1.0 - wy) + bot * wy)
    }
  }
  out
}

///|
/// Matches the intensity histogram of single-channel `src` to `reference`.
pub fn match_hist(
  src : @core.Mat,
  reference : @core.Mat,
) -> @core.Mat raise @core.Refused {
  let hs = calc_hist(src, bins=256)
  let hr = calc_hist(reference, bins=256)
  let ns = (src.rows * src.cols).to_double()
  let nr = (reference.rows * reference.cols).to_double()
  if ns == 0.0 || nr == 0.0 {
    return src.clone()
  }
  let cs = Array::make(256, 0.0)
  let cr = Array::make(256, 0.0)
  let mut as_ = 0.0
  let mut ar = 0.0
  for i in 0..<256 {
    as_ = as_ + hs[i].to_double() / ns
    ar = ar + hr[i].to_double() / nr
    cs[i] = as_
    cr[i] = ar
  }
  let lut = Array::make(256, 0.0)
  let mut j = 0
  for i in 0..<256 {
    while j < 255 && cr[j] < cs[i] {
      j = j + 1
    }
    lut[i] = j.to_double()
  }
  let out = @core.Mat::zeros(src.rows, src.cols, channels=1, depth=src.depth)
  for y in 0..<src.rows.to_int() {
    for x in 0..<src.cols.to_int() {
      let v = src.at(y, x, c=0).round().to_int()
      let ci = if v < 0 { 0 } else if v > 255 { 255 } else { v }
      out.set(y, x, lut[ci])
    }
  }
  out
}

///|
/// Computes the exact 1D Earth Mover's Distance (Wasserstein-1) between two
/// equal-length non-negative histograms.
pub fn emd_1d(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  let mut diff = 0.0
  let mut total = 0.0
  for i in 0..<n {
    diff = diff + (a[i] - b[i])
    total = total + diff.abs()
  }
  total
}

///|
/// Histogram comparison metrics matching OpenCV `compareHist`.
#derive(Eq, @debug.Debug)
pub(all) enum HistMetric {
  Corr
  ChiSqr
  Intersect
  Bhattacharyya
}

///|
/// Compares two equal-length histograms using `metric`.
pub fn hist_distance(
  a : ArrayView[Double],
  b : ArrayView[Double],
  metric~ : HistMetric = Corr,
) -> Double {
  let n = if a.length() < b.length() { a.length() } else { b.length() }
  if n == 0 {
    return 0.0
  }
  match metric {
    Corr => {
      let mut ma = 0.0
      let mut mb = 0.0
      for i in 0..<n {
        ma = ma + a[i]
        mb = mb + b[i]
      }
      ma = ma / n.to_double()
      mb = mb / n.to_double()
      let mut num = 0.0
      let mut da2 = 0.0
      let mut db2 = 0.0
      for i in 0..<n {
        let da = a[i] - ma
        let db = b[i] - mb
        num = num + da * db
        da2 = da2 + da * da
        db2 = db2 + db * db
      }
      let den = (da2 * db2).sqrt()
      if den < 1.0e-15 {
        0.0
      } else {
        num / den
      }
    }
    ChiSqr => {
      let mut s = 0.0
      for i in 0..<n {
        if a[i].abs() > 1.0e-15 {
          let d = a[i] - b[i]
          s = s + d * d / a[i]
        }
      }
      s
    }
    Intersect => {
      let mut s = 0.0
      for i in 0..<n {
        s = s + (if a[i] < b[i] { a[i] } else { b[i] })
      }
      s
    }
    Bhattacharyya => {
      let mut sa = 0.0
      let mut sb = 0.0
      let mut prod = 0.0
      for i in 0..<n {
        sa = sa + a[i]
        sb = sb + b[i]
        if a[i] > 0.0 && b[i] > 0.0 {
          prod = prod + (a[i] * b[i]).sqrt()
        }
      }
      if sa <= 0.0 || sb <= 0.0 {
        return 1.0
      }
      let bc = prod / (sa * sb).sqrt()
      let inside = 1.0 - bc
      if inside <= 0.0 {
        0.0
      } else {
        inside.sqrt()
      }
    }
  }
}

///|
/// Dynamic-range logarithmic intensity transform: `gain * log(1 + max(0, v))`.
pub fn log_transform(
  src : @core.Mat,
  gain~ : Double = 1.0,
) -> @core.Mat raise @core.Refused {
  let d = src.to_doubles()
  let out = Array::makei(d.length(), fn(i) {
    let v = if d[i] < 0.0 { 0.0 } else { d[i] }
    gain * @math.ln(1.0 + v)
  })
  @core.Mat::from_doubles(
    src.rows,
    src.cols,
    src.channels,
    out,
    depth=@core.F64,
  )
}

///|
/// Back-projects a normalized 1D histogram onto single-channel `src`.
pub fn back_project(
  src : @core.Mat,
  hist : ArrayView[Double],
  bins~ : Int32 = 256,
) -> @core.Mat raise @core.Refused {
  let b = if bins < 1 { 1 } else { bins.to_int() }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let v = src.at(y, x, c=0)
      let idx = (v * b.to_double() / 256.0).floor().to_int()
      let ci = if idx < 0 { 0 } else if idx >= b { b - 1 } else { idx }
      if ci < hist.length() {
        out.set(y, x, hist[ci])
      }
    }
  }
  out
}

///|
/// Bio-Inspired Multi-Exposure Fusion (BIMEF) low-light enhancement
/// (Ying et al., 2017) using illumination-weighted virtual exposure fusion.
pub fn bimef_enhance(
  src : @core.Mat,
  mu~ : Double = 0.5,
  a~ : Double = -0.3293,
  b~ : Double = 1.1258,
) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let lum = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let mut m = 0.0
      for c in 0..<ch {
        let v = src.at(y, x, c~) / 255.0
        if v > m {
          m = v
        }
      }
      lum.set(y, x, m)
    }
  }
  let illum = box_blur(lum, ksize=5)
  let out = @core.Mat::zeros(h, w, channels=ch, depth=src.depth)
  for y in 0..<h {
    for x in 0..<w {
      let t_raw = illum.at(y, x, c=0)
      let t = if t_raw < 1.0e-3 {
        1.0e-3
      } else if t_raw > 1.0 {
        1.0
      } else {
        t_raw
      }
      let wt = @math.pow(t, mu)
      let k = 1.0 / t
      let k_a = @math.pow(k, a)
      let beta = @math.exp((1.0 - k_a) * b)
      for c in 0..<ch {
        let v_raw = src.at(y, x, c~) / 255.0
        let v = if v_raw < 0.0 {
          0.0
        } else if v_raw > 1.0 {
          1.0
        } else {
          v_raw
        }
        let j = beta * @math.pow(v, k_a)
        let fused = wt * v + (1.0 - wt) * j
        let clamped = if fused < 0.0 {
          0.0
        } else if fused > 1.0 {
          1.0
        } else {
          fused
        }
        out.set(y, x, clamped * 255.0, c~)
      }
    }
  }
  out
}
