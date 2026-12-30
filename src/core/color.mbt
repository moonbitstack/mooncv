// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Color space conversion (`cvt_color`), trilinear 3D color LUT (`Lut3d`), and
// scientific pseudo-color palettes (`apply_colormap`).

///|
/// Color spaces supported by `cvt_color` (including perceptual `Oklab`/`Oklch`).
#derive(Eq, @debug.Debug)
pub(all) enum ColorSpace {
  Rgb
  Bgr
  Gray
  Hsv
  Hls
  Lab
  YCrCb
  Oklab
  LinearRgb
}

///|
fn to_rgb_pixel(
  src : Mat,
  y : Int32,
  x : Int32,
  from : ColorSpace,
) -> (Double, Double, Double) raise Refused {
  match from {
    Rgb => (src.at(y, x, c=0), src.at(y, x, c=1), src.at(y, x, c=2))
    Bgr => (src.at(y, x, c=2), src.at(y, x, c=1), src.at(y, x, c=0))
    Gray => {
      let g = src.at(y, x, c=0)
      (g, g, g)
    }
    LinearRgb => {
      let lin_to_srgb = fn(v : Double) -> Double {
        let u = v / 255.0
        let s = if u <= 0.0031308 {
          12.92 * u
        } else {
          1.055 * @math.pow(u, 1.0 / 2.4) - 0.055
        }
        s * 255.0
      }
      (
        lin_to_srgb(src.at(y, x, c=0)),
        lin_to_srgb(src.at(y, x, c=1)),
        lin_to_srgb(src.at(y, x, c=2)),
      )
    }
    Hsv => {
      let h = src.at(y, x, c=0) * 2.0
      let s = src.at(y, x, c=1) / 255.0
      let v = src.at(y, x, c=2)
      let c = v * s
      let hh = h / 60.0
      let x_val = c * (1.0 - (hh % 2.0 - 1.0).abs())
      let m = v - c
      let (r1, g1, b1) = if hh < 1.0 {
        (c, x_val, 0.0)
      } else if hh < 2.0 {
        (x_val, c, 0.0)
      } else if hh < 3.0 {
        (0.0, c, x_val)
      } else if hh < 4.0 {
        (0.0, x_val, c)
      } else if hh < 5.0 {
        (x_val, 0.0, c)
      } else {
        (c, 0.0, x_val)
      }
      (r1 + m, g1 + m, b1 + m)
    }
    YCrCb => {
      let yv = src.at(y, x, c=0)
      let cr = src.at(y, x, c=1) - 128.0
      let cb = src.at(y, x, c=2) - 128.0
      let r = yv + 1.403 * cr
      let g = yv - 0.714 * cr - 0.344 * cb
      let b = yv + 1.773 * cb
      (r, g, b)
    }
    _ => raise Channel("unsupported source color space")
  }
}

///|
/// Converts between color spaces on 8-bit scale `[0..255]`.
pub fn cvt_color(
  src : Mat,
  from : ColorSpace,
  to : ColorSpace,
) -> Mat raise Refused {
  if from == to {
    return src.clone()
  }
  let h = src.rows
  let w = src.cols
  let out_ch : Int32 = if to == Gray { 1 } else { 3 }
  let dst = Mat::zeros(h, w, channels=out_ch, depth=src.depth)
  for y = 0; y < h.to_int(); y = y + 1 {
    for x = 0; x < w.to_int(); x = x + 1 {
      let (r, g, b) = to_rgb_pixel(src, y, x, from)
      match to {
        Rgb => {
          dst.set(y, x, r, c=0)
          dst.set(y, x, g, c=1)
          dst.set(y, x, b, c=2)
        }
        Bgr => {
          dst.set(y, x, b, c=0)
          dst.set(y, x, g, c=1)
          dst.set(y, x, r, c=2)
        }
        Gray => {
          let gray = 0.299 * r + 0.587 * g + 0.114 * b
          dst.set(y, x, gray, c=0)
        }
        LinearRgb => {
          let srgb_to_lin = fn(v : Double) -> Double {
            let u = v / 255.0
            let lin = if u <= 0.04045 {
              u / 12.92
            } else {
              @math.pow((u + 0.055) / 1.055, 2.4)
            }
            lin * 255.0
          }
          dst.set(y, x, srgb_to_lin(r), c=0)
          dst.set(y, x, srgb_to_lin(g), c=1)
          dst.set(y, x, srgb_to_lin(b), c=2)
        }
        Hsv => {
          let rf = r / 255.0
          let gf = g / 255.0
          let bf = b / 255.0
          let vmax = @cmp.maximum(rf, @cmp.maximum(gf, bf))
          let vmin = @cmp.minimum(rf, @cmp.minimum(gf, bf))
          let diff = vmax - vmin
          let s = if vmax == 0.0 { 0.0 } else { diff / vmax }
          let mut hue = if diff == 0.0 {
            0.0
          } else if vmax == rf {
            60.0 * (gf - bf) / diff
          } else if vmax == gf {
            120.0 + 60.0 * (bf - rf) / diff
          } else {
            240.0 + 60.0 * (rf - gf) / diff
          }
          if hue < 0.0 {
            hue = hue + 360.0
          }
          dst.set(y, x, hue / 2.0, c=0)
          dst.set(y, x, s * 255.0, c=1)
          dst.set(y, x, vmax * 255.0, c=2)
        }
        Hls => {
          let rf = r / 255.0
          let gf = g / 255.0
          let bf = b / 255.0
          let vmax = @cmp.maximum(rf, @cmp.maximum(gf, bf))
          let vmin = @cmp.minimum(rf, @cmp.minimum(gf, bf))
          let l = 0.5 * (vmax + vmin)
          let diff = vmax - vmin
          let s = if diff == 0.0 {
            0.0
          } else if l < 0.5 {
            diff / (vmax + vmin)
          } else {
            diff / (2.0 - vmax - vmin)
          }
          let mut hue = if diff == 0.0 {
            0.0
          } else if vmax == rf {
            60.0 * (gf - bf) / diff
          } else if vmax == gf {
            120.0 + 60.0 * (bf - rf) / diff
          } else {
            240.0 + 60.0 * (rf - gf) / diff
          }
          if hue < 0.0 {
            hue = hue + 360.0
          }
          dst.set(y, x, hue / 2.0, c=0)
          dst.set(y, x, l * 255.0, c=1)
          dst.set(y, x, s * 255.0, c=2)
        }
        YCrCb => {
          let yv = 0.299 * r + 0.587 * g + 0.114 * b
          let cr = (r - yv) * 0.713 + 128.0
          let cb = (b - yv) * 0.564 + 128.0
          dst.set(y, x, yv, c=0)
          dst.set(y, x, cr, c=1)
          dst.set(y, x, cb, c=2)
        }
        Lab => {
          let col = @moonrgba.Color::srgb(r / 255.0, g / 255.0, b / 255.0).to_lab()
          let (l, a, bv) = col.components()
          dst.set(y, x, l * 255.0 / 100.0, c=0)
          dst.set(y, x, a + 128.0, c=1)
          dst.set(y, x, bv + 128.0, c=2)
        }
        Oklab => {
          let col = @moonrgba.Color::srgb(r / 255.0, g / 255.0, b / 255.0).to_oklab()
          let (l, a, bv) = col.components()
          dst.set(y, x, l, c=0)
          dst.set(y, x, a, c=1)
          dst.set(y, x, bv, c=2)
        }
      }
    }
  }
  dst
}

///|
/// 256-entry 1D intensity lookup table for fast per-channel tonal remapping.
pub struct Lut1d {
  table : Array[Double]
}

///|
/// Constructs an identity 256-entry 1D lookup table (`i -> i`).
pub fn Lut1d::identity() -> Lut1d {
  { table: Array::makei(256, fn(i) { i.to_double() }), }
}

///|
/// Constructs a 1D LUT from a 256-entry table.
pub fn Lut1d::from_array(table : Array[Double]) -> Lut1d raise Refused {
  if table.length() != 256 {
    raise Shape("Lut1d requires exactly 256 entries")
  }
  { table: table.copy(), }
}

///|
/// Applies the 1D LUT to every pixel and channel of `src`.
pub fn Lut1d::apply(self : Lut1d, src : Mat) -> Mat raise Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = Mat::zeros(h, w, channels=ch, depth=src.depth)
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        let idx = src.at(y, x, c~).round().to_int()
        let ci = if idx < 0 { 0 } else if idx > 255 { 255 } else { idx }
        out.set(y, x, self.table[ci], c~)
      }
    }
  }
  out
}

///|
/// Trilinear 3D RGB color lookup table of cube edge size `size`.
pub struct Lut3d {
  size : Int32
  table : Array[Double]
}

///|
/// Constructs an identity 3D color LUT with `size` nodes per axis.
pub fn Lut3d::identity(size : Int32) -> Lut3d raise Refused {
  if size < 2 {
    raise Shape("Lut3d::identity requires size >= 2")
  }
  let n = size.to_int()
  let table : Array[Double] = []
  let denom = (n - 1).to_double()
  for b in 0..<n {
    for g in 0..<n {
      for r in 0..<n {
        table.push(r.to_double() / denom * 255.0)
        table.push(g.to_double() / denom * 255.0)
        table.push(b.to_double() / denom * 255.0)
      }
    }
  }
  { size, table, }
}

///|
fn Lut3d::sample_rgb(
  self : Lut3d,
  r : Int32,
  g : Int32,
  b : Int32,
  c : Int32,
) -> Double {
  let n = self.size.to_int()
  self.table[((b * n + g) * n + r) * 3 + c]
}

///|
/// Applies trilinear 3D color LUT transformation to a 3-channel RGB `Mat`.
pub fn Lut3d::apply(self : Lut3d, src : Mat) -> Mat raise Refused {
  if src.channels < 3 {
    raise Channel("Lut3d::apply requires at least 3 channels")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let n = self.size.to_int()
  let scale = (n - 1).to_double() / 255.0
  let out = Mat::zeros(h, w, channels=3, depth=src.depth)
  for y in 0..<h {
    for x in 0..<w {
      let rf = src.at(y, x, c=0) * scale
      let gf = src.at(y, x, c=1) * scale
      let bf = src.at(y, x, c=2) * scale
      let r0 = if rf < 0.0 {
        0
      } else if rf >= (n - 1).to_double() {
        n - 2
      } else {
        rf.floor().to_int()
      }
      let g0 = if gf < 0.0 {
        0
      } else if gf >= (n - 1).to_double() {
        n - 2
      } else {
        gf.floor().to_int()
      }
      let b0 = if bf < 0.0 {
        0
      } else if bf >= (n - 1).to_double() {
        n - 2
      } else {
        bf.floor().to_int()
      }
      let dr = rf - r0.to_double()
      let dg = gf - g0.to_double()
      let db = bf - b0.to_double()
      for c in 0..<3 {
        let c000 = self.sample_rgb(r0, g0, b0, c)
        let c100 = self.sample_rgb(r0 + 1, g0, b0, c)
        let c010 = self.sample_rgb(r0, g0 + 1, b0, c)
        let c110 = self.sample_rgb(r0 + 1, g0 + 1, b0, c)
        let c001 = self.sample_rgb(r0, g0, b0 + 1, c)
        let c101 = self.sample_rgb(r0 + 1, g0, b0 + 1, c)
        let c011 = self.sample_rgb(r0, g0 + 1, b0 + 1, c)
        let c111 = self.sample_rgb(r0 + 1, g0 + 1, b0 + 1, c)
        let c00 = c000 * (1.0 - dr) + c100 * dr
        let c10 = c010 * (1.0 - dr) + c110 * dr
        let c01 = c001 * (1.0 - dr) + c101 * dr
        let c11 = c011 * (1.0 - dr) + c111 * dr
        let c0 = c00 * (1.0 - dg) + c10 * dg
        let c1 = c01 * (1.0 - dg) + c11 * dg
        out.set(y, x, c0 * (1.0 - db) + c1 * db, c~)
      }
    }
  }
  out
}

///|
/// Scientific pseudo-color palette kinds for heatmaps and depth visualization.
#derive(Eq, @debug.Debug)
pub(all) enum ColormapKind {
  Jet
  Inferno
  Gray
  Turbo
}

///|
/// Maps a single-channel grayscale `Mat` in `[0, 255]` into a 3-channel RGB heatmap.
pub fn apply_colormap(
  gray : Mat,
  kind~ : ColormapKind = Jet,
) -> Mat raise Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let out = Mat::zeros(h, w, channels=3, depth=U8)
  for y in 0..<h {
    for x in 0..<w {
      let t_raw = gray.at(y, x, c=0) / 255.0
      let t = if t_raw < 0.0 { 0.0 } else if t_raw > 1.0 { 1.0 } else { t_raw }
      let (r, g, b) = match kind {
        Gray => (t, t, t)
        Jet | Turbo => {
          let rv = 1.5 - (4.0 * t - 3.0).abs()
          let gv = 1.5 - (4.0 * t - 2.0).abs()
          let bv = 1.5 - (4.0 * t - 1.0).abs()
          let cl = fn(v : Double) -> Double {
            if v < 0.0 {
              0.0
            } else if v > 1.0 {
              1.0
            } else {
              v
            }
          }
          (cl(rv), cl(gv), cl(bv))
        }
        Inferno => (t, t * t, (1.0 - t) * t * 2.5)
      }
      out.set(y, x, r * 255.0, c=0)
      out.set(y, x, g * 255.0, c=1)
      out.set(y, x, b * 255.0, c=2)
    }
  }
  out
}
