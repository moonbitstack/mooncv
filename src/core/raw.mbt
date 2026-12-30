// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Raw camera frame conversions (NV12, NV21, I420, YV12, YUYV, UYVY) and
// Bayer demosaicing (bilinear and Malvar-He-Cutler edge-aware 5x5).

///|
fn clamp255(v : Double) -> Double {
  if v < 0.0 {
    0.0
  } else if v > 255.0 {
    255.0
  } else {
    v
  }
}

///|
fn yuv_to_rgb_tuple(
  y : Double,
  u : Double,
  v : Double,
) -> (Double, Double, Double) {
  let c = y - 16.0
  let d = u - 128.0
  let e = v - 128.0
  let r = clamp255(1.164 * c + 1.596 * e)
  let g = clamp255(1.164 * c - 0.392 * d - 0.813 * e)
  let b = clamp255(1.164 * c + 2.017 * d)
  (r, g, b)
}

///|
/// Converts an NV12 semi-planar buffer (`Y` plane followed by interleaved `UV`)
/// to a 3-channel `Rgb` `Mat`.
pub fn nv12_to_rgb(
  data : BytesView,
  height : Int32,
  width : Int32,
) -> Mat raise Refused {
  let h = height.to_int()
  let w = width.to_int()
  let need = h * w * 3 / 2
  if h <= 0 || w <= 0 || h % 2 != 0 || w % 2 != 0 || data.length() < need {
    raise Shape("invalid NV12 buffer size for \{height}x\{width}")
  }
  let y_size = h * w
  let dst = Mat::zeros(height, width, channels=3, depth=U8)
  for y in 0..<h {
    for x in 0..<w {
      let yv = data[y * w + x].to_int().to_double()
      let uv_idx = y_size + y / 2 * w + x / 2 * 2
      let u = data[uv_idx].to_int().to_double()
      let v = data[uv_idx + 1].to_int().to_double()
      let (r, g, b) = yuv_to_rgb_tuple(yv, u, v)
      dst.set(y, x, r, c=0)
      dst.set(y, x, g, c=1)
      dst.set(y, x, b, c=2)
    }
  }
  dst
}

///|
/// Converts an NV21 semi-planar buffer (`Y` plane followed by interleaved `VU`)
/// to a 3-channel `Rgb` `Mat`.
pub fn nv21_to_rgb(
  data : BytesView,
  height : Int32,
  width : Int32,
) -> Mat raise Refused {
  let h = height.to_int()
  let w = width.to_int()
  let need = h * w * 3 / 2
  if h <= 0 || w <= 0 || h % 2 != 0 || w % 2 != 0 || data.length() < need {
    raise Shape("invalid NV21 buffer size for \{height}x\{width}")
  }
  let y_size = h * w
  let dst = Mat::zeros(height, width, channels=3, depth=U8)
  for y in 0..<h {
    for x in 0..<w {
      let yv = data[y * w + x].to_int().to_double()
      let vu_idx = y_size + y / 2 * w + x / 2 * 2
      let v = data[vu_idx].to_int().to_double()
      let u = data[vu_idx + 1].to_int().to_double()
      let (r, g, b) = yuv_to_rgb_tuple(yv, u, v)
      dst.set(y, x, r, c=0)
      dst.set(y, x, g, c=1)
      dst.set(y, x, b, c=2)
    }
  }
  dst
}

///|
/// Converts an I420 planar buffer (`Y`, then `U`, then `V`) to a 3-channel `Rgb` `Mat`.
pub fn i420_to_rgb(
  data : BytesView,
  height : Int32,
  width : Int32,
) -> Mat raise Refused {
  let h = height.to_int()
  let w = width.to_int()
  let need = h * w * 3 / 2
  if h <= 0 || w <= 0 || h % 2 != 0 || w % 2 != 0 || data.length() < need {
    raise Shape("invalid I420 buffer size for \{height}x\{width}")
  }
  let y_size = h * w
  let uv_w = w / 2
  let uv_size = h / 2 * uv_w
  let dst = Mat::zeros(height, width, channels=3, depth=U8)
  for y in 0..<h {
    for x in 0..<w {
      let yv = data[y * w + x].to_int().to_double()
      let ci = y / 2 * uv_w + x / 2
      let u = data[y_size + ci].to_int().to_double()
      let v = data[y_size + uv_size + ci].to_int().to_double()
      let (r, g, b) = yuv_to_rgb_tuple(yv, u, v)
      dst.set(y, x, r, c=0)
      dst.set(y, x, g, c=1)
      dst.set(y, x, b, c=2)
    }
  }
  dst
}

///|
/// Converts a YV12 planar buffer (`Y`, then `V`, then `U`) to a 3-channel `Rgb` `Mat`.
pub fn yv12_to_rgb(
  data : BytesView,
  height : Int32,
  width : Int32,
) -> Mat raise Refused {
  let h = height.to_int()
  let w = width.to_int()
  let need = h * w * 3 / 2
  if h <= 0 || w <= 0 || h % 2 != 0 || w % 2 != 0 || data.length() < need {
    raise Shape("invalid YV12 buffer size for \{height}x\{width}")
  }
  let y_size = h * w
  let uv_w = w / 2
  let uv_size = h / 2 * uv_w
  let dst = Mat::zeros(height, width, channels=3, depth=U8)
  for y in 0..<h {
    for x in 0..<w {
      let yv = data[y * w + x].to_int().to_double()
      let ci = y / 2 * uv_w + x / 2
      let v = data[y_size + ci].to_int().to_double()
      let u = data[y_size + uv_size + ci].to_int().to_double()
      let (r, g, b) = yuv_to_rgb_tuple(yv, u, v)
      dst.set(y, x, r, c=0)
      dst.set(y, x, g, c=1)
      dst.set(y, x, b, c=2)
    }
  }
  dst
}

///|
/// Converts a packed `YUYV` (YUY2) buffer to a 3-channel `Rgb` `Mat`.
pub fn yuyv_to_rgb(
  data : BytesView,
  height : Int32,
  width : Int32,
) -> Mat raise Refused {
  let h = height.to_int()
  let w = width.to_int()
  if h <= 0 || w <= 0 || w % 2 != 0 || data.length() < h * w * 2 {
    raise Shape("invalid YUYV buffer size for \{height}x\{width}")
  }
  let dst = Mat::zeros(height, width, channels=3, depth=U8)
  for y in 0..<h {
    for x in 0..<(w / 2) {
      let base = (y * w + x * 2) * 2
      let y0 = data[base].to_int().to_double()
      let u = data[base + 1].to_int().to_double()
      let y1 = data[base + 2].to_int().to_double()
      let v = data[base + 3].to_int().to_double()
      let (r0, g0, b0) = yuv_to_rgb_tuple(y0, u, v)
      let (r1, g1, b1) = yuv_to_rgb_tuple(y1, u, v)
      dst.set(y, x * 2, r0, c=0)
      dst.set(y, x * 2, g0, c=1)
      dst.set(y, x * 2, b0, c=2)
      dst.set(y, x * 2 + 1, r1, c=0)
      dst.set(y, x * 2 + 1, g1, c=1)
      dst.set(y, x * 2 + 1, b1, c=2)
    }
  }
  dst
}

///|
/// Converts a packed `UYVY` buffer to a 3-channel `Rgb` `Mat`.
pub fn uyvy_to_rgb(
  data : BytesView,
  height : Int32,
  width : Int32,
) -> Mat raise Refused {
  let h = height.to_int()
  let w = width.to_int()
  if h <= 0 || w <= 0 || w % 2 != 0 || data.length() < h * w * 2 {
    raise Shape("invalid UYVY buffer size for \{height}x\{width}")
  }
  let dst = Mat::zeros(height, width, channels=3, depth=U8)
  for y in 0..<h {
    for x in 0..<(w / 2) {
      let base = (y * w + x * 2) * 2
      let u = data[base].to_int().to_double()
      let y0 = data[base + 1].to_int().to_double()
      let v = data[base + 2].to_int().to_double()
      let y1 = data[base + 3].to_int().to_double()
      let (r0, g0, b0) = yuv_to_rgb_tuple(y0, u, v)
      let (r1, g1, b1) = yuv_to_rgb_tuple(y1, u, v)
      dst.set(y, x * 2, r0, c=0)
      dst.set(y, x * 2, g0, c=1)
      dst.set(y, x * 2, b0, c=2)
      dst.set(y, x * 2 + 1, r1, c=0)
      dst.set(y, x * 2 + 1, g1, c=1)
      dst.set(y, x * 2 + 1, b1, c=2)
    }
  }
  dst
}

///|
/// Bilinear RGGB Bayer demosaicing from single-channel raw sensor `Mat` to `Rgb`.
pub fn bayer_rggb_to_rgb(raw : Mat) -> Mat raise Refused {
  let h = raw.rows.to_int()
  let w = raw.cols.to_int()
  let sample = fn(y : Int32, x : Int32) -> Double {
    let cy = if y < 0 { 0 } else if y >= h { h - 1 } else { y }
    let cx = if x < 0 { 0 } else if x >= w { w - 1 } else { x }
    raw.at(cy, cx, c=0) catch {
      _ => 0.0
    }
  }
  let dst = Mat::zeros(raw.rows, raw.cols, channels=3, depth=U8)
  for y in 0..<h {
    for x in 0..<w {
      let c = sample(y, x)
      let even_y = y % 2 == 0
      let even_x = x % 2 == 0
      let (r, g, b) = if even_y && even_x {
        (
          c,
          0.25 *
          (
            sample(y - 1, x) +
            sample(y + 1, x) +
            sample(y, x - 1) +
            sample(y, x + 1)
          ),
          0.25 *
          (
            sample(y - 1, x - 1) +
            sample(y - 1, x + 1) +
            sample(y + 1, x - 1) +
            sample(y + 1, x + 1)
          ),
        )
      } else if even_y && !even_x {
        (
          0.5 * (sample(y, x - 1) + sample(y, x + 1)),
          c,
          0.5 * (sample(y - 1, x) + sample(y + 1, x)),
        )
      } else if !even_y && even_x {
        (
          0.5 * (sample(y - 1, x) + sample(y + 1, x)),
          c,
          0.5 * (sample(y, x - 1) + sample(y, x + 1)),
        )
      } else {
        (
          0.25 *
          (
            sample(y - 1, x - 1) +
            sample(y - 1, x + 1) +
            sample(y + 1, x - 1) +
            sample(y + 1, x + 1)
          ),
          0.25 *
          (
            sample(y - 1, x) +
            sample(y + 1, x) +
            sample(y, x - 1) +
            sample(y, x + 1)
          ),
          c,
        )
      }
      dst.set(y, x, r, c=0)
      dst.set(y, x, g, c=1)
      dst.set(y, x, b, c=2)
    }
  }
  dst
}

///|
/// Malvar-He-Cutler (2004) 5x5 gradient-corrected edge-aware RGGB Bayer demosaicing.
pub fn bayer_rggb_to_rgb_ea(raw : Mat) -> Mat raise Refused {
  let h = raw.rows.to_int()
  let w = raw.cols.to_int()
  let s = fn(y : Int32, x : Int32) -> Double {
    let cy = if y < 0 { 0 } else if y >= h { h - 1 } else { y }
    let cx = if x < 0 { 0 } else if x >= w { w - 1 } else { x }
    raw.at(cy, cx, c=0) catch {
      _ => 0.0
    }
  }
  let dst = Mat::zeros(raw.rows, raw.cols, channels=3, depth=U8)
  for y in 0..<h {
    for x in 0..<w {
      let c = s(y, x)
      let even_y = y % 2 == 0
      let even_x = x % 2 == 0
      let lap = 4.0 * c - s(y - 2, x) - s(y + 2, x) - s(y, x - 2) - s(y, x + 2)
      let (r, g, b) = if even_y && even_x {
        let gv = 0.25 * (s(y - 1, x) + s(y + 1, x) + s(y, x - 1) + s(y, x + 1)) +
          0.125 * lap
        let bv = 0.25 *
          (
            s(y - 1, x - 1) +
            s(y - 1, x + 1) +
            s(y + 1, x - 1) +
            s(y + 1, x + 1)
          ) +
          0.1875 * lap
        (c, clamp255(gv), clamp255(bv))
      } else if even_y && !even_x {
        let corners = s(y - 1, x - 1) +
          s(y - 1, x + 1) +
          s(y + 1, x - 1) +
          s(y + 1, x + 1)
        let rv = 0.5 * (s(y, x - 1) + s(y, x + 1)) +
          0.125 *
          (
            5.0 * c -
            corners -
            s(y, x - 2) -
            s(y, x + 2) +
            0.5 * (s(y - 2, x) + s(y + 2, x))
          )
        let bv = 0.5 * (s(y - 1, x) + s(y + 1, x)) +
          0.125 *
          (
            5.0 * c -
            corners -
            s(y - 2, x) -
            s(y + 2, x) +
            0.5 * (s(y, x - 2) + s(y, x + 2))
          )
        (clamp255(rv), c, clamp255(bv))
      } else if !even_y && even_x {
        let corners = s(y - 1, x - 1) +
          s(y - 1, x + 1) +
          s(y + 1, x - 1) +
          s(y + 1, x + 1)
        let rv = 0.5 * (s(y - 1, x) + s(y + 1, x)) +
          0.125 *
          (
            5.0 * c -
            corners -
            s(y - 2, x) -
            s(y + 2, x) +
            0.5 * (s(y, x - 2) + s(y, x + 2))
          )
        let bv = 0.5 * (s(y, x - 1) + s(y, x + 1)) +
          0.125 *
          (
            5.0 * c -
            corners -
            s(y, x - 2) -
            s(y, x + 2) +
            0.5 * (s(y - 2, x) + s(y + 2, x))
          )
        (clamp255(rv), c, clamp255(bv))
      } else {
        let gv = 0.25 * (s(y - 1, x) + s(y + 1, x) + s(y, x - 1) + s(y, x + 1)) +
          0.125 * lap
        let rv = 0.25 *
          (
            s(y - 1, x - 1) +
            s(y - 1, x + 1) +
            s(y + 1, x - 1) +
            s(y + 1, x + 1)
          ) +
          0.1875 * lap
        (clamp255(rv), clamp255(gv), c)
      }
      dst.set(y, x, r, c=0)
      dst.set(y, x, g, c=1)
      dst.set(y, x, b, c=2)
    }
  }
  dst
}
