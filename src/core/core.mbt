///|
#derive(Eq, @debug.Debug)
pub(all) suberror Refused {
  Shape(String)
  Bounds(String)
  Channel(String)
  Singular(String)
  Runtime(String)
}

///|
pub impl Show for Refused with fn output(self, logger) {
  match self {
    Shape(m) => logger.write_string("Shape(\{m})")
    Bounds(m) => logger.write_string("Bounds(\{m})")
    Channel(m) => logger.write_string("Channel(\{m})")
    Singular(m) => logger.write_string("Singular(\{m})")
    Runtime(m) => logger.write_string("Runtime(\{m})")
  }
}

///|
#derive(Eq, @debug.Debug)
pub(all) enum Depth {
  U8
  U16
  I32
  F32
  F64
}

///|
#derive(Eq, @debug.Debug)
pub(all) enum ColorSpace {
  Rgb
  Bgr
  Gray
  Hsv
  Hls
  Lab
  YCrCb
}

///|
/// Open custom image filter contract.
pub(open) trait CustomFilter {
  fn apply(Self, Mat) -> Mat raise Refused
}

///|
/// Row-major image container backed by `@moonvec.NDArray` with zero-copy ROI views.
pub struct Mat {
  array : @moonvec.NDArray
  buf : Array[Double]
  rows : Int32
  cols : Int32
  channels : Int32
  depth : Depth
  offset : Int32
  row_stride : Int32
}

///|
pub fn Mat::zeros(
  rows : Int32,
  cols : Int32,
  channels~ : Int32 = 1,
  depth~ : Depth = F64,
) -> Mat raise Refused {
  if rows <= 0 || cols <= 0 || channels <= 0 {
    raise Shape("Mat::zeros requires positive dimensions")
  }
  let total = rows.to_int() * cols.to_int() * channels.to_int()
  let buf = Array::make(total, 0.0)
  let array = @moonvec.from_doubles(buf, [rows, cols, channels]) catch {
    _ => raise Runtime("moonvec::from_doubles failed")
  }
  {
    array,
    buf,
    rows,
    cols,
    channels,
    depth,
    offset: 0,
    row_stride: cols * channels,
  }
}

///|
pub fn Mat::from_doubles(
  rows : Int32,
  cols : Int32,
  channels : Int32,
  data : Array[Double],
  depth~ : Depth = F64,
) -> Mat raise Refused {
  if rows <= 0 || cols <= 0 || channels <= 0 {
    raise Shape("Mat::from_doubles requires positive dimensions")
  }
  let want = rows.to_int() * cols.to_int() * channels.to_int()
  if data.length() != want {
    raise Shape("expected \{want} elements, got \{data.length()}")
  }
  let buf = data.copy()
  let array = @moonvec.from_doubles(buf, [rows, cols, channels]) catch {
    _ => raise Runtime("moonvec::from_doubles failed")
  }
  {
    array,
    buf,
    rows,
    cols,
    channels,
    depth,
    offset: 0,
    row_stride: cols * channels,
  }
}

///|
pub fn Mat::from_ndarray(
  arr : @moonvec.NDArray,
  depth~ : Depth = F64,
) -> Mat raise Refused {
  let sh = arr.shape()
  let (r, c, ch) = match sh.length() {
    2 => (sh[0], sh[1], 1)
    3 => (sh[0], sh[1], sh[2])
    _ => raise Shape("NDArray must have 2 or 3 dims")
  }
  let buf = arr.to_doubles() catch {
    _ => raise Runtime("NDArray::to_doubles failed")
  }
  {
    array: arr,
    buf,
    rows: r,
    cols: c,
    channels: ch,
    depth,
    offset: 0,
    row_stride: c * ch,
  }
}

///|
pub fn Mat::to_doubles(self : Mat) -> Array[Double] {
  if self.offset == 0 && self.row_stride == self.cols * self.channels {
    return self.buf.copy()
  }
  let out : Array[Double] = []
  let r_len = self.rows.to_int()
  let c_len = self.cols.to_int()
  let ch_len = self.channels.to_int()
  let stride = self.row_stride.to_int()
  let off = self.offset.to_int()
  for y = 0; y < r_len; y = y + 1 {
    let row_base = off + y * stride
    for x = 0; x < c_len; x = x + 1 {
      let pix = row_base + x * ch_len
      for c = 0; c < ch_len; c = c + 1 {
        out.push(self.buf[pix + c])
      }
    }
  }
  out
}

///|
pub fn Mat::to_ndarray(self : Mat) -> @moonvec.NDArray raise Refused {
  if self.offset == 0 && self.row_stride == self.cols * self.channels {
    return self.array
  }
  @moonvec.from_doubles(self.to_doubles(), [self.rows, self.cols, self.channels]) catch {
    _ => raise Runtime("moonvec::from_doubles failed")
  }
}

///|
pub fn Mat::at(
  self : Mat,
  y : Int32,
  x : Int32,
  c~ : Int32 = 0,
) -> Double raise Refused {
  if y < 0 ||
    y >= self.rows ||
    x < 0 ||
    x >= self.cols ||
    c < 0 ||
    c >= self.channels {
    raise Bounds(
      "index (\{y}, \{x}, \{c}) out of bounds (\{self.rows}, \{self.cols}, \{self.channels})",
    )
  }
  let idx = self.offset.to_int() +
    y.to_int() * self.row_stride.to_int() +
    x.to_int() * self.channels.to_int() +
    c.to_int()
  self.buf[idx]
}

///|
pub fn Mat::set(
  self : Mat,
  y : Int32,
  x : Int32,
  v : Double,
  c~ : Int32 = 0,
) -> Unit raise Refused {
  if y < 0 ||
    y >= self.rows ||
    x < 0 ||
    x >= self.cols ||
    c < 0 ||
    c >= self.channels {
    raise Bounds("index (\{y}, \{x}, \{c}) out of bounds")
  }
  let idx = self.offset.to_int() +
    y.to_int() * self.row_stride.to_int() +
    x.to_int() * self.channels.to_int() +
    c.to_int()
  self.buf[idx] = v
}

///|
pub fn Mat::roi(
  self : Mat,
  y : Int32,
  x : Int32,
  h : Int32,
  w : Int32,
) -> Mat raise Refused {
  if y < 0 ||
    x < 0 ||
    h <= 0 ||
    w <= 0 ||
    y + h > self.rows ||
    x + w > self.cols {
    raise Bounds("ROI (\{y}, \{x}, \{h}, \{w}) out of bounds")
  }
  {
    array: self.array,
    buf: self.buf,
    rows: h,
    cols: w,
    channels: self.channels,
    depth: self.depth,
    offset: self.offset + y * self.row_stride + x * self.channels,
    row_stride: self.row_stride,
  }
}

///|
pub fn Mat::clone(self : Mat) -> Mat raise Refused {
  Mat::from_doubles(
    self.rows,
    self.cols,
    self.channels,
    self.to_doubles(),
    depth=self.depth,
  )
}

///|
pub fn Mat::from_image(img : @raster.Image) -> Mat raise Refused {
  let w = img.width
  let h = img.height
  let buf : Array[Double] = []
  for y = 0; y < h.to_int(); y = y + 1 {
    for x = 0; x < w.to_int(); x = x + 1 {
      let p = img.pixel(x, y) catch {
        _ => raise Runtime("Image::pixel failed")
      }
      buf.push(p.r * 255.0)
      buf.push(p.g * 255.0)
      buf.push(p.b * 255.0)
      buf.push(p.a * 255.0)
    }
  }
  Mat::from_doubles(h, w, 4, buf, depth=U8)
}

///|
fn clamp_byte(v : Double) -> Byte {
  let r = v.round().to_int()
  if r <= 0 {
    b'\x00'
  } else if r >= 255 {
    b'\xff'
  } else {
    r.to_byte()
  }
}

///|
pub fn Mat::to_image(self : Mat) -> @raster.Image raise Refused {
  let h = self.rows.to_int()
  let w = self.cols.to_int()
  let ch = self.channels.to_int()
  let raw = FixedArray::make(h * w * 4, b'\x00')
  for y = 0; y < h; y = y + 1 {
    for x = 0; x < w; x = x + 1 {
      let dst = (y * w + x) * 4
      if ch == 1 {
        let g = clamp_byte(self.at(y, x, c=0))
        raw[dst] = g
        raw[dst + 1] = g
        raw[dst + 2] = g
        raw[dst + 3] = b'\xff'
      } else if ch == 3 {
        raw[dst] = clamp_byte(self.at(y, x, c=0))
        raw[dst + 1] = clamp_byte(self.at(y, x, c=1))
        raw[dst + 2] = clamp_byte(self.at(y, x, c=2))
        raw[dst + 3] = b'\xff'
      } else if ch >= 4 {
        raw[dst] = clamp_byte(self.at(y, x, c=0))
        raw[dst + 1] = clamp_byte(self.at(y, x, c=1))
        raw[dst + 2] = clamp_byte(self.at(y, x, c=2))
        raw[dst + 3] = clamp_byte(self.at(y, x, c=3))
      } else {
        raise Channel("unsupported channel count \{ch} for Image")
      }
    }
  }
  @raster.Image::of(
    self.cols,
    self.rows,
    @raster.PixelFormat::Rgba8,
    Bytes::from_array(raw[:]),
  ) catch {
    _ => raise Runtime("Image::of failed")
  }
}

///|
pub fn Mat::pixel_color(
  self : Mat,
  y : Int32,
  x : Int32,
) -> @moonrgba.Color raise Refused {
  if self.channels == 1 {
    let g = self.at(y, x, c=0) / 255.0
    @moonrgba.Color::srgb(g, g, g)
  } else if self.channels == 3 {
    @moonrgba.Color::srgb(
      self.at(y, x, c=0) / 255.0,
      self.at(y, x, c=1) / 255.0,
      self.at(y, x, c=2) / 255.0,
    )
  } else if self.channels >= 4 {
    @moonrgba.Color::srgb(
      self.at(y, x, c=0) / 255.0,
      self.at(y, x, c=1) / 255.0,
      self.at(y, x, c=2) / 255.0,
      alpha=self.at(y, x, c=3) / 255.0,
    )
  } else {
    raise Channel("unsupported channel count \{self.channels}")
  }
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
    Hsv => {
      // OpenCV H in [0, 180], S,V in [0, 255]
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
/// Convert between `Rgb`, `Bgr`, `Gray`, `Hsv`, `Hls`, `Lab` and `YCrCb` (8-bit scale `[0..255]`).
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
      }
    }
  }
  dst
}
