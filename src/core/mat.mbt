// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Strided 9-depth `Mat` backed by `@moonvec.NDArray`, 6-mode `BorderKind`
// padding, channel split/merge, flips/transposes, and `CustomFilter`.

///|
/// Structured error raised by computer vision operations on invalid inputs.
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
/// Nine element depths supported by `Mat`.
#derive(Eq, @debug.Debug)
pub(all) enum Depth {
  U8
  I8
  U16
  I16
  I32
  F16
  Bf16
  F32
  F64
}

///|
/// Six border extrapolation modes matching standard image-processing semantics.
#derive(Eq, @debug.Debug)
pub(all) enum BorderKind {
  Constant
  Replicate
  Reflect
  Reflect101
  Wrap
  Isolated
}

///|
/// Maps an arbitrary coordinate `idx` into `[0, limit - 1]` for `kind`, or
/// returns `-1` for `Constant`/`Isolated` out-of-bounds positions.
pub fn border_index(idx : Int32, limit : Int32, kind : BorderKind) -> Int32 {
  if idx >= 0 && idx < limit {
    return idx
  }
  if limit <= 0 {
    return -1
  }
  match kind {
    Constant | Isolated => -1
    Replicate => if idx < 0 { 0 } else { limit - 1 }
    Reflect => {
      if limit == 1 {
        return 0
      }
      let period = 2 * limit
      let mut m = idx % period
      if m < 0 {
        m = m + period
      }
      if m < limit {
        m
      } else {
        period - 1 - m
      }
    }
    Reflect101 => {
      if limit == 1 {
        return 0
      }
      let period = 2 * (limit - 1)
      let mut m = idx % period
      if m < 0 {
        m = m + period
      }
      if m < limit {
        m
      } else {
        period - m
      }
    }
    Wrap => {
      let mut m = idx % limit
      if m < 0 {
        m = m + limit
      }
      m
    }
  }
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
/// Allocates a zero-filled `Mat` of shape `[rows, cols, channels]`.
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
/// Creates a `Mat` from row-major `Double` data matching `[rows, cols, channels]`.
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
/// Wraps a 2D or 3D `@moonvec.NDArray` as a `Mat`.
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
/// Returns a contiguous row-major copy of pixel values as `Array[Double]`.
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
/// Converts `self` back to `@moonvec.NDArray` (zero-copy when contiguous).
pub fn Mat::to_ndarray(self : Mat) -> @moonvec.NDArray raise Refused {
  if self.offset == 0 && self.row_stride == self.cols * self.channels {
    return self.array
  }
  @moonvec.from_doubles(self.to_doubles(), [self.rows, self.cols, self.channels]) catch {
    _ => raise Runtime("moonvec::from_doubles failed")
  }
}

///|
/// Reads pixel value at `(y, x, c)`.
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
/// Writes pixel value `v` at `(y, x, c)`.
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
/// Returns a zero-copy strided region-of-interest view inside `self`.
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
/// Deep-copies `self` into a contiguous `Mat`.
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
/// Builds an RGBA8 `Mat` from a `@raster.Image`.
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
/// Converts a 1-, 3-, or 4-channel `Mat` to an RGBA8 `@raster.Image`.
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
/// Reads pixel `(y, x)` as a `@moonrgba.Color`.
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
/// Pads `src` on all four sides using any `BorderKind`.
pub fn copy_border(
  src : Mat,
  top : Int32,
  bottom : Int32,
  left : Int32,
  right : Int32,
  kind~ : BorderKind = Reflect101,
  value~ : Double = 0.0,
) -> Mat raise Refused {
  if top < 0 || bottom < 0 || left < 0 || right < 0 {
    raise Shape("copy_border requires non-negative padding widths")
  }
  let oh = src.rows + top + bottom
  let ow = src.cols + left + right
  let out = Mat::zeros(oh, ow, channels=src.channels, depth=src.depth)
  let ch = src.channels.to_int()
  for y in 0..<oh.to_int() {
    let sy = border_index(y - top.to_int(), src.rows, kind)
    for x in 0..<ow.to_int() {
      let sx = border_index(x - left.to_int(), src.cols, kind)
      for c in 0..<ch {
        let v = if sy < 0 || sx < 0 { value } else { src.at(sy, sx, c~) }
        out.set(y, x, v, c~)
      }
    }
  }
  out
}

///|
/// Splits a multi-channel `Mat` into single-channel planes.
pub fn split(src : Mat) -> Array[Mat] raise Refused {
  let planes : Array[Mat] = []
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  for c in 0..<src.channels.to_int() {
    let p = Mat::zeros(h, w, channels=1, depth=src.depth)
    for y in 0..<h {
      for x in 0..<w {
        p.set(y, x, src.at(y, x, c~), c=0)
      }
    }
    planes.push(p)
  }
  planes
}

///|
/// Merges single-channel equal-size planes into a multi-channel `Mat`.
pub fn merge(planes : ArrayView[Mat]) -> Mat raise Refused {
  if planes.is_empty() {
    raise Shape("merge requires at least one channel plane")
  }
  let h = planes[0].rows
  let w = planes[0].cols
  let ch = planes.length()
  let out = Mat::zeros(h, w, channels=ch, depth=planes[0].depth)
  for c in 0..<ch {
    if planes[c].rows != h || planes[c].cols != w {
      raise Shape("merge requires equal-size channel planes")
    }
    for y in 0..<h.to_int() {
      for x in 0..<w.to_int() {
        out.set(y, x, planes[c].at(y, x, c=0), c~)
      }
    }
  }
  out
}

///|
/// Flips `src` horizontally (`horiz = true`) and/or vertically (`vert = true`).
pub fn flip(
  src : Mat,
  horiz~ : Bool = true,
  vert~ : Bool = false,
) -> Mat raise Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = Mat::zeros(h, w, channels=ch, depth=src.depth)
  for y in 0..<h {
    let sy = if vert { h - 1 - y } else { y }
    for x in 0..<w {
      let sx = if horiz { w - 1 - x } else { x }
      for c in 0..<ch {
        out.set(y, x, src.at(sy, sx, c~), c~)
      }
    }
  }
  out
}

///|
/// Transposes image spatial axes `[h, w, c] -> [w, h, c]`.
pub fn transpose(src : Mat) -> Mat raise Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = Mat::zeros(w, h, channels=ch, depth=src.depth)
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        out.set(x, y, src.at(y, x, c~), c~)
      }
    }
  }
  out
}
