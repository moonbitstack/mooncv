// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Morphological structuring operations.
#derive(Eq, @debug.Debug)
pub(all) enum MorphOp {
  Erode
  Dilate
  Open
  Close
  Gradient
}

///|
/// Image thresholding modes.
#derive(Eq, @debug.Debug)
pub(all) enum ThreshKind {
  Binary
  BinaryInv
  Otsu
  AdaptiveMean
}

///|
/// Spatial resampling interpolation kernels.
#derive(Eq, @debug.Debug)
pub(all) enum Interp {
  Nearest
  Bilinear
  Bicubic
  Lanczos4
}

///|
/// Template matching similarity metrics.
#derive(Eq, @debug.Debug)
pub(all) enum MatchMethod {
  SqDiff
  Ncc
}

///|
/// Integer 2D pixel coordinate.
#derive(Eq, @debug.Debug)
pub(all) struct Point2i {
  x : Int32
  y : Int32
}

///|
/// Floating-point 2D image coordinate.
#derive(Eq, @debug.Debug)
pub(all) struct Point2f {
  x : Double
  y : Double
}

///|
/// Axis-aligned integer bounding rectangle.
#derive(Eq, @debug.Debug)
pub(all) struct Rect {
  x : Int32
  y : Int32
  width : Int32
  height : Int32
}

///|
fn reflect101(idx : Int32, limit : Int32) -> Int32 {
  if limit <= 1 {
    return 0
  }
  let mut i = idx
  while i < 0 || i >= limit {
    if i < 0 {
      i = -i
    }
    if i >= limit {
      i = 2 * limit - 2 - i
    }
  }
  i
}

///|
fn clamp_i(idx : Int32, limit : Int32) -> Int32 {
  if idx < 0 {
    0
  } else if idx >= limit {
    limit - 1
  } else {
    idx
  }
}

///|
/// Execute 2D convolution through `moontile` (`conv2d_spec` + `TileBackend`).
pub fn convolve2d_tile(
  src : @core.Mat,
  kernel : @core.Mat,
  backend? : &@tile_kernel.TileBackend,
) -> @core.Mat raise @core.Refused {
  if kernel.channels != 1 || kernel.rows % 2 == 0 || kernel.cols % 2 == 0 {
    raise @core.Shape("convolve2d_tile requires odd-sized 1-channel kernel")
  }
  let kh = kernel.rows
  let kw = kernel.cols
  let pad_h = kh / 2
  let pad_w = kw / 2
  let h = src.rows
  let w = src.cols
  let ch = src.channels
  let dst = @core.Mat::zeros(h, w, channels=ch, depth=src.depth)
  let k_flat = kernel.to_doubles()
  let be : &@tile_kernel.TileBackend = match backend {
    Some(b) => b
    None => @tile_cpu.CpuBackend::new()
  }
  let spec = @moontile.conv2d_spec(
    "mooncv_conv2d",
    h~,
    w~,
    kh~,
    kw~,
    stride=1,
    pad=pad_h,
  )
  // Pad input with reflect101 if kh != kw or to match OpenCV BORDER_REFLECT_101
  if kh == kw && pad_h == pad_w {
    for c = 0; c < ch.to_int(); c = c + 1 {
      let plane : Array[Double] = []
      for y = 0; y < h.to_int(); y = y + 1 {
        for x = 0; x < w.to_int(); x = x + 1 {
          plane.push(src.at(y, x, c~))
        }
      }
      let res = @tile_kernel.TileBackend::execute(be, spec, [plane, k_flat]) catch {
        _ => raise @core.Runtime("moontile conv2d execute failed")
      }
      let out_plane = res[0]
      // Re-compute border pixels with reflect101 to match OpenCV BORDER_REFLECT_101
      for y = 0; y < h.to_int(); y = y + 1 {
        for x = 0; x < w.to_int(); x = x + 1 {
          let is_border = y < pad_h.to_int() ||
            y >= h.to_int() - pad_h.to_int() ||
            x < pad_w.to_int() ||
            x >= w.to_int() - pad_w.to_int()
          if !is_border && y * w.to_int() + x < out_plane.length() {
            dst.set(y, x, out_plane[y * w.to_int() + x], c~)
          } else {
            let mut acc = 0.0
            for ky = 0; ky < kh.to_int(); ky = ky + 1 {
              let sy = reflect101(y + ky - pad_h.to_int(), h.to_int())
              for kx = 0; kx < kw.to_int(); kx = kx + 1 {
                let sx = reflect101(x + kx - pad_w.to_int(), w.to_int())
                acc = acc + src.at(sy, sx, c~) * k_flat[ky * kw.to_int() + kx]
              }
            }
            dst.set(y, x, acc, c~)
          }
        }
      }
    }
  } else {
    for c = 0; c < ch.to_int(); c = c + 1 {
      for y = 0; y < h.to_int(); y = y + 1 {
        for x = 0; x < w.to_int(); x = x + 1 {
          let mut acc = 0.0
          for ky = 0; ky < kh.to_int(); ky = ky + 1 {
            let sy = reflect101(y + ky - pad_h.to_int(), h.to_int())
            for kx = 0; kx < kw.to_int(); kx = kx + 1 {
              let sx = reflect101(x + kx - pad_w.to_int(), w.to_int())
              acc = acc + src.at(sy, sx, c~) * k_flat[ky * kw.to_int() + kx]
            }
          }
          dst.set(y, x, acc, c~)
        }
      }
    }
  }
  dst
}

///|
/// Generates a normalized 2D isotropic Gaussian convolution kernel.
pub fn gaussian_kernel(
  ksize : Int32,
  sigma : Double,
) -> @core.Mat raise @core.Refused {
  if ksize <= 0 || ksize % 2 == 0 {
    raise @core.Shape("gaussian_kernel requires positive odd ksize")
  }
  let s = if sigma <= 0.0 {
    0.3 * ((ksize.to_double() - 1.0) * 0.5 - 1.0) + 0.8
  } else {
    sigma
  }
  let half = ksize.to_int() / 2
  let k1d : Array[Double] = []
  let mut sum1d = 0.0
  let denom = 2.0 * s * s
  for i = 0; i < ksize.to_int(); i = i + 1 {
    let d = (i - half).to_double()
    let v = @math.exp(-(d * d) / denom)
    k1d.push(v)
    sum1d = sum1d + v
  }
  for i = 0; i < ksize.to_int(); i = i + 1 {
    k1d[i] = k1d[i] / sum1d
  }
  let k2d : Array[Double] = []
  for y = 0; y < ksize.to_int(); y = y + 1 {
    for x = 0; x < ksize.to_int(); x = x + 1 {
      k2d.push(k1d[y] * k1d[x])
    }
  }
  @core.Mat::from_doubles(ksize, ksize, 1, k2d)
}

///|
/// Applies Gaussian smoothing via the optional tile backend.
pub fn gaussian_blur(
  src : @core.Mat,
  ksize~ : Int32 = 3,
  sigma~ : Double = 0.0,
  backend? : &@tile_kernel.TileBackend,
) -> @core.Mat raise @core.Refused {
  let kern = gaussian_kernel(ksize, sigma)
  convolve2d_tile(src, kern, backend?)
}

///|
/// Applies normalized box averaging blur via the optional tile backend.
pub fn box_blur(
  src : @core.Mat,
  ksize~ : Int32 = 3,
  backend? : &@tile_kernel.TileBackend,
) -> @core.Mat raise @core.Refused {
  if ksize <= 0 || ksize % 2 == 0 {
    raise @core.Shape("box_blur requires positive odd ksize")
  }
  let inv = 1.0 / (ksize * ksize).to_double()
  let kern = @core.Mat::from_doubles(
    ksize,
    ksize,
    1,
    Array::make((ksize * ksize).to_int(), inv),
  )
  convolve2d_tile(src, kern, backend?)
}

///|
/// Applies a square median filter of odd side length `ksize`.
pub fn median_blur(
  src : @core.Mat,
  ksize~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  if ksize <= 0 || ksize % 2 == 0 {
    raise @core.Shape("median_blur requires positive odd ksize")
  }
  let half = ksize.to_int() / 2
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let dst = @core.Mat::zeros(
    src.rows,
    src.cols,
    channels=src.channels,
    depth=src.depth,
  )
  for c = 0; c < ch; c = c + 1 {
    for y = 0; y < h; y = y + 1 {
      for x = 0; x < w; x = x + 1 {
        let win : Array[Double] = []
        for ky = -half; ky <= half; ky = ky + 1 {
          let sy = clamp_i(y + ky, h)
          for kx = -half; kx <= half; kx = kx + 1 {
            let sx = clamp_i(x + kx, w)
            win.push(src.at(sy, sx, c~))
          }
        }
        win.sort()
        dst.set(y, x, win[win.length() / 2], c~)
      }
    }
  }
  dst
}

///|
/// Computes 3x3 Sobel directional derivative (`dx`, `dy`).
pub fn sobel(
  src : @core.Mat,
  dx : Int32,
  dy : Int32,
  ksize~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  if ksize != 3 {
    raise @core.Shape("sobel supports ksize=3")
  }
  let kdata : Array[Double] = if dx == 1 && dy == 0 {
    [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0]
  } else if dx == 0 && dy == 1 {
    [-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0]
  } else {
    raise @core.Shape("sobel supports (dx=1,dy=0) or (dx=0,dy=1)")
  }
  convolve2d_tile(src, @core.Mat::from_doubles(3, 3, 1, kdata))
}

///|
/// Computes 3x3 Scharr rotational-symmetry directional derivative.
pub fn scharr(
  src : @core.Mat,
  dx : Int32,
  dy : Int32,
) -> @core.Mat raise @core.Refused {
  let kdata : Array[Double] = if dx == 1 && dy == 0 {
    [-3.0, 0.0, 3.0, -10.0, 0.0, 10.0, -3.0, 0.0, 3.0]
  } else if dx == 0 && dy == 1 {
    [-3.0, -10.0, -3.0, 0.0, 0.0, 0.0, 3.0, 10.0, 3.0]
  } else {
    raise @core.Shape("scharr supports (dx=1,dy=0) or (dx=0,dy=1)")
  }
  convolve2d_tile(src, @core.Mat::from_doubles(3, 3, 1, kdata))
}

///|
/// Applies a 4-neighbor discrete Laplacian operator.
pub fn laplacian(src : @core.Mat) -> @core.Mat raise @core.Refused {
  let kdata : Array[Double] = [0.0, 1.0, 0.0, 1.0, -4.0, 1.0, 0.0, 1.0, 0.0]
  convolve2d_tile(src, @core.Mat::from_doubles(3, 3, 1, kdata))
}

///|
/// Fast separable triangular-weight stack blur approximating Gaussian smoothing.
pub fn stack_blur(
  src : @core.Mat,
  radius~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  let r = if radius < 1 { 1 } else { radius.to_int() }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let tmp = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  let out = @core.Mat::zeros(h, w, channels=ch, depth=src.depth)
  let w_sum = ((r + 1) * (r + 1)).to_double()
  for c in 0..<ch {
    for y in 0..<h {
      for x in 0..<w {
        let mut acc = 0.0
        for dx = -r; dx <= r; dx = dx + 1 {
          let sx = clamp_i(x + dx, w)
          let wt = (r + 1 - dx.abs()).to_double()
          acc = acc + src.at(y, sx, c~) * wt
        }
        tmp.set(y, x, acc / w_sum, c~)
      }
    }
    for y in 0..<h {
      for x in 0..<w {
        let mut acc = 0.0
        for dy = -r; dy <= r; dy = dy + 1 {
          let sy = clamp_i(y + dy, h)
          let wt = (r + 1 - dy.abs()).to_double()
          acc = acc + tmp.at(sy, x, c~) * wt
        }
        out.set(y, x, acc / w_sum, c~)
      }
    }
  }
  out
}

///|
/// Unsharp mask sharpening: `src + amount * (src - blur)` where `|src - blur| >= threshold`.
pub fn unsharp_mask(
  src : @core.Mat,
  ksize~ : Int32 = 3,
  sigma~ : Double = 1.0,
  amount~ : Double = 1.0,
  threshold~ : Double = 0.0,
) -> @core.Mat raise @core.Refused {
  let blurred = gaussian_blur(src, ksize~, sigma~)
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = @core.Mat::zeros(h, w, channels=ch, depth=src.depth)
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        let v = src.at(y, x, c~)
        let d = v - blurred.at(y, x, c~)
        out.set(y, x, if d.abs() >= threshold { v + amount * d } else { v }, c~)
      }
    }
  }
  out
}
