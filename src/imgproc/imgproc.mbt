///|
#derive(Eq, @debug.Debug)
pub(all) enum MorphOp {
  Erode
  Dilate
  Open
  Close
  Gradient
}

///|
#derive(Eq, @debug.Debug)
pub(all) enum ThreshKind {
  Binary
  BinaryInv
  Otsu
  AdaptiveMean
}

///|
#derive(Eq, @debug.Debug)
pub(all) enum Interp {
  Nearest
  Bilinear
  Bicubic
  Lanczos4
}

///|
#derive(Eq, @debug.Debug)
pub(all) enum MatchMethod {
  SqDiff
  Ncc
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct Point2i {
  x : Int32
  y : Int32
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct Point2f {
  x : Double
  y : Double
}

///|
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
pub fn bilateral_filter(
  src : @core.Mat,
  d~ : Int32 = 5,
  sigma_color~ : Double = 25.0,
  sigma_space~ : Double = 25.0,
) -> @core.Mat raise @core.Refused {
  let half = if d <= 1 { 1 } else { d.to_int() / 2 }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let dst = @core.Mat::zeros(
    src.rows,
    src.cols,
    channels=src.channels,
    depth=src.depth,
  )
  let sc2 = 2.0 * sigma_color * sigma_color
  let ss2 = 2.0 * sigma_space * sigma_space
  for y = 0; y < h; y = y + 1 {
    for x = 0; x < w; x = x + 1 {
      for c = 0; c < ch; c = c + 1 {
        let center = src.at(y, x, c~)
        let mut wsum = 0.0
        let mut vsum = 0.0
        for ky = -half; ky <= half; ky = ky + 1 {
          let sy = reflect101(y + ky, h)
          for kx = -half; kx <= half; kx = kx + 1 {
            let sx = reflect101(x + kx, w)
            let val = src.at(sy, sx, c~)
            let ds2 = (ky * ky + kx * kx).to_double()
            let dc = val - center
            let wt = @math.exp(-ds2 / ss2 - dc * dc / sc2)
            wsum = wsum + wt
            vsum = vsum + wt * val
          }
        }
        dst.set(y, x, vsum / wsum, c~)
      }
    }
  }
  dst
}

///|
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
pub fn laplacian(src : @core.Mat) -> @core.Mat raise @core.Refused {
  let kdata : Array[Double] = [0.0, 1.0, 0.0, 1.0, -4.0, 1.0, 0.0, 1.0, 0.0]
  convolve2d_tile(src, @core.Mat::from_doubles(3, 3, 1, kdata))
}

///|
/// Canny edge detector (Sobel gradients, non-maximum suppression, dual-threshold hysteresis).
pub fn canny(
  src : @core.Mat,
  low_thresh : Double,
  high_thresh : Double,
) -> @core.Mat raise @core.Refused {
  let gray = if src.channels == 1 {
    src
  } else {
    @core.cvt_color(src, @core.Rgb, @core.Gray)
  }
  let gx = sobel(gray, 1, 0)
  let gy = sobel(gray, 0, 1)
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let mag = Array::make(h * w, 0.0)
  let angle = Array::make(h * w, 0.0)
  for y = 0; y < h; y = y + 1 {
    for x = 0; x < w; x = x + 1 {
      let vx = gx.at(y, x, c=0)
      let vy = gy.at(y, x, c=0)
      mag[y * w + x] = (vx * vx + vy * vy).sqrt()
      let mut deg = @math.atan2(vy, vx) * 180.0 / @math.PI
      if deg < 0.0 {
        deg = deg + 180.0
      }
      angle[y * w + x] = deg
    }
  }
  // Non-maximum suppression
  let nms = Array::make(h * w, 0.0)
  for y = 1; y < h - 1; y = y + 1 {
    for x = 1; x < w - 1; x = x + 1 {
      let idx = y * w + x
      let a = angle[idx]
      let (m1, m2) = if a < 22.5 || a >= 157.5 {
        (mag[y * w + (x - 1)], mag[y * w + (x + 1)])
      } else if a < 67.5 {
        (mag[(y + 1) * w + (x - 1)], mag[(y - 1) * w + (x + 1)])
      } else if a < 112.5 {
        (mag[(y - 1) * w + x], mag[(y + 1) * w + x])
      } else {
        (mag[(y - 1) * w + (x - 1)], mag[(y + 1) * w + (x + 1)])
      }
      if mag[idx] >= m1 && mag[idx] >= m2 {
        nms[idx] = mag[idx]
      }
    }
  }
  // Dual-threshold + hysteresis BFS
  let out = Array::make(h * w, 0.0)
  let queue : Array[(Int32, Int32)] = []
  for y = 0; y < h; y = y + 1 {
    for x = 0; x < w; x = x + 1 {
      if nms[y * w + x] >= high_thresh {
        out[y * w + x] = 255.0
        queue.push((y, x))
      }
    }
  }
  let mut head = 0
  while head < queue.length() {
    let (cy, cx) = queue[head]
    head = head + 1
    for dy = -1; dy <= 1; dy = dy + 1 {
      for dx = -1; dx <= 1; dx = dx + 1 {
        if dy == 0 && dx == 0 {
          continue
        }
        let ny = cy + dy
        let nx = cx + dx
        if ny >= 0 && ny < h && nx >= 0 && nx < w {
          let nidx = ny * w + nx
          if out[nidx] == 0.0 && nms[nidx] >= low_thresh {
            out[nidx] = 255.0
            queue.push((ny, nx))
          }
        }
      }
    }
  }
  @core.Mat::from_doubles(gray.rows, gray.cols, 1, out, depth=@core.U8)
}

///|
fn morph_step(
  src : @core.Mat,
  ksize : Int32,
  is_dilate : Bool,
) -> @core.Mat raise @core.Refused {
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
        let mut best = src.at(y, x, c~)
        for ky = -half; ky <= half; ky = ky + 1 {
          let sy = clamp_i(y + ky, h)
          for kx = -half; kx <= half; kx = kx + 1 {
            let sx = clamp_i(x + kx, w)
            let v = src.at(sy, sx, c~)
            if (is_dilate && v > best) || (!is_dilate && v < best) {
              best = v
            }
          }
        }
        dst.set(y, x, best, c~)
      }
    }
  }
  dst
}

///|
pub fn morphology_ex(
  src : @core.Mat,
  op : MorphOp,
  ksize~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  if ksize <= 0 || ksize % 2 == 0 {
    raise @core.Shape("morphology_ex requires positive odd ksize")
  }
  match op {
    Erode => morph_step(src, ksize, false)
    Dilate => morph_step(src, ksize, true)
    Open => morph_step(morph_step(src, ksize, false), ksize, true)
    Close => morph_step(morph_step(src, ksize, true), ksize, false)
    Gradient => {
      let dil = morph_step(src, ksize, true)
      let ero = morph_step(src, ksize, false)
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
            dst.set(y, x, dil.at(y, x, c~) - ero.at(y, x, c~), c~)
          }
        }
      }
      dst
    }
  }
}

///|
pub fn threshold(
  src : @core.Mat,
  thresh : Double,
  max_val~ : Double = 255.0,
  kind~ : ThreshKind = Binary,
  block_size~ : Int32 = 11,
  c_offset~ : Double = 2.0,
) -> (Double, @core.Mat) raise @core.Refused {
  let gray = if src.channels == 1 {
    src
  } else {
    @core.cvt_color(src, @core.Rgb, @core.Gray)
  }
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let dst = @core.Mat::zeros(gray.rows, gray.cols, channels=1, depth=@core.U8)
  match kind {
    Binary => {
      for y = 0; y < h; y = y + 1 {
        for x = 0; x < w; x = x + 1 {
          dst.set(y, x, if gray.at(y, x) > thresh { max_val } else { 0.0 })
        }
      }
      (thresh, dst)
    }
    BinaryInv => {
      for y = 0; y < h; y = y + 1 {
        for x = 0; x < w; x = x + 1 {
          dst.set(y, x, if gray.at(y, x) > thresh { 0.0 } else { max_val })
        }
      }
      (thresh, dst)
    }
    Otsu => {
      let hist = Array::make(256, 0.0)
      let total = (h * w).to_double()
      for y = 0; y < h; y = y + 1 {
        for x = 0; x < w; x = x + 1 {
          let b = clamp_i(gray.at(y, x).round().to_int(), 256)
          hist[b] = hist[b] + 1.0
        }
      }
      let mut sum_all = 0.0
      for t = 0; t < 256; t = t + 1 {
        sum_all = sum_all + t.to_double() * hist[t]
      }
      let mut sum_b = 0.0
      let mut w_b = 0.0
      let mut best_var = -1.0
      let mut best_t = 0
      for t = 0; t < 256; t = t + 1 {
        w_b = w_b + hist[t]
        if w_b == 0.0 {
          continue
        }
        let w_f = total - w_b
        if w_f == 0.0 {
          break
        }
        sum_b = sum_b + t.to_double() * hist[t]
        let m_b = sum_b / w_b
        let m_f = (sum_all - sum_b) / w_f
        let v = w_b * w_f * (m_b - m_f) * (m_b - m_f)
        if v > best_var {
          best_var = v
          best_t = t
        }
      }
      let bt = best_t.to_double()
      for y = 0; y < h; y = y + 1 {
        for x = 0; x < w; x = x + 1 {
          dst.set(y, x, if gray.at(y, x) > bt { max_val } else { 0.0 })
        }
      }
      (bt, dst)
    }
    AdaptiveMean => {
      let half = block_size.to_int() / 2
      for y = 0; y < h; y = y + 1 {
        for x = 0; x < w; x = x + 1 {
          let mut s = 0.0
          let mut cnt = 0
          for ky = -half; ky <= half; ky = ky + 1 {
            let sy = clamp_i(y + ky, h)
            for kx = -half; kx <= half; kx = kx + 1 {
              let sx = clamp_i(x + kx, w)
              s = s + gray.at(sy, sx)
              cnt = cnt + 1
            }
          }
          let mean = s / cnt.to_double()
          dst.set(
            y,
            x,
            if gray.at(y, x) > mean - c_offset {
              max_val
            } else {
              0.0
            },
          )
        }
      }
      (0.0, dst)
    }
  }
}

///|
fn cubic_weight(d : Double) -> Double {
  let a = -0.75
  let x = d.abs()
  if x <= 1.0 {
    ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
  } else if x < 2.0 {
    ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
  } else {
    0.0
  }
}

///|
fn lanczos_weight(x : Double) -> Double {
  let ax = x.abs()
  if ax < 1.0e-12 {
    1.0
  } else if ax < 4.0 {
    let px = @math.PI * ax
    4.0 * @math.sin(px) * @math.sin(px / 4.0) / (px * px)
  } else {
    0.0
  }
}

///|
fn sample_at(
  src : @core.Mat,
  sy : Double,
  sx : Double,
  c : Int32,
  interp : Interp,
) -> Double raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  match interp {
    Nearest => {
      let iy = clamp_i(sy.round().to_int(), h)
      let ix = clamp_i(sx.round().to_int(), w)
      src.at(iy, ix, c~)
    }
    Bilinear => {
      let y0f = sy.floor()
      let x0f = sx.floor()
      let y0 = y0f.to_int()
      let x0 = x0f.to_int()
      let wy = sy - y0f
      let wx = sx - x0f
      let cy0 = clamp_i(y0, h)
      let cy1 = clamp_i(y0 + 1, h)
      let cx0 = clamp_i(x0, w)
      let cx1 = clamp_i(x0 + 1, w)
      let v00 = src.at(cy0, cx0, c~)
      let v01 = src.at(cy0, cx1, c~)
      let v10 = src.at(cy1, cx0, c~)
      let v11 = src.at(cy1, cx1, c~)
      (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) +
      wy * ((1.0 - wx) * v10 + wx * v11)
    }
    Bicubic => {
      let y0 = sy.floor().to_int()
      let x0 = sx.floor().to_int()
      let mut acc = 0.0
      let mut wsum = 0.0
      for dy = -1; dy <= 2; dy = dy + 1 {
        let wy = cubic_weight(sy - (y0 + dy).to_double())
        let iy = clamp_i(y0 + dy, h)
        for dx = -1; dx <= 2; dx = dx + 1 {
          let wx = cubic_weight(sx - (x0 + dx).to_double())
          let wt = wy * wx
          acc = acc + wt * src.at(iy, clamp_i(x0 + dx, w), c~)
          wsum = wsum + wt
        }
      }
      if wsum.abs() < 1.0e-12 {
        0.0
      } else {
        acc / wsum
      }
    }
    Lanczos4 => {
      let y0 = sy.floor().to_int()
      let x0 = sx.floor().to_int()
      let mut acc = 0.0
      let mut wsum = 0.0
      for dy = -3; dy <= 4; dy = dy + 1 {
        let wy = lanczos_weight(sy - (y0 + dy).to_double())
        let iy = clamp_i(y0 + dy, h)
        for dx = -3; dx <= 4; dx = dx + 1 {
          let wx = lanczos_weight(sx - (x0 + dx).to_double())
          let wt = wy * wx
          acc = acc + wt * src.at(iy, clamp_i(x0 + dx, w), c~)
          wsum = wsum + wt
        }
      }
      if wsum.abs() < 1.0e-12 {
        0.0
      } else {
        acc / wsum
      }
    }
  }
}

///|
pub fn resize(
  src : @core.Mat,
  dst_h : Int32,
  dst_w : Int32,
  interp~ : Interp = Bilinear,
) -> @core.Mat raise @core.Refused {
  if dst_h <= 0 || dst_w <= 0 {
    raise @core.Shape("resize requires positive dst dimensions")
  }
  let dst = @core.Mat::zeros(
    dst_h,
    dst_w,
    channels=src.channels,
    depth=src.depth,
  )
  let scale_y = src.rows.to_double() / dst_h.to_double()
  let scale_x = src.cols.to_double() / dst_w.to_double()
  let ch = src.channels.to_int()
  for y = 0; y < dst_h.to_int(); y = y + 1 {
    let sy = if interp == Nearest {
      (y.to_double() + 0.5) * scale_y - 0.5
    } else {
      (y.to_double() + 0.5) * scale_y - 0.5
    }
    for x = 0; x < dst_w.to_int(); x = x + 1 {
      let sx = (x.to_double() + 0.5) * scale_x - 0.5
      for c = 0; c < ch; c = c + 1 {
        dst.set(y, x, sample_at(src, sy, sx, c, interp), c~)
      }
    }
  }
  dst
}

///|
pub fn warp_affine(
  src : @core.Mat,
  m23 : Array[Double],
  dst_h : Int32,
  dst_w : Int32,
  interp~ : Interp = Bilinear,
) -> @core.Mat raise @core.Refused {
  if m23.length() != 6 {
    raise @core.Shape("warp_affine expects 6-element 2x3 matrix")
  }
  // Invert 2x2 linear part
  let a = m23[0]
  let b = m23[1]
  let tx = m23[2]
  let c = m23[3]
  let d = m23[4]
  let ty = m23[5]
  let det = a * d - b * c
  if det.abs() < 1.0e-12 {
    raise @core.Singular("singular affine matrix")
  }
  let ia = d / det
  let ib = -b / det
  let ic = -c / det
  let id = a / det
  let dst = @core.Mat::zeros(
    dst_h,
    dst_w,
    channels=src.channels,
    depth=src.depth,
  )
  let ch = src.channels.to_int()
  for y = 0; y < dst_h.to_int(); y = y + 1 {
    for x = 0; x < dst_w.to_int(); x = x + 1 {
      let dx = x.to_double() - tx
      let dy = y.to_double() - ty
      let sx = ia * dx + ib * dy
      let sy = ic * dx + id * dy
      if sx >= -0.5 &&
        sx <= src.cols.to_double() - 0.5 &&
        sy >= -0.5 &&
        sy <= src.rows.to_double() - 0.5 {
        for k = 0; k < ch; k = k + 1 {
          dst.set(y, x, sample_at(src, sy, sx, k, interp), c=k)
        }
      }
    }
  }
  dst
}

///|
fn invert_3x3(h : Array[Double]) -> Array[Double] raise @core.Refused {
  let a = h[0]
  let b = h[1]
  let c = h[2]
  let d = h[3]
  let e = h[4]
  let f = h[5]
  let g = h[6]
  let hv = h[7]
  let i = h[8]
  let c00 = e * i - f * hv
  let c01 = -(d * i - f * g)
  let c02 = d * hv - e * g
  let c10 = -(b * i - c * hv)
  let c11 = a * i - c * g
  let c12 = -(a * hv - b * g)
  let c20 = b * f - c * e
  let c21 = -(a * f - c * d)
  let c22 = a * e - b * d
  let det = a * c00 + b * c01 + c * c02
  if det.abs() < 1.0e-12 {
    raise @core.Singular("singular homography")
  }
  [
    c00 / det,
    c10 / det,
    c20 / det,
    c01 / det,
    c11 / det,
    c21 / det,
    c02 / det,
    c12 / det,
    c22 / det,
  ]
}

///|
pub fn warp_perspective(
  src : @core.Mat,
  h33 : Array[Double],
  dst_h : Int32,
  dst_w : Int32,
  interp~ : Interp = Bilinear,
) -> @core.Mat raise @core.Refused {
  if h33.length() != 9 {
    raise @core.Shape("warp_perspective expects 9-element 3x3 matrix")
  }
  let inv = invert_3x3(h33)
  let dst = @core.Mat::zeros(
    dst_h,
    dst_w,
    channels=src.channels,
    depth=src.depth,
  )
  let ch = src.channels.to_int()
  for y = 0; y < dst_h.to_int(); y = y + 1 {
    for x = 0; x < dst_w.to_int(); x = x + 1 {
      let fx = x.to_double()
      let fy = y.to_double()
      let denom = inv[6] * fx + inv[7] * fy + inv[8]
      if denom.abs() > 1.0e-12 {
        let sx = (inv[0] * fx + inv[1] * fy + inv[2]) / denom
        let sy = (inv[3] * fx + inv[4] * fy + inv[5]) / denom
        if sx >= 0.0 &&
          sx <= (src.cols - 1).to_double() &&
          sy >= 0.0 &&
          sy <= (src.rows - 1).to_double() {
          for k = 0; k < ch; k = k + 1 {
            dst.set(y, x, sample_at(src, sy, sx, k, interp), c=k)
          }
        }
      }
    }
  }
  dst
}

///|
pub fn remap(
  src : @core.Mat,
  map_x : @core.Mat,
  map_y : @core.Mat,
  interp~ : Interp = Bilinear,
) -> @core.Mat raise @core.Refused {
  if map_x.rows != map_y.rows || map_x.cols != map_y.cols {
    raise @core.Shape("map_x and map_y shape mismatch")
  }
  let h = map_x.rows
  let w = map_x.cols
  let dst = @core.Mat::zeros(h, w, channels=src.channels, depth=src.depth)
  let ch = src.channels.to_int()
  for y = 0; y < h.to_int(); y = y + 1 {
    for x = 0; x < w.to_int(); x = x + 1 {
      let sx = map_x.at(y, x)
      let sy = map_y.at(y, x)
      if sx >= 0.0 &&
        sx <= (src.cols - 1).to_double() &&
        sy >= 0.0 &&
        sy <= (src.rows - 1).to_double() {
        for k = 0; k < ch; k = k + 1 {
          dst.set(y, x, sample_at(src, sy, sx, k, interp), c=k)
        }
      }
    }
  }
  dst
}

///|
/// Extract connected-component boundary contours from a binary image.
pub fn find_contours(
  binary : @core.Mat,
) -> Array[Array[Point2i]] raise @core.Refused {
  let h = binary.rows.to_int()
  let w = binary.cols.to_int()
  let visited = Array::make(h * w, false)
  let contours : Array[Array[Point2i]] = []
  for y = 0; y < h; y = y + 1 {
    for x = 0; x < w; x = x + 1 {
      if binary.at(y, x) > 0.0 && !visited[y * w + x] {
        let queue : Array[(Int32, Int32)] = [(y, x)]
        visited[y * w + x] = true
        let boundary : Array[Point2i] = []
        let mut head = 0
        while head < queue.length() {
          let (cy, cx) = queue[head]
          head = head + 1
          let mut is_edge = false
          for dy = -1; dy <= 1; dy = dy + 1 {
            for dx = -1; dx <= 1; dx = dx + 1 {
              if dy == 0 && dx == 0 {
                continue
              }
              let ny = cy + dy
              let nx = cx + dx
              if ny < 0 ||
                ny >= h ||
                nx < 0 ||
                nx >= w ||
                binary.at(ny, nx) == 0.0 {
                is_edge = true
              } else if !visited[ny * w + nx] {
                visited[ny * w + nx] = true
                queue.push((ny, nx))
              }
            }
          }
          if is_edge {
            boundary.push({ x: cx, y: cy, })
          }
        }
        if boundary.length() > 0 {
          contours.push(boundary)
        }
      }
    }
  }
  contours
}

///|
fn point_line_dist(p : Point2i, a : Point2i, b : Point2i) -> Double {
  let dx = (b.x - a.x).to_double()
  let dy = (b.y - a.y).to_double()
  let len = (dx * dx + dy * dy).sqrt()
  if len < 1.0e-12 {
    let px = (p.x - a.x).to_double()
    let py = (p.y - a.y).to_double()
    (px * px + py * py).sqrt()
  } else {
    (dy * p.x.to_double() -
    dx * p.y.to_double() +
    b.x.to_double() * a.y.to_double() -
    b.y.to_double() * a.x.to_double()).abs() /
    len
  }
}

///|
/// Ramer-Douglas-Peucker polyline simplification.
pub fn approx_poly_dp(
  pts : Array[Point2i],
  epsilon : Double,
  closed~ : Bool = true,
) -> Array[Point2i] {
  if pts.length() <= 2 {
    return pts.copy()
  }
  let mut max_d = 0.0
  let mut idx = 0
  let end_i = if closed { pts.length() - 1 } else { pts.length() - 1 }
  for i = 1; i < end_i; i = i + 1 {
    let d = point_line_dist(pts[i], pts[0], pts[end_i])
    if d > max_d {
      max_d = d
      idx = i
    }
  }
  if max_d > epsilon {
    let left = approx_poly_dp(pts[:idx + 1].to_owned(), epsilon, closed=false)
    let right = approx_poly_dp(pts[idx:].to_owned(), epsilon, closed=false)
    let out = left[:left.length() - 1].to_owned()
    for p in right {
      out.push(p)
    }
    out
  } else {
    [pts[0], pts[end_i]]
  }
}

///|
pub fn bounding_rect(pts : Array[Point2i]) -> Rect {
  if pts.length() == 0 {
    return { x: 0, y: 0, width: 0, height: 0, }
  }
  let mut min_x = pts[0].x
  let mut max_x = pts[0].x
  let mut min_y = pts[0].y
  let mut max_y = pts[0].y
  for p in pts {
    if p.x < min_x {
      min_x = p.x
    }
    if p.x > max_x {
      max_x = p.x
    }
    if p.y < min_y {
      min_y = p.y
    }
    if p.y > max_y {
      max_y = p.y
    }
  }
  { x: min_x, y: min_y, width: max_x - min_x + 1, height: max_y - min_y + 1, }
}

///|
pub fn min_area_rect(pts : Array[Point2i]) -> (Point2f, Double, Double, Double) {
  let r = bounding_rect(pts)
  let cx = r.x.to_double() + (r.width.to_double() - 1.0) * 0.5
  let cy = r.y.to_double() + (r.height.to_double() - 1.0) * 0.5
  ({ x: cx, y: cy, }, r.width.to_double(), r.height.to_double(), 0.0)
}

///|
pub fn hough_lines(
  edges : @core.Mat,
  rho_res~ : Double = 1.0,
  theta_res~ : Double = 0.017453292519943295,
  threshold~ : Int32 = 20,
) -> Array[(Double, Double, Int32)] raise @core.Refused {
  let h = edges.rows.to_int()
  let w = edges.cols.to_int()
  let diag = (h * h + w * w).to_double().sqrt().ceil().to_int()
  let n_rho = (2 * diag).to_double() / rho_res
  let n_rho_i = n_rho.ceil().to_int() + 1
  let n_theta = (@math.PI / theta_res).ceil().to_int()
  let acc = Array::make(n_rho_i * n_theta, 0)
  for y = 0; y < h; y = y + 1 {
    for x = 0; x < w; x = x + 1 {
      if edges.at(y, x) > 0.0 {
        for ti = 0; ti < n_theta; ti = ti + 1 {
          let th = ti.to_double() * theta_res
          let rho = x.to_double() * @math.cos(th) +
            y.to_double() * @math.sin(th)
          let ri = ((rho + diag.to_double()) / rho_res).round().to_int()
          if ri >= 0 && ri < n_rho_i {
            acc[ri * n_theta + ti] = acc[ri * n_theta + ti] + 1
          }
        }
      }
    }
  }
  let out : Array[(Double, Double, Int32)] = []
  for ri = 0; ri < n_rho_i; ri = ri + 1 {
    for ti = 0; ti < n_theta; ti = ti + 1 {
      let votes = acc[ri * n_theta + ti]
      if votes >= threshold.to_int() {
        let rho = ri.to_double() * rho_res - diag.to_double()
        let th = ti.to_double() * theta_res
        out.push((rho, th, votes))
      }
    }
  }
  out
}

///|
pub fn hough_circles(
  edges : @core.Mat,
  min_r : Int32,
  max_r : Int32,
  threshold~ : Int32 = 15,
) -> Array[(Int32, Int32, Int32, Int32)] raise @core.Refused {
  let h = edges.rows.to_int()
  let w = edges.cols.to_int()
  let out : Array[(Int32, Int32, Int32, Int32)] = []
  let steps = 24
  for r = min_r.to_int(); r <= max_r.to_int(); r = r + 1 {
    let acc = Array::make(h * w, 0)
    for y = 0; y < h; y = y + 1 {
      for x = 0; x < w; x = x + 1 {
        if edges.at(y, x) > 0.0 {
          for k = 0; k < steps; k = k + 1 {
            let th = 2.0 * @math.PI * k.to_double() / steps.to_double()
            let cx = x - (r.to_double() * @math.cos(th)).round().to_int()
            let cy = y - (r.to_double() * @math.sin(th)).round().to_int()
            if cx >= 0 && cx < w && cy >= 0 && cy < h {
              acc[cy * w + cx] = acc[cy * w + cx] + 1
            }
          }
        }
      }
    }
    for cy = 0; cy < h; cy = cy + 1 {
      for cx = 0; cx < w; cx = cx + 1 {
        let v = acc[cy * w + cx]
        if v >= threshold.to_int() {
          out.push((cx, cy, r, v))
        }
      }
    }
  }
  out
}

///|
/// Order 4 quad corners as `[top_left, top_right, bottom_right, bottom_left]`.
pub fn order_quad_points(
  pts : Array[Point2f],
) -> Array[Point2f] raise @core.Refused {
  if pts.length() != 4 {
    raise @core.Shape("order_quad_points requires 4 points")
  }
  let mut tl = pts[0]
  let mut br = pts[0]
  let mut tr = pts[0]
  let mut bl = pts[0]
  let mut min_sum = pts[0].x + pts[0].y
  let mut max_sum = min_sum
  let mut min_diff = pts[0].y - pts[0].x
  let mut max_diff = min_diff
  for p in pts {
    let s = p.x + p.y
    let d = p.y - p.x
    if s < min_sum {
      min_sum = s
      tl = p
    }
    if s > max_sum {
      max_sum = s
      br = p
    }
    if d < min_diff {
      min_diff = d
      tr = p
    }
    if d > max_diff {
      max_diff = d
      bl = p
    }
  }
  [tl, tr, br, bl]
}

///|
/// Perspective-rectify a quadrilateral region into an `(out_h, out_w)` document image.
pub fn rectify_document(
  src : @core.Mat,
  quad : Array[Point2f],
  out_h : Int32,
  out_w : Int32,
) -> @core.Mat raise @core.Refused {
  let ordered = order_quad_points(quad)
  let dst_pts : Array[Point2f] = [
    { x: 0.0, y: 0.0, },
    { x: (out_w - 1).to_double(), y: 0.0, },
    { x: (out_w - 1).to_double(), y: (out_h - 1).to_double(), },
    { x: 0.0, y: (out_h - 1).to_double(), },
  ]
  // Solve 8x8 homography mapping src -> dst
  let a_vals : Array[Double] = []
  let b_vals : Array[Double] = []
  for i = 0; i < 4; i = i + 1 {
    let sx = ordered[i].x
    let sy = ordered[i].y
    let dx = dst_pts[i].x
    let dy = dst_pts[i].y
    a_vals.push(sx)
    a_vals.push(sy)
    a_vals.push(1.0)
    a_vals.push(0.0)
    a_vals.push(0.0)
    a_vals.push(0.0)
    a_vals.push(-dx * sx)
    a_vals.push(-dx * sy)
    b_vals.push(dx)
    a_vals.push(0.0)
    a_vals.push(0.0)
    a_vals.push(0.0)
    a_vals.push(sx)
    a_vals.push(sy)
    a_vals.push(1.0)
    a_vals.push(-dy * sx)
    a_vals.push(-dy * sy)
    b_vals.push(dy)
  }
  let a_mat = @moonvec.from_doubles(a_vals, [8, 8]) catch {
    _ => raise @core.Runtime("moonvec::from_doubles failed")
  }
  let b_vec = @moonvec.from_doubles(b_vals, [8]) catch {
    _ => raise @core.Runtime("moonvec::from_doubles failed")
  }
  let h_sol = @linalg.solve(a_mat, b_vec) catch {
    _ => raise @core.Singular("rectify_document homography solve failed")
  }
  let hv = h_sol.to_doubles() catch {
    _ => raise @core.Runtime("to_doubles failed")
  }
  let h33 = [hv[0], hv[1], hv[2], hv[3], hv[4], hv[5], hv[6], hv[7], 1.0]
  warp_perspective(src, h33, out_h, out_w)
}

///|
pub fn match_template(
  img : @core.Mat,
  templ : @core.Mat,
  method_~ : MatchMethod = Ncc,
) -> @core.Mat raise @core.Refused {
  if templ.rows > img.rows ||
    templ.cols > img.cols ||
    templ.channels != img.channels {
    raise @core.Shape("template larger than image or channel mismatch")
  }
  let out_h = img.rows - templ.rows + 1
  let out_w = img.cols - templ.cols + 1
  let th = templ.rows.to_int()
  let tw = templ.cols.to_int()
  let ch = templ.channels.to_int()
  let dst = @core.Mat::zeros(out_h, out_w, channels=1, depth=@core.F64)
  let mut t_norm = 0.0
  for c = 0; c < ch; c = c + 1 {
    for ky = 0; ky < th; ky = ky + 1 {
      for kx = 0; kx < tw; kx = kx + 1 {
        let tv = templ.at(ky, kx, c~)
        t_norm = t_norm + tv * tv
      }
    }
  }
  for y = 0; y < out_h.to_int(); y = y + 1 {
    for x = 0; x < out_w.to_int(); x = x + 1 {
      let mut num = 0.0
      let mut i_norm = 0.0
      let mut sq = 0.0
      for c = 0; c < ch; c = c + 1 {
        for ky = 0; ky < th; ky = ky + 1 {
          for kx = 0; kx < tw; kx = kx + 1 {
            let iv = img.at(y + ky, x + kx, c~)
            let tv = templ.at(ky, kx, c~)
            match method_ {
              SqDiff => {
                let d = iv - tv
                sq = sq + d * d
              }
              Ncc => {
                num = num + iv * tv
                i_norm = i_norm + iv * iv
              }
            }
          }
        }
      }
      let score = match method_ {
        SqDiff => sq
        Ncc => {
          let denom = (i_norm * t_norm).sqrt()
          if denom < 1.0e-12 {
            0.0
          } else {
            num / denom
          }
        }
      }
      dst.set(y, x, score)
    }
  }
  dst
}
