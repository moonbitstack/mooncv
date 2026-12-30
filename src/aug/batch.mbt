// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Batched `[B, C, H, W]` spatial sampling and fused single-pass geometric
// augmentation pipeline (`GpuAugPipe`), avoiding repeated resampling blur.

///|
/// Interpolation kernel used by `batch_grid_sample`.
#derive(Eq, @debug.Debug)
pub(all) enum GridSampleMode {
  Nearest
  Bilinear
  Bicubic
}

///|
/// Boundary padding rule for out-of-range normalized sampling coordinates.
#derive(Eq, @debug.Debug)
pub(all) enum PaddingMode {
  Zeros
  Border
  Reflection
}

///|
fn reflect_coord_f64(x : Double, lo : Double, hi : Double) -> Double {
  if hi <= lo {
    return lo
  }
  let span = hi - lo
  let period = 2.0 * span
  let mut t = (x - lo) % period
  if t < 0.0 {
    t = t + period
  }
  if t > span {
    hi - (t - span)
  } else {
    lo + t
  }
}

///|
fn sample_padded_nchw(
  data : Array[Double],
  base : Int32,
  h : Int32,
  w : Int32,
  y : Int32,
  x : Int32,
  padding : PaddingMode,
) -> Double {
  match padding {
    Zeros =>
      if y < 0 || y >= h || x < 0 || x >= w {
        0.0
      } else {
        data[base + y * w + x]
      }
    Border => {
      let yy = if y < 0 { 0 } else if y >= h { h - 1 } else { y }
      let xx = if x < 0 { 0 } else if x >= w { w - 1 } else { x }
      data[base + yy * w + xx]
    }
    Reflection => {
      let yy = reflect_coord_f64(y.to_double(), 0.0, (h - 1).to_double())
        .round()
        .to_int()
      let xx = reflect_coord_f64(x.to_double(), 0.0, (w - 1).to_double())
        .round()
        .to_int()
      data[base + yy * w + xx]
    }
  }
}

///|
fn cubic_weight(t : Double) -> Double {
  let a = -0.5
  let x = t.abs()
  if x <= 1.0 {
    (a + 2.0) * x * x * x - (a + 3.0) * x * x + 1.0
  } else if x < 2.0 {
    a * x * x * x - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a
  } else {
    0.0
  }
}

///|
fn unnormalize_coord(
  norm : Double,
  size : Int32,
  align_corners : Bool,
) -> Double {
  if align_corners {
    0.5 * (norm + 1.0) * (size - 1).to_double()
  } else {
    0.5 * ((norm + 1.0) * size.to_double() - 1.0)
  }
}

///|
fn read_ndarray_doubles(
  t : @moonvec.NDArray,
) -> Array[Double] raise @core.Refused {
  t.to_doubles() catch {
    err => raise @core.Runtime(Show::to_string(err))
  }
}

///|
fn make_ndarray(
  data : Array[Double],
  shape : Array[Int32],
) -> @moonvec.NDArray raise @core.Refused {
  @moonvec.from_doubles(data, shape) catch {
    err => raise @core.Runtime(Show::to_string(err))
  }
}

///|
/// Samples a `[B, C, H, W]` NCHW batch tensor using a `[B, H_out, W_out, 2]`
/// normalized coordinate grid in `[-1, 1]` `(x, y)`.
pub fn batch_grid_sample(
  input : @moonvec.NDArray,
  grid : @moonvec.NDArray,
  mode~ : GridSampleMode = Bilinear,
  padding~ : PaddingMode = Zeros,
  align_corners~ : Bool = false,
) -> @moonvec.NDArray raise @core.Refused {
  let ish = input.shape()
  let gsh = grid.shape()
  if ish.length() != 4 || gsh.length() != 4 || gsh[3] != 2 {
    raise @core.Shape(
      "batch_grid_sample expects [B,C,H,W] input and [B,H_out,W_out,2] grid",
    )
  }
  let b = ish[0].to_int()
  let c = ish[1].to_int()
  let h = ish[2].to_int()
  let w = ish[3].to_int()
  let ho = gsh[1].to_int()
  let wo = gsh[2].to_int()
  if gsh[0].to_int() != b {
    raise @core.Shape("batch_grid_sample batch size mismatch")
  }
  let inp = read_ndarray_doubles(input)
  let grd = read_ndarray_doubles(grid)
  let out = Array::make(b * c * ho * wo, 0.0)
  for bi in 0..<b {
    for oy in 0..<ho {
      for ox in 0..<wo {
        let gidx = ((bi * ho + oy) * wo + ox) * 2
        let ix_raw = unnormalize_coord(grd[gidx], w, align_corners)
        let iy_raw = unnormalize_coord(grd[gidx + 1], h, align_corners)
        let ix = match padding {
          Reflection => reflect_coord_f64(ix_raw, 0.0, (w - 1).to_double())
          _ => ix_raw
        }
        let iy = match padding {
          Reflection => reflect_coord_f64(iy_raw, 0.0, (h - 1).to_double())
          _ => iy_raw
        }
        for ci in 0..<c {
          let base = (bi * c + ci) * h * w
          let val = match mode {
            Nearest =>
              sample_padded_nchw(
                inp,
                base,
                h,
                w,
                iy.round().to_int(),
                ix.round().to_int(),
                padding,
              )
            Bilinear => {
              let x0 = ix.floor().to_int()
              let y0 = iy.floor().to_int()
              let fx = ix - x0.to_double()
              let fy = iy - y0.to_double()
              let v00 = sample_padded_nchw(inp, base, h, w, y0, x0, padding)
              let v01 = sample_padded_nchw(inp, base, h, w, y0, x0 + 1, padding)
              let v10 = sample_padded_nchw(inp, base, h, w, y0 + 1, x0, padding)
              let v11 = sample_padded_nchw(
                inp,
                base,
                h,
                w,
                y0 + 1,
                x0 + 1,
                padding,
              )
              (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) +
              fy * ((1.0 - fx) * v10 + fx * v11)
            }
            Bicubic => {
              let x0 = ix.floor().to_int()
              let y0 = iy.floor().to_int()
              let fx = ix - x0.to_double()
              let fy = iy - y0.to_double()
              let mut acc = 0.0
              for dy in -1..<=2 {
                let wy = cubic_weight(fy - dy.to_double())
                for dx in -1..<=2 {
                  let wx = cubic_weight(fx - dx.to_double())
                  acc = acc +
                    wy *
                    wx *
                    sample_padded_nchw(
                      inp,
                      base,
                      h,
                      w,
                      y0 + dy,
                      x0 + dx,
                      padding,
                    )
                }
              }
              acc
            }
          }
          out[((bi * c + ci) * ho + oy) * wo + ox] = val
        }
      }
    }
  }
  make_ndarray(out, [b, c, ho, wo])
}

///|
/// Builds a row-major 3x3 homogeneous affine matrix in normalized `[-1, 1]` coordinates.
pub fn affine_matrix_2d(
  angle_rad~ : Double = 0.0,
  scale_x~ : Double = 1.0,
  scale_y~ : Double = 1.0,
  tx~ : Double = 0.0,
  ty~ : Double = 0.0,
  shear_x~ : Double = 0.0,
  shear_y~ : Double = 0.0,
) -> FixedArray[Double] {
  let c = @math.cos(angle_rad)
  let s = @math.sin(angle_rad)
  let m00 = c * scale_x - s * shear_y * scale_y
  let m01 = c * shear_x * scale_x - s * scale_y
  let m10 = s * scale_x + c * shear_y * scale_y
  let m11 = s * shear_x * scale_x + c * scale_y
  [m00, m01, tx, m10, m11, ty, 0.0, 0.0, 1.0]
}

///|
/// Multiplies two row-major 3x3 homogeneous matrices `a * b`.
pub fn matmul3(
  a : FixedArray[Double],
  b : FixedArray[Double],
) -> FixedArray[Double] {
  let out : FixedArray[Double] = FixedArray::make(9, 0.0)
  for r in 0..<3 {
    for c in 0..<3 {
      out[r * 3 + c] = a[r * 3] * b[c] +
        a[r * 3 + 1] * b[3 + c] +
        a[r * 3 + 2] * b[6 + c]
    }
  }
  out
}

///|
/// Inverts a row-major 3x3 homography matrix, raising `Singular` if degenerate.
pub fn invert_homography(
  m : FixedArray[Double],
) -> FixedArray[Double] raise @core.Refused {
  let a = m[0]
  let b = m[1]
  let c = m[2]
  let d = m[3]
  let e = m[4]
  let f = m[5]
  let g = m[6]
  let h = m[7]
  let i = m[8]
  let c00 = e * i - f * h
  let c01 = -(d * i - f * g)
  let c02 = d * h - e * g
  let det = a * c00 + b * c01 + c * c02
  if det.abs() < 1.0e-12 {
    raise @core.Singular("invert_homography singular matrix")
  }
  let inv = 1.0 / det
  [
    c00 * inv,
    -(b * i - c * h) * inv,
    (b * f - c * e) * inv,
    c01 * inv,
    (a * i - c * g) * inv,
    -(a * f - c * d) * inv,
    c02 * inv,
    -(a * h - b * g) * inv,
    (a * e - b * d) * inv,
  ]
}

///|
fn build_homography_grid(
  matrices : ArrayView[FixedArray[Double]],
  out_h : Int32,
  out_w : Int32,
) -> @moonvec.NDArray raise @core.Refused {
  let b = matrices.length()
  let buf = Array::make(b * out_h * out_w * 2, 0.0)
  for bi in 0..<b {
    let inv = invert_homography(matrices[bi])
    for oy in 0..<out_h {
      let yn = 2.0 * (oy.to_double() + 0.5) / out_h.to_double() - 1.0
      for ox in 0..<out_w {
        let xn = 2.0 * (ox.to_double() + 0.5) / out_w.to_double() - 1.0
        let w = inv[6] * xn + inv[7] * yn + inv[8]
        let denom = if w.abs() > 1.0e-12 { w } else { 1.0e-12 }
        let sx = (inv[0] * xn + inv[1] * yn + inv[2]) / denom
        let sy = (inv[3] * xn + inv[4] * yn + inv[5]) / denom
        let idx = ((bi * out_h + oy) * out_w + ox) * 2
        buf[idx] = sx
        buf[idx + 1] = sy
      }
    }
  }
  make_ndarray(buf, [b, out_h, out_w, 2])
}

///|
/// Warps a `[B, C, H, W]` batch tensor with per-sample 3x3 homography matrices
/// in a single resampled pass.
pub fn batch_warp_persp(
  input : @moonvec.NDArray,
  matrices : ArrayView[FixedArray[Double]],
  out_h~ : Int32,
  out_w~ : Int32,
  mode~ : GridSampleMode = Bilinear,
  padding~ : PaddingMode = Zeros,
) -> @moonvec.NDArray raise @core.Refused {
  let grid = build_homography_grid(matrices, out_h.to_int(), out_w.to_int())
  batch_grid_sample(input, grid, mode~, padding~)
}

///|
/// Warps a `[B, C, H, W]` batch tensor with per-sample 3x3 affine matrices.
pub fn batch_warp_affine(
  input : @moonvec.NDArray,
  matrices : ArrayView[FixedArray[Double]],
  out_h~ : Int32,
  out_w~ : Int32,
  mode~ : GridSampleMode = Bilinear,
  padding~ : PaddingMode = Zeros,
) -> @moonvec.NDArray raise @core.Refused {
  batch_warp_persp(input, matrices, out_h~, out_w~, mode~, padding~)
}

///|
/// Applies stateless per-sample brightness/contrast jitter to a `[B, C, H, W]` tensor.
pub fn batch_color_jitter(
  input : @moonvec.NDArray,
  rng_key : @key.Key,
  brightness~ : Double = 0.2,
  contrast~ : Double = 0.2,
) -> @moonvec.NDArray raise @core.Refused {
  let sh = input.shape()
  if sh.length() != 4 {
    raise @core.Shape("batch_color_jitter expects [B,C,H,W] tensor")
  }
  let b = sh[0].to_int()
  let plane = sh[1].to_int() * sh[2].to_int() * sh[3].to_int()
  let data = read_ndarray_doubles(input)
  let keys = rng_key.split_n(b)
  for bi in 0..<b {
    let bf = 1.0 + (keys[bi].uniform_f64(0UL) * 2.0 - 1.0) * brightness
    let cf = 1.0 + (keys[bi].uniform_f64(1UL) * 2.0 - 1.0) * contrast
    let start = bi * plane
    let mut sum = 0.0
    for i in 0..<plane {
      sum = sum + data[start + i]
    }
    let mean = if plane > 0 { sum / plane.to_double() } else { 0.0 }
    for i in 0..<plane {
      data[start + i] = (data[start + i] * bf - mean) * cf + mean
    }
  }
  make_ndarray(data, sh)
}

///|
/// Fused batch augmentation pipeline that multiplies all geometric 3x3
/// transforms into a single matrix so pixels are resampled only once.
pub struct GpuAugPipe {
  transforms : Array[FixedArray[Double]]
}

///|
/// Creates an empty identity `GpuAugPipe`.
pub fn GpuAugPipe::new() -> GpuAugPipe {
  { transforms: [], }
}

///|
/// Appends a 3x3 homogeneous geometric transform to the fused chain.
pub fn GpuAugPipe::add_transform(
  self : GpuAugPipe,
  mat : FixedArray[Double],
) -> GpuAugPipe {
  let next = self.transforms.copy()
  next.push(mat)
  { transforms: next, }
}

///|
/// Number of geometric transforms fused into this pipeline.
pub fn GpuAugPipe::transform_count(self : GpuAugPipe) -> Int32 {
  self.transforms.length()
}

///|
/// Computes the single fused 3x3 matrix representing all chained transforms.
pub fn GpuAugPipe::fused_matrix(self : GpuAugPipe) -> FixedArray[Double] {
  let mut acc : FixedArray[Double] = [
    1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
  ]
  for m in self.transforms {
    acc = matmul3(m, acc)
  }
  acc
}

///|
/// Executes the fused geometric pipeline in one resampling pass, optionally
/// followed by stateless batch color jitter.
pub fn GpuAugPipe::apply(
  self : GpuAugPipe,
  input : @moonvec.NDArray,
  out_h~ : Int32,
  out_w~ : Int32,
  mode~ : GridSampleMode = Bilinear,
  padding~ : PaddingMode = Zeros,
  color_key? : @key.Key,
  brightness~ : Double = 0.0,
  contrast~ : Double = 0.0,
) -> @moonvec.NDArray raise @core.Refused {
  let b = input.shape()[0].to_int()
  let fused = self.fused_matrix()
  let mats = Array::make(b, fused)
  let warped = batch_warp_persp(input, mats[:], out_h~, out_w~, mode~, padding~)
  match color_key {
    None => warped
    Some(k) => batch_color_jitter(warped, k, brightness~, contrast~)
  }
}
