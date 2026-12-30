// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Batched `[B, C, H, W]` spatial grid sampling kernels (`batch_grid_sample`).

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
