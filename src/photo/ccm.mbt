// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Linear 3x3 color-correction matrix (CCM) fitting against reference color-card
// patches via least squares (`moonvec/linalg.lstsq`).

///|
/// Fitted 3x3 RGB color-correction matrix transforming measured linear RGB to
/// target reference RGB.
#derive(Debug)
pub(all) struct ColorCardModel {
  matrix : Array[Double]
}

///|
/// Fits a 3x3 color-correction matrix `M` minimizing `||measured * M - reference||_F`.
pub fn ColorCardModel::fit(
  measured : Array[(Double, Double, Double)],
  reference : Array[(Double, Double, Double)],
) -> ColorCardModel raise @core.Refused {
  let n = measured.length()
  if n < 3 || n != reference.length() {
    raise @core.Shape("ColorCardModel::fit requires >=3 matching RGB patches")
  }
  let a_vals : Array[Double] = []
  let b_vals : Array[Double] = []
  for i in 0..<n {
    let m = measured[i]
    let r = reference[i]
    a_vals.push(m.0)
    a_vals.push(m.1)
    a_vals.push(m.2)
    b_vals.push(r.0)
    b_vals.push(r.1)
    b_vals.push(r.2)
  }
  let a = @moonvec.from_doubles(a_vals, [n, 3], dtype=@moonvec.DType::F64) catch {
    _ => raise @core.Runtime("moonvec from_doubles failed")
  }
  let b = @moonvec.from_doubles(b_vals, [n, 3], dtype=@moonvec.DType::F64) catch {
    _ => raise @core.Runtime("moonvec from_doubles failed")
  }
  let x = @linalg.lstsq(a, b) catch {
    _ => raise @core.Runtime("color-card lstsq failed")
  }
  let matrix = x.to_doubles() catch {
    _ => raise @core.Runtime("color-card matrix read failed")
  }
  { matrix, }
}

///|
/// Applies the fitted 3x3 CCM to a 3-channel RGB `Mat`, clamping to `[0, 255]`.
pub fn ColorCardModel::apply(
  self : ColorCardModel,
  src : @core.Mat,
) -> @core.Mat raise @core.Refused {
  if src.channels != 3 {
    raise @core.Shape("ColorCardModel::apply requires 3-channel RGB Mat")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let m = self.matrix
  let out = @core.Mat::zeros(h, w, channels=3, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let r = src.at(y, x, c=0)
      let g = src.at(y, x, c=1)
      let b = src.at(y, x, c=2)
      let nr = r * m[0] + g * m[3] + b * m[6]
      let ng = r * m[1] + g * m[4] + b * m[7]
      let nb = r * m[2] + g * m[5] + b * m[8]
      out.set(
        y,
        x,
        if nr < 0.0 {
          0.0
        } else if nr > 255.0 {
          255.0
        } else {
          nr
        },
        c=0,
      )
      out.set(
        y,
        x,
        if ng < 0.0 {
          0.0
        } else if ng > 255.0 {
          255.0
        } else {
          ng
        },
        c=1,
      )
      out.set(
        y,
        x,
        if nb < 0.0 {
          0.0
        } else if nb > 255.0 {
          255.0
        } else {
          nb
        },
        c=2,
      )
    }
  }
  out
}

///|
/// Computes RGB RMSE between transformed `measured` patches and `reference`.
pub fn ColorCardModel::rmse(
  self : ColorCardModel,
  measured : Array[(Double, Double, Double)],
  reference : Array[(Double, Double, Double)],
) -> Double {
  let n = measured.length()
  if n == 0 || n != reference.length() {
    return 0.0
  }
  let m = self.matrix
  let mut err = 0.0
  for i in 0..<n {
    let p = measured[i]
    let t = reference[i]
    let dr = p.0 * m[0] + p.1 * m[3] + p.2 * m[6] - t.0
    let dg = p.0 * m[1] + p.1 * m[4] + p.2 * m[7] - t.1
    let db = p.0 * m[2] + p.1 * m[5] + p.2 * m[8] - t.2
    err = err + dr * dr + dg * dg + db * db
  }
  (err / (n * 3).to_double()).sqrt()
}
