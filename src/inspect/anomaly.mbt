// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Golden-template statistical variation model for surface defect detection.

///|
/// Pixel-wise mean and standard-deviation statistical envelope learned from
/// defect-free golden training images.
pub struct VariationModel {
  rows : Int32
  cols : Int32
  mean : Array[Double]
  var_sum : Array[Double]
  mut count : Int32
}

///|
/// Allocates an empty `VariationModel` for single-channel `rows x cols` images.
pub fn VariationModel::new(rows : Int32, cols : Int32) -> VariationModel {
  let n = rows.to_int() * cols.to_int()
  {
    rows,
    cols,
    mean: Array::make(n, 0.0),
    var_sum: Array::make(n, 0.0),
    count: 0,
  }
}

///|
/// Folds one defect-free training image into the model using Welford's online
/// mean/variance update.
pub fn VariationModel::train(
  self : VariationModel,
  img : @core.Mat,
) -> Unit raise @core.Refused {
  if img.rows != self.rows || img.cols != self.cols {
    raise @core.Shape("VariationModel::train image size mismatch")
  }
  self.count = self.count + 1
  let n = self.count.to_double()
  let w = self.cols.to_int()
  for y in 0..<self.rows.to_int() {
    for x in 0..<w {
      let i = y * w + x
      let v = img.at(y, x, c=0)
      let delta = v - self.mean[i]
      self.mean[i] = self.mean[i] + delta / n
      let delta2 = v - self.mean[i]
      self.var_sum[i] = self.var_sum[i] + delta * delta2
    }
  }
}

///|
/// Flags pixels outside `mean +/- (abs_tol + var_tol * std)` with `255.0`.
pub fn VariationModel::compare(
  self : VariationModel,
  img : @core.Mat,
  abs_tol~ : Double = 5.0,
  var_tol~ : Double = 3.0,
) -> @core.Mat raise @core.Refused {
  if img.rows != self.rows || img.cols != self.cols {
    raise @core.Shape("VariationModel::compare image size mismatch")
  }
  let out = @core.Mat::zeros(self.rows, self.cols, channels=1, depth=@core.U8)
  let w = self.cols.to_int()
  let denom = if self.count > 1 { (self.count - 1).to_double() } else { 1.0 }
  for y in 0..<self.rows.to_int() {
    for x in 0..<w {
      let i = y * w + x
      let std = if self.count > 1 {
        (self.var_sum[i] / denom).sqrt()
      } else {
        0.0
      }
      let tol = abs_tol + var_tol * std
      if (img.at(y, x, c=0) - self.mean[i]).abs() > tol {
        out.set(y, x, 255.0, c=0)
      }
    }
  }
  out
}
