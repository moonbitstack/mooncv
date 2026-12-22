// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Adaptive running-Gaussian background subtractor for foreground motion masks.

///|
/// Per-pixel adaptive Gaussian background subtractor (`Mog2`-style single-mode
/// variance-normalized foreground detector).
pub struct BgModel {
  rows : Int32
  cols : Int32
  mean : Array[Double]
  variance : Array[Double]
  mut initialized : Bool
}

///|
/// Allocates an adaptive background model for `rows x cols` grayscale frames.
pub fn BgModel::new(rows : Int32, cols : Int32) -> BgModel {
  let n = rows.to_int() * cols.to_int()
  {
    rows,
    cols,
    mean: Array::make(n, 0.0),
    variance: Array::make(n, 25.0),
    initialized: false,
  }
}

///|
/// Updates the background statistics with `frame` and returns a `U8` foreground
/// mask (`255` where `|x - mean| > thresh * sqrt(var)`).
pub fn BgModel::apply(
  self : BgModel,
  frame : @core.Mat,
  alpha~ : Double = 0.05,
  var_thresh~ : Double = 3.0,
) -> @core.Mat raise @core.Refused {
  if frame.rows != self.rows || frame.cols != self.cols {
    raise @core.Shape("BgModel::apply frame size mismatch")
  }
  let h = self.rows.to_int()
  let w = self.cols.to_int()
  let mask = @core.Mat::zeros(self.rows, self.cols, channels=1, depth=@core.U8)
  if !self.initialized {
    for y in 0..<h {
      for x in 0..<w {
        self.mean[y * w + x] = frame.at(y, x, c=0)
        self.variance[y * w + x] = 25.0
      }
    }
    self.initialized = true
    return mask
  }
  for y in 0..<h {
    for x in 0..<w {
      let i = y * w + x
      let v = frame.at(y, x, c=0)
      let d = v - self.mean[i]
      let std = self.variance[i].sqrt()
      if d.abs() > var_thresh * std {
        mask.set(y, x, 255.0, c=0)
      }
      self.mean[i] = (1.0 - alpha) * self.mean[i] + alpha * v
      let nv = (1.0 - alpha) * self.variance[i] + alpha * d * d
      self.variance[i] = if nv > 4.0 { nv } else { 4.0 }
    }
  }
  mask
}
