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

///|
/// Fast counting-based background subtractor (`CNT`-style pixel stability
/// counter resilient to brief foreground flickers).
pub struct CntBg {
  rows : Int32
  cols : Int32
  bg : Array[Double]
  stability : Array[Int32]
  min_stability : Int32
  max_stability : Int32
  mut initialized : Bool
}

///|
/// Creates a `CntBg` background subtractor for `rows x cols` frames.
pub fn CntBg::new(
  rows : Int32,
  cols : Int32,
  min_stability~ : Int32 = 3,
  max_stability~ : Int32 = 15,
) -> CntBg {
  let n = rows.to_int() * cols.to_int()
  {
    rows,
    cols,
    bg: Array::make(n, 0.0),
    stability: Array::make(n, 0),
    min_stability,
    max_stability,
    initialized: false,
  }
}

///|
/// Updates `CntBg` with `frame` and returns a `U8` foreground mask.
pub fn CntBg::apply(
  self : CntBg,
  frame : @core.Mat,
  thresh~ : Double = 15.0,
) -> @core.Mat raise @core.Refused {
  if frame.rows != self.rows || frame.cols != self.cols {
    raise @core.Shape("CntBg::apply frame size mismatch")
  }
  let h = self.rows.to_int()
  let w = self.cols.to_int()
  let mask = @core.Mat::zeros(self.rows, self.cols, channels=1, depth=@core.U8)
  if !self.initialized {
    for y in 0..<h {
      for x in 0..<w {
        self.bg[y * w + x] = frame.at(y, x, c=0)
        self.stability[y * w + x] = self.min_stability
      }
    }
    self.initialized = true
    return mask
  }
  for y in 0..<h {
    for x in 0..<w {
      let i = y * w + x
      let v = frame.at(y, x, c=0)
      if (v - self.bg[i]).abs() <= thresh {
        let s = self.stability[i] + 1
        self.stability[i] = if s > self.max_stability {
          self.max_stability
        } else {
          s
        }
        self.bg[i] = 0.9 * self.bg[i] + 0.1 * v
      } else {
        mask.set(y, x, 255.0, c=0)
        let s = self.stability[i] - 1
        if s < 0 {
          self.bg[i] = v
          self.stability[i] = 0
        } else {
          self.stability[i] = s
        }
      }
    }
  }
  mask
}

///|
/// Two-component adaptive Gaussian Mixture background subtractor (`Mog2`-style)
/// with per-pixel dominant background matching and shadow suppression.
pub struct Mog2Bg {
  rows : Int32
  cols : Int32
  w1 : Array[Double]
  m1 : Array[Double]
  v1 : Array[Double]
  m2 : Array[Double]
  v2 : Array[Double]
  mut initialized : Bool
}

///|
/// Allocates a `Mog2Bg` background subtractor for `rows x cols` grayscale frames.
pub fn Mog2Bg::new(rows : Int32, cols : Int32) -> Mog2Bg {
  let n = rows.to_int() * cols.to_int()
  {
    rows,
    cols,
    w1: Array::make(n, 1.0),
    m1: Array::make(n, 0.0),
    v1: Array::make(n, 25.0),
    m2: Array::make(n, 0.0),
    v2: Array::make(n, 25.0),
    initialized: false,
  }
}

///|
/// Updates `Mog2Bg` with `frame`, returning `0` (background), `127` (shadow
/// when `detect_shadows`), or `255` (foreground).
pub fn Mog2Bg::apply(
  self : Mog2Bg,
  frame : @core.Mat,
  alpha~ : Double = 0.05,
  var_thresh~ : Double = 3.0,
  detect_shadows~ : Bool = true,
) -> @core.Mat raise @core.Refused {
  if frame.rows != self.rows || frame.cols != self.cols {
    raise @core.Shape("Mog2Bg::apply frame size mismatch")
  }
  let h = self.rows.to_int()
  let w = self.cols.to_int()
  let mask = @core.Mat::zeros(self.rows, self.cols, channels=1, depth=@core.U8)
  if !self.initialized {
    for y in 0..<h {
      for x in 0..<w {
        let i = y * w + x
        let v = frame.at(y, x, c=0)
        self.m1[i] = v
        self.m2[i] = v
      }
    }
    self.initialized = true
    return mask
  }
  for y in 0..<h {
    for x in 0..<w {
      let i = y * w + x
      let v = frame.at(y, x, c=0)
      let d1 = v - self.m1[i]
      let std1 = self.v1[i].sqrt()
      let d2 = v - self.m2[i]
      let std2 = self.v2[i].sqrt()
      if d1.abs() <= var_thresh * std1 {
        self.m1[i] = (1.0 - alpha) * self.m1[i] + alpha * v
        let nv = (1.0 - alpha) * self.v1[i] + alpha * d1 * d1
        self.v1[i] = if nv > 4.0 { nv } else { 4.0 }
        let nw = self.w1[i] + alpha * (1.0 - self.w1[i])
        self.w1[i] = if nw > 1.0 { 1.0 } else { nw }
      } else if d2.abs() <= var_thresh * std2 && self.w1[i] < 0.7 {
        self.m2[i] = (1.0 - alpha) * self.m2[i] + alpha * v
        let nv = (1.0 - alpha) * self.v2[i] + alpha * d2 * d2
        self.v2[i] = if nv > 4.0 { nv } else { 4.0 }
      } else {
        if detect_shadows &&
          self.m1[i] > 1.0 &&
          v < self.m1[i] &&
          v / self.m1[i] >= 0.5 &&
          v / self.m1[i] <= 0.85 {
          mask.set(y, x, 127.0, c=0)
        } else {
          mask.set(y, x, 255.0, c=0)
        }
        self.w1[i] = (1.0 - alpha) * self.w1[i]
        self.m2[i] = (1.0 - alpha * 2.0) * self.m2[i] + alpha * 2.0 * v
        let nv = (1.0 - alpha) * self.v2[i] + alpha * d2 * d2
        self.v2[i] = if nv > 4.0 { nv } else { 4.0 }
      }
    }
  }
  mask
}
