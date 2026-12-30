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

///|
/// Dual-threshold hysteresis defect mask: pixels above `high_tol` seed defects
/// and connected pixels above `low_tol` are retained.
pub fn VariationModel::hysteresis_defects(
  self : VariationModel,
  img : @core.Mat,
  low_tol~ : Double = 3.0,
  high_tol~ : Double = 10.0,
  var_tol~ : Double = 3.0,
) -> @core.Mat raise @core.Refused {
  let strong = self.compare(img, abs_tol=high_tol, var_tol~)
  let weak = self.compare(img, abs_tol=low_tol, var_tol~)
  let h = self.rows.to_int()
  let w = self.cols.to_int()
  let out = strong.clone()
  let qy : Array[Int32] = []
  let qx : Array[Int32] = []
  for y in 0..<h {
    for x in 0..<w {
      if out.at(y, x, c=0) > 127.0 {
        qy.push(y)
        qx.push(x)
      }
    }
  }
  let mut head = 0
  while head < qy.length() {
    let cy = qy[head]
    let cx = qx[head]
    head = head + 1
    for dy in -1..<=1 {
      for dx in -1..<=1 {
        let ny = cy + dy
        let nx = cx + dx
        if ny >= 0 && ny < h && nx >= 0 && nx < w {
          if out.at(ny, nx, c=0) < 127.0 && weak.at(ny, nx, c=0) > 127.0 {
            out.set(ny, nx, 255.0, c=0)
            qy.push(ny)
            qx.push(nx)
          }
        }
      }
    }
  }
  out
}

///|
/// Suppresses periodic row/column texture background by subtracting the
/// row-mean + column-mean separable harmonic projection.
pub fn periodic_notch_residual(
  img : @core.Mat,
) -> @core.Mat raise @core.Refused {
  let h = img.rows.to_int()
  let w = img.cols.to_int()
  let row_mean = Array::make(h, 0.0)
  let col_mean = Array::make(w, 0.0)
  let mut total = 0.0
  for y in 0..<h {
    for x in 0..<w {
      let v = img.at(y, x, c=0)
      row_mean[y] = row_mean[y] + v
      col_mean[x] = col_mean[x] + v
      total = total + v
    }
  }
  let global_m = if h * w > 0 { total / (h * w).to_double() } else { 0.0 }
  for y in 0..<h {
    row_mean[y] = row_mean[y] / w.to_double()
  }
  for x in 0..<w {
    col_mean[x] = col_mean[x] / h.to_double()
  }
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let bg = row_mean[y] + col_mean[x] - global_m
      out.set(y, x, (img.at(y, x, c=0) - bg).abs(), c=0)
    }
  }
  out
}

///|
/// Detects surface defects via dual-threshold hysteresis around the learned
/// golden-template statistical envelope.
pub fn VariationModel::detect_defects(
  self : VariationModel,
  img : @core.Mat,
  low_tol~ : Double = 3.0,
  high_tol~ : Double = 10.0,
  var_tol~ : Double = 3.0,
) -> @core.Mat raise @core.Refused {
  self.hysteresis_defects(img, low_tol~, high_tol~, var_tol~)
}

///|
/// Suppresses periodic texture background and returns a residual defect map
/// (optionally binarized when `thresh` is supplied).
pub fn fft_texture_defect(
  img : @core.Mat,
  thresh? : Double,
) -> @core.Mat raise @core.Refused {
  let resid = periodic_notch_residual(img)
  match thresh {
    None => resid
    Some(t) => {
      let h = resid.rows.to_int()
      let w = resid.cols.to_int()
      let out = @core.Mat::zeros(h, w, channels=1, depth=@core.U8)
      for y in 0..<h {
        for x in 0..<w {
          if resid.at(y, x, c=0) > t {
            out.set(y, x, 255.0, c=0)
          }
        }
      }
      out
    }
  }
}

///|
/// PatchCore-style nearest-neighbor patch memory index wrapper.
pub struct PatchCoreIndex {
  inner : PatchMemory
}

///|
/// Creates an empty `PatchCoreIndex`.
pub fn PatchCoreIndex::new(
  patch_size~ : Int32 = 3,
  stride~ : Int32 = 1,
) -> PatchCoreIndex {
  { inner: PatchMemory::new(patch_size~, stride~), }
}

///|
/// Populates the nominal patch memory index from defect-free images.
pub fn PatchCoreIndex::fit(
  self : PatchCoreIndex,
  images : ArrayView[@core.Mat],
) -> Unit raise @core.Refused {
  self.inner.fit(images)
}

///|
/// Computes the L2 nearest-neighbor anomaly heat map for `img`.
pub fn PatchCoreIndex::anomaly_map(
  self : PatchCoreIndex,
  img : @core.Mat,
) -> @core.Mat raise @core.Refused {
  self.inner.anomaly_map(img)
}

///|
/// Lightweight patch memory-bank anomaly detector (PatchCore-inspired
/// nearest-neighbor patch distance heat map).
pub struct PatchMemory {
  patch_size : Int32
  stride : Int32
  bank : Array[Array[Double]]
}

///|
pub fn PatchMemory::new(
  patch_size~ : Int32 = 3,
  stride~ : Int32 = 1,
) -> PatchMemory {
  {
    patch_size: if patch_size > 0 {
      patch_size
    } else {
      3
    },
    stride: if stride > 0 {
      stride
    } else {
      1
    },
    bank: [],
  }
}

///|
fn extract_patch(
  img : @core.Mat,
  y0 : Int32,
  x0 : Int32,
  p : Int32,
) -> Array[Double] raise @core.Refused {
  let vec = Array::make(p * p, 0.0)
  for dy in 0..<p {
    for dx in 0..<p {
      vec[dy * p + dx] = img.at(y0 + dy, x0 + dx, c=0)
    }
  }
  vec
}

///|
/// Populates the nominal patch memory bank from defect-free images.
pub fn PatchMemory::fit(
  self : PatchMemory,
  images : ArrayView[@core.Mat],
) -> Unit raise @core.Refused {
  let p = self.patch_size.to_int()
  let st = self.stride.to_int()
  for img in images {
    let h = img.rows.to_int()
    let w = img.cols.to_int()
    let mut y = 0
    while y + p <= h {
      let mut x = 0
      while x + p <= w {
        self.bank.push(extract_patch(img, y, x, p))
        x = x + st
      }
      y = y + st
    }
  }
}

///|
/// Scores each spatial location by L2 distance to its nearest nominal patch.
pub fn PatchMemory::anomaly_map(
  self : PatchMemory,
  img : @core.Mat,
) -> @core.Mat raise @core.Refused {
  let h = img.rows.to_int()
  let w = img.cols.to_int()
  let p = self.patch_size.to_int()
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  if self.bank.is_empty() || h < p || w < p {
    return out
  }
  let half = p / 2
  for y = 0; y <= h - p; y = y + 1 {
    for x = 0; x <= w - p; x = x + 1 {
      let q = extract_patch(img, y, x, p)
      let mut best = 1.0e300
      for b in self.bank {
        let mut d2 = 0.0
        for i in 0..<q.length() {
          let diff = q[i] - b[i]
          d2 = d2 + diff * diff
        }
        if d2 < best {
          best = d2
        }
      }
      out.set(y + half, x + half, best.sqrt(), c=0)
    }
  }
  out
}
