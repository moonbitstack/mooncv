// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Upright and squared integral images (summed-area tables) plus online frame
// accumulators for constant-time rectangular region sums and running averages.

///|
/// Computes the upright summed-area table (`(h+1) x (w+1)`, `F64`) of a
/// single-channel image (RGB inputs are converted to grayscale first).
pub fn integral_image(src : @core.Mat) -> @core.Mat raise @core.Refused {
  let gray = if src.channels == 1 {
    src
  } else {
    @core.cvt_color(src, @core.Rgb, @core.Gray)
  }
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let sat = @core.Mat::zeros(h + 1, w + 1, channels=1, depth=@core.F64)
  for y = 1; y <= h; y = y + 1 {
    let mut row_sum = 0.0
    for x = 1; x <= w; x = x + 1 {
      row_sum = row_sum + gray.at(y - 1, x - 1)
      sat.set(y, x, sat.at(y - 1, x) + row_sum)
    }
  }
  sat
}

///|
/// Computes both the upright integral image and the squared integral image
/// (`sum(I^2)`) in a single pass for O(1) window mean and variance queries.
pub fn integral2(src : @core.Mat) -> (@core.Mat, @core.Mat) raise @core.Refused {
  let gray = if src.channels == 1 {
    src
  } else {
    @core.cvt_color(src, @core.Rgb, @core.Gray)
  }
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let sat = @core.Mat::zeros(h + 1, w + 1, channels=1, depth=@core.F64)
  let sq = @core.Mat::zeros(h + 1, w + 1, channels=1, depth=@core.F64)
  for y = 1; y <= h; y = y + 1 {
    let mut r1 = 0.0
    let mut r2 = 0.0
    for x = 1; x <= w; x = x + 1 {
      let v = gray.at(y - 1, x - 1)
      r1 = r1 + v
      r2 = r2 + v * v
      sat.set(y, x, sat.at(y - 1, x) + r1)
      sq.set(y, x, sq.at(y - 1, x) + r2)
    }
  }
  (sat, sq)
}

///|
/// Queries the exact sum inside `[y, y+h) x [x, x+w)` from an integral image.
pub fn rect_sum(
  sat : @core.Mat,
  y : Int32,
  x : Int32,
  h : Int32,
  w : Int32,
) -> Double raise @core.Refused {
  let yi = y.to_int()
  let xi = x.to_int()
  let hi = h.to_int()
  let wi = w.to_int()
  sat.at(yi + hi, xi + wi) -
  sat.at(yi, xi + wi) -
  sat.at(yi + hi, xi) +
  sat.at(yi, xi)
}

///|
/// Computes the 45-degree tilted integral image (`(h+1) x (w+1)`, `F64`)
/// supporting rotated Haar-like rectangular queries.
pub fn integral_tilted(src : @core.Mat) -> @core.Mat raise @core.Refused {
  let gray = if src.channels == 1 {
    src
  } else {
    @core.cvt_color(src, @core.Rgb, @core.Gray)
  }
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let ts = @core.Mat::zeros(h + 1, w + 1, channels=1, depth=@core.F64)
  for y = 1; y <= h; y = y + 1 {
    for x = 1; x <= w; x = x + 1 {
      let v = gray.at(y - 1, x - 1)
      let left = if x > 0 { ts.at(y - 1, x - 1) } else { 0.0 }
      let right = if x < w { ts.at(y - 1, x + 1) } else { 0.0 }
      let top2 = if y >= 2 { ts.at(y - 2, x) } else { 0.0 }
      let prev = if y >= 1 { gray.at(y - 1, x - 1) } else { 0.0 }
      let above = if y >= 2 { gray.at(y - 2, x - 1) } else { 0.0 }
      ignore(v)
      ts.set(y, x, left + right - top2 + prev + above)
    }
  }
  ts
}

///|
/// Adds `src` into running accumulator `dst` (`dst = dst + src`).
pub fn accumulate(src : @core.Mat, dst : @core.Mat) -> Unit raise @core.Refused {
  if src.rows != dst.rows ||
    src.cols != dst.cols ||
    src.channels != dst.channels {
    raise @core.Shape("accumulate requires matching image dimensions")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        dst.set(y, x, dst.at(y, x, c~) + src.at(y, x, c~), c~)
      }
    }
  }
}

///|
/// Updates running exponential average `dst = (1 - alpha) * dst + alpha * src`.
pub fn accumulate_weighted(
  src : @core.Mat,
  dst : @core.Mat,
  alpha~ : Double = 0.1,
) -> Unit raise @core.Refused {
  if src.rows != dst.rows ||
    src.cols != dst.cols ||
    src.channels != dst.channels {
    raise @core.Shape("accumulate_weighted requires matching image dimensions")
  }
  let inv = 1.0 - alpha
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        dst.set(y, x, inv * dst.at(y, x, c~) + alpha * src.at(y, x, c~), c~)
      }
    }
  }
}

///|
/// Adds element-wise `src^2` into running accumulator `dst`.
pub fn accumulate_square(
  src : @core.Mat,
  dst : @core.Mat,
) -> Unit raise @core.Refused {
  if src.rows != dst.rows ||
    src.cols != dst.cols ||
    src.channels != dst.channels {
    raise @core.Shape("accumulate_square requires matching image dimensions")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        let v = src.at(y, x, c~)
        dst.set(y, x, dst.at(y, x, c~) + v * v, c~)
      }
    }
  }
}

///|
/// Adds element-wise `a * b` into running accumulator `dst`.
pub fn accumulate_product(
  a : @core.Mat,
  b : @core.Mat,
  dst : @core.Mat,
) -> Unit raise @core.Refused {
  if a.rows != b.rows ||
    a.cols != b.cols ||
    a.channels != b.channels ||
    a.rows != dst.rows ||
    a.cols != dst.cols ||
    a.channels != dst.channels {
    raise @core.Shape("accumulate_product requires matching image dimensions")
  }
  let h = a.rows.to_int()
  let w = a.cols.to_int()
  let ch = a.channels.to_int()
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        dst.set(y, x, dst.at(y, x, c~) + a.at(y, x, c~) * b.at(y, x, c~), c~)
      }
    }
  }
}

///|
/// Computes upright sum, squared sum, and 45-degree tilted integral images in one call.
pub fn integral3(
  src : @core.Mat,
) -> (@core.Mat, @core.Mat, @core.Mat) raise @core.Refused {
  let (sat, sq) = integral2(src)
  let tilted = integral_tilted(src)
  (sat, sq, tilted)
}
