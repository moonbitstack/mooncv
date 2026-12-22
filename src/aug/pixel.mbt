// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Deterministic image augmentation primitives (MixUp, CutMix, Gaussian noise).

///|
/// Linearly mixes two same-shaped images: `lam * a + (1 - lam) * b`.
pub fn mixup(
  a : @core.Mat,
  b : @core.Mat,
  lam : Double,
) -> @core.Mat raise @core.Refused {
  @core.add_weighted(a, lam, b, 1.0 - lam)
}

///|
/// Pastes rectangular patch `[x0..x1, y0..y1)` from `b` onto a clone of `a`.
pub fn cutmix(
  a : @core.Mat,
  b : @core.Mat,
  x0 : Int32,
  y0 : Int32,
  x1 : Int32,
  y1 : Int32,
) -> @core.Mat raise @core.Refused {
  if a.rows != b.rows || a.cols != b.cols || a.channels != b.channels {
    raise @core.Shape("cutmix requires matching image shapes")
  }
  let out = a.clone()
  let sy = if y0 < 0 { 0 } else { y0.to_int() }
  let ey = if y1 > a.rows { a.rows.to_int() } else { y1.to_int() }
  let sx = if x0 < 0 { 0 } else { x0.to_int() }
  let ex = if x1 > a.cols { a.cols.to_int() } else { x1.to_int() }
  for y in sy..<ey {
    for x in sx..<ex {
      for c in 0..<a.channels.to_int() {
        out.set(y, x, b.at(y, x, c~), c~)
      }
    }
  }
  out
}

///|
/// Adds deterministic seeded Gaussian noise with standard deviation `sigma`.
pub fn add_gaussian_noise(
  src : @core.Mat,
  sigma : Double,
  seed : BytesView,
) -> @core.Mat raise @core.Refused {
  let rng = @moonrand.seeded(seed)
  let d = src.to_doubles()
  let out = Array::makei(d.length(), fn(i) {
    let n = @moonrand.gauss(rng, mu=0.0, sigma~)
    let v = d[i] + n
    if src.depth == @core.Depth::U8 {
      if v < 0.0 {
        0.0
      } else if v > 255.0 {
        255.0
      } else {
        v
      }
    } else {
      v
    }
  })
  @core.Mat::from_doubles(
    src.rows,
    src.cols,
    src.channels,
    out,
    depth=src.depth,
  )
}
