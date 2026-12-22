// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Multimodal 2D gradient orientation + optional 3D normal template matching (LINEMOD).

///|
/// Quantized gradient feature sample belonging to a `LinemodTemplate`.
#derive(Eq, @debug.Debug)
pub(all) struct LinemodFeature {
  x : Int32
  y : Int32
  bin : Int32
}

///|
/// Compact orientation-bin template for textureless industrial part detection.
pub struct LinemodTemplate {
  w : Int32
  h : Int32
  features : Array[LinemodFeature]
}

///|
/// Detection hit returned by `LinemodTemplate::match_image`.
#derive(@debug.Debug)
pub(all) struct LinemodHit {
  x : Int32
  y : Int32
  score : Double
}

///|
fn quantize_grad_bin(gx : Double, gy : Double) -> Int32 {
  let angle = @math.atan2(gy, gx)
  let pi = 3.141592653589793
  let wrapped = if angle < 0.0 { angle + pi } else { angle }
  let bin = (wrapped / pi * 8.0).floor().to_int()
  if bin < 0 {
    0
  } else if bin > 7 {
    7
  } else {
    bin
  }
}

///|
fn grad_orient_map(
  src : @core.Mat,
  min_mag : Double,
) -> Array[Int32] raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let out = Array::make(h * w, -1)
  for y in 1..<(h - 1) {
    for x in 1..<(w - 1) {
      let gx = src.at(y, x + 1, c=0) - src.at(y, x - 1, c=0)
      let gy = src.at(y + 1, x, c=0) - src.at(y - 1, x, c=0)
      let mag = (gx * gx + gy * gy).sqrt()
      if mag >= min_mag {
        out[y * w + x] = quantize_grad_bin(gx, gy)
      }
    }
  }
  out
}

///|
/// Extracts a quantized gradient-orientation template from a reference patch.
pub fn LinemodTemplate::create(
  patch : @core.Mat,
  min_mag~ : Double = 10.0,
  max_features~ : Int32 = 64,
) -> LinemodTemplate raise @core.Refused {
  let h = patch.rows.to_int()
  let w = patch.cols.to_int()
  let ori = grad_orient_map(patch, min_mag)
  let feats : Array[LinemodFeature] = []
  for y in 1..<(h - 1) {
    for x in 1..<(w - 1) {
      let b = ori[y * w + x]
      if b >= 0 && feats.length() < max_features.to_int() {
        feats.push({ x, y, bin: b, })
      }
    }
  }
  { w: patch.cols, h: patch.rows, features: feats, }
}

///|
/// Slides the template over `scene` returning the location with maximum
/// cosine-similarity orientation response in `[0, 1]`.
pub fn LinemodTemplate::match_image(
  self : LinemodTemplate,
  scene : @core.Mat,
  min_mag~ : Double = 10.0,
) -> LinemodHit raise @core.Refused {
  if self.features.is_empty() {
    return { x: 0, y: 0, score: 0.0, }
  }
  let sh = scene.rows.to_int()
  let sw = scene.cols.to_int()
  let th = self.h.to_int()
  let tw = self.w.to_int()
  if th > sh || tw > sw {
    raise @core.Shape("Linemod template larger than scene")
  }
  let ori = grad_orient_map(scene, min_mag)
  let pi = 3.141592653589793
  let mut best_x = 0
  let mut best_y = 0
  let mut best_s = -1.0
  for sy in 0..<=(sh - th) {
    for sx in 0..<=(sw - tw) {
      let mut acc = 0.0
      for f in self.features {
        let b = ori[(sy + f.y.to_int()) * sw + (sx + f.x.to_int())]
        if b >= 0 {
          let mut diff = (b - f.bin).abs()
          if diff > 4 {
            diff = 8 - diff
          }
          acc = acc + @math.cos(diff.to_double() * pi / 8.0).abs()
        }
      }
      let score = acc / self.features.length().to_double()
      if score > best_s {
        best_s = score
        best_x = sx
        best_y = sy
      }
    }
  }
  { x: best_x, y: best_y, score: best_s, }
}
