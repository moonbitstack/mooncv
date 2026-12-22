// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Industrial template matching: normalized cross-correlation (NCC) and
// contrast/polarity-robust normalized gradient-direction shape matching.

///|
/// Match result giving top-left `(x, y)` coordinate and correlation score.
#derive(Debug)
pub(all) struct MatchHit {
  x : Int32
  y : Int32
  score : Double
}

///|
/// Zero-mean normalized cross-correlation template model (`NccModel`).
pub struct NccModel {
  w : Int32
  h : Int32
  centered : Array[Double]
  norm : Double
}

///|
/// Builds an `NccModel` from a single-channel template image.
pub fn NccModel::create(tmpl : @core.Mat) -> NccModel raise @core.Refused {
  let h = tmpl.rows.to_int()
  let w = tmpl.cols.to_int()
  let n = (h * w).to_double()
  let mut mean = 0.0
  for y in 0..<h {
    for x in 0..<w {
      mean = mean + tmpl.at(y, x, c=0)
    }
  }
  mean = mean / (if n > 0.0 { n } else { 1.0 })
  let centered = Array::make(h * w, 0.0)
  let mut n2 = 0.0
  for y in 0..<h {
    for x in 0..<w {
      let v = tmpl.at(y, x, c=0) - mean
      centered[y * w + x] = v
      n2 = n2 + v * v
    }
  }
  { w, h, centered, norm: n2.sqrt(), }
}

///|
/// Finds the highest-scoring NCC location inside `scene`.
pub fn NccModel::find(
  self : NccModel,
  scene : @core.Mat,
) -> MatchHit raise @core.Refused {
  let sh = scene.rows.to_int()
  let sw = scene.cols.to_int()
  let tw = self.w.to_int()
  let th = self.h.to_int()
  if tw > sw || th > sh || self.norm <= 1.0e-12 {
    return { x: 0, y: 0, score: 0.0, }
  }
  let n = (tw * th).to_double()
  let mut best_x = 0
  let mut best_y = 0
  let mut best_s = -2.0
  for y = 0; y <= sh - th; y = y + 1 {
    for x = 0; x <= sw - tw; x = x + 1 {
      let mut mean = 0.0
      for ty in 0..<th {
        for tx in 0..<tw {
          mean = mean + scene.at(y + ty, x + tx, c=0)
        }
      }
      mean = mean / n
      let mut dot = 0.0
      let mut s2 = 0.0
      for ty in 0..<th {
        for tx in 0..<tw {
          let sv = scene.at(y + ty, x + tx, c=0) - mean
          dot = dot + sv * self.centered[ty * tw + tx]
          s2 = s2 + sv * sv
        }
      }
      let denom = self.norm * s2.sqrt()
      let sc = if denom > 1.0e-12 { dot / denom } else { 0.0 }
      if sc > best_s {
        best_s = sc
        best_x = x
        best_y = y
      }
    }
  }
  { x: best_x, y: best_y, score: best_s, }
}

///|
/// Polarity-invariant normalized gradient-direction shape template model.
pub struct ShapeModel {
  points : Array[(Int32, Int32, Double, Double)]
  w : Int32
  h : Int32
}

///|
/// Extracts high-gradient edge unit normals from `tmpl` to build a `ShapeModel`.
pub fn ShapeModel::create(
  tmpl : @core.Mat,
  min_mag~ : Double = 10.0,
) -> ShapeModel raise @core.Refused {
  let h = tmpl.rows.to_int()
  let w = tmpl.cols.to_int()
  let pts : Array[(Int32, Int32, Double, Double)] = []
  for y = 1; y < h - 1; y = y + 1 {
    for x = 1; x < w - 1; x = x + 1 {
      let gx = tmpl.at(y, x + 1, c=0) - tmpl.at(y, x - 1, c=0)
      let gy = tmpl.at(y + 1, x, c=0) - tmpl.at(y - 1, x, c=0)
      let mag = (gx * gx + gy * gy).sqrt()
      if mag >= min_mag {
        pts.push((x, y, gx / mag, gy / mag))
      }
    }
  }
  { points: pts, w, h, }
}

///|
/// Matches `ShapeModel` against `scene` using absolute normalized gradient dot
/// product (invariant to global contrast inversion and occlusion).
pub fn ShapeModel::find(
  self : ShapeModel,
  scene : @core.Mat,
) -> MatchHit raise @core.Refused {
  let sh = scene.rows.to_int()
  let sw = scene.cols.to_int()
  let tw = self.w.to_int()
  let th = self.h.to_int()
  if self.points.length() == 0 || tw > sw || th > sh {
    return { x: 0, y: 0, score: 0.0, }
  }
  let mut best_x = 0
  let mut best_y = 0
  let mut best_s = -1.0
  let inv_n = 1.0 / self.points.length().to_double()
  for y = 0; y <= sh - th; y = y + 1 {
    for x = 0; x <= sw - tw; x = x + 1 {
      let mut sum = 0.0
      for p in self.points {
        let sx = x + p.0.to_int()
        let sy = y + p.1.to_int()
        if sx > 0 && sx < sw - 1 && sy > 0 && sy < sh - 1 {
          let gx = scene.at(sy, sx + 1, c=0) - scene.at(sy, sx - 1, c=0)
          let gy = scene.at(sy + 1, sx, c=0) - scene.at(sy - 1, sx, c=0)
          let mag = (gx * gx + gy * gy).sqrt()
          if mag > 1.0e-6 {
            sum = sum + ((gx * p.2 + gy * p.3) / mag).abs()
          }
        }
      }
      let sc = sum * inv_n
      if sc > best_s {
        best_s = sc
        best_x = x
        best_y = y
      }
    }
  }
  { x: best_x, y: best_y, score: best_s, }
}
