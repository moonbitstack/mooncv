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

///|
/// Full 2D similarity pose returned by `PatternModel::find_pose`.
#derive(Eq, @debug.Debug)
pub(all) struct MatchPose {
  x : Double
  y : Double
  angle : Double
  scale_x : Double
  scale_y : Double
  score : Double
}

///|
/// Open contract unifying industrial template matchers (`NccModel`,
/// `ShapeModel`, `AnisoModel`, `CompModel`, `DeformModel`).
pub(open) trait PatternModel {
  fn find_pose(Self, @core.Mat) -> MatchPose raise @core.Refused
}

///|
pub impl PatternModel for NccModel with fn find_pose(self, scene) {
  let hit = self.find(scene)
  {
    x: hit.x.to_double(),
    y: hit.y.to_double(),
    angle: 0.0,
    scale_x: 1.0,
    scale_y: 1.0,
    score: hit.score,
  }
}

///|
pub impl PatternModel for ShapeModel with fn find_pose(self, scene) {
  let hit = self.find(scene)
  {
    x: hit.x.to_double(),
    y: hit.y.to_double(),
    angle: 0.0,
    scale_x: 1.0,
    scale_y: 1.0,
    score: hit.score,
  }
}

///|
/// Matches `ShapeModel` over an explicit angular search range in radians.
pub fn ShapeModel::find_rotated(
  self : ShapeModel,
  scene : @core.Mat,
  angle_start~ : Double = -3.141592653589793,
  angle_extent~ : Double = 6.283185307179586,
  angle_step~ : Double = 0.17453292519943295,
) -> MatchPose raise @core.Refused {
  let sh = scene.rows.to_int()
  let sw = scene.cols.to_int()
  if self.points.is_empty() {
    return {
      x: 0.0,
      y: 0.0,
      angle: 0.0,
      scale_x: 1.0,
      scale_y: 1.0,
      score: 0.0,
    }
  }
  let cx = 0.5 * self.w.to_double()
  let cy = 0.5 * self.h.to_double()
  let step = if angle_step > 1.0e-4 { angle_step } else { 0.17453292519943295 }
  let n_steps = (angle_extent / step).ceil().to_int()
  let inv_n = 1.0 / self.points.length().to_double()
  let mut best_s = -1.0
  let mut best_x = 0.0
  let mut best_y = 0.0
  let mut best_a = 0.0
  for ai in 0..<=n_steps {
    let ang = angle_start + ai.to_double() * step
    let ca = @math.cos(ang)
    let sa = @math.sin(ang)
    let rot_pts : Array[(Int32, Int32, Double, Double)] = []
    for p in self.points {
      let rx = p.0.to_double() - cx
      let ry = p.1.to_double() - cy
      let ox = (ca * rx - sa * ry).round().to_int()
      let oy = (sa * rx + ca * ry).round().to_int()
      let rnx = ca * p.2 - sa * p.3
      let rny = sa * p.2 + ca * p.3
      rot_pts.push((ox, oy, rnx, rny))
    }
    for y in 1..<(sh - 1) {
      for x in 1..<(sw - 1) {
        let mut sum = 0.0
        for rp in rot_pts {
          let sx = x + rp.0
          let sy = y + rp.1
          if sx > 0 && sx < sw - 1 && sy > 0 && sy < sh - 1 {
            let gx = scene.at(sy, sx + 1, c=0) - scene.at(sy, sx - 1, c=0)
            let gy = scene.at(sy + 1, sx, c=0) - scene.at(sy - 1, sx, c=0)
            let mag = (gx * gx + gy * gy).sqrt()
            if mag > 1.0e-6 {
              sum = sum + ((gx * rp.2 + gy * rp.3) / mag).abs()
            }
          }
        }
        let sc = sum * inv_n
        if sc > best_s {
          best_s = sc
          best_x = x.to_double()
          best_y = y.to_double()
          best_a = ang
        }
      }
    }
  }
  {
    x: best_x,
    y: best_y,
    angle: best_a,
    scale_x: 1.0,
    scale_y: 1.0,
    score: best_s,
  }
}

///|
/// Anisotropic scale-aware gradient shape matcher.
pub struct AnisoModel {
  base : ShapeModel
  scale_x_min : Double
  scale_x_max : Double
  scale_y_min : Double
  scale_y_max : Double
}

///|
pub fn AnisoModel::create(
  tmpl : @core.Mat,
  min_mag~ : Double = 10.0,
  scale_x_min~ : Double = 0.9,
  scale_x_max~ : Double = 1.1,
  scale_y_min~ : Double = 0.9,
  scale_y_max~ : Double = 1.1,
) -> AnisoModel raise @core.Refused {
  {
    base: ShapeModel::create(tmpl, min_mag~),
    scale_x_min,
    scale_x_max,
    scale_y_min,
    scale_y_max,
  }
}

///|
pub impl PatternModel for AnisoModel with fn find_pose(self, scene) {
  let sh = scene.rows.to_int()
  let sw = scene.cols.to_int()
  let inv_n = if self.base.points.is_empty() {
    0.0
  } else {
    1.0 / self.base.points.length().to_double()
  }
  let sxs = [
    self.scale_x_min,
    0.5 * (self.scale_x_min + self.scale_x_max),
    self.scale_x_max,
  ]
  let sys = [
    self.scale_y_min,
    0.5 * (self.scale_y_min + self.scale_y_max),
    self.scale_y_max,
  ]
  let cx = 0.5 * self.base.w.to_double()
  let cy = 0.5 * self.base.h.to_double()
  let mut best : MatchPose = {
    x: 0.0,
    y: 0.0,
    angle: 0.0,
    scale_x: 1.0,
    scale_y: 1.0,
    score: -1.0,
  }
  for sx in sxs {
    for sy in sys {
      for y in 1..<(sh - 1) {
        for x in 1..<(sw - 1) {
          let mut sum = 0.0
          for p in self.base.points {
            let px = x + ((p.0.to_double() - cx) * sx).round().to_int()
            let py = y + ((p.1.to_double() - cy) * sy).round().to_int()
            if px > 0 && px < sw - 1 && py > 0 && py < sh - 1 {
              let gx = scene.at(py, px + 1, c=0) - scene.at(py, px - 1, c=0)
              let gy = scene.at(py + 1, px, c=0) - scene.at(py - 1, px, c=0)
              let mag = (gx * gx + gy * gy).sqrt()
              if mag > 1.0e-6 {
                sum = sum + ((gx * p.2 + gy * p.3) / mag).abs()
              }
            }
          }
          let sc = sum * inv_n
          if sc > best.score {
            best = {
              x: x.to_double(),
              y: y.to_double(),
              angle: 0.0,
              scale_x: sx,
              scale_y: sy,
              score: sc,
            }
          }
        }
      }
    }
  }
  best
}

///|
/// Multi-component rigid/articulated template model.
pub struct CompModel {
  parts : Array[ShapeModel]
}

///|
pub fn CompModel::create(parts : Array[ShapeModel]) -> CompModel {
  { parts, }
}

///|
pub impl PatternModel for CompModel with fn find_pose(self, scene) {
  if self.parts.is_empty() {
    return {
      x: 0.0,
      y: 0.0,
      angle: 0.0,
      scale_x: 1.0,
      scale_y: 1.0,
      score: 0.0,
    }
  }
  let mut sx = 0.0
  let mut sy = 0.0
  let mut sc = 0.0
  for p in self.parts {
    let h = p.find(scene)
    sx = sx + h.x.to_double()
    sy = sy + h.y.to_double()
    sc = sc + h.score
  }
  let n = self.parts.length().to_double()
  {
    x: sx / n,
    y: sy / n,
    angle: 0.0,
    scale_x: 1.0,
    scale_y: 1.0,
    score: sc / n,
  }
}

///|
/// Local-displacement-tolerant shape matcher (`DeformModel`).
pub struct DeformModel {
  base : ShapeModel
  max_shift : Int32
}

///|
pub fn DeformModel::create(
  tmpl : @core.Mat,
  min_mag~ : Double = 10.0,
  max_shift~ : Int32 = 1,
) -> DeformModel raise @core.Refused {
  { base: ShapeModel::create(tmpl, min_mag~), max_shift, }
}

///|
pub impl PatternModel for DeformModel with fn find_pose(self, scene) {
  let sh = scene.rows.to_int()
  let sw = scene.cols.to_int()
  let tw = self.base.w.to_int()
  let th = self.base.h.to_int()
  if self.base.points.is_empty() || tw > sw || th > sh {
    return {
      x: 0.0,
      y: 0.0,
      angle: 0.0,
      scale_x: 1.0,
      scale_y: 1.0,
      score: 0.0,
    }
  }
  let inv_n = 1.0 / self.base.points.length().to_double()
  let r = self.max_shift.to_int()
  let mut best_x = 0
  let mut best_y = 0
  let mut best_s = -1.0
  for y = 0; y <= sh - th; y = y + 1 {
    for x = 0; x <= sw - tw; x = x + 1 {
      let mut sum = 0.0
      for p in self.base.points {
        let mut local_best = 0.0
        for dy in -r..<=r {
          for dx in -r..<=r {
            let sx = x + p.0.to_int() + dx
            let sy = y + p.1.to_int() + dy
            if sx > 0 && sx < sw - 1 && sy > 0 && sy < sh - 1 {
              let gx = scene.at(sy, sx + 1, c=0) - scene.at(sy, sx - 1, c=0)
              let gy = scene.at(sy + 1, sx, c=0) - scene.at(sy - 1, sx, c=0)
              let mag = (gx * gx + gy * gy).sqrt()
              if mag > 1.0e-6 {
                let d = ((gx * p.2 + gy * p.3) / mag).abs()
                if d > local_best {
                  local_best = d
                }
              }
            }
          }
        }
        sum = sum + local_best
      }
      let sc = sum * inv_n
      if sc > best_s {
        best_s = sc
        best_x = x
        best_y = y
      }
    }
  }
  {
    x: best_x.to_double(),
    y: best_y.to_double(),
    angle: 0.0,
    scale_x: 1.0,
    scale_y: 1.0,
    score: best_s,
  }
}
