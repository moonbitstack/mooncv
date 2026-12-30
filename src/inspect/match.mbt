// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Anisotropic, multi-component, and deformable shape matchers implementing
// `PatternModel`.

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
