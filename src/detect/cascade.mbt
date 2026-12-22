// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Haar-like feature response and boosted stage-cascade object detector over
// upright integral images.

///|
/// Evaluates a two-rectangle vertical Haar-like response `(top - bottom)` over
/// an upright summed-area table `sat` at `[y, y+h) x [x, x+w)`.
pub fn haar_like_response(
  sat : @core.Mat,
  y : Int32,
  x : Int32,
  h : Int32,
  w : Int32,
) -> Double raise @core.Refused {
  let yi = y.to_int()
  let xi = x.to_int()
  let wi = w.to_int()
  let hh = h.to_int() / 2
  let top = sat.at(yi + hh, xi + wi) -
    sat.at(yi, xi + wi) -
    sat.at(yi + hh, xi) +
    sat.at(yi, xi)
  let bot = sat.at(yi + 2 * hh, xi + wi) -
    sat.at(yi + hh, xi + wi) -
    sat.at(yi + 2 * hh, xi) +
    sat.at(yi + hh, xi)
  top - bot
}

///|
/// Single weighted rectangle inside a Haar feature descriptor.
#derive(Debug)
pub(all) struct HaarRect {
  x : Int32
  y : Int32
  w : Int32
  h : Int32
  weight : Double
}

///|
/// Weak decision stump inside a boosted cascade stage.
#derive(Debug)
pub(all) struct HaarStump {
  rects : Array[HaarRect]
  threshold : Double
  left_val : Double
  right_val : Double
}

///|
/// One stage of a boosted cascade classifier.
#derive(Debug)
pub(all) struct HaarStage {
  stumps : Array[HaarStump]
  threshold : Double
}

///|
/// Boosted Haar cascade window classifier.
#derive(Debug)
pub(all) struct Cascade {
  win_w : Int32
  win_h : Int32
  stages : Array[HaarStage]
}

///|
/// Constructs a Haar cascade classifier over windows of size `win_w x win_h`.
pub fn Cascade::new(
  win_w~ : Int32,
  win_h~ : Int32,
  stages : Array[HaarStage],
) -> Cascade {
  { win_w, win_h, stages, }
}

///|
/// Evaluates all cascade stages at `(x, y)` on integral image `sat`.
pub fn Cascade::eval_at(
  self : Cascade,
  sat : @core.Mat,
  x : Int32,
  y : Int32,
) -> Bool raise @core.Refused {
  let xi = x.to_int()
  let yi = y.to_int()
  for stage in self.stages {
    let mut score = 0.0
    for stump in stage.stumps {
      let mut feat = 0.0
      for r in stump.rects {
        let rx = xi + r.x.to_int()
        let ry = yi + r.y.to_int()
        let rw = r.w.to_int()
        let rh = r.h.to_int()
        let s = sat.at(ry + rh, rx + rw) -
          sat.at(ry, rx + rw) -
          sat.at(ry + rh, rx) +
          sat.at(ry, rx)
        feat = feat + r.weight * s
      }
      score = score +
        (if feat < stump.threshold { stump.left_val } else { stump.right_val })
    }
    if score < stage.threshold {
      return false
    }
  }
  true
}

///|
/// Runs sliding-window cascade detection over integral image `sat` with stride `step`.
pub fn Cascade::detect_sat(
  self : Cascade,
  sat : @core.Mat,
  step~ : Int32 = 4,
  class_id~ : Int32 = 0,
) -> Array[@core.DetBox] raise @core.Refused {
  let max_y = sat.rows.to_int() - 1 - self.win_h.to_int()
  let max_x = sat.cols.to_int() - 1 - self.win_w.to_int()
  let s = if step > 0 { step.to_int() } else { 1 }
  let out : Array[@core.DetBox] = []
  let mut y = 0
  while y <= max_y {
    let mut x = 0
    while x <= max_x {
      if self.eval_at(sat, x, y) {
        out.push({
          x1: x.to_double(),
          y1: y.to_double(),
          x2: (x + self.win_w.to_int()).to_double(),
          y2: (y + self.win_h.to_int()).to_double(),
          score: 1.0,
          class_id,
          tracker_id: None,
        })
      }
      x = x + s
    }
    y = y + s
  }
  out
}
