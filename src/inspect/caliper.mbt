// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// 1D subpixel caliper measurement locating rising/falling edge pairs along a
// sampled intensity profile.

///|
/// Measured edge-pair span from a 1D caliper probe.
#derive(Eq, @debug.Debug)
pub(all) struct CaliperPair {
  first : Double
  second : Double
  width : Double
}

///|
/// Measures subpixel rising-to-falling edge pairs across a 1D intensity profile.
pub fn measure_edge_pairs(
  profile : ArrayView[Double],
  min_amp~ : Double = 10.0,
) -> Array[CaliperPair] {
  let n = profile.length()
  if n < 5 {
    return []
  }
  let grad = Array::make(n, 0.0)
  let ag = Array::make(n, 0.0)
  for i in 1..<(n - 1) {
    let d = 0.5 * (profile[i + 1] - profile[i - 1])
    grad[i] = d
    ag[i] = d.abs()
  }
  let mut rising : Double? = None
  let pairs : Array[CaliperPair] = []
  for i in 2..<(n - 2) {
    if ag[i] >= min_amp && ag[i] >= ag[i - 1] && ag[i] > ag[i + 1] {
      let pos = subpix_peak_1d(ag[:], i)
      if grad[i] > 0.0 {
        rising = Some(pos)
      } else if rising is Some(r) {
        pairs.push({ first: r, second: pos, width: pos - r, })
        rising = None
      }
    }
  }
  pairs
}

///|
/// Edge transition polarity filter for 2D caliper measurements.
#derive(Eq, @debug.Debug)
pub(all) enum EdgePolarity {
  Rising
  Falling
  Any
}

///|
/// Oriented 2D caliper probe rectangle centered at `(cx, cy)` with half-length
/// `length1` along `angle` and half-width `length2` orthogonal to `angle`.
#derive(Eq, @debug.Debug)
pub(all) struct CaliperRect {
  cx : Double
  cy : Double
  angle : Double
  length1 : Double
  length2 : Double
}

///|
fn sample_gray_bilinear(
  img : @core.Mat,
  y : Double,
  x : Double,
) -> Double raise @core.Refused {
  let h = img.rows.to_int()
  let w = img.cols.to_int()
  let yc = if y < 0.0 {
    0.0
  } else if y > (h - 1).to_double() {
    (h - 1).to_double()
  } else {
    y
  }
  let xc = if x < 0.0 {
    0.0
  } else if x > (w - 1).to_double() {
    (w - 1).to_double()
  } else {
    x
  }
  let y0 = yc.floor().to_int()
  let x0 = xc.floor().to_int()
  let y1 = if y0 + 1 < h { y0 + 1 } else { y0 }
  let x1 = if x0 + 1 < w { x0 + 1 } else { x0 }
  let fy = yc - y0.to_double()
  let fx = xc - x0.to_double()
  let v00 = img.at(y0, x0, c=0)
  let v01 = img.at(y0, x1, c=0)
  let v10 = img.at(y1, x0, c=0)
  let v11 = img.at(y1, x1, c=0)
  (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) +
  fy * ((1.0 - fx) * v10 + fx * v11)
}

///|
/// Projects an oriented 2D caliper rectangle onto a 1D averaged profile.
pub fn sample_caliper_profile(
  img : @core.Mat,
  rect : CaliperRect,
  n_samples~ : Int32 = 32,
) -> Array[Double] raise @core.Refused {
  let n = if n_samples < 5 { 5 } else { n_samples.to_int() }
  let ca = @math.cos(rect.angle)
  let sa = @math.sin(rect.angle)
  let ny = rect.length2.round().to_int()
  let span_y = if ny < 0 { 0 } else { ny }
  let out = Array::make(n, 0.0)
  for i in 0..<n {
    let t = (i.to_double() / (n - 1).to_double() * 2.0 - 1.0) * rect.length1
    let mut acc = 0.0
    let mut cnt = 0
    for j in -span_y..<=span_y {
      let px = rect.cx + ca * t - sa * j.to_double()
      let py = rect.cy + sa * t + ca * j.to_double()
      acc = acc + sample_gray_bilinear(img, py, px)
      cnt = cnt + 1
    }
    out[i] = acc / cnt.to_double()
  }
  out
}

///|
/// Measures subpixel edge pairs across an oriented 2D caliper rectangle.
pub fn measure_caliper_2d(
  img : @core.Mat,
  rect : CaliperRect,
  min_amp~ : Double = 10.0,
  polarity~ : EdgePolarity = Any,
) -> Array[CaliperPair] raise @core.Refused {
  let prof = sample_caliper_profile(
    img,
    rect,
    n_samples=(rect.length1 * 2.0).round().to_int() + 1,
  )
  match polarity {
    Any | Rising => measure_edge_pairs(prof[:], min_amp~)
    Falling => {
      let neg = prof.map(fn(v) { -v })
      measure_edge_pairs(neg[:], min_amp~)
    }
  }
}

///|
/// Multi-caliper metrology array that automatically follows a `Fixture2d` pose.
pub struct MetrologyModel {
  calipers : Array[CaliperRect]
}

///|
pub fn MetrologyModel::new() -> MetrologyModel {
  { calipers: [], }
}

///|
pub fn MetrologyModel::add_caliper(
  self : MetrologyModel,
  rect : CaliperRect,
) -> MetrologyModel {
  let next = self.calipers.copy()
  next.push(rect)
  { calipers: next, }
}

///|
pub fn MetrologyModel::measure(
  self : MetrologyModel,
  img : @core.Mat,
  fixture : Fixture2d,
  min_amp~ : Double = 10.0,
) -> Array[Array[CaliperPair]] raise @core.Refused {
  let f_ang = @math.atan2(fixture.sin_a, fixture.cos_a)
  let results : Array[Array[CaliperPair]] = []
  for r in self.calipers {
    let (wx, wy) = fixture.transform(r.cx, r.cy)
    let world_rect : CaliperRect = {
      cx: wx,
      cy: wy,
      angle: r.angle + f_ang,
      length1: r.length1,
      length2: r.length2,
    }
    results.push(measure_caliper_2d(img, world_rect, min_amp~))
  }
  results
}

///|
/// Single bead-width inspection sample along a contour guide path.
#derive(Eq, @debug.Debug)
pub(all) struct BeadSample {
  x : Double
  y : Double
  width : Double
  ok : Bool
}

///|
/// Samples normal calipers along a polyline contour to inspect adhesive bead
/// width continuity against `[min_width, max_width]`.
pub fn inspect_bead(
  img : @core.Mat,
  path : ArrayView[(Double, Double)],
  half_width~ : Double = 8.0,
  min_width~ : Double = 2.0,
  max_width~ : Double = 12.0,
  min_amp~ : Double = 10.0,
) -> Array[BeadSample] raise @core.Refused {
  let n = path.length()
  if n < 2 {
    return []
  }
  let out : Array[BeadSample] = []
  for i in 0..<n {
    let p_prev = path[if i > 0 { i - 1 } else { 0 }]
    let p_next = path[if i + 1 < n { i + 1 } else { n - 1 }]
    let tang = @math.atan2(p_next.1 - p_prev.1, p_next.0 - p_prev.0)
    let norm_ang = tang + 1.5707963267948966
    let rect : CaliperRect = {
      cx: path[i].0,
      cy: path[i].1,
      angle: norm_ang,
      length1: half_width,
      length2: 1.0,
    }
    let pairs = measure_caliper_2d(img, rect, min_amp~)
    if pairs.is_empty() {
      out.push({ x: path[i].0, y: path[i].1, width: 0.0, ok: false, })
    } else {
      let w = pairs[0].width
      out.push({
        x: path[i].0,
        y: path[i].1,
        width: w,
        ok: w >= min_width && w <= max_width,
      })
    }
  }
  out
}

///|
/// Reusable adhesive/weld bead inspection model following a `Fixture2d` pose.
pub struct BeadModel {
  path : Array[(Double, Double)]
  half_width : Double
  min_width : Double
  max_width : Double
  min_amp : Double
}

///|
/// Creates a `BeadModel` with nominal guide polyline and width tolerance bounds.
pub fn BeadModel::new(
  path : Array[(Double, Double)],
  half_width~ : Double = 8.0,
  min_width~ : Double = 2.0,
  max_width~ : Double = 12.0,
  min_amp~ : Double = 10.0,
) -> BeadModel {
  { path, half_width, min_width, max_width, min_amp, }
}

///|
/// Inspects the bead along this model's guide path transformed by optional `fixture`.
pub fn BeadModel::inspect(
  self : BeadModel,
  img : @core.Mat,
  fixture? : Fixture2d,
) -> Array[BeadSample] raise @core.Refused {
  let world_path = match fixture {
    None => self.path
    Some(fx) => self.path.map(fn(p) { fx.transform(p.0, p.1) })
  }
  inspect_bead(
    img,
    world_path[:],
    half_width=self.half_width,
    min_width=self.min_width,
    max_width=self.max_width,
    min_amp=self.min_amp,
  )
}
