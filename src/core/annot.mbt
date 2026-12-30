// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Open `Annotator` trait, detection box container, composable visual annotators
// (Box, Corner, RoundBox, Halo, Blur, Pixelate), crossing counter `LineZone`,
// and polygon dwell zone `PolyZone`.

///|
/// Bounding box detection record consumed by annotators and crossing zones.
#derive(Eq, Debug)
pub(all) struct DetBox {
  x1 : Double
  y1 : Double
  x2 : Double
  y2 : Double
  score : Double
  class_id : Int32
  tracker_id : Int32?
}

///|
/// Constructs a `DetBox`.
pub fn DetBox::new(
  x1 : Double,
  y1 : Double,
  x2 : Double,
  y2 : Double,
  score~ : Double = 1.0,
  class_id~ : Int32 = 0,
  tracker_id? : Int32,
) -> DetBox {
  { x1, y1, x2, y2, score, class_id, tracker_id, }
}

///|
/// Open contract for composable detection overlay annotators.
pub(open) trait Annotator {
  /// Renders annotations for `dets` onto a copy of `frame` (or returns annotated `Mat`).
  fn annotate(Self, Mat, ArrayView[DetBox]) -> Mat raise Refused
}

///|
/// Draws rectangular outlines around detections.
pub struct BoxAnnotator {
  color : Array[Double]
}

///|
/// Creates a `BoxAnnotator` with RGB/gray `color`.
pub fn BoxAnnotator::new(
  color~ : Array[Double] = [255.0, 64.0, 64.0],
) -> BoxAnnotator {
  { color, }
}

///|
pub impl Annotator for BoxAnnotator with fn annotate(self, frame, dets) {
  let out = frame.clone()
  for d in dets {
    let x = d.x1.round().to_int()
    let y = d.y1.round().to_int()
    let w = (d.x2 - d.x1).round().to_int()
    let h = (d.y2 - d.y1).round().to_int()
    if w > 0 && h > 0 {
      draw_rect(out, x, y, w, h, self.color[:])
    }
  }
  out
}

///|
/// Draws bracketed corner ticks around each detection box.
pub struct CornerAnnotator {
  color : Array[Double]
  tick : Int32
}

///|
pub fn CornerAnnotator::new(
  color~ : Array[Double] = [240.0, 177.0, 94.0],
  tick~ : Int32 = 8,
) -> CornerAnnotator {
  { color, tick: if tick < 2 { 2 } else { tick }, }
}

///|
pub impl Annotator for CornerAnnotator with fn annotate(self, frame, dets) {
  let out = frame.clone()
  for d in dets {
    let x0 = d.x1.round().to_int()
    let y0 = d.y1.round().to_int()
    let x1 = d.x2.round().to_int()
    let y1 = d.y2.round().to_int()
    let t = self.tick.to_int()
    if x1 <= x0 || y1 <= y0 {
      continue
    }
    let tx = if t < (x1 - x0) / 2 { t } else { (x1 - x0) / 2 }
    let ty = if t < (y1 - y0) / 2 { t } else { (y1 - y0) / 2 }
    draw_line(out, x0, y0, x0 + tx, y0, self.color[:])
    draw_line(out, x0, y0, x0, y0 + ty, self.color[:])
    draw_line(out, x1, y0, x1 - tx, y0, self.color[:])
    draw_line(out, x1, y0, x1, y0 + ty, self.color[:])
    draw_line(out, x0, y1, x0 + tx, y1, self.color[:])
    draw_line(out, x0, y1, x0, y1 - ty, self.color[:])
    draw_line(out, x1, y1, x1 - tx, y1, self.color[:])
    draw_line(out, x1, y1, x1, y1 - ty, self.color[:])
  }
  out
}

///|
/// Draws a translucent spotlight halo inside each detection box.
pub struct HaloAnnotator {
  color : Array[Double]
  alpha : Double
}

///|
pub fn HaloAnnotator::new(
  color~ : Array[Double] = [240.0, 177.0, 94.0],
  alpha~ : Double = 0.25,
) -> HaloAnnotator {
  { color, alpha, }
}

///|
pub impl Annotator for HaloAnnotator with fn annotate(self, frame, dets) {
  let out = frame.clone()
  let ch = out.channels.to_int()
  let inv = 1.0 - self.alpha
  for d in dets {
    let x0 = if d.x1.to_int() < 0 { 0 } else { d.x1.to_int() }
    let y0 = if d.y1.to_int() < 0 { 0 } else { d.y1.to_int() }
    let x1 = if d.x2.to_int() > out.cols.to_int() {
      out.cols.to_int()
    } else {
      d.x2.to_int()
    }
    let y1 = if d.y2.to_int() > out.rows.to_int() {
      out.rows.to_int()
    } else {
      d.y2.to_int()
    }
    for y in y0..<y1 {
      for x in x0..<x1 {
        for c in 0..<ch {
          let fg = if c < self.color.length() {
            self.color[c]
          } else {
            self.color[0]
          }
          out.set(y, x, out.at(y, x, c~) * inv + fg * self.alpha, c~)
        }
      }
    }
  }
  out
}

///|
/// Masks detected regions with a coarse block pixelation mosaic.
pub struct PixelateAnnotator {
  block : Int32
}

///|
pub fn PixelateAnnotator::new(block~ : Int32 = 8) -> PixelateAnnotator {
  { block: if block < 2 { 2 } else { block }, }
}

///|
pub impl Annotator for PixelateAnnotator with fn annotate(self, frame, dets) {
  let out = frame.clone()
  let bs = self.block.to_int()
  let ch = out.channels.to_int()
  for d in dets {
    let x0 = if d.x1.to_int() < 0 { 0 } else { d.x1.to_int() }
    let y0 = if d.y1.to_int() < 0 { 0 } else { d.y1.to_int() }
    let x1 = if d.x2.to_int() > out.cols.to_int() {
      out.cols.to_int()
    } else {
      d.x2.to_int()
    }
    let y1 = if d.y2.to_int() > out.rows.to_int() {
      out.rows.to_int()
    } else {
      d.y2.to_int()
    }
    let mut y = y0
    while y < y1 {
      let mut x = x0
      let ye = if y + bs < y1 { y + bs } else { y1 }
      while x < x1 {
        let xe = if x + bs < x1 { x + bs } else { x1 }
        let cnt = ((ye - y) * (xe - x)).to_double()
        for c in 0..<ch {
          let mut sum = 0.0
          for yy in y..<ye {
            for xx in x..<xe {
              sum = sum + out.at(yy, xx, c~)
            }
          }
          let avg = sum / cnt
          for yy in y..<ye {
            for xx in x..<xe {
              out.set(yy, xx, avg, c~)
            }
          }
        }
        x = xe
      }
      y = ye
    }
  }
  out
}

///|
/// Masks detected regions with a uniform box blur.
pub struct BlurAnnotator {
  radius : Int32
}

///|
pub fn BlurAnnotator::new(radius~ : Int32 = 3) -> BlurAnnotator {
  { radius: if radius < 1 { 1 } else { radius }, }
}

///|
pub impl Annotator for BlurAnnotator with fn annotate(self, frame, dets) {
  let out = frame.clone()
  let r = self.radius.to_int()
  let ch = out.channels.to_int()
  let h = frame.rows.to_int()
  let w = frame.cols.to_int()
  for d in dets {
    let x0 = if d.x1.to_int() < 0 { 0 } else { d.x1.to_int() }
    let y0 = if d.y1.to_int() < 0 { 0 } else { d.y1.to_int() }
    let x1 = if d.x2.to_int() > w { w } else { d.x2.to_int() }
    let y1 = if d.y2.to_int() > h { h } else { d.y2.to_int() }
    for y in y0..<y1 {
      let sy0 = if y - r < 0 { 0 } else { y - r }
      let sy1 = if y + r >= h { h - 1 } else { y + r }
      for x in x0..<x1 {
        let sx0 = if x - r < 0 { 0 } else { x - r }
        let sx1 = if x + r >= w { w - 1 } else { x + r }
        let cnt = ((sy1 - sy0 + 1) * (sx1 - sx0 + 1)).to_double()
        for c in 0..<ch {
          let mut s = 0.0
          for yy in sy0..<=sy1 {
            for xx in sx0..<=sx1 {
              s = s + frame.at(yy, xx, c~)
            }
          }
          out.set(y, x, s / cnt, c~)
        }
      }
    }
  }
  out
}

///|
/// Counts tracked objects crossing a directed line segment `start -> end`.
pub struct LineZone {
  ax : Double
  ay : Double
  bx : Double
  by : Double
  last_side : Map[Int32, Double]
  mut in_count : Int32
  mut out_count : Int32
}

///|
pub fn LineZone::new(
  ax : Double,
  ay : Double,
  bx : Double,
  by : Double,
) -> LineZone {
  { ax, ay, bx, by, last_side: Map([]), in_count: 0, out_count: 0, }
}

///|
/// Counts detections whose center lies inside a polygon region.
pub struct PolyZone {
  vertices : Array[(Double, Double)]
}

///|
pub fn PolyZone::new(vertices : Array[(Double, Double)]) -> PolyZone {
  { vertices, }
}

///|
/// Returns the number of detections whose center lies inside `self`.
pub fn PolyZone::trigger(self : PolyZone, dets : ArrayView[DetBox]) -> Int32 {
  let n = self.vertices.length()
  if n < 3 {
    return 0
  }
  let mut count = 0
  for d in dets {
    let cx = 0.5 * (d.x1 + d.x2)
    let cy = 0.5 * (d.y1 + d.y2)
    let mut inside = false
    let mut j = n - 1
    for i in 0..<n {
      let (xi, yi) = self.vertices[i]
      let (xj, yj) = self.vertices[j]
      if (yi > cy) != (yj > cy) && cx < (xj - xi) * (cy - yi) / (yj - yi) + xi {
        inside = !inside
      }
      j = i
    }
    if inside {
      count = count + 1
    }
  }
  count
}

///|
/// Measure UTF-8 label text `(advance_px, line_height_px)` from raw SFNT/TTF
/// font bytes using pure-MoonBit `moonfont`.
pub fn measure_ttf_label(
  font_bytes : BytesView,
  text : String,
  px_size : Int32,
) -> (Int32, Int32) raise Refused {
  if px_size <= 0 {
    raise Shape("px_size must be positive")
  }
  let face = @moonfont.decode(font_bytes) catch {
    e => raise Runtime("moonfont decode failed: \{e}")
  }
  let metrics = face.measure(text, px_size)
  (metrics.advance, metrics.ascent - metrics.descent)
}

///|
/// Updates crossing counters from tracked detections and returns `(in, out)`.
pub fn LineZone::trigger(
  self : LineZone,
  dets : ArrayView[DetBox],
) -> (Int32, Int32) {
  for d in dets {
    if d.tracker_id is Some(tid) {
      let cx = 0.5 * (d.x1 + d.x2)
      let cy = 0.5 * (d.y1 + d.y2)
      let side = (self.bx - self.ax) * (cy - self.ay) -
        (self.by - self.ay) * (cx - self.ax)
      match self.last_side.get(tid) {
        Some(prev) =>
          if prev < 0.0 && side >= 0.0 {
            self.in_count = self.in_count + 1
          } else if prev >= 0.0 && side < 0.0 {
            self.out_count = self.out_count + 1
          }
        None => ()
      }
      self.last_side[tid] = side
    }
  }
  (self.in_count, self.out_count)
}
