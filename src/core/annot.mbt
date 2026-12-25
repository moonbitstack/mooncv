// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Open `Annotator` trait, detection box container, composable visual annotators
// (Box, Blur, Pixelate), and bidirectional crossing counter `LineZone`.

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
/// Implements `Annotator` by drawing detection rectangles.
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
/// Masks detected regions with a coarse block pixelation mosaic.
pub struct PixelateAnnotator {
  block : Int32
}

///|
/// Creates a `PixelateAnnotator` with cell size `block` pixels.
pub fn PixelateAnnotator::new(block~ : Int32 = 8) -> PixelateAnnotator {
  { block: if block < 2 { 2 } else { block }, }
}

///|
/// Implements `Annotator` by averaging each detection region in blocks.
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
/// Creates a `LineZone` spanning `(ax, ay)` to `(bx, by)`.
pub fn LineZone::new(
  ax : Double,
  ay : Double,
  bx : Double,
  by : Double,
) -> LineZone {
  { ax, ay, bx, by, last_side: Map([]), in_count: 0, out_count: 0, }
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
