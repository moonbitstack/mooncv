// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Multi-column XY-Cut reading-order Markdown layout reconstruction and
// industrial optical character verification (OCV).

///|
/// Recognized text block with bounding box for layout ordering.
#derive(@debug.Debug)
pub(all) struct TextBlock {
  box_ : @core.DetBox
  text : String
}

///|
/// Orders text blocks into natural top-to-bottom, left-to-right column reading
/// order using horizontal gap clustering (XY-Cut) and renders Markdown paragraphs.
pub fn xy_cut_markdown(
  blocks : ArrayView[TextBlock],
  col_gap~ : Double = 40.0,
) -> String {
  if blocks.is_empty() {
    return ""
  }
  let arr : Array[TextBlock] = []
  for b in blocks {
    arr.push(b)
  }
  // Group into columns by sorting on x1 and splitting where gap > col_gap.
  arr.sort_by(fn(a, b) { a.box_.x1.compare(b.box_.x1) })
  let cols : Array[Array[TextBlock]] = []
  let mut cur : Array[TextBlock] = [arr[0]]
  let mut cur_right = arr[0].box_.x2
  for i in 1..<arr.length() {
    if arr[i].box_.x1 - cur_right > col_gap {
      cols.push(cur)
      cur = [arr[i]]
      cur_right = arr[i].box_.x2
    } else {
      cur.push(arr[i])
      if arr[i].box_.x2 > cur_right {
        cur_right = arr[i].box_.x2
      }
    }
  }
  cols.push(cur)
  let buf = StringBuilder()
  let mut first = true
  for col in cols {
    col.sort_by(fn(a, b) { a.box_.y1.compare(b.box_.y1) })
    for b in col {
      if !first {
        buf.write_string("\n\n")
      }
      buf.write_string(b.text)
      first = false
    }
  }
  buf.to_string()
}

///|
/// Optical character verification (OCV) comparing a candidate glyph patch
/// against a golden reference glyph via normalized cross-correlation in `[-1, 1]`.
pub fn ocv_verify(
  candidate : @core.Mat,
  golden : @core.Mat,
) -> Double raise @core.Refused {
  if candidate.rows != golden.rows || candidate.cols != golden.cols {
    raise @core.Shape("ocv_verify requires matching glyph dimensions")
  }
  let h = candidate.rows.to_int()
  let w = candidate.cols.to_int()
  let n = (h * w).to_double()
  let mut ma = 0.0
  let mut mb = 0.0
  for y in 0..<h {
    for x in 0..<w {
      ma = ma + candidate.at(y, x, c=0)
      mb = mb + golden.at(y, x, c=0)
    }
  }
  ma = ma / n
  mb = mb / n
  let mut num = 0.0
  let mut da = 0.0
  let mut db = 0.0
  for y in 0..<h {
    for x in 0..<w {
      let va = candidate.at(y, x, c=0) - ma
      let vb = golden.at(y, x, c=0) - mb
      num = num + va * vb
      da = da + va * va
      db = db + vb * vb
    }
  }
  let denom = (da * db).sqrt()
  if denom < 1.0e-12 {
    0.0
  } else {
    num / denom
  }
}

///|
/// Industrial optical character verification (OCV) model storing a golden
/// reference glyph and minimum normalized cross-correlation threshold.
pub struct OcvModel {
  golden : @core.Mat
  min_score : Double
}

///|
/// Trains an `OcvModel` from a golden reference glyph patch.
pub fn OcvModel::train(
  golden : @core.Mat,
  min_score~ : Double = 0.85,
) -> OcvModel {
  { golden, min_score, }
}

///|
/// Verifies a candidate glyph against the golden reference, returning
/// `(ncc_score, passed)`.
pub fn OcvModel::verify(
  self : OcvModel,
  candidate : @core.Mat,
) -> (Double, Bool) raise @core.Refused {
  let score = ocv_verify(candidate, self.golden)
  (score, score >= self.min_score)
}

///|
/// Document scanner background shadow removal and local adaptive binarization.
/// Returns a single-channel `F64` image with ink at `0.0` and paper at `255.0`.
pub fn scan_doc(
  src : @core.Mat,
  radius~ : Int32 = 7,
  c_offset~ : Double = 10.0,
) -> @core.Mat raise @core.Refused {
  let gray = if src.channels == 1 {
    src
  } else {
    @core.cvt_color(src, @core.Rgb, @core.Gray)
  }
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let r = if radius > 0 { radius.to_int() } else { 1 }
  let out = @core.Mat::zeros(gray.rows, gray.cols, channels=1, depth=@core.F64)
  for y in 0..<h {
    let y0 = if y - r > 0 { y - r } else { 0 }
    let y1 = if y + r < h { y + r } else { h - 1 }
    for x in 0..<w {
      let x0 = if x - r > 0 { x - r } else { 0 }
      let x1 = if x + r < w { x + r } else { w - 1 }
      let mut sum = 0.0
      let mut cnt = 0.0
      for yy in y0..<=y1 {
        for xx in x0..<=x1 {
          sum = sum + gray.at(yy, xx, c=0)
          cnt = cnt + 1.0
        }
      }
      let mean = sum / cnt
      let v = gray.at(y, x, c=0)
      out.set(y, x, if v < mean - c_offset { 0.0 } else { 255.0 }, c=0)
    }
  }
  out
}
