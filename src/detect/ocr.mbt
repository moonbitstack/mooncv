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
