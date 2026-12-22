// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Industrial Run-Length Encoded (RLE) `Region` boolean lattice supporting exact
// `O(R1 + R2)` union, intersection, difference, and shape moments.

///|
/// One horizontal inclusive run `[x0, x1]` on row `row`.
#derive(Eq, @debug.Debug)
pub(all) struct Chord {
  row : Int32
  x0 : Int32
  x1 : Int32
}

///|
/// Canonical sorted non-overlapping RLE binary region.
#derive(Eq, @debug.Debug)
pub struct Region {
  chords : Array[Chord]
}

///|
/// Builds a `Region` from a single-channel mask `Mat` where pixel `>= thresh`.
pub fn Region::from_mask(
  mask : @core.Mat,
  thresh~ : Double = 127.5,
) -> Region raise @core.Refused {
  let chords : Array[Chord] = []
  let h = mask.rows.to_int()
  let w = mask.cols.to_int()
  for y in 0..<h {
    let mut in_run = false
    let mut start = 0
    for x in 0..<w {
      let on = mask.at(y, x, c=0) >= thresh
      if on && !in_run {
        in_run = true
        start = x
      } else if !on && in_run {
        chords.push({ row: y, x0: start, x1: x - 1, })
        in_run = false
      }
    }
    if in_run {
      chords.push({ row: y, x0: start, x1: w - 1, })
    }
  }
  { chords, }
}

///|
/// Total pixel area enclosed by this region.
pub fn Region::area(self : Region) -> Int32 {
  let mut a = 0
  for c in self.chords {
    a = a + (c.x1 - c.x0 + 1)
  }
  a
}

///|
/// Returns centroid `(cx, cy)` or `(0.0, 0.0)` for empty regions.
pub fn Region::centroid(self : Region) -> (Double, Double) {
  let mut area = 0.0
  let mut sx = 0.0
  let mut sy = 0.0
  for c in self.chords {
    let len = (c.x1 - c.x0 + 1).to_double()
    area = area + len
    sy = sy + len * c.row.to_double()
    sx = sx + len * 0.5 * (c.x0 + c.x1).to_double()
  }
  if area == 0.0 {
    (0.0, 0.0)
  } else {
    (sx / area, sy / area)
  }
}

///|
fn normalize_chords(raw : Array[Chord]) -> Array[Chord] {
  if raw.is_empty() {
    return []
  }
  raw.sort_by(fn(a, b) {
    if a.row != b.row {
      a.row - b.row
    } else {
      a.x0 - b.x0
    }
  })
  let out : Array[Chord] = [raw[0]]
  for i in 1..<raw.length() {
    let cur = raw[i]
    let last = out[out.length() - 1]
    if cur.row == last.row && cur.x0 <= last.x1 + 1 {
      let end = if cur.x1 > last.x1 { cur.x1 } else { last.x1 }
      out[out.length() - 1] = { row: last.row, x0: last.x0, x1: end, }
    } else {
      out.push(cur)
    }
  }
  out
}

///|
/// Exact set union `self | other`.
pub fn Region::union(self : Region, other : Region) -> Region {
  let merged = self.chords.copy()
  for c in other.chords {
    merged.push(c)
  }
  { chords: normalize_chords(merged), }
}

///|
/// Exact set intersection `self & other`.
pub fn Region::intersect(self : Region, other : Region) -> Region {
  let out : Array[Chord] = []
  let mut i = 0
  let mut j = 0
  while i < self.chords.length() && j < other.chords.length() {
    let a = self.chords[i]
    let b = other.chords[j]
    if a.row < b.row {
      i = i + 1
    } else if b.row < a.row {
      j = j + 1
    } else {
      let x0 = if a.x0 > b.x0 { a.x0 } else { b.x0 }
      let x1 = if a.x1 < b.x1 { a.x1 } else { b.x1 }
      if x0 <= x1 {
        out.push({ row: a.row, x0, x1, })
      }
      if a.x1 < b.x1 {
        i = i + 1
      } else {
        j = j + 1
      }
    }
  }
  { chords: out, }
}

///|
/// Exact set difference `self - other`.
pub fn Region::subtract(self : Region, other : Region) -> Region {
  let out : Array[Chord] = []
  let mut j = 0
  for a in self.chords {
    let mut cur_x0 = a.x0
    while j < other.chords.length() && other.chords[j].row < a.row {
      j = j + 1
    }
    let mut k = j
    while k < other.chords.length() && other.chords[k].row == a.row {
      let b = other.chords[k]
      if b.x1 < cur_x0 {
        k = k + 1
        continue
      }
      if b.x0 > a.x1 {
        break
      }
      if b.x0 > cur_x0 {
        out.push({ row: a.row, x0: cur_x0, x1: b.x0 - 1, })
      }
      cur_x0 = b.x1 + 1
      if cur_x0 > a.x1 {
        break
      }
      k = k + 1
    }
    if cur_x0 <= a.x1 {
      out.push({ row: a.row, x0: cur_x0, x1: a.x1, })
    }
  }
  { chords: out, }
}
