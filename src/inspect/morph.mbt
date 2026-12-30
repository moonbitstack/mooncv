// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Shape moments, connected components, morphology, hole fill, and grayscale
// statistics over RLE `Region`.

///|
/// Central second moments `(mu20, mu11, mu02)` divided by region area.
fn Region::central_cov(self : Region) -> (Double, Double, Double) {
  let (cx, cy) = self.centroid()
  let mut area = 0.0
  let mut m20 = 0.0
  let mut m11 = 0.0
  let mut m02 = 0.0
  for c in self.chords {
    let n = (c.x1 - c.x0 + 1).to_double()
    let dy = c.row.to_double() - cy
    area = area + n
    m02 = m02 + n * dy * dy
    for x in c.x0.to_int()..<=c.x1.to_int() {
      let dx = x.to_double() - cx
      m20 = m20 + dx * dx
      m11 = m11 + dx * dy
    }
  }
  if area <= 0.0 {
    (0.0, 0.0, 0.0)
  } else {
    (m20 / area, m11 / area, m02 / area)
  }
}

///|
/// Principal orientation angle in radians `[-pi/2, pi/2]`.
pub fn Region::orientation(self : Region) -> Double {
  let (m20, m11, m02) = self.central_cov()
  0.5 * @math.atan2(2.0 * m11, m20 - m02)
}

///|
/// Ellipse eccentricity in `[0, 1]` derived from normalized central moments.
pub fn Region::eccentricity(self : Region) -> Double {
  let (m20, m11, m02) = self.central_cov()
  let diff = m20 - m02
  let disc = (diff * diff + 4.0 * m11 * m11).sqrt()
  let l1 = 0.5 * (m20 + m02 + disc)
  let l2 = 0.5 * (m20 + m02 - disc)
  if l1 <= 1.0e-12 {
    0.0
  } else {
    let ratio = if l2 < 0.0 { 0.0 } else { l2 / l1 }
    (1.0 - ratio).sqrt()
  }
}

///|
/// Approximate circularity `min(1, area / (pi * r_max^2))`.
pub fn Region::circularity(self : Region) -> Double {
  let a = self.area().to_double()
  if a <= 0.0 {
    return 0.0
  }
  let (cx, cy) = self.centroid()
  let mut max_r2 = 0.0
  for c in self.chords {
    let dy = c.row.to_double() - cy
    let d0 = c.x0.to_double() - cx
    let d1 = c.x1.to_double() - cx
    let r2_0 = d0 * d0 + dy * dy
    let r2_1 = d1 * d1 + dy * dy
    if r2_0 > max_r2 {
      max_r2 = r2_0
    }
    if r2_1 > max_r2 {
      max_r2 = r2_1
    }
  }
  let denom = 3.141592653589793 * (max_r2 + 0.5)
  let ratio = a / denom
  if ratio > 1.0 {
    1.0
  } else {
    ratio
  }
}

///|
/// Splits a `Region` into connected component regions using union-find on chords.
pub fn Region::connection(
  self : Region,
  eight_conn~ : Bool = true,
) -> Array[Region] {
  let n = self.chords.length()
  if n == 0 {
    return []
  }
  let parent = Array::makei(n, fn(i) { i })
  let find = fn(x : Int32) -> Int32 {
    let mut r = x
    while parent[r] != r {
      r = parent[r]
    }
    let mut cur = x
    while parent[cur] != r {
      let nxt = parent[cur]
      parent[cur] = r
      cur = nxt
    }
    r
  }
  let pad = if eight_conn { 1 } else { 0 }
  for i in 0..<n {
    let a = self.chords[i]
    for j in (i + 1)..<n {
      let b = self.chords[j]
      if b.row > a.row + 1 {
        break
      }
      if b.row == a.row + 1 && a.x0 <= b.x1 + pad && b.x0 <= a.x1 + pad {
        let ra = find(i)
        let rb = find(j)
        if ra != rb {
          parent[rb] = ra
        }
      }
    }
  }
  let groups : Map[Int32, Array[Chord]] = Map([])
  for i in 0..<n {
    let r = find(i)
    match groups.get(r) {
      Some(arr) => arr.push(self.chords[i])
      None => groups.set(r, [self.chords[i]])
    }
  }
  let out : Array[Region] = []
  groups.each(fn(_, arr) { out.push({ chords: normalize_chords(arr), }) })
  out
}

///|
/// Filters connected regions by area and circularity bounds.
pub fn Region::select_shape(
  regions : ArrayView[Region],
  min_area~ : Int32 = 0,
  max_area~ : Int32 = 2147483647,
  min_circ~ : Double = 0.0,
) -> Array[Region] {
  let out : Array[Region] = []
  for r in regions {
    let a = r.area()
    if a >= min_area && a <= max_area && r.circularity() >= min_circ {
      out.push(r)
    }
  }
  out
}

///|
/// Pure RLE rectangular dilation with half-widths `(half_h, half_w)`.
pub fn Region::dilate_rect(
  self : Region,
  half_h : Int32,
  half_w : Int32,
) -> Region {
  let raw : Array[Chord] = []
  for c in self.chords {
    for dy in -half_h.to_int()..<=half_h.to_int() {
      raw.push({ row: c.row + dy, x0: c.x0 - half_w, x1: c.x1 + half_w, })
    }
  }
  { chords: normalize_chords(raw), }
}

///|
/// Pure RLE rectangular erosion with half-widths `(half_h, half_w)`.
pub fn Region::erode_rect(
  self : Region,
  half_h : Int32,
  half_w : Int32,
) -> Region {
  match self.bounding_box() {
    None => { chords: [], }
    Some((min_x, min_y, max_x, max_y)) => {
      let hh = half_h.to_int()
      let hw = half_w.to_int()
      let oy = min_y - hh - 1
      let ox = min_x - hw - 1
      let h = max_y - min_y + 2 * hh + 3
      let w = max_x - min_x + 2 * hw + 3
      let shifted = self.chords.map(fn(c) {
        { row: c.row - oy, x0: c.x0 - ox, x1: c.x1 - ox, }
      })
      let comp = Region::{ chords: shifted, }.complement(h, w)
      let dilated = comp.dilate_rect(half_h, half_w)
      let eroded = dilated.complement(h, w)
      let out = eroded.chords.map(fn(c) {
        { row: c.row + oy, x0: c.x0 + ox, x1: c.x1 + ox, }
      })
      { chords: normalize_chords(out), }
    }
  }
}

///|
/// Free-function rectangular dilation over an RLE `Region`.
pub fn region_dilate(region : Region, half_h : Int32, half_w : Int32) -> Region {
  region.dilate_rect(half_h, half_w)
}

///|
/// Free-function rectangular erosion over an RLE `Region`.
pub fn region_erode(region : Region, half_h : Int32, half_w : Int32) -> Region {
  region.erode_rect(half_h, half_w)
}

///|
/// Fills interior holes enclosed by this `Region` using a padded border flood fill.
pub fn Region::fill_up(self : Region) -> Region {
  match self.bounding_box() {
    None => { chords: [], }
    Some((min_x, min_y, max_x, max_y)) => {
      let ox = min_x - 1
      let oy = min_y - 1
      let w = (max_x - min_x + 3).to_int()
      let h = (max_y - min_y + 3).to_int()
      let fg = Array::make(h * w, false)
      for c in self.chords {
        let ry = (c.row - oy).to_int()
        for x in c.x0.to_int()..<=c.x1.to_int() {
          fg[ry * w + (x - ox.to_int())] = true
        }
      }
      let ext = Array::make(h * w, false)
      let qy : Array[Int32] = [0]
      let qx : Array[Int32] = [0]
      ext[0] = true
      let mut head = 0
      while head < qy.length() {
        let cy = qy[head]
        let cx = qx[head]
        head = head + 1
        let neighbors = [(cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)]
        for nb in neighbors {
          let ny = nb.0
          let nx = nb.1
          if ny >= 0 && ny < h && nx >= 0 && nx < w {
            let idx = ny * w + nx
            if !fg[idx] && !ext[idx] {
              ext[idx] = true
              qy.push(ny)
              qx.push(nx)
            }
          }
        }
      }
      let chords : Array[Chord] = []
      for y in 0..<h {
        let mut in_run = false
        let mut start = 0
        for x in 0..<w {
          let inside = !ext[y * w + x]
          if inside && !in_run {
            in_run = true
            start = x
          } else if !inside && in_run {
            chords.push({ row: y + oy, x0: start + ox, x1: x - 1 + ox, })
            in_run = false
          }
        }
        if in_run {
          chords.push({ row: y + oy, x0: start + ox, x1: w - 1 + ox, })
        }
      }
      { chords, }
    }
  }
}

///|
/// Summary intensity statistics sampled directly over a `Region` on `img`.
#derive(Eq, @debug.Debug)
pub(all) struct GrayStats {
  mean : Double
  std : Double
  min_val : Double
  max_val : Double
  count : Int32
}

///|
/// Computes zero-copy grayscale intensity statistics inside this `Region`.
pub fn Region::gray_stats(
  self : Region,
  img : @core.Mat,
) -> GrayStats raise @core.Refused {
  let mut count = 0
  let mut mean = 0.0
  let mut m2 = 0.0
  let mut min_v = 0.0
  let mut max_v = 0.0
  for c in self.chords {
    let y = c.row.to_int()
    if y < 0 || y >= img.rows.to_int() {
      continue
    }
    let sx = if c.x0 < 0 { 0 } else { c.x0.to_int() }
    let ex = if c.x1 >= img.cols {
      img.cols.to_int() - 1
    } else {
      c.x1.to_int()
    }
    for x in sx..<=ex {
      let v = img.at(y, x, c=0)
      count = count + 1
      if count == 1 {
        min_v = v
        max_v = v
      } else {
        if v < min_v {
          min_v = v
        }
        if v > max_v {
          max_v = v
        }
      }
      let delta = v - mean
      mean = mean + delta / count.to_double()
      m2 = m2 + delta * (v - mean)
    }
  }
  if count == 0 {
    { mean: 0.0, std: 0.0, min_val: 0.0, max_val: 0.0, count: 0, }
  } else {
    {
      mean,
      std: (m2 / count.to_double()).sqrt(),
      min_val: min_v,
      max_val: max_v,
      count,
    }
  }
}
