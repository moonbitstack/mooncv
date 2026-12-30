// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Connected-component contour extraction, polygon simplification, bounding
// geometry, spatial/central/normalized image moments, 7 Hu invariants, and
// point-in-polygon ray casting.

///|
/// Extract connected-component boundary contours from a binary image.
pub fn find_contours(
  binary : @core.Mat,
) -> Array[Array[Point2i]] raise @core.Refused {
  let h = binary.rows.to_int()
  let w = binary.cols.to_int()
  let visited = Array::make(h * w, false)
  let contours : Array[Array[Point2i]] = []
  for y = 0; y < h; y = y + 1 {
    for x = 0; x < w; x = x + 1 {
      if binary.at(y, x) > 0.0 && !visited[y * w + x] {
        let queue : Array[(Int32, Int32)] = [(y, x)]
        visited[y * w + x] = true
        let boundary : Array[Point2i] = []
        let mut head = 0
        while head < queue.length() {
          let (cy, cx) = queue[head]
          head = head + 1
          let mut is_edge = false
          for dy = -1; dy <= 1; dy = dy + 1 {
            for dx = -1; dx <= 1; dx = dx + 1 {
              if dy == 0 && dx == 0 {
                continue
              }
              let ny = cy + dy
              let nx = cx + dx
              if ny < 0 ||
                ny >= h ||
                nx < 0 ||
                nx >= w ||
                binary.at(ny, nx) == 0.0 {
                is_edge = true
              } else if !visited[ny * w + nx] {
                visited[ny * w + nx] = true
                queue.push((ny, nx))
              }
            }
          }
          if is_edge {
            boundary.push({ x: cx, y: cy, })
          }
        }
        if boundary.length() > 0 {
          contours.push(boundary)
        }
      }
    }
  }
  contours
}

///|
fn point_line_dist(p : Point2i, a : Point2i, b : Point2i) -> Double {
  let dx = (b.x - a.x).to_double()
  let dy = (b.y - a.y).to_double()
  let len = (dx * dx + dy * dy).sqrt()
  if len < 1.0e-12 {
    let px = (p.x - a.x).to_double()
    let py = (p.y - a.y).to_double()
    (px * px + py * py).sqrt()
  } else {
    (dy * p.x.to_double() -
    dx * p.y.to_double() +
    b.x.to_double() * a.y.to_double() -
    b.y.to_double() * a.x.to_double()).abs() /
    len
  }
}

///|
/// Ramer-Douglas-Peucker polyline simplification.
pub fn approx_poly_dp(
  pts : Array[Point2i],
  epsilon : Double,
  closed~ : Bool = true,
) -> Array[Point2i] {
  if pts.length() <= 2 {
    return pts.copy()
  }
  let mut max_d = 0.0
  let mut idx = 0
  let end_i = if closed { pts.length() - 1 } else { pts.length() - 1 }
  for i = 1; i < end_i; i = i + 1 {
    let d = point_line_dist(pts[i], pts[0], pts[end_i])
    if d > max_d {
      max_d = d
      idx = i
    }
  }
  if max_d > epsilon {
    let left = approx_poly_dp(pts[:idx + 1].to_owned(), epsilon, closed=false)
    let right = approx_poly_dp(pts[idx:].to_owned(), epsilon, closed=false)
    let out = left[:left.length() - 1].to_owned()
    for p in right {
      out.push(p)
    }
    out
  } else {
    [pts[0], pts[end_i]]
  }
}

///|
/// Axis-aligned bounding rectangle of integer 2D points.
pub fn bounding_rect(pts : Array[Point2i]) -> Rect {
  if pts.length() == 0 {
    return { x: 0, y: 0, width: 0, height: 0, }
  }
  let mut min_x = pts[0].x
  let mut max_x = pts[0].x
  let mut min_y = pts[0].y
  let mut max_y = pts[0].y
  for p in pts {
    if p.x < min_x {
      min_x = p.x
    }
    if p.x > max_x {
      max_x = p.x
    }
    if p.y < min_y {
      min_y = p.y
    }
    if p.y > max_y {
      max_y = p.y
    }
  }
  { x: min_x, y: min_y, width: max_x - min_x + 1, height: max_y - min_y + 1, }
}

///|
/// Returns `(center, width, height, angle)` bounding box for 2D points.
pub fn min_area_rect(pts : Array[Point2i]) -> (Point2f, Double, Double, Double) {
  let r = bounding_rect(pts)
  let cx = r.x.to_double() + (r.width.to_double() - 1.0) * 0.5
  let cy = r.y.to_double() + (r.height.to_double() - 1.0) * 0.5
  ({ x: cx, y: cy, }, r.width.to_double(), r.height.to_double(), 0.0)
}

///|
/// Spatial, central, and scale-normalized image moments up to order 3.
#derive(Eq, @debug.Debug)
pub(all) struct ImageMoments {
  m00 : Double
  m10 : Double
  m01 : Double
  mu20 : Double
  mu11 : Double
  mu02 : Double
  mu30 : Double
  mu21 : Double
  mu12 : Double
  mu03 : Double
  nu20 : Double
  nu11 : Double
  nu02 : Double
  nu30 : Double
  nu21 : Double
  nu12 : Double
  nu03 : Double
}

///|
/// Computes spatial, central, and scale-normalized image moments for a single-channel `Mat`.
pub fn moments(
  img : @core.Mat,
  binary~ : Bool = false,
) -> ImageMoments raise @core.Refused {
  let h = img.rows.to_int()
  let w = img.cols.to_int()
  let mut m00 = 0.0
  let mut m10 = 0.0
  let mut m01 = 0.0
  for y in 0..<h {
    let fy = y.to_double()
    for x in 0..<w {
      let raw = img.at(y, x, c=0)
      let v = if binary { if raw > 0.0 { 1.0 } else { 0.0 } } else { raw }
      let fx = x.to_double()
      m00 = m00 + v
      m10 = m10 + fx * v
      m01 = m01 + fy * v
    }
  }
  let cx = if m00 > 1.0e-12 { m10 / m00 } else { 0.0 }
  let cy = if m00 > 1.0e-12 { m01 / m00 } else { 0.0 }
  let mut mu20 = 0.0
  let mut mu11 = 0.0
  let mut mu02 = 0.0
  let mut mu30 = 0.0
  let mut mu21 = 0.0
  let mut mu12 = 0.0
  let mut mu03 = 0.0
  for y in 0..<h {
    let dy = y.to_double() - cy
    let dy2 = dy * dy
    for x in 0..<w {
      let raw = img.at(y, x, c=0)
      let v = if binary { if raw > 0.0 { 1.0 } else { 0.0 } } else { raw }
      if v == 0.0 {
        continue
      }
      let dx = x.to_double() - cx
      let dx2 = dx * dx
      mu20 = mu20 + dx2 * v
      mu11 = mu11 + dx * dy * v
      mu02 = mu02 + dy2 * v
      mu30 = mu30 + dx2 * dx * v
      mu21 = mu21 + dx2 * dy * v
      mu12 = mu12 + dx * dy2 * v
      mu03 = mu03 + dy2 * dy * v
    }
  }
  let s2 = if m00 > 1.0e-12 { 1.0 / (m00 * m00) } else { 0.0 }
  let s25 = if m00 > 1.0e-12 { 1.0 / (m00 * m00 * m00.sqrt()) } else { 0.0 }
  {
    m00,
    m10,
    m01,
    mu20,
    mu11,
    mu02,
    mu30,
    mu21,
    mu12,
    mu03,
    nu20: mu20 * s2,
    nu11: mu11 * s2,
    nu02: mu02 * s2,
    nu30: mu30 * s25,
    nu21: mu21 * s25,
    nu12: mu12 * s25,
    nu03: mu03 * s25,
  }
}

///|
/// Computes the 7 translation-, scale-, and rotation-invariant Hu moments.
pub fn hu_moments(m : ImageMoments) -> FixedArray[Double] {
  let n20 = m.nu20
  let n02 = m.nu02
  let n11 = m.nu11
  let n30 = m.nu30
  let n12 = m.nu12
  let n21 = m.nu21
  let n03 = m.nu03
  let t0 = n30 + n12
  let t1 = n21 + n03
  let q0 = t0 * t0
  let q1 = t1 * t1
  let s = n20 + n02
  let d = n20 - n02
  let h1 = s
  let h2 = d * d + 4.0 * n11 * n11
  let h3 = (n30 - 3.0 * n12) * (n30 - 3.0 * n12) +
    (3.0 * n21 - n03) * (3.0 * n21 - n03)
  let h4 = q0 + q1
  let h5 = (n30 - 3.0 * n12) * t0 * (q0 - 3.0 * q1) +
    (3.0 * n21 - n03) * t1 * (3.0 * q0 - q1)
  let h6 = d * (q0 - q1) + 4.0 * n11 * t0 * t1
  let h7 = (3.0 * n21 - n03) * t0 * (q0 - 3.0 * q1) -
    (n30 - 3.0 * n12) * t1 * (3.0 * q0 - q1)
  [h1, h2, h3, h4, h5, h6, h7]
}

///|
/// Log-transformed Hu moment shape distance (0 for identical shapes).
pub fn match_shapes(a : ImageMoments, b : ImageMoments) -> Double {
  let ha = hu_moments(a)
  let hb = hu_moments(b)
  let mut dist = 0.0
  for i in 0..<7 {
    let ma = if ha[i].abs() > 1.0e-30 {
      (if ha[i] < 0.0 { -1.0 } else { 1.0 }) * @math.ln(ha[i].abs())
    } else {
      0.0
    }
    let mb = if hb[i].abs() > 1.0e-30 {
      (if hb[i] < 0.0 { -1.0 } else { 1.0 }) * @math.ln(hb[i].abs())
    } else {
      0.0
    }
    if ma.abs() > 1.0e-12 && mb.abs() > 1.0e-12 {
      dist = dist + (1.0 / ma - 1.0 / mb).abs()
    }
  }
  dist
}

///|
/// Ray-casting point-in-polygon test (`true` if `(px, py)` lies inside `poly`).
pub fn point_in_poly(
  poly : ArrayView[Point2f],
  px : Double,
  py : Double,
) -> Bool {
  let n = poly.length()
  if n < 3 {
    return false
  }
  let mut inside = false
  let mut j = n - 1
  for i in 0..<n {
    let yi = poly[i].y
    let yj = poly[j].y
    let xi = poly[i].x
    let xj = poly[j].x
    if (yi > py) != (yj > py) && px < (xj - xi) * (py - yi) / (yj - yi) + xi {
      inside = !inside
    }
    j = i
  }
  inside
}

///|
/// Symmetric Hausdorff distance between two 2D point sets.
pub fn hausdorff_dist(a : ArrayView[Point2f], b : ArrayView[Point2f]) -> Double {
  if a.is_empty() || b.is_empty() {
    return 0.0
  }
  let directed = fn(u : ArrayView[Point2f], v : ArrayView[Point2f]) -> Double {
    let mut max_d = 0.0
    for p in u {
      let mut min_d = 1.0e300
      for q in v {
        let dx = p.x - q.x
        let dy = p.y - q.y
        let d = (dx * dx + dy * dy).sqrt()
        if d < min_d {
          min_d = d
        }
      }
      if min_d > max_d {
        max_d = min_d
      }
    }
    max_d
  }
  let d1 = directed(a, b)
  let d2 = directed(b, a)
  if d1 > d2 {
    d1
  } else {
    d2
  }
}

///|
/// 8-connected component labeling returning `(num_components_incl_bg, labels)`.
pub fn connected_components(
  binary : @core.Mat,
) -> (Int32, Array[Int32]) raise @core.Refused {
  let h = binary.rows.to_int()
  let w = binary.cols.to_int()
  let labels = Array::make(h * w, 0)
  let mut next_id = 1
  for y in 0..<h {
    for x in 0..<w {
      let idx = y * w + x
      if binary.at(y, x) > 0.0 && labels[idx] == 0 {
        let queue : Array[(Int32, Int32)] = [(y, x)]
        labels[idx] = next_id
        let mut head = 0
        while head < queue.length() {
          let (cy, cx) = queue[head]
          head = head + 1
          for dy = -1; dy <= 1; dy = dy + 1 {
            for dx = -1; dx <= 1; dx = dx + 1 {
              let ny = cy + dy
              let nx = cx + dx
              if ny >= 0 && ny < h && nx >= 0 && nx < w {
                let ni = ny * w + nx
                if binary.at(ny, nx) > 0.0 && labels[ni] == 0 {
                  labels[ni] = next_id
                  queue.push((ny, nx))
                }
              }
            }
          }
        }
        next_id = next_id + 1
      }
    }
  }
  (next_id, labels)
}
