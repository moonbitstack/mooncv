// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// 2D Delaunay triangulation via Bowyer-Watson incremental insertion.

///|
/// Triangle indexed into a vertex array.
#derive(Eq, @debug.Debug)
pub(all) struct Tri2d {
  a : Int32
  b : Int32
  c : Int32
}

///|
/// Returns true when point `p` lies strictly inside the circumcircle of triangle
/// `(a, b, c)` (assumes counter-clockwise orientation or corrects by sign).
pub fn in_circumcircle(
  a : Point2f,
  b : Point2f,
  c : Point2f,
  p : Point2f,
) -> Bool {
  let orient = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
  let ax = a.x - p.x
  let ay = a.y - p.y
  let bx = b.x - p.x
  let by = b.y - p.y
  let cx = c.x - p.x
  let cy = c.y - p.y
  let det = (ax * ax + ay * ay) * (bx * cy - cx * by) -
    (bx * bx + by * by) * (ax * cy - cx * ay) +
    (cx * cx + cy * cy) * (ax * by - bx * ay)
  if orient >= 0.0 {
    det > 1.0e-12
  } else {
    det < -1.0e-12
  }
}

///|
/// Computes a 2D Delaunay triangulation over `points`, returning triangle indices.
pub fn delaunay_2d(points : Array[Point2f]) -> Array[Tri2d] {
  let n = points.length()
  if n < 3 {
    return []
  }
  let mut min_x = points[0].x
  let mut max_x = points[0].x
  let mut min_y = points[0].y
  let mut max_y = points[0].y
  for p in points {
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
  let dx = max_x - min_x
  let dy = max_y - min_y
  let delta = (if dx > dy { dx } else { dy }).max(1.0) * 10.0
  let mid_x = 0.5 * (min_x + max_x)
  let mid_y = 0.5 * (min_y + max_y)
  let pts = points.copy()
  let s0 = n
  let s1 = n + 1
  let s2 = n + 2
  pts.push({ x: mid_x - delta, y: mid_y - delta, })
  pts.push({ x: mid_x + delta, y: mid_y - delta, })
  pts.push({ x: mid_x, y: mid_y + delta, })
  let mut tris : Array[Tri2d] = [{ a: s0, b: s1, c: s2, }]
  for i in 0..<n {
    let p = pts[i]
    let bad : Array[Tri2d] = []
    let good : Array[Tri2d] = []
    for t in tris {
      if in_circumcircle(pts[t.a], pts[t.b], pts[t.c], p) {
        bad.push(t)
      } else {
        good.push(t)
      }
    }
    let edges : Array[(Int32, Int32)] = []
    for t in bad {
      edges.push((t.a, t.b))
      edges.push((t.b, t.c))
      edges.push((t.c, t.a))
    }
    let boundary : Array[(Int32, Int32)] = []
    for e in edges {
      let mut shared = 0
      for o in edges {
        if (e.0 == o.0 && e.1 == o.1) || (e.0 == o.1 && e.1 == o.0) {
          shared = shared + 1
        }
      }
      if shared == 1 {
        boundary.push(e)
      }
    }
    for e in boundary {
      good.push({ a: e.0, b: e.1, c: i, })
    }
    tris = good
  }
  tris.filter(fn(t) { t.a < n && t.b < n && t.c < n })
}

///|
/// Computes the counter-clockwise convex hull of 2D integer points (Andrew's monotone chain).
pub fn convex_hull(pts : ArrayView[Point2i]) -> Array[Point2i] {
  if pts.length() <= 2 {
    return pts.to_owned()
  }
  let s = pts.to_owned()
  s.sort_by(fn(a, b) {
    if a.x != b.x {
      a.x.compare(b.x)
    } else {
      a.y.compare(b.y)
    }
  })
  let cross = fn(o : Point2i, a : Point2i, b : Point2i) -> Int64 {
    (a.x - o.x).to_int64() * (b.y - o.y).to_int64() -
    (a.y - o.y).to_int64() * (b.x - o.x).to_int64()
  }
  let lower : Array[Point2i] = []
  for p in s {
    while lower.length() >= 2 &&
          cross(lower[lower.length() - 2], lower[lower.length() - 1], p) <= 0L {
      ignore(lower.pop())
    }
    lower.push(p)
  }
  let upper : Array[Point2i] = []
  for i = s.length() - 1; i >= 0; i = i - 1 {
    let p = s[i]
    while upper.length() >= 2 &&
          cross(upper[upper.length() - 2], upper[upper.length() - 1], p) <= 0L {
      ignore(upper.pop())
    }
    upper.push(p)
  }
  ignore(lower.pop())
  ignore(upper.pop())
  for p in upper {
    lower.push(p)
  }
  lower
}

///|
/// Fits a total-least-squares 2D line returning unit direction `(vx, vy)` and centroid `(x0, y0)`.
pub fn fit_line(
  pts : ArrayView[Point2f],
) -> (Double, Double, Double, Double) raise @core.Refused {
  let n = pts.length()
  if n < 2 {
    raise @core.Shape("fit_line requires at least 2 points")
  }
  let mut mx = 0.0
  let mut my = 0.0
  for p in pts {
    mx = mx + p.x
    my = my + p.y
  }
  mx = mx / n.to_double()
  my = my / n.to_double()
  let mut cxx = 0.0
  let mut cxy = 0.0
  let mut cyy = 0.0
  for p in pts {
    let dx = p.x - mx
    let dy = p.y - my
    cxx = cxx + dx * dx
    cxy = cxy + dx * dy
    cyy = cyy + dy * dy
  }
  let theta = 0.5 * @math.atan2(2.0 * cxy, cxx - cyy)
  (@math.cos(theta), @math.sin(theta), mx, my)
}
