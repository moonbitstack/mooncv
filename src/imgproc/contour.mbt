// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
