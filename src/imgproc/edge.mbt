// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Canny edge detector (Sobel gradients, non-maximum suppression, dual-threshold hysteresis).
pub fn canny(
  src : @core.Mat,
  low_thresh : Double,
  high_thresh : Double,
) -> @core.Mat raise @core.Refused {
  let gray = if src.channels == 1 {
    src
  } else {
    @core.cvt_color(src, @core.Rgb, @core.Gray)
  }
  let gx = sobel(gray, 1, 0)
  let gy = sobel(gray, 0, 1)
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let mag = Array::make(h * w, 0.0)
  let angle = Array::make(h * w, 0.0)
  for y = 0; y < h; y = y + 1 {
    for x = 0; x < w; x = x + 1 {
      let vx = gx.at(y, x, c=0)
      let vy = gy.at(y, x, c=0)
      mag[y * w + x] = (vx * vx + vy * vy).sqrt()
      let mut deg = @math.atan2(vy, vx) * 180.0 / @math.PI
      if deg < 0.0 {
        deg = deg + 180.0
      }
      angle[y * w + x] = deg
    }
  }
  // Non-maximum suppression
  let nms = Array::make(h * w, 0.0)
  for y = 1; y < h - 1; y = y + 1 {
    for x = 1; x < w - 1; x = x + 1 {
      let idx = y * w + x
      let a = angle[idx]
      let (m1, m2) = if a < 22.5 || a >= 157.5 {
        (mag[y * w + (x - 1)], mag[y * w + (x + 1)])
      } else if a < 67.5 {
        (mag[(y + 1) * w + (x - 1)], mag[(y - 1) * w + (x + 1)])
      } else if a < 112.5 {
        (mag[(y - 1) * w + x], mag[(y + 1) * w + x])
      } else {
        (mag[(y - 1) * w + (x - 1)], mag[(y + 1) * w + (x + 1)])
      }
      if mag[idx] >= m1 && mag[idx] >= m2 {
        nms[idx] = mag[idx]
      }
    }
  }
  // Dual-threshold + hysteresis BFS
  let out = Array::make(h * w, 0.0)
  let queue : Array[(Int32, Int32)] = []
  for y = 0; y < h; y = y + 1 {
    for x = 0; x < w; x = x + 1 {
      if nms[y * w + x] >= high_thresh {
        out[y * w + x] = 255.0
        queue.push((y, x))
      }
    }
  }
  let mut head = 0
  while head < queue.length() {
    let (cy, cx) = queue[head]
    head = head + 1
    for dy = -1; dy <= 1; dy = dy + 1 {
      for dx = -1; dx <= 1; dx = dx + 1 {
        if dy == 0 && dx == 0 {
          continue
        }
        let ny = cy + dy
        let nx = cx + dx
        if ny >= 0 && ny < h && nx >= 0 && nx < w {
          let nidx = ny * w + nx
          if out[nidx] == 0.0 && nms[nidx] >= low_thresh {
            out[nidx] = 255.0
            queue.push((ny, nx))
          }
        }
      }
    }
  }
  @core.Mat::from_doubles(gray.rows, gray.cols, 1, out, depth=@core.U8)
}

///|
/// Standard Hough transform returning `(rho, theta, votes)` lines.
pub fn hough_lines(
  edges : @core.Mat,
  rho_res~ : Double = 1.0,
  theta_res~ : Double = 0.017453292519943295,
  threshold~ : Int32 = 20,
) -> Array[(Double, Double, Int32)] raise @core.Refused {
  let h = edges.rows.to_int()
  let w = edges.cols.to_int()
  let diag = (h * h + w * w).to_double().sqrt().ceil().to_int()
  let n_rho = (2 * diag).to_double() / rho_res
  let n_rho_i = n_rho.ceil().to_int() + 1
  let n_theta = (@math.PI / theta_res).ceil().to_int()
  let acc = Array::make(n_rho_i * n_theta, 0)
  for y = 0; y < h; y = y + 1 {
    for x = 0; x < w; x = x + 1 {
      if edges.at(y, x) > 0.0 {
        for ti = 0; ti < n_theta; ti = ti + 1 {
          let th = ti.to_double() * theta_res
          let rho = x.to_double() * @math.cos(th) +
            y.to_double() * @math.sin(th)
          let ri = ((rho + diag.to_double()) / rho_res).round().to_int()
          if ri >= 0 && ri < n_rho_i {
            acc[ri * n_theta + ti] = acc[ri * n_theta + ti] + 1
          }
        }
      }
    }
  }
  let out : Array[(Double, Double, Int32)] = []
  for ri = 0; ri < n_rho_i; ri = ri + 1 {
    for ti = 0; ti < n_theta; ti = ti + 1 {
      let votes = acc[ri * n_theta + ti]
      if votes >= threshold.to_int() {
        let rho = ri.to_double() * rho_res - diag.to_double()
        let th = ti.to_double() * theta_res
        out.push((rho, th, votes))
      }
    }
  }
  out
}

///|
/// Hough circle detector returning `(cx, cy, radius, votes)` tuples.
pub fn hough_circles(
  edges : @core.Mat,
  min_r : Int32,
  max_r : Int32,
  threshold~ : Int32 = 15,
) -> Array[(Int32, Int32, Int32, Int32)] raise @core.Refused {
  let h = edges.rows.to_int()
  let w = edges.cols.to_int()
  let out : Array[(Int32, Int32, Int32, Int32)] = []
  let steps = 24
  for r = min_r.to_int(); r <= max_r.to_int(); r = r + 1 {
    let acc = Array::make(h * w, 0)
    for y = 0; y < h; y = y + 1 {
      for x = 0; x < w; x = x + 1 {
        if edges.at(y, x) > 0.0 {
          for k = 0; k < steps; k = k + 1 {
            let th = 2.0 * @math.PI * k.to_double() / steps.to_double()
            let cx = x - (r.to_double() * @math.cos(th)).round().to_int()
            let cy = y - (r.to_double() * @math.sin(th)).round().to_int()
            if cx >= 0 && cx < w && cy >= 0 && cy < h {
              acc[cy * w + cx] = acc[cy * w + cx] + 1
            }
          }
        }
      }
    }
    for cy = 0; cy < h; cy = cy + 1 {
      for cx = 0; cx < w; cx = cx + 1 {
        let v = acc[cy * w + cx]
        if v >= threshold.to_int() {
          out.push((cx, cy, r, v))
        }
      }
    }
  }
  out
}

///|
/// Automatic-threshold Canny edge detector driven by the image intensity median.
pub fn auto_canny(
  src : @core.Mat,
  sigma~ : Double = 0.33,
) -> @core.Mat raise @core.Refused {
  let gray = if src.channels == 1 {
    src
  } else {
    @core.cvt_color(src, @core.Rgb, @core.Gray)
  }
  let vals = gray.to_doubles()
  if vals.is_empty() {
    return gray.clone()
  }
  vals.sort()
  let med = vals[vals.length() / 2]
  let low = if (1.0 - sigma) * med < 0.0 { 0.0 } else { (1.0 - sigma) * med }
  let high = if (1.0 + sigma) * med > 255.0 {
    255.0
  } else {
    (1.0 + sigma) * med
  }
  canny(gray, low, high)
}

///|
/// Probabilistic Hough line segment detector returning `(x1, y1, x2, y2)` segments.
pub fn hough_lines_p(
  edges : @core.Mat,
  rho_res~ : Double = 1.0,
  theta_res~ : Double = 0.017453292519943295,
  threshold~ : Int32 = 15,
  min_line_len~ : Double = 10.0,
  max_line_gap~ : Double = 3.0,
) -> Array[(Int32, Int32, Int32, Int32)] raise @core.Refused {
  let lines = hough_lines(edges, rho_res~, theta_res~, threshold~)
  let h = edges.rows.to_int()
  let w = edges.cols.to_int()
  let pts : Array[(Int32, Int32)] = []
  for y in 0..<h {
    for x in 0..<w {
      if edges.at(y, x) > 0.0 {
        pts.push((x, y))
      }
    }
  }
  let segs : Array[(Int32, Int32, Int32, Int32)] = []
  let tol = if rho_res > 1.0 { rho_res } else { 1.0 }
  for line in lines {
    let (rho, th, _votes) = line
    let ct = @math.cos(th)
    let st = @math.sin(th)
    let on_line : Array[(Double, Int32, Int32)] = []
    for p in pts {
      let (px, py) = p
      let d = (px.to_double() * ct + py.to_double() * st - rho).abs()
      if d <= tol {
        let proj = -px.to_double() * st + py.to_double() * ct
        on_line.push((proj, px, py))
      }
    }
    if on_line.length() < 2 {
      continue
    }
    on_line.sort_by(fn(a, b) { a.0.compare(b.0) })
    let mut start = on_line[0]
    let mut prev = on_line[0]
    for i in 1..<on_line.length() {
      let cur = on_line[i]
      if cur.0 - prev.0 > max_line_gap {
        let dx = (prev.1 - start.1).to_double()
        let dy = (prev.2 - start.2).to_double()
        if (dx * dx + dy * dy).sqrt() >= min_line_len {
          segs.push((start.1, start.2, prev.1, prev.2))
        }
        start = cur
      }
      prev = cur
    }
    let dx = (prev.1 - start.1).to_double()
    let dy = (prev.2 - start.2).to_double()
    if (dx * dx + dy * dy).sqrt() >= min_line_len {
      segs.push((start.1, start.2, prev.1, prev.2))
    }
  }
  segs
}
