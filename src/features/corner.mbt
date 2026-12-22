// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Corner detectors (`harris_corners`, `shi_tomasi_corners`, `fast_detect`) and
// iterative subpixel corner refinement (`corner_sub_pix`).

///|
/// Local keypoint descriptor anchor in image coordinates.
#derive(Eq, @debug.Debug)
pub(all) struct KeyPoint {
  x : Double
  y : Double
  size : Double
  angle : Double
  response : Double
  octave : Int32
}

///|
fn to_gray(src : @core.Mat) -> @core.Mat raise @core.Refused {
  if src.channels == 1 {
    src
  } else {
    @core.cvt_color(src, @core.Rgb, @core.Gray)
  }
}

///|
fn structure_tensor_corners(
  src : @core.Mat,
  use_harris : Bool,
  k : Double,
  quality_level : Double,
  max_corners : Int32,
) -> Array[KeyPoint] raise @core.Refused {
  let gray = to_gray(src)
  let gx = @imgproc.sobel(gray, 1, 0)
  let gy = @imgproc.sobel(gray, 0, 1)
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let resp = Array::make(h * w, 0.0)
  let mut max_r = 0.0
  for y = 1; y < h - 1; y = y + 1 {
    for x = 1; x < w - 1; x = x + 1 {
      let mut sxx = 0.0
      let mut syy = 0.0
      let mut sxy = 0.0
      for dy = -1; dy <= 1; dy = dy + 1 {
        for dx = -1; dx <= 1; dx = dx + 1 {
          let vx = gx.at(y + dy, x + dx)
          let vy = gy.at(y + dy, x + dx)
          sxx = sxx + vx * vx
          syy = syy + vy * vy
          sxy = sxy + vx * vy
        }
      }
      let r = if use_harris {
        let det = sxx * syy - sxy * sxy
        let tr = sxx + syy
        det - k * tr * tr
      } else {
        let tr = sxx + syy
        let disc = ((sxx - syy) * (sxx - syy) + 4.0 * sxy * sxy).sqrt()
        0.5 * (tr - disc)
      }
      resp[y * w + x] = r
      if r > max_r {
        max_r = r
      }
    }
  }
  let thr = max_r * quality_level
  let kps : Array[KeyPoint] = []
  for y = 1; y < h - 1; y = y + 1 {
    for x = 1; x < w - 1; x = x + 1 {
      let r = resp[y * w + x]
      if r > thr {
        let mut is_max = true
        for dy = -1; dy <= 1; dy = dy + 1 {
          for dx = -1; dx <= 1; dx = dx + 1 {
            if resp[(y + dy) * w + (x + dx)] > r {
              is_max = false
            }
          }
        }
        if is_max {
          kps.push({
            x: x.to_double(),
            y: y.to_double(),
            size: 3.0,
            angle: 0.0,
            response: r,
            octave: 0,
          })
        }
      }
    }
  }
  kps.sort_by((a, b) => b.response.compare(a.response))
  if kps.length() > max_corners.to_int() {
    kps[:max_corners.to_int()].to_owned()
  } else {
    kps
  }
}

///|
/// Detects Harris corner keypoints using the structure tensor determinant-trace response.
pub fn harris_corners(
  src : @core.Mat,
  k~ : Double = 0.04,
  thresh_ratio~ : Double = 0.01,
  max_corners~ : Int32 = 200,
) -> Array[KeyPoint] raise @core.Refused {
  structure_tensor_corners(src, true, k, thresh_ratio, max_corners)
}

///|
/// Detects Shi-Tomasi minimum-eigenvalue corner keypoints.
pub fn shi_tomasi_corners(
  src : @core.Mat,
  quality_level~ : Double = 0.01,
  max_corners~ : Int32 = 200,
) -> Array[KeyPoint] raise @core.Refused {
  structure_tensor_corners(src, false, 0.04, quality_level, max_corners)
}

///|
let fast_circle : Array[(Int32, Int32)] = [
  (0, -3),
  (1, -3),
  (2, -2),
  (3, -1),
  (3, 0),
  (3, 1),
  (2, 2),
  (1, 3),
  (0, 3),
  (-1, 3),
  (-2, 2),
  (-3, 1),
  (-3, 0),
  (-3, -1),
  (-2, -2),
  (-1, -3),
]

///|
/// Detects FAST-9 corners on a 16-pixel Bresenham circle.
pub fn fast_detect(
  src : @core.Mat,
  threshold~ : Double = 20.0,
  max_corners~ : Int32 = 200,
) -> Array[KeyPoint] raise @core.Refused {
  let gray = to_gray(src)
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let kps : Array[KeyPoint] = []
  for y = 3; y < h - 3; y = y + 1 {
    for x = 3; x < w - 3; x = x + 1 {
      let c = gray.at(y, x)
      let mut bright_run = 0
      let mut dark_run = 0
      let mut max_run = 0
      let mut score = 0.0
      for i = 0; i < 32; i = i + 1 {
        let (dx, dy) = fast_circle[i % 16]
        let p = gray.at(y + dy, x + dx)
        if p > c + threshold {
          bright_run = bright_run + 1
          dark_run = 0
          score = score + (p - c - threshold)
        } else if p < c - threshold {
          dark_run = dark_run + 1
          bright_run = 0
          score = score + (c - threshold - p)
        } else {
          bright_run = 0
          dark_run = 0
        }
        if bright_run > max_run {
          max_run = bright_run
        }
        if dark_run > max_run {
          max_run = dark_run
        }
      }
      if max_run >= 9 {
        kps.push({
          x: x.to_double(),
          y: y.to_double(),
          size: 7.0,
          angle: 0.0,
          response: score,
          octave: 0,
        })
      }
    }
  }
  kps.sort_by((a, b) => b.response.compare(a.response))
  if kps.length() > max_corners.to_int() {
    kps[:max_corners.to_int()].to_owned()
  } else {
    kps
  }
}

///|
/// Refines corner coordinates to subpixel accuracy using iterative
/// gradient-orthogonality least squares inside a `(2*win+1)` patch.
pub fn corner_sub_pix(
  src : @core.Mat,
  pts : ArrayView[KeyPoint],
  win~ : Int32 = 3,
  max_iters~ : Int32 = 10,
  eps~ : Double = 1.0e-3,
) -> Array[KeyPoint] raise @core.Refused {
  let gray = to_gray(src)
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let r = if win > 0 { win.to_int() } else { 2 }
  let out : Array[KeyPoint] = []
  for kp in pts {
    let mut cx = kp.x
    let mut cy = kp.y
    for _ in 0..<max_iters.to_int() {
      let ix = cx.round().to_int()
      let iy = cy.round().to_int()
      if ix - r < 1 || ix + r >= w - 1 || iy - r < 1 || iy + r >= h - 1 {
        break
      }
      let mut a = 0.0
      let mut b = 0.0
      let mut c = 0.0
      let mut bb1 = 0.0
      let mut bb2 = 0.0
      for dy = -r; dy <= r; dy = dy + 1 {
        for dx = -r; dx <= r; dx = dx + 1 {
          let py = iy + dy
          let px = ix + dx
          let gx = gray.at(py, px + 1) - gray.at(py, px - 1)
          let gy = gray.at(py + 1, px) - gray.at(py - 1, px)
          let gxx = gx * gx
          let gxy = gx * gy
          let gyy = gy * gy
          a = a + gxx
          b = b + gxy
          c = c + gyy
          bb1 = bb1 + gxx * px.to_double() + gxy * py.to_double()
          bb2 = bb2 + gxy * px.to_double() + gyy * py.to_double()
        }
      }
      let det = a * c - b * b
      if det.abs() < 1.0e-9 {
        break
      }
      let nx = (c * bb1 - b * bb2) / det
      let ny = (a * bb2 - b * bb1) / det
      if (nx - cx).abs() > 2.0 || (ny - cy).abs() > 2.0 {
        break
      }
      let delta = ((nx - cx) * (nx - cx) + (ny - cy) * (ny - cy)).sqrt()
      cx = nx
      cy = ny
      if delta < eps {
        break
      }
    }
    out.push({
      x: cx,
      y: cy,
      size: kp.size,
      angle: kp.angle,
      response: kp.response,
      octave: kp.octave,
    })
  }
  out
}
