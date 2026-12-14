///|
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
#derive(Eq, @debug.Debug)
pub(all) struct DMatch {
  query_idx : Int32
  train_idx : Int32
  distance : Double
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
pub fn harris_corners(
  src : @core.Mat,
  k~ : Double = 0.04,
  thresh_ratio~ : Double = 0.01,
  max_corners~ : Int32 = 200,
) -> Array[KeyPoint] raise @core.Refused {
  structure_tensor_corners(src, true, k, thresh_ratio, max_corners)
}

///|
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
fn clamp_coord(v : Int32, lim : Int32) -> Int32 {
  if v < 0 {
    0
  } else if v >= lim {
    lim - 1
  } else {
    v
  }
}

///|
/// Detect FAST keypoints with intensity-centroid orientation and 256-bit rBRIEF descriptors.
pub fn orb_detect_and_compute(
  src : @core.Mat,
  max_features~ : Int32 = 200,
  fast_thresh~ : Double = 20.0,
) -> (Array[KeyPoint], Array[Array[Byte]]) raise @core.Refused {
  let gray = to_gray(src)
  let blurred = @imgproc.gaussian_blur(gray, ksize=3)
  let raw_kps = fast_detect(
    blurred,
    threshold=fast_thresh,
    max_corners=max_features,
  )
  let h = blurred.rows.to_int()
  let w = blurred.cols.to_int()
  let kps : Array[KeyPoint] = []
  let descs : Array[Array[Byte]] = []
  for kp in raw_kps {
    let cx = kp.x.to_int()
    let cy = kp.y.to_int()
    if cx < 8 || cx >= w - 8 || cy < 8 || cy >= h - 8 {
      continue
    }
    let mut m10 = 0.0
    let mut m01 = 0.0
    for dy = -5; dy <= 5; dy = dy + 1 {
      for dx = -5; dx <= 5; dx = dx + 1 {
        let v = blurred.at(cy + dy, cx + dx)
        m10 = m10 + dx.to_double() * v
        m01 = m01 + dy.to_double() * v
      }
    }
    let theta = @math.atan2(m01, m10)
    let cos_t = @math.cos(theta)
    let sin_t = @math.sin(theta)
    let deg = theta * 180.0 / @math.PI
    kps.push({
      x: kp.x,
      y: kp.y,
      size: 16.0,
      angle: if deg < 0.0 {
        deg + 360.0
      } else {
        deg
      },
      response: kp.response,
      octave: 0,
    })
    let desc = Array::make(32, b'\x00')
    for bit = 0; bit < 256; bit = bit + 1 {
      let ox1 = (bit * 7 + 3) % 13 - 6
      let oy1 = (bit * 11 + 5) % 13 - 6
      let ox2 = (bit * 13 + 7) % 13 - 6
      let oy2 = (bit * 17 + 1) % 13 - 6
      let rx1 = (ox1.to_double() * cos_t - oy1.to_double() * sin_t)
        .round()
        .to_int()
      let ry1 = (ox1.to_double() * sin_t + oy1.to_double() * cos_t)
        .round()
        .to_int()
      let rx2 = (ox2.to_double() * cos_t - oy2.to_double() * sin_t)
        .round()
        .to_int()
      let ry2 = (ox2.to_double() * sin_t + oy2.to_double() * cos_t)
        .round()
        .to_int()
      let p1 = blurred.at(clamp_coord(cy + ry1, h), clamp_coord(cx + rx1, w))
      let p2 = blurred.at(clamp_coord(cy + ry2, h), clamp_coord(cx + rx2, w))
      if p1 < p2 {
        let byte_i = bit / 8
        let mask = 1 << (bit % 8)
        desc[byte_i] = (desc[byte_i].to_int() | mask).to_byte()
      }
    }
    descs.push(desc)
  }
  (kps, descs)
}

///|
/// Detect Shi-Tomasi keypoints and compute 128-D SIFT gradient-orientation histograms.
pub fn sift_detect_and_compute(
  src : @core.Mat,
  max_features~ : Int32 = 200,
) -> (Array[KeyPoint], Array[Array[Double]]) raise @core.Refused {
  let gray = to_gray(src)
  let gx = @imgproc.sobel(gray, 1, 0)
  let gy = @imgproc.sobel(gray, 0, 1)
  let raw_kps = shi_tomasi_corners(gray, max_corners=max_features)
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let kps : Array[KeyPoint] = []
  let descs : Array[Array[Double]] = []
  for kp in raw_kps {
    let cx = kp.x.to_int()
    let cy = kp.y.to_int()
    if cx < 8 || cx >= w - 8 || cy < 8 || cy >= h - 8 {
      continue
    }
    let vec128 = Array::make(128, 0.0)
    for py = -8; py < 8; py = py + 1 {
      let cell_y = (py + 8) / 4
      for px = -8; px < 8; px = px + 1 {
        let cell_x = (px + 8) / 4
        let vx = gx.at(cy + py, cx + px)
        let vy = gy.at(cy + py, cx + px)
        let mag = (vx * vx + vy * vy).sqrt()
        let mut ang = @math.atan2(vy, vx)
        if ang < 0.0 {
          ang = ang + 2.0 * @math.PI
        }
        let bin = (ang * 8.0 / (2.0 * @math.PI)).to_int() % 8
        let idx = (cell_y * 4 + cell_x) * 8 + bin
        vec128[idx] = vec128[idx] + mag
      }
    }
    let mut norm2 = 0.0
    for v in vec128 {
      norm2 = norm2 + v * v
    }
    let norm = norm2.sqrt()
    if norm > 1.0e-12 {
      for i = 0; i < 128; i = i + 1 {
        vec128[i] = vec128[i] / norm
      }
    }
    kps.push(kp)
    descs.push(vec128)
  }
  (kps, descs)
}

///|
fn popcount_byte(b : Byte) -> Int32 {
  let mut x = b.to_int()
  let mut c = 0
  while x > 0 {
    c = c + (x & 1)
    x = x >> 1
  }
  c
}

///|
pub fn bf_match_hamming(
  desc1 : Array[Array[Byte]],
  desc2 : Array[Array[Byte]],
  ratio~ : Double = 0.75,
) -> Array[DMatch] {
  let out : Array[DMatch] = []
  if desc2.length() == 0 {
    return out
  }
  for i = 0; i < desc1.length(); i = i + 1 {
    let d1 = desc1[i]
    let mut best_idx = 0
    let mut best_dist = 1.0e18
    let mut second_dist = 1.0e18
    for j = 0; j < desc2.length(); j = j + 1 {
      let d2 = desc2[j]
      let mut h = 0
      let n = if d1.length() < d2.length() { d1.length() } else { d2.length() }
      for k = 0; k < n; k = k + 1 {
        h = h + popcount_byte((d1[k].to_int() ^ d2[k].to_int()).to_byte())
      }
      let dist = h.to_double()
      if dist < best_dist {
        second_dist = best_dist
        best_dist = dist
        best_idx = j
      } else if dist < second_dist {
        second_dist = dist
      }
    }
    if desc2.length() == 1 || best_dist <= ratio * second_dist {
      out.push({ query_idx: i, train_idx: best_idx, distance: best_dist, })
    }
  }
  out.sort_by((a, b) => a.distance.compare(b.distance))
  out
}

///|
pub fn bf_match_l2(
  desc1 : Array[Array[Double]],
  desc2 : Array[Array[Double]],
  ratio~ : Double = 0.75,
) -> Array[DMatch] {
  let out : Array[DMatch] = []
  if desc2.length() == 0 {
    return out
  }
  for i = 0; i < desc1.length(); i = i + 1 {
    let d1 = desc1[i]
    let mut best_idx = 0
    let mut best_dist = 1.0e18
    let mut second_dist = 1.0e18
    for j = 0; j < desc2.length(); j = j + 1 {
      let d2 = desc2[j]
      let mut s = 0.0
      let n = if d1.length() < d2.length() { d1.length() } else { d2.length() }
      for k = 0; k < n; k = k + 1 {
        let diff = d1[k] - d2[k]
        s = s + diff * diff
      }
      let dist = s.sqrt()
      if dist < best_dist {
        second_dist = best_dist
        best_dist = dist
        best_idx = j
      } else if dist < second_dist {
        second_dist = dist
      }
    }
    if desc2.length() == 1 || best_dist <= ratio * second_dist {
      out.push({ query_idx: i, train_idx: best_idx, distance: best_dist, })
    }
  }
  out.sort_by((a, b) => a.distance.compare(b.distance))
  out
}

///|
/// Match float descriptors using `@moonvec/index.KdTree`.
pub fn flann_match(
  desc1 : Array[Array[Double]],
  desc2 : Array[Array[Double]],
  ratio~ : Double = 0.75,
) -> Array[DMatch] {
  let out : Array[DMatch] = []
  if desc2.length() == 0 {
    return out
  }
  let tree = @vec_index.KdTree::build(desc2, metric=@vec_index.L2)
  let k : Int32 = if desc2.length() >= 2 { 2 } else { 1 }
  for i = 0; i < desc1.length(); i = i + 1 {
    let nbrs = tree.search(desc1[i][:], k)
    if nbrs.length() == 1 {
      out.push({
        query_idx: i,
        train_idx: nbrs[0].0,
        distance: nbrs[0].1.sqrt(),
      })
    } else if nbrs.length() >= 2 {
      let d0 = nbrs[0].1.sqrt()
      let d1 = nbrs[1].1.sqrt()
      if d0 <= ratio * d1 {
        out.push({ query_idx: i, train_idx: nbrs[0].0, distance: d0, })
      }
    }
  }
  out.sort_by((a, b) => a.distance.compare(b.distance))
  out
}
