// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Binary local descriptors (`orb_detect_and_compute`, `brief_descriptor`).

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
/// Detects FAST keypoints with intensity-centroid orientation and 256-bit rBRIEF descriptors.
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
/// Unified batch container for binary or float local descriptors.
#derive(@debug.Debug)
pub(all) enum DescBatch {
  Binary(bits~ : Int32, data~ : Array[Array[Byte]])
  Float(dim~ : Int32, data~ : Array[Array[Double]])
}

///|
/// Open keypoint detector contract (`P01` strategy bridge).
pub(open) trait KeypointDetector {
  fn detect(Self, @core.Mat) -> Array[KeyPoint] raise @core.Refused
}

///|
/// Open descriptor extractor contract (`P01` strategy bridge).
pub(open) trait DescriptorExtractor {
  fn compute(Self, @core.Mat, ArrayView[KeyPoint]) -> DescBatch raise @core.Refused
}

///|
/// Computes upright 256-bit BRIEF binary descriptors at supplied keypoints.
pub fn brief_compute(
  src : @core.Mat,
  kps : ArrayView[KeyPoint],
) -> (Array[KeyPoint], Array[Array[Byte]]) raise @core.Refused {
  let gray = to_gray(src)
  let blurred = @imgproc.gaussian_blur(gray, ksize=3)
  let h = blurred.rows.to_int()
  let w = blurred.cols.to_int()
  let out_kps : Array[KeyPoint] = []
  let out_descs : Array[Array[Byte]] = []
  for kp in kps {
    let cx = kp.x.to_int()
    let cy = kp.y.to_int()
    if cx < 8 || cx >= w - 8 || cy < 8 || cy >= h - 8 {
      continue
    }
    let desc = Array::make(32, b'\x00')
    for bit = 0; bit < 256; bit = bit + 1 {
      let ox1 = (bit * 7 + 3) % 13 - 6
      let oy1 = (bit * 11 + 5) % 13 - 6
      let ox2 = (bit * 13 + 7) % 13 - 6
      let oy2 = (bit * 17 + 1) % 13 - 6
      let p1 = blurred.at(clamp_coord(cy + oy1, h), clamp_coord(cx + ox1, w))
      let p2 = blurred.at(clamp_coord(cy + oy2, h), clamp_coord(cx + ox2, w))
      if p1 < p2 {
        let byte_i = bit / 8
        let mask = 1 << (bit % 8)
        desc[byte_i] = (desc[byte_i].to_int() | mask).to_byte()
      }
    }
    out_kps.push(kp)
    out_descs.push(desc)
  }
  (out_kps, out_descs)
}

///|
/// Detects FAST keypoints and computes 256-bit BRISK-style concentric-ring
/// binary descriptors oriented by the dominant radial gradient pair.
pub fn brisk_detect_and_compute(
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
  let radii = [0.0, 2.9, 4.9, 7.4]
  let counts = [1, 10, 14, 15]
  let pattern_x : Array[Double] = []
  let pattern_y : Array[Double] = []
  for ring in 0..<radii.length() {
    let r = radii[ring]
    let n = counts[ring]
    for k in 0..<n {
      let ang = 2.0 * @math.PI * k.to_double() / n.to_double()
      pattern_x.push(r * @math.cos(ang))
      pattern_y.push(r * @math.sin(ang))
    }
  }
  let np = pattern_x.length()
  let kps : Array[KeyPoint] = []
  let descs : Array[Array[Byte]] = []
  for kp in raw_kps {
    let cx = kp.x.to_int()
    let cy = kp.y.to_int()
    if cx < 9 || cx >= w - 9 || cy < 9 || cy >= h - 9 {
      continue
    }
    let mut gx = 0.0
    let mut gy = 0.0
    for i in 1..<np {
      let x1 = clamp_coord((kp.x + pattern_x[i]).round().to_int(), w)
      let y1 = clamp_coord((kp.y + pattern_y[i]).round().to_int(), h)
      let v = blurred.at(y1, x1)
      let r2 = pattern_x[i] * pattern_x[i] + pattern_y[i] * pattern_y[i]
      if r2 > 1.0e-6 {
        gx = gx + v * pattern_x[i] / r2
        gy = gy + v * pattern_y[i] / r2
      }
    }
    let theta = @math.atan2(gy, gx)
    let cos_t = @math.cos(theta)
    let sin_t = @math.sin(theta)
    let samples = Array::make(np, 0.0)
    for i in 0..<np {
      let rx = pattern_x[i] * cos_t - pattern_y[i] * sin_t
      let ry = pattern_x[i] * sin_t + pattern_y[i] * cos_t
      let sx = clamp_coord((kp.x + rx).round().to_int(), w)
      let sy = clamp_coord((kp.y + ry).round().to_int(), h)
      samples[i] = blurred.at(sy, sx)
    }
    let desc = Array::make(32, b'\x00')
    for bit in 0..<256 {
      let i1 = (bit * 7 + 1) % np
      let i2 = (bit * 13 + 5) % np
      if samples[i1] < samples[i2] {
        let byte_i = bit / 8
        let mask = 1 << (bit % 8)
        desc[byte_i] = (desc[byte_i].to_int() | mask).to_byte()
      }
    }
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
    descs.push(desc)
  }
  (kps, descs)
}
