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
