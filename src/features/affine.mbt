// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Affine-invariant ASIFT tilt-simulation wrapper over any local detector/descriptor.

///|
/// Generates a horizontally tilted/foreshortened view for affine simulation.
pub fn simulate_tilt(
  src : @core.Mat,
  tilt : Double,
) -> @core.Mat raise @core.Refused {
  let t = if tilt > 1.0 { tilt } else { 1.0 }
  let new_h = (src.rows.to_double() / t).round().to_int()
  let h = if new_h > 4 { new_h } else { 4 }
  @imgproc.resize(src, h, src.cols, interp=@imgproc.Bilinear)
}

///|
/// Extracts multi-tilt affine-invariant ORB features by sampling vertical
/// foreshortening factors and mapping keypoint coordinates back to the source frame.
pub fn asift_orb(
  src : @core.Mat,
  tilts~ : ArrayView[Double] = [1.0, 1.4142135623730951, 2.0],
  max_per_tilt~ : Int32 = 120,
) -> (Array[KeyPoint], Array[Array[Byte]]) raise @core.Refused {
  let all_kps : Array[KeyPoint] = []
  let all_descs : Array[Array[Byte]] = []
  for t in tilts {
    let view = if t <= 1.01 { src } else { simulate_tilt(src, t) }
    let scale_y = src.rows.to_double() / view.rows.to_double()
    let (kps, descs) = orb_detect_and_compute(view, max_features=max_per_tilt)
    for i in 0..<kps.length() {
      let kp = kps[i]
      all_kps.push({
        x: kp.x,
        y: kp.y * scale_y,
        size: kp.size * scale_y,
        angle: kp.angle,
        response: kp.response,
        octave: kp.octave,
      })
      all_descs.push(descs[i])
    }
  }
  (all_kps, all_descs)
}

///|
/// Generic ASIFT-style affine-tilt decorator wrapping any `KeypointDetector`
/// and `DescriptorExtractor` pair.
pub struct AffineFeat[D, E] {
  detector : D
  extractor : E
  tilts : Array[Double]
}

///|
/// Wraps a detector and descriptor extractor for multi-tilt affine invariance.
pub fn[D, E] AffineFeat::wrap(
  detector : D,
  extractor : E,
  tilts~ : ArrayView[Double] = [1.0, 1.4142135623730951, 2.0],
) -> AffineFeat[D, E] {
  let ts : Array[Double] = []
  for t in tilts {
    ts.push(t)
  }
  { detector, extractor, tilts: ts, }
}

///|
/// Detects keypoints and extracts descriptors across all configured tilt views,
/// merging results into a single `DescBatch` aligned to the source frame.
pub fn[D : KeypointDetector, E : DescriptorExtractor] AffineFeat::detect_and_compute(
  self : AffineFeat[D, E],
  src : @core.Mat,
) -> (Array[KeyPoint], DescBatch) raise @core.Refused {
  let all_kps : Array[KeyPoint] = []
  let bin_data : Array[Array[Byte]] = []
  let flt_data : Array[Array[Double]] = []
  let mut bits : Int32 = 0
  let mut dim : Int32 = 0
  let mut is_binary = true
  let mut first = true
  for t in self.tilts {
    let view = if t <= 1.01 { src } else { simulate_tilt(src, t) }
    let scale_y = src.rows.to_double() / view.rows.to_double()
    let kps = self.detector.detect(view)
    let batch = self.extractor.compute(view, kps[:])
    for kp in kps {
      all_kps.push({
        x: kp.x,
        y: kp.y * scale_y,
        size: kp.size * scale_y,
        angle: kp.angle,
        response: kp.response,
        octave: kp.octave,
      })
    }
    match batch {
      Binary(bits=b, data=d) => {
        if first {
          is_binary = true
          bits = b
          first = false
        }
        for row in d {
          bin_data.push(row)
        }
      }
      Float(dim=k, data=d) => {
        if first {
          is_binary = false
          dim = k
          first = false
        }
        for row in d {
          flt_data.push(row)
        }
      }
    }
  }
  let out_batch = if is_binary {
    Binary(bits~, data=bin_data)
  } else {
    Float(dim~, data=flt_data)
  }
  (all_kps, out_batch)
}
