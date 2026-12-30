// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Multi-modal atomic augmentation container (`Sample`), open `AugOp` trait,
// and replayable transform record (`Replay`) synchronizing image, mask,
// bounding boxes, and keypoints.

///|
/// Synchronized multi-modal vision sample for atomic data augmentation.
pub(all) struct Sample {
  image : @core.Mat
  mask : @core.Mat?
  boxes : Array[@core.DetBox]
  keypoints : Array[(Double, Double)]
}

///|
/// Constructs a `Sample` wrapping an image with optional mask, boxes, and keypoints.
pub fn Sample::new(
  image : @core.Mat,
  mask? : @core.Mat,
  boxes~ : Array[@core.DetBox] = [],
  keypoints~ : Array[(Double, Double)] = [],
) -> Sample {
  { image, mask, boxes, keypoints, }
}

///|
/// Deterministic record of applied augmentation choices for exact replay.
#derive(Debug)
pub(all) struct Replay {
  flip_h : Bool
  flip_v : Bool
  crop : (Int32, Int32, Int32, Int32)?
}

///|
/// Empty identity replay record.
pub fn Replay::identity() -> Replay {
  { flip_h: false, flip_v: false, crop: None, }
}

///|
/// Open contract for deterministic, replayable multi-modal augmentation ops
/// driven by stateless `@moonrand/key.Key`.
pub(open) trait AugOp {
  fn apply_sample(Self, Sample, @key.Key) -> (Sample, Replay) raise @core.Refused
}

///|
/// Serializes a `Replay` record to JSON for deterministic cross-run reproduction.
pub fn Replay::to_json(self : Replay) -> Json {
  let crop_json = match self.crop {
    Some((y, x, h, w)) =>
      Json::array([
        Json::number(y.to_double()),
        Json::number(x.to_double()),
        Json::number(h.to_double()),
        Json::number(w.to_double()),
      ])
    None => Json::null()
  }
  Json::object({
    "flip_h": Json::boolean(self.flip_h),
    "flip_v": Json::boolean(self.flip_v),
    "crop": crop_json,
  })
}
