// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Multi-modal atomic augmentation container (`Sample`) and replayable transform
// record (`Replay`) synchronizing image, mask, bounding boxes, and keypoints.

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
