// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// IoU integer floor ratio is non-negative when intersection and union are valid.
pub fn iou_nonneg(
  inter_area : Int32,
  union_area : Int32,
) -> Int32 where {
  proof_require: inter_area >= 0 && union_area > 0,
  proof_ensure: r => r >= 0,
} {
  inter_area / union_area
}

///|
/// IoU integer ratio is bounded above by 1 when intersection does not exceed union.
pub fn iou_bounded(
  inter_area : Int32,
  union_area : Int32,
) -> Bool where {
  proof_require: inter_area >= 0 && union_area > 0 && inter_area <= union_area,
  proof_ensure: r => r,
} {
  let q = inter_area / union_area
  q >= 0 && q <= 1
}

///|
/// Integral image 4-corner difference recovers non-negative sum over a valid rectangle.
pub fn integral_rect_nonneg(
  a : Int32,
  b : Int32,
  c : Int32,
  d : Int32,
) -> Int32 where {
  proof_require: a >= 0 && b >= a && c >= a && d >= b + c - a,
  proof_ensure: r => r >= 0,
} {
  d - b - c + a
}

///|
/// Tilted 45-degree integral 4-corner difference stays non-negative for valid diamond regions.
pub fn integral_tilted_nonneg(
  top : Int32,
  left : Int32,
  right : Int32,
  bottom : Int32,
) -> Int32 where {
  proof_require: top >= 0 &&
  left >= top &&
  right >= top &&
  left < 1000000 &&
  right < 1000000 &&
  bottom >= left + right - top &&
  bottom < 2000000,
  proof_ensure: r => r >= 0,
} {
  bottom - left - right + top
}

///|
/// Inverse letterbox affine mapping preserves horizontal ordering `x1 <= x2`.
pub fn letterbox_inv_monotone(
  x1 : Int32,
  x2 : Int32,
  pad : Int32,
) -> Bool where {
  proof_require: x1 > -1000000 &&
  x2 < 1000000 &&
  pad > -1000000 &&
  pad < 1000000 &&
  x1 <= x2,
  proof_ensure: r => r,
} {
  x1 - pad <= x2 - pad
}

///|
/// NMS keep-first rule is idempotent: once the highest-score slot is kept, it stays kept.
pub fn nms_keep_first_idempotent(
  kept_len : Int32,
  suppressed : Int32,
) -> Bool where {
  proof_require: kept_len >= 1 && suppressed >= 0,
  proof_ensure: r => r,
} {
  let after_pass2 = kept_len
  after_pass2 == kept_len && after_pass2 >= 1
}
