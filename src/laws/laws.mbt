///|
/// Formally proved pixel bounds, clamping and homography invariants.
pub fn clamp_u8_val(
  v : Int32,
) -> Int32 where {
  proof_ensure: r => 0 <= r && r <= 255,
} {
  if v < 0 {
    0
  } else if v > 255 {
    255
  } else {
    v
  }
}

///|
pub fn clamp_coord(
  idx : Int32,
  limit : Int32,
) -> Int32 where {
  proof_require: limit > 0,
  proof_ensure: r => 0 <= r && r < limit,
} {
  if idx < 0 {
    0
  } else if idx >= limit {
    limit - 1
  } else {
    idx
  }
}

///|
pub fn reflect_coord(
  idx : Int32,
  limit : Int32,
) -> Int32 where {
  proof_require: limit >= 2,
  proof_ensure: r => 0 <= r && r < limit,
} {
  if idx < 0 {
    let pos = -idx
    if pos < limit {
      pos
    } else {
      limit - 1
    }
  } else if idx >= limit {
    let r = 2 * limit - 2 - idx
    if r >= 0 {
      r
    } else {
      0
    }
  } else {
    idx
  }
}

///|
pub fn linear_index(
  y : Int32,
  x : Int32,
  c : Int32,
  w : Int32,
  ch : Int32,
) -> Int32 where {
  proof_require: 0 <= y &&
  0 <= x &&
  x < w &&
  0 <= c &&
  c < ch &&
  w > 0 &&
  ch > 0,
  proof_ensure: r => r >= 0,
} {
  (y * w + x) * ch + c
}

///|
pub fn iou_nonneg(
  inter_area : Int32,
  union_area : Int32,
) -> Int32 where {
  proof_require: inter_area >= 0 && union_area > 0,
  proof_ensure: r => r >= 0,
} {
  inter_area / union_area
}
