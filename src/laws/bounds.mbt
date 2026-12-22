// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Formally proved pixel bounds, clamping and all six border coordinate mappings.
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
/// Clamp coordinate into `[0, limit - 1]` (Replicate border mode).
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
/// Reflect coordinate without repeating edge pixel (`Reflect101` border mode).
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
/// Symmetric reflect coordinate repeating edge pixel (`Reflect` border mode).
pub fn reflect_edge_coord(
  idx : Int32,
  limit : Int32,
) -> Int32 where {
  proof_require: limit >= 1 &&
  limit < 1000000 &&
  idx > -1000000 &&
  idx < 1000000,
  proof_ensure: r => 0 <= r && r < limit,
} {
  if idx < 0 {
    let pos = -idx - 1
    if pos < limit {
      pos
    } else {
      limit - 1
    }
  } else if idx >= limit {
    let r = 2 * limit - 1 - idx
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
/// Periodic wrap coordinate mapping (`Wrap` border mode).
pub fn wrap_coord(
  idx : Int32,
  limit : Int32,
) -> Int32 where {
  proof_require: limit > 0 && limit < 1000000 && idx > -1000000 && idx < 1000000,
  proof_ensure: r => 0 <= r && r < limit,
} {
  let m = idx % limit
  if m < 0 {
    m + limit
  } else {
    m
  }
}

///|
/// Row-major linear pixel index is strictly non-negative for valid coordinates.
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
/// Nested ROI offset plus extent never exceeds parent extent.
pub fn roi_offset_safe(
  parent_off : Int32,
  y : Int32,
  h : Int32,
  parent_len : Int32,
) -> Bool where {
  proof_require: parent_off >= 0 && y >= 0 && h > 0 && y + h <= parent_len,
  proof_ensure: r => r,
} {
  parent_off + y >= parent_off && y + h <= parent_len
}

///|
/// Two-level nested ROI extent stays inside the root buffer length.
pub fn roi_nested_safe(
  root_len : Int32,
  y1 : Int32,
  h1 : Int32,
  y2 : Int32,
  h2 : Int32,
) -> Bool where {
  proof_require: root_len > 0 &&
  root_len < 1000000 &&
  y1 >= 0 &&
  h1 > 0 &&
  y1 + h1 <= root_len &&
  y2 >= 0 &&
  h2 > 0 &&
  y2 + h2 <= h1,
  proof_ensure: r => r,
} {
  y1 + y2 >= 0 && y1 + y2 + h2 <= root_len
}
