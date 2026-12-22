// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Feather alpha blending across horizontal panorama seams.

///|
/// Horizontally blends two equal-height `Mat` frames across an overlap band of
/// width `overlap` pixels using smooth linear feather weights.
pub fn feather_blend_x(
  left : @core.Mat,
  right : @core.Mat,
  overlap : Int32,
) -> @core.Mat raise @core.Refused {
  if left.rows != right.rows || left.channels != right.channels {
    raise @core.Shape("feather_blend_x requires matching height and channels")
  }
  let ov = if overlap < 0 {
    0
  } else if overlap > left.cols {
    left.cols
  } else if overlap > right.cols {
    right.cols
  } else {
    overlap
  }
  let out_w = left.cols + right.cols - ov
  let out = @core.Mat::zeros(
    left.rows,
    out_w,
    channels=left.channels,
    depth=left.depth,
  )
  let ch = left.channels.to_int()
  let lw = left.cols.to_int()
  let rw = right.cols.to_int()
  let ovi = ov.to_int()
  for y in 0..<left.rows.to_int() {
    for x in 0..<(lw - ovi) {
      for c in 0..<ch {
        out.set(y, x, left.at(y, x, c~), c~)
      }
    }
    for k in 0..<ovi {
      let alpha = (k.to_double() + 0.5) / ovi.to_double()
      let ox = lw - ovi + k
      for c in 0..<ch {
        let v = left.at(y, ox, c~) * (1.0 - alpha) + right.at(y, k, c~) * alpha
        out.set(y, ox, v, c~)
      }
    }
    for x in ovi..<rw {
      let ox = lw - ovi + x
      for c in 0..<ch {
        out.set(y, ox, right.at(y, x, c~), c~)
      }
    }
  }
  out
}
