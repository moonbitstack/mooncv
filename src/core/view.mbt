// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Strided zero-copy ROI views, border padding, channel split/merge, flips,
// concatenation, 90-degree rotations, and spatial transpose.

///|
/// Returns a zero-copy strided region-of-interest view inside `self`.
pub fn Mat::roi(
  self : Mat,
  y : Int32,
  x : Int32,
  h : Int32,
  w : Int32,
) -> Mat raise Refused {
  if y < 0 ||
    x < 0 ||
    h <= 0 ||
    w <= 0 ||
    y + h > self.rows ||
    x + w > self.cols {
    raise Bounds("ROI (\{y}, \{x}, \{h}, \{w}) out of bounds")
  }
  {
    array: self.array,
    rows: h,
    cols: w,
    channels: self.channels,
    depth: self.depth,
    offset: self.offset + y * self.row_stride + x * self.channels,
    row_stride: self.row_stride,
  }
}

///|
/// Pads `src` on all four sides using any `BorderKind`.
pub fn copy_border(
  src : Mat,
  top : Int32,
  bottom : Int32,
  left : Int32,
  right : Int32,
  kind~ : BorderKind = Reflect101,
  value~ : Double = 0.0,
) -> Mat raise Refused {
  if top < 0 || bottom < 0 || left < 0 || right < 0 {
    raise Shape("copy_border requires non-negative padding widths")
  }
  let oh = src.rows + top + bottom
  let ow = src.cols + left + right
  let out = Mat::zeros(oh, ow, channels=src.channels, depth=src.depth)
  let ch = src.channels.to_int()
  for y in 0..<oh.to_int() {
    let sy = border_index(y - top.to_int(), src.rows, kind)
    for x in 0..<ow.to_int() {
      let sx = border_index(x - left.to_int(), src.cols, kind)
      for c in 0..<ch {
        let v = if sy < 0 || sx < 0 { value } else { src.at(sy, sx, c~) }
        out.set(y, x, v, c~)
      }
    }
  }
  out
}

///|
/// Splits a multi-channel `Mat` into single-channel planes.
pub fn split(src : Mat) -> Array[Mat] raise Refused {
  let planes : Array[Mat] = []
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  for c in 0..<src.channels.to_int() {
    let p = Mat::zeros(h, w, channels=1, depth=src.depth)
    for y in 0..<h {
      for x in 0..<w {
        p.set(y, x, src.at(y, x, c~), c=0)
      }
    }
    planes.push(p)
  }
  planes
}

///|
/// Merges single-channel equal-size planes into a multi-channel `Mat`.
pub fn merge(planes : ArrayView[Mat]) -> Mat raise Refused {
  if planes.is_empty() {
    raise Shape("merge requires at least one channel plane")
  }
  let h = planes[0].rows
  let w = planes[0].cols
  let ch = planes.length()
  let out = Mat::zeros(h, w, channels=ch, depth=planes[0].depth)
  for c in 0..<ch {
    if planes[c].rows != h || planes[c].cols != w {
      raise Shape("merge requires equal-size channel planes")
    }
    for y in 0..<h.to_int() {
      for x in 0..<w.to_int() {
        out.set(y, x, planes[c].at(y, x, c=0), c~)
      }
    }
  }
  out
}

///|
/// Flips `src` horizontally (`horiz = true`) and/or vertically (`vert = true`).
pub fn flip(
  src : Mat,
  horiz~ : Bool = true,
  vert~ : Bool = false,
) -> Mat raise Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = Mat::zeros(h, w, channels=ch, depth=src.depth)
  for y in 0..<h {
    let sy = if vert { h - 1 - y } else { y }
    for x in 0..<w {
      let sx = if horiz { w - 1 - x } else { x }
      for c in 0..<ch {
        out.set(y, x, src.at(sy, sx, c~), c~)
      }
    }
  }
  out
}

///|
/// Transposes image spatial axes `[h, w, c] -> [w, h, c]`.
pub fn transpose(src : Mat) -> Mat raise Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = Mat::zeros(w, h, channels=ch, depth=src.depth)
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        out.set(x, y, src.at(y, x, c~), c~)
      }
    }
  }
  out
}

///|
/// Concatenates equal-height, equal-channel images horizontally.
pub fn hconcat(mats : ArrayView[Mat]) -> Mat raise Refused {
  if mats.is_empty() {
    raise Shape("hconcat requires at least one Mat")
  }
  let h = mats[0].rows
  let ch = mats[0].channels
  let mut total_w = 0
  for m in mats {
    if m.rows != h || m.channels != ch {
      raise Shape("hconcat requires matching height and channel count")
    }
    total_w = total_w + m.cols.to_int()
  }
  let out = Mat::zeros(h, total_w, channels=ch, depth=mats[0].depth)
  let mut x_off = 0
  for m in mats {
    for y in 0..<h.to_int() {
      for x in 0..<m.cols.to_int() {
        for c in 0..<ch.to_int() {
          out.set(y, x_off + x, m.at(y, x, c~), c~)
        }
      }
    }
    x_off = x_off + m.cols.to_int()
  }
  out
}

///|
/// Concatenates equal-width, equal-channel images vertically.
pub fn vconcat(mats : ArrayView[Mat]) -> Mat raise Refused {
  if mats.is_empty() {
    raise Shape("vconcat requires at least one Mat")
  }
  let w = mats[0].cols
  let ch = mats[0].channels
  let mut total_h = 0
  for m in mats {
    if m.cols != w || m.channels != ch {
      raise Shape("vconcat requires matching width and channel count")
    }
    total_h = total_h + m.rows.to_int()
  }
  let out = Mat::zeros(total_h, w, channels=ch, depth=mats[0].depth)
  let mut y_off = 0
  for m in mats {
    for y in 0..<m.rows.to_int() {
      for x in 0..<w.to_int() {
        for c in 0..<ch.to_int() {
          out.set(y_off + y, x, m.at(y, x, c~), c~)
        }
      }
    }
    y_off = y_off + m.rows.to_int()
  }
  out
}

///|
/// Rotates `src` clockwise by `90 * (k mod 4)` degrees without resampling.
pub fn rotate_90(src : Mat, k~ : Int32 = 1) -> Mat raise Refused {
  let turns = (k.to_int() % 4 + 4) % 4
  match turns {
    0 => src.clone()
    1 => {
      let h = src.rows.to_int()
      let w = src.cols.to_int()
      let ch = src.channels.to_int()
      let out = Mat::zeros(w, h, channels=ch, depth=src.depth)
      for y in 0..<h {
        for x in 0..<w {
          for c in 0..<ch {
            out.set(x, h - 1 - y, src.at(y, x, c~), c~)
          }
        }
      }
      out
    }
    2 => flip(src, horiz=true, vert=true)
    _ => {
      let h = src.rows.to_int()
      let w = src.cols.to_int()
      let ch = src.channels.to_int()
      let out = Mat::zeros(w, h, channels=ch, depth=src.depth)
      for y in 0..<h {
        for x in 0..<w {
          for c in 0..<ch {
            out.set(w - 1 - x, y, src.at(y, x, c~), c~)
          }
        }
      }
      out
    }
  }
}
