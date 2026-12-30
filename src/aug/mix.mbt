// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Multi-sample mixing augmentations: 4-quadrant Mosaic composition with
// synchronized bounding boxes and keypoints.

///|
/// Composes four equal-size `Sample` tiles into a 2x2 Mosaic sample with
/// quadrant-shifted bounding boxes and keypoints.
pub fn mosaic4(
  tl : Sample,
  tr : Sample,
  bl : Sample,
  br : Sample,
) -> Sample raise @core.Refused {
  let h = tl.image.rows.to_int()
  let w = tl.image.cols.to_int()
  let ch = tl.image.channels.to_int()
  let canvas = @core.Mat::zeros(h * 2, w * 2, channels=ch, depth=@core.F64)
  let boxes : Array[@core.DetBox] = []
  let keypoints : Array[(Double, Double)] = []
  let tiles = [(tl, 0, 0), (tr, w, 0), (bl, 0, h), (br, w, h)]
  for t in tiles {
    let s = t.0
    let ox = t.1
    let oy = t.2
    for y in 0..<h {
      for x in 0..<w {
        for c in 0..<ch {
          canvas.set(oy + y, ox + x, s.image.at(y, x, c~), c~)
        }
      }
    }
    let oxf = ox.to_double()
    let oyf = oy.to_double()
    for b in s.boxes {
      boxes.push({
        x1: b.x1 + oxf,
        y1: b.y1 + oyf,
        x2: b.x2 + oxf,
        y2: b.y2 + oyf,
        score: b.score,
        class_id: b.class_id,
        tracker_id: b.tracker_id,
      })
    }
    for k in s.keypoints {
      keypoints.push((k.0 + oxf, k.1 + oyf))
    }
  }
  { image: canvas, mask: None, boxes, keypoints, }
}

///|
/// Blackbody-style Planckian color-temperature tint shifting RGB balance smoothly.
/// `kelvin_shift` in `[-1.0, 1.0]` warms (`> 0`) or cools (`< 0`) the frame.
pub fn planckian_shift(
  src : @core.Mat,
  kelvin_shift : Double,
) -> @core.Mat raise @core.Refused {
  if src.channels < 3 {
    return src.clone()
  }
  let s = if kelvin_shift < -1.0 {
    -1.0
  } else if kelvin_shift > 1.0 {
    1.0
  } else {
    kelvin_shift
  }
  let r_gain = 1.0 + 0.25 * s
  let b_gain = 1.0 - 0.25 * s
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let out = @core.Mat::zeros(h, w, channels=src.channels, depth=src.depth)
  for y in 0..<h {
    for x in 0..<w {
      let r = src.at(y, x, c=0) * r_gain
      let g = src.at(y, x, c=1)
      let b = src.at(y, x, c=2) * b_gain
      out.set(
        y,
        x,
        if r > 255.0 {
          255.0
        } else if r < 0.0 {
          0.0
        } else {
          r
        },
        c=0,
      )
      out.set(y, x, g, c=1)
      out.set(
        y,
        x,
        if b > 255.0 {
          255.0
        } else if b < 0.0 {
          0.0
        } else {
          b
        },
        c=2,
      )
    }
  }
  out
}

///|
/// Foreground mask-guided copy-paste synthesis blending `fg` onto `bg` wherever
/// `mask > 0.5` (normalized `[0, 1]`).
pub fn synth_seg(
  bg : @core.Mat,
  fg : @core.Mat,
  mask : @core.Mat,
) -> @core.Mat raise @core.Refused {
  if bg.rows != fg.rows ||
    bg.cols != fg.cols ||
    bg.rows != mask.rows ||
    bg.cols != mask.cols {
    raise @core.Shape("synth_seg requires matching bg, fg, and mask dimensions")
  }
  let h = bg.rows.to_int()
  let w = bg.cols.to_int()
  let ch = bg.channels.to_int()
  let out = @core.Mat::zeros(h, w, channels=ch, depth=bg.depth)
  for y in 0..<h {
    for x in 0..<w {
      let m = mask.at(y, x, c=0)
      let mc = if m < 0.0 { 0.0 } else if m > 1.0 { 1.0 } else { m }
      for c in 0..<ch {
        let bv = bg.at(y, x, c~)
        let fv = fg.at(y, x, c~)
        out.set(y, x, (1.0 - mc) * bv + mc * fv, c~)
      }
    }
  }
  out
}

///|
/// Flips a 3D volume (`Array[@core.Mat]` of equal-size slices) along the Z axis.
pub fn flip_3d_z(vol : ArrayView[@core.Mat]) -> Array[@core.Mat] {
  let n = vol.length()
  Array::makei(n, fn(i) { vol[n - 1 - i] })
}

///|
/// Composes nine equal-size `Sample` tiles into a 3x3 Mosaic sample with
/// grid-shifted bounding boxes and keypoints.
pub fn mosaic9(tiles : ArrayView[Sample]) -> Sample raise @core.Refused {
  if tiles.length() != 9 {
    raise @core.Shape("mosaic9 requires exactly 9 samples")
  }
  let h = tiles[0].image.rows.to_int()
  let w = tiles[0].image.cols.to_int()
  let ch = tiles[0].image.channels.to_int()
  let canvas = @core.Mat::zeros(h * 3, w * 3, channels=ch, depth=@core.F64)
  let boxes : Array[@core.DetBox] = []
  let keypoints : Array[(Double, Double)] = []
  for idx in 0..<9 {
    let s = tiles[idx]
    let gy = idx / 3
    let gx = idx % 3
    let ox = gx * w
    let oy = gy * h
    for y in 0..<h {
      for x in 0..<w {
        for c in 0..<ch {
          canvas.set(oy + y, ox + x, s.image.at(y, x, c~), c~)
        }
      }
    }
    let oxf = ox.to_double()
    let oyf = oy.to_double()
    for b in s.boxes {
      boxes.push({
        x1: b.x1 + oxf,
        y1: b.y1 + oyf,
        x2: b.x2 + oxf,
        y2: b.y2 + oyf,
        score: b.score,
        class_id: b.class_id,
        tracker_id: b.tracker_id,
      })
    }
    for k in s.keypoints {
      keypoints.push((k.0 + oxf, k.1 + oyf))
    }
  }
  { image: canvas, mask: None, boxes, keypoints, }
}

///|
/// Pastes masked foreground pixels and annotations from `fg` onto `bg`.
pub fn copy_paste(
  bg : Sample,
  fg : Sample,
  mask : @core.Mat,
) -> Sample raise @core.Refused {
  let image = synth_seg(bg.image, fg.image, mask)
  let boxes = bg.boxes.copy()
  for b in fg.boxes {
    boxes.push(b)
  }
  let keypoints = bg.keypoints.copy()
  for k in fg.keypoints {
    keypoints.push(k)
  }
  let out_mask = match bg.mask {
    None => Some(mask.clone())
    Some(bm) => Some(synth_seg(bm, mask, mask))
  }
  { image, mask: out_mask, boxes, keypoints, }
}

///|
/// Stacks equal-sized HWC `Mat` images into a contiguous `[B, C, H, W]` NCHW
/// `@moonvec.NDArray` batch tensor.
pub fn collate_batch(
  images : ArrayView[@core.Mat],
) -> @moonvec.NDArray raise @core.Refused {
  if images.is_empty() {
    raise @core.Shape("collate_batch requires at least one image")
  }
  let b = images.length()
  let h = images[0].rows.to_int()
  let w = images[0].cols.to_int()
  let c = images[0].channels.to_int()
  let buf = Array::make(b * c * h * w, 0.0)
  for bi in 0..<b {
    let img = images[bi]
    if img.rows.to_int() != h ||
      img.cols.to_int() != w ||
      img.channels.to_int() != c {
      raise @core.Shape("collate_batch requires uniform image shapes")
    }
    for y in 0..<h {
      for x in 0..<w {
        for ci in 0..<c {
          let dst = ((bi * c + ci) * h + y) * w + x
          buf[dst] = img.at(y, x, c=ci)
        }
      }
    }
  }
  @moonvec.from_doubles(buf, [b, c, h, w]) catch {
    err => raise @core.Runtime(Show::to_string(err))
  }
}
