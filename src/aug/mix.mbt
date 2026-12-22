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
