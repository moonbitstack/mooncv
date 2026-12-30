// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Interactive visual prompt segmentation contract (SAM-2 style), compact RLE
// mask algebra, stability scoring, and sliding video mask memory bank.

///|
/// Visual prompt primitives accepted by `PromptSegmenter::decode_prompt`.
pub(all) enum VisualPrompt {
  Point(x~ : Double, y~ : Double, label~ : Int32)
  Box(@core.DetBox)
  MaskInput(@core.Mat)
}

///|
/// Cached image feature embedding produced once per frame by a `PromptSegmenter`.
pub(all) struct ImageEmbed {
  width : Int32
  height : Int32
  feat_w : Int32
  feat_h : Int32
  channels : Int32
  data : Array[Double]
}

///|
/// Compact column-major run-length encoded binary mask (COCO RLE convention:
/// first run is always background count, possibly 0).
#derive(Eq, @debug.Debug)
pub(all) struct RleMask {
  height : Int32
  width : Int32
  counts : Array[Int32]
}

///|
/// Candidate segmentation mask returned by interactive prompt decoding.
#derive(@debug.Debug)
pub(all) struct PromptMask {
  mask : RleMask
  iou_score : Double
  stability_score : Double
  area : Int32
}

///|
/// Open contract for encode-once / prompt-many interactive segmentation backends.
pub(open) trait PromptSegmenter {
  fn encode_image(Self, @core.Mat) -> ImageEmbed raise @core.Refused
  fn decode_prompt(Self, ImageEmbed, ArrayView[VisualPrompt]) -> Array[
    PromptMask,
  ] raise @core.Refused
}

///|
/// Encodes a binary mask `Mat` (channel 0 > `thresh`) into a compact `RleMask`.
pub fn RleMask::from_mat(
  src : @core.Mat,
  thresh~ : Double = 0.0,
) -> RleMask raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let counts : Array[Int32] = []
  let mut cur_fg = false
  let mut run : Int32 = 0
  for x in 0..<w {
    for y in 0..<h {
      let fg = src.at(y, x, c=0) > thresh
      if fg == cur_fg {
        run = run + 1
      } else {
        counts.push(run)
        cur_fg = fg
        run = 1
      }
    }
  }
  if h * w > 0 || run > 0 {
    counts.push(run)
  }
  { height: src.rows, width: src.cols, counts, }
}

///|
/// Decodes an `RleMask` back into a single-channel `F64` binary `Mat` (`0.0`/`1.0`).
pub fn RleMask::to_mat(self : RleMask) -> @core.Mat raise @core.Refused {
  let h = self.height.to_int()
  let w = self.width.to_int()
  let out = @core.Mat::zeros(
    self.height,
    self.width,
    channels=1,
    depth=@core.F64,
  )
  let mut fg = false
  let mut pos = 0
  for run in self.counts {
    let n = run.to_int()
    if fg {
      for _ in 0..<n {
        if pos >= h * w {
          break
        }
        let x = pos / h
        let y = pos % h
        out.set(y, x, 1.0, c=0)
        pos = pos + 1
      }
    } else {
      pos = pos + n
    }
    fg = !fg
  }
  out
}

///|
/// Total foreground pixel area computed directly from RLE runs.
pub fn RleMask::area(self : RleMask) -> Int32 {
  let mut total = 0
  let mut i = 1
  while i < self.counts.length() {
    total = total + self.counts[i]
    i = i + 2
  }
  total
}

///|
/// Computes the tight axis-aligned bounding box of foreground pixels, if any.
pub fn RleMask::to_bbox(self : RleMask) -> @core.DetBox? {
  let h = self.height.to_int()
  let mut min_x = self.width.to_int()
  let mut min_y = h
  let mut max_x = -1
  let mut max_y = -1
  let mut fg = false
  let mut pos = 0
  for run in self.counts {
    let n = run.to_int()
    if fg && n > 0 {
      for k in 0..<n {
        let p = pos + k
        let x = p / h
        let y = p % h
        if x < min_x {
          min_x = x
        }
        if x > max_x {
          max_x = x
        }
        if y < min_y {
          min_y = y
        }
        if y > max_y {
          max_y = y
        }
      }
    }
    pos = pos + n
    fg = !fg
  }
  if max_x < min_x {
    None
  } else {
    Some(
      @core.DetBox::new(
        min_x.to_double(),
        min_y.to_double(),
        (max_x + 1).to_double(),
        (max_y + 1).to_double(),
        score=1.0,
        class_id=0,
      ),
    )
  }
}

///|
/// Pixel-wise binary op helper over two same-size `RleMask` instances.
fn rle_binop(
  a : RleMask,
  b : RleMask,
  op : (Bool, Bool) -> Bool,
) -> RleMask raise @core.Refused {
  if a.height != b.height || a.width != b.width {
    raise @core.Shape("RleMask dimensions must match")
  }
  let ma = a.to_mat()
  let mb = b.to_mat()
  let h = a.height.to_int()
  let w = a.width.to_int()
  let out = @core.Mat::zeros(a.height, a.width, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let va = ma.at(y, x, c=0) > 0.5
      let vb = mb.at(y, x, c=0) > 0.5
      if op(va, vb) {
        out.set(y, x, 1.0, c=0)
      }
    }
  }
  RleMask::from_mat(out, thresh=0.5)
}

///|
/// Boolean union of two same-size RLE masks.
pub fn RleMask::union(
  self : RleMask,
  other : RleMask,
) -> RleMask raise @core.Refused {
  rle_binop(self, other, fn(a, b) { a || b })
}

///|
/// Boolean intersection of two same-size RLE masks.
pub fn RleMask::intersect(
  self : RleMask,
  other : RleMask,
) -> RleMask raise @core.Refused {
  rle_binop(self, other, fn(a, b) { a && b })
}

///|
/// Boolean difference (`self \ other`) of two same-size RLE masks.
pub fn RleMask::subtract(
  self : RleMask,
  other : RleMask,
) -> RleMask raise @core.Refused {
  rle_binop(self, other, fn(a, b) { a && !b })
}

///|
/// Exact foreground IoU between two same-size RLE masks.
pub fn RleMask::iou(
  self : RleMask,
  other : RleMask,
) -> Double raise @core.Refused {
  let inter = self.intersect(other).area().to_double()
  let uni = self.union(other).area().to_double()
  if uni <= 0.0 {
    0.0
  } else {
    inter / uni
  }
}

///|
/// Serializes run counts as a comma-separated ASCII string.
pub fn RleMask::to_counts_string(self : RleMask) -> String {
  let buf = StringBuilder()
  for i in 0..<self.counts.length() {
    if i > 0 {
      buf.write_string(",")
    }
    buf.write_string(self.counts[i].to_string())
  }
  buf.to_string()
}

///|
/// Computes SAM-style mask stability score: IoU between masks thresholded at
/// `mask_thresh + offset` and `mask_thresh - offset`.
pub fn mask_stability_score(
  logits : @core.Mat,
  mask_thresh~ : Double = 0.0,
  offset~ : Double = 1.0,
) -> Double raise @core.Refused {
  let hi = mask_thresh + offset
  let lo = mask_thresh - offset
  let h = logits.rows.to_int()
  let w = logits.cols.to_int()
  let mut inter = 0
  let mut uni = 0
  for y in 0..<h {
    for x in 0..<w {
      let v = logits.at(y, x, c=0)
      if v > hi {
        inter = inter + 1
      }
      if v > lo {
        uni = uni + 1
      }
    }
  }
  if uni == 0 {
    0.0
  } else {
    inter.to_double() / uni.to_double()
  }
}

///|
/// Single frame entry in a sliding `MaskMemoryBank`.
#derive(@debug.Debug)
pub(all) struct MaskMemoryEntry {
  frame_idx : Int32
  mask : RleMask
  iou_score : Double
  occluded : Bool
}

///|
/// Occlusion-aware sliding spatiotemporal memory bank for video prompt tracking.
pub struct MaskMemoryBank {
  max_memory : Int32
  entries : Array[MaskMemoryEntry]
}

///|
/// Creates a `MaskMemoryBank` retaining up to `max_memory` entries.
pub fn MaskMemoryBank::new(max_memory~ : Int32 = 7) -> MaskMemoryBank {
  let cap = if max_memory > 0 { max_memory } else { 1 }
  { max_memory: cap, entries: [], }
}

///|
/// Number of entries currently stored in the bank.
pub fn MaskMemoryBank::len(self : MaskMemoryBank) -> Int32 {
  self.entries.length()
}

///|
/// Pushes a tracked mask frame, evicting the oldest non-anchor entry when full.
pub fn MaskMemoryBank::push(
  self : MaskMemoryBank,
  frame_idx : Int32,
  mask : RleMask,
  iou_score : Double,
  occluded~ : Bool = false,
) -> Unit {
  if self.entries.length() >= self.max_memory.to_int() {
    if self.entries.length() > 1 {
      ignore(self.entries.remove(1))
    } else {
      ignore(self.entries.remove(0))
    }
  }
  self.entries.push({ frame_idx, mask, iou_score, occluded, })
}

///|
/// Returns the most recent non-occluded mask entry, if available.
pub fn MaskMemoryBank::latest_visible(
  self : MaskMemoryBank,
) -> MaskMemoryEntry? {
  let mut i = self.entries.length() - 1
  while i >= 0 {
    if !self.entries[i].occluded {
      return Some(self.entries[i])
    }
    i = i - 1
  }
  None
}

///|
/// Finds the stored visible entry with highest IoU against `query`.
pub fn MaskMemoryBank::best_match(
  self : MaskMemoryBank,
  query : RleMask,
) -> (MaskMemoryEntry, Double)? raise @core.Refused {
  let mut best : MaskMemoryEntry? = None
  let mut best_iou = -1.0
  for e in self.entries {
    if e.occluded {
      continue
    }
    let s = e.mask.iou(query)
    if s > best_iou {
      best_iou = s
      best = Some(e)
    }
  }
  match best {
    Some(e) => Some((e, best_iou))
    None => None
  }
}

///|
/// Configuration preset for SAM-2 style promptable segmentation & memory bank.
#derive(@debug.Debug)
pub(all) struct PromptConfig {
  mask_thresh : Double
  stability_offset : Double
  stability_thresh : Double
  max_memory : Int32
}

///|
/// Returns the default `PromptConfig` matching SAM-2 recommended thresholds.
pub fn PromptConfig::default() -> PromptConfig {
  {
    mask_thresh: 0.0,
    stability_offset: 1.0,
    stability_thresh: 0.92,
    max_memory: 7,
  }
}
