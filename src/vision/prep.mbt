// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Declarative vision preprocessing/postprocessing: aspect-preserving letterbox
// resize with exact inverse box unletterbox mapping.

///|
/// Geometry metadata produced by `letterbox` for exact `unletterbox_box`
/// coordinate recovery.
#derive(Debug)
pub(all) struct LetterboxMeta {
  scale : Double
  pad_x : Double
  pad_y : Double
  orig_w : Int32
  orig_h : Int32
}

///|
/// Resizes `src` into `dst_h x dst_w` preserving aspect ratio with constant
/// border padding `pad_val`, returning exact inverse mapping metadata.
pub fn letterbox(
  src : @core.Mat,
  dst_h : Int32,
  dst_w : Int32,
  pad_val~ : Double = 114.0,
) -> (@core.Mat, LetterboxMeta) raise @core.Refused {
  let sh = src.rows.to_int()
  let sw = src.cols.to_int()
  let dh = dst_h.to_int()
  let dw = dst_w.to_int()
  let ch = src.channels.to_int()
  let sx = dw.to_double() / sw.to_double()
  let sy = dh.to_double() / sh.to_double()
  let scale = if sx < sy { sx } else { sy }
  let nw = (sw.to_double() * scale).round().to_int()
  let nh = (sh.to_double() * scale).round().to_int()
  let pad_x = (dw - nw).to_double() * 0.5
  let pad_y = (dh - nh).to_double() * 0.5
  let out = @core.Mat::zeros(dst_h, dst_w, channels=ch, depth=@core.F64)
  for y in 0..<dh {
    for x in 0..<dw {
      for c in 0..<ch {
        out.set(y, x, pad_val, c~)
      }
    }
  }
  let ox = pad_x.floor().to_int()
  let oy = pad_y.floor().to_int()
  for y in 0..<nh {
    let sy_f = (y.to_double() / scale).floor().to_int()
    let cy = if sy_f < 0 { 0 } else if sy_f >= sh { sh - 1 } else { sy_f }
    let ty = oy + y
    if ty < 0 || ty >= dh {
      continue
    }
    for x in 0..<nw {
      let sx_f = (x.to_double() / scale).floor().to_int()
      let cx = if sx_f < 0 { 0 } else if sx_f >= sw { sw - 1 } else { sx_f }
      let tx = ox + x
      if tx < 0 || tx >= dw {
        continue
      }
      for c in 0..<ch {
        out.set(ty, tx, src.at(cy, cx, c~), c~)
      }
    }
  }
  (out, { scale, pad_x, pad_y, orig_w: src.cols, orig_h: src.rows, })
}

///|
/// Maps a letterboxed rectangle `(x1, y1, x2, y2)` back into original image
/// coordinates, clamped to `[0, orig_w] x [0, orig_h]`.
pub fn unletterbox_box(
  meta : LetterboxMeta,
  x1 : Double,
  y1 : Double,
  x2 : Double,
  y2 : Double,
) -> (Double, Double, Double, Double) {
  let inv = if meta.scale > 1.0e-12 { 1.0 / meta.scale } else { 1.0 }
  let clamp = fn(v : Double, hi : Double) -> Double {
    if v < 0.0 {
      0.0
    } else if v > hi {
      hi
    } else {
      v
    }
  }
  let ow = meta.orig_w.to_double()
  let oh = meta.orig_h.to_double()
  (
    clamp((x1 - meta.pad_x) * inv, ow),
    clamp((y1 - meta.pad_y) * inv, oh),
    clamp((x2 - meta.pad_x) * inv, ow),
    clamp((y2 - meta.pad_y) * inv, oh),
  )
}

///|
/// Maps a single letterboxed point `(x, y)` back into original image coordinates.
pub fn unletterbox_point(
  meta : LetterboxMeta,
  x : Double,
  y : Double,
) -> (Double, Double) {
  let inv = if meta.scale > 1.0e-12 { 1.0 / meta.scale } else { 1.0 }
  let ow = meta.orig_w.to_double()
  let oh = meta.orig_h.to_double()
  let ox = (x - meta.pad_x) * inv
  let oy = (y - meta.pad_y) * inv
  (
    if ox < 0.0 {
      0.0
    } else if ox > ow {
      ow
    } else {
      ox
    },
    if oy < 0.0 {
      0.0
    } else if oy > oh {
      oh
    } else {
      oy
    },
  )
}

///|
/// Maps a batch of letterboxed `DetBox` detections back into original image coordinates.
pub fn unletterbox_detections(
  meta : LetterboxMeta,
  boxes : ArrayView[@core.DetBox],
) -> Array[@core.DetBox] {
  let out : Array[@core.DetBox] = []
  for b in boxes {
    let (x1, y1, x2, y2) = unletterbox_box(meta, b.x1, b.y1, b.x2, b.y2)
    out.push(
      @core.DetBox::new(
        x1,
        y1,
        x2,
        y2,
        score=b.score,
        class_id=b.class_id,
        tracker_id?=b.tracker_id,
      ),
    )
  }
  out
}

///|
/// Declarative preprocessing pipeline specification (`letterbox` -> normalize -> layout).
#derive(@debug.Debug)
pub struct PrePostSpec {
  target_h : Int32
  target_w : Int32
  pad_val : Double
  mean : Array[Double]
  std : Array[Double]
  scale : Double
  nchw : Bool
}

///|
/// Creates a default `PrePostSpec` targeting `target_h x target_w` in `NHWC` order.
pub fn PrePostSpec::new(target_h : Int32, target_w : Int32) -> PrePostSpec {
  {
    target_h,
    target_w,
    pad_val: 114.0,
    mean: [0.0, 0.0, 0.0],
    std: [1.0, 1.0, 1.0],
    scale: 1.0 / 255.0,
    nchw: false,
  }
}

///|
/// Configures channel-wise normalization `(pixel * scale - mean) / std`.
pub fn PrePostSpec::with_norm(
  self : PrePostSpec,
  mean : Array[Double],
  std : Array[Double],
  scale~ : Double = 1.0 / 255.0,
) -> PrePostSpec {
  { ..self, mean, std, scale, }
}

///|
/// Switches output layout between `NCHW` (`true`) and `NHWC` (`false`).
pub fn PrePostSpec::with_nchw(self : PrePostSpec, nchw : Bool) -> PrePostSpec {
  { ..self, nchw, }
}

///|
/// Executes `letterbox`, scaling, mean/std normalization, and optional `NCHW`
/// transpose, returning `(tensor_data, meta)`.
pub fn PrePostSpec::preprocess(
  self : PrePostSpec,
  src : @core.Mat,
) -> (Array[Double], LetterboxMeta) raise @core.Refused {
  let (lb, meta) = letterbox(
    src,
    self.target_h,
    self.target_w,
    pad_val=self.pad_val,
  )
  let h = lb.rows.to_int()
  let w = lb.cols.to_int()
  let ch = lb.channels.to_int()
  let buf = Array::make(h * w * ch, 0.0)
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        let m = if c < self.mean.length() { self.mean[c] } else { 0.0 }
        let s = if c < self.std.length() && self.std[c].abs() > 1.0e-12 {
          self.std[c]
        } else {
          1.0
        }
        let v = (lb.at(y, x, c~) * self.scale - m) / s
        let idx = if self.nchw {
          c * h * w + y * w + x
        } else {
          (y * w + x) * ch + c
        }
        buf[idx] = v
      }
    }
  }
  (buf, meta)
}

///|
/// Converts a flat `NHWC` tensor buffer `[h * w * c]` to `NCHW` `[c * h * w]`.
pub fn nhwc_to_nchw(
  data : ArrayView[Double],
  h : Int32,
  w : Int32,
  c : Int32,
) -> Array[Double] {
  let hi = h.to_int()
  let wi = w.to_int()
  let ci = c.to_int()
  let out = Array::make(hi * wi * ci, 0.0)
  for y in 0..<hi {
    for x in 0..<wi {
      for k in 0..<ci {
        let src_i = (y * wi + x) * ci + k
        if src_i < data.length() {
          out[k * hi * wi + y * wi + x] = data[src_i]
        }
      }
    }
  }
  out
}

///|
/// Converts a flat `NCHW` tensor buffer `[c * h * w]` to `NHWC` `[h * w * c]`.
pub fn nchw_to_nhwc(
  data : ArrayView[Double],
  c : Int32,
  h : Int32,
  w : Int32,
) -> Array[Double] {
  let ci = c.to_int()
  let hi = h.to_int()
  let wi = w.to_int()
  let out = Array::make(hi * wi * ci, 0.0)
  for k in 0..<ci {
    for y in 0..<hi {
      for x in 0..<wi {
        let src_i = k * hi * wi + y * wi + x
        if src_i < data.length() {
          out[(y * wi + x) * ci + k] = data[src_i]
        }
      }
    }
  }
  out
}

///|
/// Normalizes each channel of `src` as `(pixel * scale - mean[c]) / std[c]`.
pub fn normalize_mean_std(
  src : @core.Mat,
  mean : ArrayView[Double],
  std : ArrayView[Double],
  scale~ : Double = 1.0 / 255.0,
) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = @core.Mat::zeros(src.rows, src.cols, channels=ch, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        let m = if c < mean.length() { mean[c] } else { 0.0 }
        let s = if c < std.length() && std[c].abs() > 1.0e-12 {
          std[c]
        } else {
          1.0
        }
        out.set(y, x, (src.at(y, x, c~) * scale - m) / s, c~)
      }
    }
  }
  out
}
