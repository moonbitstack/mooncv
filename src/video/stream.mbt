// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Middlebury `.flo` optical-flow binary codec (magic tag `PIEH`).

///|
fn push_u32_le(out : Array[Byte], v : UInt32) -> Unit {
  out.push((v & 0xFFU).to_byte())
  out.push(((v >> 8) & 0xFFU).to_byte())
  out.push(((v >> 16) & 0xFFU).to_byte())
  out.push(((v >> 24) & 0xFFU).to_byte())
}

///|
fn read_u32_le(data : BytesView, off : Int32) -> UInt32 {
  data[off].to_uint() |
  (data[off + 1].to_uint() << 8) |
  (data[off + 2].to_uint() << 16) |
  (data[off + 3].to_uint() << 24)
}

///|
/// Encodes a 2-channel `(u, v)` flow field as Middlebury `.flo` bytes.
pub fn encode_flo(flow : @core.Mat) -> Bytes raise @core.Refused {
  if flow.channels != 2 {
    raise @core.Channel("encode_flo requires a 2-channel flow Mat")
  }
  let out : Array[Byte] = [b'P', b'I', b'E', b'H']
  push_u32_le(out, flow.cols.reinterpret_as_uint())
  push_u32_le(out, flow.rows.reinterpret_as_uint())
  for y in 0..<flow.rows.to_int() {
    for x in 0..<flow.cols.to_int() {
      let u = Float::from_double(flow.at(y, x, c=0))
      let v = Float::from_double(flow.at(y, x, c=1))
      push_u32_le(out, u.reinterpret_as_uint())
      push_u32_le(out, v.reinterpret_as_uint())
    }
  }
  Bytes::from_array(out[:])
}

///|
/// Decodes Middlebury `.flo` bytes back into a 2-channel `F32` flow `Mat`.
pub fn decode_flo(data : BytesView) -> @core.Mat raise @core.Refused {
  if data.length() < 12 ||
    data[0] != b'P' ||
    data[1] != b'I' ||
    data[2] != b'E' ||
    data[3] != b'H' {
    raise @core.Shape("invalid .flo magic header")
  }
  let w = read_u32_le(data, 4).reinterpret_as_int()
  let h = read_u32_le(data, 8).reinterpret_as_int()
  let need = 12 + w * h * 8
  if w <= 0 || h <= 0 || data.length() < need {
    raise @core.Shape("truncated .flo payload")
  }
  let out = @core.Mat::zeros(h, w, channels=2, depth=@core.Depth::F32)
  let mut off = 12
  for y in 0..<h {
    for x in 0..<w {
      let u = Float::reinterpret_from_uint(read_u32_le(data, off)).to_double()
      let v = Float::reinterpret_from_uint(read_u32_le(data, off + 4)).to_double()
      out.set(y, x, u, c=0)
      out.set(y, x, v, c=1)
      off = off + 8
    }
  }
  out
}

///|
/// Sans-I/O source of video frames decoupling vision algorithms from container
/// demuxers and live capture devices.
pub(open) trait FrameSource {
  fn next_frame(Self) -> @core.Mat?
}

///|
/// Sans-I/O sink receiving processed video frames.
pub(open) trait FrameSink {
  fn write_frame(Self, @core.Mat) -> Unit raise @core.Refused
}

///|
/// Selects sharp and visually diverse keyframes from a stream using Laplacian
/// energy and compact average-hash Hamming distance deduplication.
pub struct KeyframeSelector {
  min_sharpness : Double
  min_hash_dist : Int32
  kept_hashes : Array[UInt64]
}

///|
/// Creates a `KeyframeSelector`.
pub fn KeyframeSelector::new(
  min_sharpness~ : Double = 10.0,
  min_hash_dist~ : Int32 = 6,
) -> KeyframeSelector {
  { min_sharpness, min_hash_dist, kept_hashes: [], }
}

///|
fn frame_sharpness(gray : @core.Mat) -> Double raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  if h < 3 || w < 3 {
    return 0.0
  }
  let mut sum = 0.0
  let mut sum2 = 0.0
  let mut cnt = 0
  for y in 1..<(h - 1) {
    for x in 1..<(w - 1) {
      let lap = gray.at(y - 1, x, c=0) +
        gray.at(y + 1, x, c=0) +
        gray.at(y, x - 1, c=0) +
        gray.at(y, x + 1, c=0) -
        4.0 * gray.at(y, x, c=0)
      sum = sum + lap
      sum2 = sum2 + lap * lap
      cnt = cnt + 1
    }
  }
  if cnt == 0 {
    return 0.0
  }
  let m = sum / cnt.to_double()
  let v = sum2 / cnt.to_double() - m * m
  if v > 0.0 {
    v
  } else {
    0.0
  }
}

///|
fn frame_avg_hash(gray : @core.Mat) -> UInt64 raise @core.Refused {
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  if h <= 0 || w <= 0 {
    return 0UL
  }
  let vals = Array::make(64, 0.0)
  let mut sum = 0.0
  for gy in 0..<8 {
    let sy = gy * h / 8
    for gx in 0..<8 {
      let sx = gx * w / 8
      let v = gray.at(sy, sx, c=0)
      vals[gy * 8 + gx] = v
      sum = sum + v
    }
  }
  let avg = sum / 64.0
  let mut bits = 0UL
  for i in 0..<64 {
    if vals[i] >= avg {
      bits = bits | (1UL << i)
    }
  }
  bits
}

///|
fn hamming_u64(a : UInt64, b : UInt64) -> Int32 {
  let mut x = a ^ b
  let mut cnt = 0
  while x != 0UL {
    x = x & (x - 1UL)
    cnt = cnt + 1
  }
  cnt
}

///|
/// Evaluates a candidate frame; returns `true` and records its hash if it passes
/// sharpness and diversity thresholds.
pub fn KeyframeSelector::accept(
  self : KeyframeSelector,
  frame : @core.Mat,
) -> Bool raise @core.Refused {
  let gray = if frame.channels == 1 {
    frame
  } else {
    @core.cvt_color(frame, @core.Rgb, @core.Gray)
  }
  let sharp = frame_sharpness(gray)
  if sharp < self.min_sharpness {
    return false
  }
  let h = frame_avg_hash(gray)
  for prev in self.kept_hashes {
    if hamming_u64(prev, h) < self.min_hash_dist {
      return false
    }
  }
  self.kept_hashes.push(h)
  true
}
