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
