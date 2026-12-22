// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Perceptual image hashing (average hash, difference hash) and Hamming distance
// for near-duplicate clustering and visual indexing.

///|
fn resize_gray_mean(
  src : @core.Mat,
  out_h : Int32,
  out_w : Int32,
) -> Array[Double] raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let oh = out_h.to_int()
  let ow = out_w.to_int()
  let grid = Array::make(oh * ow, 0.0)
  for y in 0..<oh {
    let sy0 = y * h / oh
    let sy1 = if (y + 1) * h / oh > sy0 { (y + 1) * h / oh } else { sy0 + 1 }
    for x in 0..<ow {
      let sx0 = x * w / ow
      let sx1 = if (x + 1) * w / ow > sx0 { (x + 1) * w / ow } else { sx0 + 1 }
      let mut sum = 0.0
      let mut cnt = 0.0
      for sy in sy0..<sy1 {
        for sx in sx0..<sx1 {
          sum = sum + src.at(sy, sx, c=0)
          cnt = cnt + 1.0
        }
      }
      grid[y * ow + x] = if cnt > 0.0 { sum / cnt } else { 0.0 }
    }
  }
  grid
}

///|
/// Computes a 64-bit average perceptual hash (`AvgHash`) over a single-channel `Mat`.
pub fn avg_hash(gray : @core.Mat) -> UInt64 raise @core.Refused {
  let g = resize_gray_mean(gray, 8, 8)
  let mut sum = 0.0
  for v in g {
    sum = sum + v
  }
  let mean = sum / 64.0
  let mut bits = 0UL
  for i in 0..<64 {
    if g[i] >= mean {
      bits = bits | (1UL << i)
    }
  }
  bits
}

///|
/// Computes a 64-bit horizontal gradient difference hash (`DHash`).
pub fn d_hash(gray : @core.Mat) -> UInt64 raise @core.Refused {
  let g = resize_gray_mean(gray, 8, 9)
  let mut bits = 0UL
  for y in 0..<8 {
    for x in 0..<8 {
      if g[y * 9 + x] < g[y * 9 + x + 1] {
        bits = bits | (1UL << (y * 8 + x))
      }
    }
  }
  bits
}

///|
/// Computes Hamming bit distance between two 64-bit perceptual hashes.
pub fn hash_distance(a : UInt64, b : UInt64) -> Int32 {
  let mut x = a ^ b
  let mut cnt = 0
  while x != 0UL {
    cnt = cnt + (x & 1UL).to_int()
    x = x >> 1
  }
  cnt
}
