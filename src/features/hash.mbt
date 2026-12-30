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

///|
/// Computes a 64-bit DCT perceptual hash (`PHash`) over the low-frequency `8x8`
/// block of a `32x32` resized grayscale image.
pub fn p_hash(gray : @core.Mat) -> UInt64 raise @core.Refused {
  let g = resize_gray_mean(gray, 32, 32)
  // Compute separable 2D DCT-II for the top-left 8x8 frequencies.
  let row_dct = Array::make(32 * 8, 0.0)
  for y in 0..<32 {
    for u in 0..<8 {
      let mut sum = 0.0
      for x in 0..<32 {
        let ang = @math.PI * (2 * x + 1).to_double() * u.to_double() / 64.0
        sum = sum + g[y * 32 + x] * @math.cos(ang)
      }
      row_dct[y * 8 + u] = sum
    }
  }
  let coeffs : Array[Double] = []
  for v in 0..<8 {
    for u in 0..<8 {
      let mut sum = 0.0
      for y in 0..<32 {
        let ang = @math.PI * (2 * y + 1).to_double() * v.to_double() / 64.0
        sum = sum + row_dct[y * 8 + u] * @math.cos(ang)
      }
      coeffs.push(sum)
    }
  }
  // Median excluding DC term.
  let ac = Array::makei(63, fn(i) { coeffs[i + 1] })
  ac.sort_by((a, b) => a.compare(b))
  let med = ac[31]
  let mut bits = 0UL
  for i in 0..<64 {
    if coeffs[i] > med {
      bits = bits | (1UL << i)
    }
  }
  bits
}

///|
/// Computes a 64-bit block-mean perceptual hash (`BlockMeanHash`) dividing the
/// image into an `8x8` grid.
pub fn block_mean_hash(gray : @core.Mat) -> UInt64 raise @core.Refused {
  let g = resize_gray_mean(gray, 8, 8)
  let sorted = Array::makei(64, fn(i) { g[i] })
  sorted.sort_by((a, b) => a.compare(b))
  let med = 0.5 * (sorted[31] + sorted[32])
  let mut bits = 0UL
  for i in 0..<64 {
    if g[i] >= med {
      bits = bits | (1UL << i)
    }
  }
  bits
}

///|
/// Groups near-duplicate perceptual hashes into clusters via union-find where
/// edges connect pairs with Hamming distance `<= max_dist`.
pub fn dedup_images(
  hashes : ArrayView[UInt64],
  max_dist~ : Int32 = 6,
) -> Array[Array[Int32]] {
  let n = hashes.length()
  let parent = Array::makei(n, fn(i) { i })
  fn find(p : Array[Int32], x : Int32) -> Int32 {
    let mut r = x
    while p[r] != r {
      r = p[r]
    }
    let mut cur = x
    while p[cur] != r {
      let nx = p[cur]
      p[cur] = r
      cur = nx
    }
    r
  }
  for i in 0..<n {
    for j in (i + 1)..<n {
      if hash_distance(hashes[i], hashes[j]) <= max_dist {
        let ri = find(parent, i)
        let rj = find(parent, j)
        if ri != rj {
          parent[rj] = ri
        }
      }
    }
  }
  let groups : Map[Int32, Array[Int32]] = Map([])
  for i in 0..<n {
    let r = find(parent, i)
    match groups.get(r) {
      Some(arr) => arr.push(i)
      None => groups.set(r, [i])
    }
  }
  let out : Array[Array[Int32]] = []
  for _, arr in groups {
    out.push(arr)
  }
  out
}
