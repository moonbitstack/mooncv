// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Feature matchers (`bf_match_hamming`, `bf_match_l2`, `flann_match`) and
// Grid-based Motion Statistics outlier rejection (`match_gms`).

///|
/// Descriptor correspondence pair with match distance.
#derive(Eq, @debug.Debug)
pub(all) struct DMatch {
  query_idx : Int32
  train_idx : Int32
  distance : Double
}

///|
fn popcount_byte(b : Byte) -> Int32 {
  let mut x = b.to_int()
  let mut c = 0
  while x > 0 {
    c = c + (x & 1)
    x = x >> 1
  }
  c
}

///|
/// Brute-force Hamming descriptor matcher with Lowe ratio test.
pub fn bf_match_hamming(
  desc1 : Array[Array[Byte]],
  desc2 : Array[Array[Byte]],
  ratio~ : Double = 0.75,
) -> Array[DMatch] {
  let out : Array[DMatch] = []
  if desc2.length() == 0 {
    return out
  }
  for i = 0; i < desc1.length(); i = i + 1 {
    let d1 = desc1[i]
    let mut best_idx = 0
    let mut best_dist = 1.0e18
    let mut second_dist = 1.0e18
    for j = 0; j < desc2.length(); j = j + 1 {
      let d2 = desc2[j]
      let mut h = 0
      let n = if d1.length() < d2.length() { d1.length() } else { d2.length() }
      for k = 0; k < n; k = k + 1 {
        h = h + popcount_byte((d1[k].to_int() ^ d2[k].to_int()).to_byte())
      }
      let dist = h.to_double()
      if dist < best_dist {
        second_dist = best_dist
        best_dist = dist
        best_idx = j
      } else if dist < second_dist {
        second_dist = dist
      }
    }
    if desc2.length() == 1 || best_dist <= ratio * second_dist {
      out.push({ query_idx: i, train_idx: best_idx, distance: best_dist, })
    }
  }
  out.sort_by((a, b) => a.distance.compare(b.distance))
  out
}

///|
/// Brute-force Euclidean (L2) descriptor matcher with Lowe ratio test.
pub fn bf_match_l2(
  desc1 : Array[Array[Double]],
  desc2 : Array[Array[Double]],
  ratio~ : Double = 0.75,
) -> Array[DMatch] {
  let out : Array[DMatch] = []
  if desc2.length() == 0 {
    return out
  }
  for i = 0; i < desc1.length(); i = i + 1 {
    let d1 = desc1[i]
    let mut best_idx = 0
    let mut best_dist = 1.0e18
    let mut second_dist = 1.0e18
    for j = 0; j < desc2.length(); j = j + 1 {
      let d2 = desc2[j]
      let mut s = 0.0
      let n = if d1.length() < d2.length() { d1.length() } else { d2.length() }
      for k = 0; k < n; k = k + 1 {
        let diff = d1[k] - d2[k]
        s = s + diff * diff
      }
      let dist = s.sqrt()
      if dist < best_dist {
        second_dist = best_dist
        best_dist = dist
        best_idx = j
      } else if dist < second_dist {
        second_dist = dist
      }
    }
    if desc2.length() == 1 || best_dist <= ratio * second_dist {
      out.push({ query_idx: i, train_idx: best_idx, distance: best_dist, })
    }
  }
  out.sort_by((a, b) => a.distance.compare(b.distance))
  out
}

///|
/// Matches float descriptors using `@moonvec/index.KdTree`.
pub fn flann_match(
  desc1 : Array[Array[Double]],
  desc2 : Array[Array[Double]],
  ratio~ : Double = 0.75,
) -> Array[DMatch] {
  let out : Array[DMatch] = []
  if desc2.length() == 0 {
    return out
  }
  let tree = @vec_index.KdTree::build(desc2, metric=@vec_index.L2)
  let k : Int32 = if desc2.length() >= 2 { 2 } else { 1 }
  for i = 0; i < desc1.length(); i = i + 1 {
    let nbrs = tree.search(desc1[i][:], k)
    if nbrs.length() == 1 {
      out.push({
        query_idx: i,
        train_idx: nbrs[0].0,
        distance: nbrs[0].1.sqrt(),
      })
    } else if nbrs.length() >= 2 {
      let d0 = nbrs[0].1.sqrt()
      let d1 = nbrs[1].1.sqrt()
      if d0 <= ratio * d1 {
        out.push({ query_idx: i, train_idx: nbrs[0].0, distance: d0, })
      }
    }
  }
  out.sort_by((a, b) => a.distance.compare(b.distance))
  out
}

///|
/// Filters candidate matches using Grid-based Motion Statistics (GMS): keeps
/// matches whose spatial displacement is supported by neighboring grid matches.
pub fn match_gms(
  kps1 : ArrayView[KeyPoint],
  kps2 : ArrayView[KeyPoint],
  matches : ArrayView[DMatch],
  radius~ : Double = 24.0,
  min_support~ : Int32 = 2,
) -> Array[DMatch] {
  let out : Array[DMatch] = []
  for i in 0..<matches.length() {
    let mi = matches[i]
    let p1 = kps1[mi.query_idx.to_int()]
    let p2 = kps2[mi.train_idx.to_int()]
    let dx = p2.x - p1.x
    let dy = p2.y - p1.y
    let mut support : Int32 = 0
    for j in 0..<matches.length() {
      if i == j {
        continue
      }
      let mj = matches[j]
      let q1 = kps1[mj.query_idx.to_int()]
      let q2 = kps2[mj.train_idx.to_int()]
      let d1x = q1.x - p1.x
      let d1y = q1.y - p1.y
      if d1x * d1x + d1y * d1y <= radius * radius {
        let jdx = q2.x - q1.x
        let jdy = q2.y - q1.y
        let dd = (jdx - dx) * (jdx - dx) + (jdy - dy) * (jdy - dy)
        if dd <= 0.25 * radius * radius {
          support = support + 1
        }
      }
    }
    if support >= min_support {
      out.push(mi)
    }
  }
  out
}
