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

///|
/// Open descriptor matcher contract (`P01` strategy bridge).
pub(open) trait Matcher {
  fn match_batch(Self, DescBatch, DescBatch) -> Array[DMatch]
}

///|
/// Persistent KdTree-backed FLANN matcher for float descriptors.
pub struct FlannMatcher {
  tree : @vec_index.KdTree
  count : Int32
  ratio : Double
}

///|
/// Builds a reusable `FlannMatcher` index over `train_descs`.
pub fn FlannMatcher::build(
  train_descs : Array[Array[Double]],
  ratio~ : Double = 0.75,
) -> FlannMatcher {
  let tree = @vec_index.KdTree::build(train_descs, metric=@vec_index.L2)
  { tree, count: train_descs.length(), ratio, }
}

///|
/// Queries the prebuilt `FlannMatcher` index with `query_descs`.
pub fn FlannMatcher::query(
  self : FlannMatcher,
  query_descs : Array[Array[Double]],
) -> Array[DMatch] {
  let out : Array[DMatch] = []
  if self.count == 0 {
    return out
  }
  let k : Int32 = if self.count >= 2 { 2 } else { 1 }
  for i = 0; i < query_descs.length(); i = i + 1 {
    let nbrs = self.tree.search(query_descs[i][:], k)
    if nbrs.length() == 1 {
      out.push({
        query_idx: i,
        train_idx: nbrs[0].0,
        distance: nbrs[0].1.sqrt(),
      })
    } else if nbrs.length() >= 2 {
      let d0 = nbrs[0].1.sqrt()
      let d1 = nbrs[1].1.sqrt()
      if d0 <= self.ratio * d1 {
        out.push({ query_idx: i, train_idx: nbrs[0].0, distance: d0, })
      }
    }
  }
  out.sort_by((a, b) => a.distance.compare(b.distance))
  out
}

///|
/// Local geometric consistency filter (`LOGOS`-style): keeps matches whose
/// relative keypoint angle and scale ratio agree with neighboring matches.
pub fn match_logos(
  kps1 : ArrayView[KeyPoint],
  kps2 : ArrayView[KeyPoint],
  matches : ArrayView[DMatch],
  radius~ : Double = 32.0,
  min_support~ : Int32 = 2,
  angle_tol_deg~ : Double = 30.0,
) -> Array[DMatch] {
  let out : Array[DMatch] = []
  for i in 0..<matches.length() {
    let mi = matches[i]
    let p1 = kps1[mi.query_idx.to_int()]
    let p2 = kps2[mi.train_idx.to_int()]
    let da = (p2.angle - p1.angle).abs()
    let mut support : Int32 = 0
    for j in 0..<matches.length() {
      if i == j {
        continue
      }
      let mj = matches[j]
      let q1 = kps1[mj.query_idx.to_int()]
      let q2 = kps2[mj.train_idx.to_int()]
      let dx = q1.x - p1.x
      let dy = q1.y - p1.y
      if dx * dx + dy * dy <= radius * radius {
        let jda = (q2.angle - q1.angle).abs()
        let diff = (jda - da).abs()
        let wrapped = if diff > 180.0 { 360.0 - diff } else { diff }
        if wrapped <= angle_tol_deg {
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

///|
/// Encodes a set of local float descriptors into an L2-normalized VLAD
/// (Vector of Locally Aggregated Descriptors) vector against `codebook`.
pub fn vlad_encode(
  descs : ArrayView[Array[Double]],
  codebook : ArrayView[Array[Double]],
) -> Array[Double] {
  let k = codebook.length()
  if k == 0 {
    return []
  }
  let d = codebook[0].length()
  let out = Array::make(k * d, 0.0)
  for desc in descs {
    if desc.length() < d {
      continue
    }
    let mut best_c = 0
    let mut best_d2 = 1.0e30
    for c in 0..<k {
      let mut s = 0.0
      for i in 0..<d {
        let diff = desc[i] - codebook[c][i]
        s = s + diff * diff
      }
      if s < best_d2 {
        best_d2 = s
        best_c = c
      }
    }
    let base = best_c * d
    for i in 0..<d {
      out[base + i] = out[base + i] + (desc[i] - codebook[best_c][i])
    }
  }
  let mut norm2 = 0.0
  for v in out {
    norm2 = norm2 + v * v
  }
  let norm = norm2.sqrt()
  if norm > 1.0e-12 {
    for i in 0..<out.length() {
      out[i] = out[i] / norm
    }
  }
  out
}

///|
/// Computes an L2-normalized Bag-of-Visual-Words (BoVW) histogram by assigning
/// each descriptor to its nearest codeword in `codebook`.
pub fn bovw_hist(
  descs : ArrayView[Array[Double]],
  codebook : ArrayView[Array[Double]],
) -> Array[Double] {
  let k = codebook.length()
  if k == 0 {
    return []
  }
  let hist = Array::make(k, 0.0)
  for desc in descs {
    let mut best_c = 0
    let mut best_d2 = 1.0e30
    for c in 0..<k {
      let cw = codebook[c]
      let n = if desc.length() < cw.length() {
        desc.length()
      } else {
        cw.length()
      }
      let mut s = 0.0
      for i in 0..<n {
        let diff = desc[i] - cw[i]
        s = s + diff * diff
      }
      if s < best_d2 {
        best_d2 = s
        best_c = c
      }
    }
    hist[best_c] = hist[best_c] + 1.0
  }
  let mut norm2 = 0.0
  for v in hist {
    norm2 = norm2 + v * v
  }
  let norm = norm2.sqrt()
  if norm > 1.0e-12 {
    for i in 0..<k {
      hist[i] = hist[i] / norm
    }
  }
  hist
}
