// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Panorama vs planar scan stitching modes and horizon wave correction.

///|
/// High-level stitching geometry model.
#derive(Eq, @debug.Debug)
pub(all) enum StitchMode {
  Panorama
  Scans
}

///|
/// Computes horizon-leveling tilt offsets from a sequence of camera yaw/pitch
/// angle pairs `(yaw, pitch)` by removing linear drift across the sequence.
pub fn wave_correct(
  angles : ArrayView[(Double, Double)],
) -> Array[(Double, Double)] {
  let n = angles.length()
  if n <= 1 {
    let out : Array[(Double, Double)] = []
    for a in angles {
      out.push(a)
    }
    return out
  }
  let mut mean_pitch = 0.0
  for a in angles {
    mean_pitch = mean_pitch + a.1
  }
  mean_pitch = mean_pitch / n.to_double()
  let mut sum_x = 0.0
  let mut sum_y = 0.0
  let mut sum_xx = 0.0
  let mut sum_xy = 0.0
  for i in 0..<n {
    let x = i.to_double()
    let y = angles[i].1 - mean_pitch
    sum_x = sum_x + x
    sum_y = sum_y + y
    sum_xx = sum_xx + x * x
    sum_xy = sum_xy + x * y
  }
  let denom = n.to_double() * sum_xx - sum_x * sum_x
  let slope = if denom.abs() > 1.0e-12 {
    (n.to_double() * sum_xy - sum_x * sum_y) / denom
  } else {
    0.0
  }
  let intercept = (sum_y - slope * sum_x) / n.to_double()
  let out : Array[(Double, Double)] = []
  for i in 0..<n {
    let x = i.to_double()
    let residual = angles[i].1 - (mean_pitch + slope * x + intercept)
    out.push((angles[i].0, residual))
  }
  out
}

///|
/// End-to-end two-frame horizontal stitch applying gain compensation, seam
/// finding, and blending according to `mode`.
pub fn stitch_pair(
  left : @core.Mat,
  right : @core.Mat,
  overlap : Int32,
  mode~ : StitchMode = Panorama,
  bands~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  let (_, right_adj) = compensate_gain(left, right, overlap)
  match mode {
    Scans => {
      let seam = find_seam_dp(left, right_adj, overlap)
      blend_along_seam_x(left, right_adj, overlap, seam[:])
    }
    Panorama => multi_band_blend_x(left, right_adj, overlap, bands~)
  }
}

///|
/// Partitions an unordered image collection into connected panorama subsets
/// given pairwise match edges `(img_i, img_j)`.
pub fn find_connected_subsets(
  num_images : Int32,
  edges : ArrayView[(Int32, Int32)],
) -> Array[Array[Int32]] {
  let n = num_images.to_int()
  if n <= 0 {
    return []
  }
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
  for e in edges {
    let a = e.0.to_int()
    let b = e.1.to_int()
    if a >= 0 && a < n && b >= 0 && b < n {
      let ra = find(parent, a)
      let rb = find(parent, b)
      if ra != rb {
        parent[rb] = ra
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

///|
/// Sequentially stitches a list of horizontally overlapping frames using
/// `mode` and per-seam overlap widths.
pub fn stitch_panorama(
  images : ArrayView[@core.Mat],
  overlaps : ArrayView[Int32],
  mode~ : StitchMode = Panorama,
  bands~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  if images.length() == 0 {
    raise @core.Shape("stitch_panorama requires at least one image")
  }
  let mut acc = images[0]
  for i in 1..<images.length() {
    let ov = if i - 1 < overlaps.length() { overlaps[i - 1] } else { 0 }
    acc = stitch_pair(acc, images[i], ov, mode~, bands~)
  }
  acc
}

///|
/// Groups matched image indices into panorama clusters containing at least
/// `min_group_size` images.
pub fn find_panorama_groups(
  num_images : Int32,
  edges : ArrayView[(Int32, Int32)],
  min_group_size~ : Int32 = 2,
) -> Array[Array[Int32]] {
  let groups = find_connected_subsets(num_images, edges)
  let out : Array[Array[Int32]] = []
  for g in groups {
    if g.length() >= min_group_size.to_int() {
      out.push(g)
    }
  }
  out
}
