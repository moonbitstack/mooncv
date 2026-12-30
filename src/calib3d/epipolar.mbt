// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Two-view epipolar geometry: normalized DLT homography with RANSAC, 8-point
// fundamental matrix, essential matrix, and linear DLT triangulation.

///|
fn normalize_points_2d(
  pts : Array[@imgproc.Point2f],
) -> (Array[@imgproc.Point2f], Array[Double]) {
  let n = pts.length().to_double()
  let mut mx = 0.0
  let mut my = 0.0
  for p in pts {
    mx = mx + p.x
    my = my + p.y
  }
  mx = mx / n
  my = my / n
  let mut mean_d = 0.0
  for p in pts {
    let dx = p.x - mx
    let dy = p.y - my
    mean_d = mean_d + (dx * dx + dy * dy).sqrt()
  }
  mean_d = mean_d / n
  let s = if mean_d < 1.0e-12 { 1.0 } else { 2.0.sqrt() / mean_d }
  let norm : Array[@imgproc.Point2f] = []
  for p in pts {
    norm.push({ x: (p.x - mx) * s, y: (p.y - my) * s, })
  }
  let t = [s, 0.0, -s * mx, 0.0, s, -s * my, 0.0, 0.0, 1.0]
  (norm, t)
}

///|
fn mul_3x3(a : Array[Double], b : Array[Double]) -> Array[Double] {
  let out = Array::make(9, 0.0)
  for i = 0; i < 3; i = i + 1 {
    for j = 0; j < 3; j = j + 1 {
      let mut s = 0.0
      for k = 0; k < 3; k = k + 1 {
        s = s + a[i * 3 + k] * b[k * 3 + j]
      }
      out[i * 3 + j] = s
    }
  }
  out
}

///|
fn invert_3x3_mat(h : Array[Double]) -> Array[Double] raise @core.Refused {
  let a = h[0]
  let b = h[1]
  let c = h[2]
  let d = h[3]
  let e = h[4]
  let f = h[5]
  let g = h[6]
  let hv = h[7]
  let i = h[8]
  let c00 = e * i - f * hv
  let c01 = -(d * i - f * g)
  let c02 = d * hv - e * g
  let c10 = -(b * i - c * hv)
  let c11 = a * i - c * g
  let c12 = -(a * hv - b * g)
  let c20 = b * f - c * e
  let c21 = -(a * f - c * d)
  let c22 = a * e - b * d
  let det = a * c00 + b * c01 + c * c02
  if det.abs() < 1.0e-12 {
    raise @core.Singular("singular 3x3 matrix")
  }
  [
    c00 / det,
    c10 / det,
    c20 / det,
    c01 / det,
    c11 / det,
    c21 / det,
    c02 / det,
    c12 / det,
    c22 / det,
  ]
}

///|
fn smallest_right_singular_9(
  rows : Array[Array[Double]],
) -> Array[Double] raise @core.Refused {
  let ata = Array::make(81, 0.0)
  for r in rows {
    for i = 0; i < 9; i = i + 1 {
      for j = 0; j < 9; j = j + 1 {
        ata[i * 9 + j] = ata[i * 9 + j] + r[i] * r[j]
      }
    }
  }
  let m = @moonvec.from_doubles(ata, [9, 9]) catch {
    _ => raise @core.Runtime("moonvec::from_doubles failed")
  }
  let (_, _, vt) = @linalg.svd(m) catch {
    _ => raise @core.Singular("SVD failed in DLT")
  }
  let vflat = vt.to_doubles() catch {
    _ => raise @core.Runtime("to_doubles failed")
  }
  let h : Array[Double] = []
  for j = 0; j < 9; j = j + 1 {
    h.push(vflat[8 * 9 + j])
  }
  h
}

///|
fn dlt_homography(
  src : Array[@imgproc.Point2f],
  dst : Array[@imgproc.Point2f],
) -> Array[Double] raise @core.Refused {
  let (ns, ts) = normalize_points_2d(src)
  let (nd, td) = normalize_points_2d(dst)
  let rows : Array[Array[Double]] = []
  for i = 0; i < ns.length(); i = i + 1 {
    let x = ns[i].x
    let y = ns[i].y
    let u = nd[i].x
    let v = nd[i].y
    rows.push([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
    rows.push([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
  }
  let h_norm = smallest_right_singular_9(rows)
  let td_inv = invert_3x3_mat(td)
  let h = mul_3x3(td_inv, mul_3x3(h_norm, ts))
  let scale = if h[8].abs() > 1.0e-12 { h[8] } else { 1.0 }
  for i = 0; i < 9; i = i + 1 {
    h[i] = h[i] / scale
  }
  h
}

///|
fn homography_reproj_err(
  h : Array[Double],
  p : @imgproc.Point2f,
  q : @imgproc.Point2f,
) -> Double {
  let denom = h[6] * p.x + h[7] * p.y + h[8]
  if denom.abs() < 1.0e-12 {
    return 1.0e18
  }
  let px = (h[0] * p.x + h[1] * p.y + h[2]) / denom
  let py = (h[3] * p.x + h[4] * p.y + h[5]) / denom
  let dx = px - q.x
  let dy = py - q.y
  (dx * dx + dy * dy).sqrt()
}

///|
/// Estimates a 3x3 homography using normalized DLT + RANSAC.
pub fn find_homography(
  src_pts : Array[@imgproc.Point2f],
  dst_pts : Array[@imgproc.Point2f],
  ransac_thresh~ : Double = 3.0,
  max_iters~ : Int32 = 200,
) -> (Array[Double], Array[Bool]) raise @core.Refused {
  let n = src_pts.length()
  if n < 4 || n != dst_pts.length() {
    raise @core.Shape("find_homography requires >= 4 matched point pairs")
  }
  if n == 4 {
    let h = dlt_homography(src_pts, dst_pts)
    return (h, Array::make(4, true))
  }
  let mut best_inliers = Array::make(n, false)
  let mut best_count = -1
  let mut best_h = dlt_homography(
    src_pts[:4].to_owned(),
    dst_pts[:4].to_owned(),
  )
  let mut seed = 1337
  for _iter = 0; _iter < max_iters.to_int(); _iter = _iter + 1 {
    let idxs : Array[Int32] = []
    let mut tries = 0
    while idxs.length() < 4 && tries < 64 {
      seed = (seed * 1103515245 + 12345) & 0x7fffffff
      let cand = seed % n
      let mut dup = false
      for k in idxs {
        if k == cand {
          dup = true
        }
      }
      if !dup {
        idxs.push(cand)
      }
      tries = tries + 1
    }
    if idxs.length() < 4 {
      continue
    }
    let s4 = [
      src_pts[idxs[0]],
      src_pts[idxs[1]],
      src_pts[idxs[2]],
      src_pts[idxs[3]],
    ]
    let d4 = [
      dst_pts[idxs[0]],
      dst_pts[idxs[1]],
      dst_pts[idxs[2]],
      dst_pts[idxs[3]],
    ]
    let h_cand = dlt_homography(s4, d4) catch { _ => continue }
    let inliers = Array::make(n, false)
    let mut cnt = 0
    for i = 0; i < n; i = i + 1 {
      let err = homography_reproj_err(h_cand, src_pts[i], dst_pts[i])
      if err <= ransac_thresh {
        inliers[i] = true
        cnt = cnt + 1
      }
    }
    if cnt > best_count {
      best_count = cnt
      best_inliers = inliers
      best_h = h_cand
    }
  }
  if best_count >= 4 {
    let in_s : Array[@imgproc.Point2f] = []
    let in_d : Array[@imgproc.Point2f] = []
    for i = 0; i < n; i = i + 1 {
      if best_inliers[i] {
        in_s.push(src_pts[i])
        in_d.push(dst_pts[i])
      }
    }
    let refined = dlt_homography(in_s, in_d) catch { _ => best_h }
    return (refined, best_inliers)
  }
  (best_h, best_inliers)
}

///|
/// Normalized 8-point fundamental matrix with rank-2 enforcement.
pub fn find_fundamental_mat(
  pts1 : Array[@imgproc.Point2f],
  pts2 : Array[@imgproc.Point2f],
) -> Array[Double] raise @core.Refused {
  let n = pts1.length()
  if n < 8 || n != pts2.length() {
    raise @core.Shape("find_fundamental_mat requires >= 8 matched point pairs")
  }
  let (n1, t1) = normalize_points_2d(pts1)
  let (n2, t2) = normalize_points_2d(pts2)
  let rows : Array[Array[Double]] = []
  for i = 0; i < n; i = i + 1 {
    let x1 = n1[i].x
    let y1 = n1[i].y
    let x2 = n2[i].x
    let y2 = n2[i].y
    rows.push([x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1.0])
  }
  let f0 = smallest_right_singular_9(rows)
  let f_mat = @moonvec.from_doubles(f0, [3, 3]) catch {
    _ => raise @core.Runtime("moonvec::from_doubles failed")
  }
  let (u, s, vt) = @linalg.svd(f_mat) catch {
    _ => raise @core.Singular("SVD failed in fundamental matrix")
  }
  let sv = s.to_doubles() catch {
    _ => raise @core.Runtime("to_doubles failed")
  }
  let uv = u.to_doubles() catch {
    _ => raise @core.Runtime("to_doubles failed")
  }
  let vtv = vt.to_doubles() catch {
    _ => raise @core.Runtime("to_doubles failed")
  }
  let f_rank2 = Array::make(9, 0.0)
  for i = 0; i < 3; i = i + 1 {
    for j = 0; j < 3; j = j + 1 {
      f_rank2[i * 3 + j] = uv[i * 3 + 0] * sv[0] * vtv[0 * 3 + j] +
        uv[i * 3 + 1] * sv[1] * vtv[1 * 3 + j]
    }
  }
  let t2t = [t2[0], t2[3], t2[6], t2[1], t2[4], t2[7], t2[2], t2[5], t2[8]]
  mul_3x3(t2t, mul_3x3(f_rank2, t1))
}

///|
/// Computes the essential matrix `E = K^T F K` with equal-singular-value
/// `(s, s, 0)` projection for calibrated pinhole correspondences.
pub fn find_essential_mat(
  pts1 : Array[@imgproc.Point2f],
  pts2 : Array[@imgproc.Point2f],
  cam : CameraIntrinsics,
) -> Array[Double] raise @core.Refused {
  let f = find_fundamental_mat(pts1, pts2)
  let k = [cam.fx, 0.0, cam.cx, 0.0, cam.fy, cam.cy, 0.0, 0.0, 1.0]
  let kt = [k[0], k[3], k[6], k[1], k[4], k[7], k[2], k[5], k[8]]
  let raw_e = mul_3x3(kt, mul_3x3(f, k))
  let em = @moonvec.from_doubles(raw_e, [3, 3]) catch {
    _ => raise @core.Runtime("moonvec::from_doubles failed")
  }
  let (u, s, vt) = @linalg.svd(em) catch {
    _ => raise @core.Singular("SVD failed in essential matrix")
  }
  let sv = s.to_doubles() catch {
    _ => raise @core.Runtime("to_doubles failed")
  }
  let uv = u.to_doubles() catch {
    _ => raise @core.Runtime("to_doubles failed")
  }
  let vtv = vt.to_doubles() catch {
    _ => raise @core.Runtime("to_doubles failed")
  }
  let avg = 0.5 * (sv[0] + sv[1])
  let out = Array::make(9, 0.0)
  for i = 0; i < 3; i = i + 1 {
    for j = 0; j < 3; j = j + 1 {
      out[i * 3 + j] = avg *
        (uv[i * 3 + 0] * vtv[0 * 3 + j] + uv[i * 3 + 1] * vtv[1 * 3 + j])
    }
  }
  out
}

///|
/// Two-view linear DLT triangulation solving `A X = 0` for a pair of `3x4`
/// projection matrices and corresponding image observations.
pub fn triangulate_dlt(
  p1 : Array[Double],
  p2 : Array[Double],
  pt1 : @imgproc.Point2f,
  pt2 : @imgproc.Point2f,
) -> @math64.Vec3 raise @core.Refused {
  if p1.length() != 12 || p2.length() != 12 {
    raise @core.Shape(
      "triangulate_dlt expects 3x4 row-major projection matrices",
    )
  }
  let rows = [
    [
      pt1.x * p1[8] - p1[0],
      pt1.x * p1[9] - p1[1],
      pt1.x * p1[10] - p1[2],
      pt1.x * p1[11] - p1[3],
    ],
    [
      pt1.y * p1[8] - p1[4],
      pt1.y * p1[9] - p1[5],
      pt1.y * p1[10] - p1[6],
      pt1.y * p1[11] - p1[7],
    ],
    [
      pt2.x * p2[8] - p2[0],
      pt2.x * p2[9] - p2[1],
      pt2.x * p2[10] - p2[2],
      pt2.x * p2[11] - p2[3],
    ],
    [
      pt2.y * p2[8] - p2[4],
      pt2.y * p2[9] - p2[5],
      pt2.y * p2[10] - p2[6],
      pt2.y * p2[11] - p2[7],
    ],
  ]
  let ata = Array::make(16, 0.0)
  for r in rows {
    for i in 0..<4 {
      for j in 0..<4 {
        ata[i * 4 + j] = ata[i * 4 + j] + r[i] * r[j]
      }
    }
  }
  let m = @moonvec.from_doubles(ata, [4, 4]) catch {
    _ => raise @core.Runtime("moonvec::from_doubles failed")
  }
  let (_, _, vt) = @linalg.svd(m) catch {
    _ => raise @core.Singular("SVD failed in triangulation")
  }
  let v = vt.to_doubles() catch {
    _ => raise @core.Runtime("to_doubles failed")
  }
  let w = if v[15].abs() > 1.0e-12 { v[15] } else { 1.0 }
  @math64.Vec3::new(v[12] / w, v[13] / w, v[14] / w)
}

///|
/// First-order Sampson correction projecting correspondence pairs `(p1, p2)`
/// closer to the epipolar constraint `p2^T F p1 = 0`.
pub fn correct_matches(
  f : Array[Double],
  pts1 : Array[@imgproc.Point2f],
  pts2 : Array[@imgproc.Point2f],
) -> (Array[@imgproc.Point2f], Array[@imgproc.Point2f]) raise @core.Refused {
  if f.length() != 9 || pts1.length() != pts2.length() {
    raise @core.Shape("correct_matches requires 3x3 F and matched point counts")
  }
  let o1 : Array[@imgproc.Point2f] = []
  let o2 : Array[@imgproc.Point2f] = []
  for i in 0..<pts1.length() {
    let p1 = pts1[i]
    let p2 = pts2[i]
    let l2x = f[0] * p1.x + f[1] * p1.y + f[2]
    let l2y = f[3] * p1.x + f[4] * p1.y + f[5]
    let l2z = f[6] * p1.x + f[7] * p1.y + f[8]
    let l1x = f[0] * p2.x + f[3] * p2.y + f[6]
    let l1y = f[1] * p2.x + f[4] * p2.y + f[7]
    let err = p2.x * l2x + p2.y * l2y + l2z
    let den = l1x * l1x + l1y * l1y + l2x * l2x + l2y * l2y
    let s = if den > 1.0e-12 { err / den } else { 0.0 }
    o1.push({ x: p1.x - s * l1x, y: p1.y - s * l1y, })
    o2.push({ x: p2.x - s * l2x, y: p2.y - s * l2y, })
  }
  (o1, o2)
}
