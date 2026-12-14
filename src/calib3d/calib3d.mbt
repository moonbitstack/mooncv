///|
#derive(Eq, @debug.Debug)
pub(all) struct CameraIntrinsics {
  fx : Double
  fy : Double
  cx : Double
  cy : Double
  k1 : Double
  k2 : Double
  p1 : Double
  p2 : Double
  k3 : Double
}

///|
pub fn CameraIntrinsics::new(
  fx~ : Double,
  fy~ : Double,
  cx~ : Double,
  cy~ : Double,
  k1~ : Double = 0.0,
  k2~ : Double = 0.0,
  p1~ : Double = 0.0,
  p2~ : Double = 0.0,
  k3~ : Double = 0.0,
) -> CameraIntrinsics {
  { fx, fy, cx, cy, k1, k2, p1, p2, k3, }
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct Pose {
  rvec : @math64.Vec3
  tvec : @math64.Vec3
  rmat : Array[Double]
}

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
/// Estimate 3x3 homography using normalized DLT + RANSAC.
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
  // Zero out smallest singular value sv[2]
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
/// Undistort 2D pixel coordinates using Brown-Conrady radial + tangential model.
pub fn undistort_points(
  pts : Array[@imgproc.Point2f],
  cam : CameraIntrinsics,
  iters~ : Int32 = 8,
) -> Array[@imgproc.Point2f] {
  let out : Array[@imgproc.Point2f] = []
  for p in pts {
    let xd = (p.x - cam.cx) / cam.fx
    let yd = (p.y - cam.cy) / cam.fy
    let mut x = xd
    let mut y = yd
    for _k = 0; _k < iters.to_int(); _k = _k + 1 {
      let r2 = x * x + y * y
      let r4 = r2 * r2
      let r6 = r4 * r2
      let radial = 1.0 + cam.k1 * r2 + cam.k2 * r4 + cam.k3 * r6
      let dx = 2.0 * cam.p1 * x * y + cam.p2 * (r2 + 2.0 * x * x)
      let dy = cam.p1 * (r2 + 2.0 * y * y) + 2.0 * cam.p2 * x * y
      x = (xd - dx) / radial
      y = (yd - dy) / radial
    }
    out.push({ x: x * cam.fx + cam.cx, y: y * cam.fy + cam.cy, })
  }
  out
}

///|
/// Undistort an entire image using inverse distortion mapping + bilinear remap.
pub fn undistort(
  src : @core.Mat,
  cam : CameraIntrinsics,
) -> @core.Mat raise @core.Refused {
  let h = src.rows
  let w = src.cols
  let mx = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  let my = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y = 0; y < h.to_int(); y = y + 1 {
    for x = 0; x < w.to_int(); x = x + 1 {
      let xn = (x.to_double() - cam.cx) / cam.fx
      let yn = (y.to_double() - cam.cy) / cam.fy
      let r2 = xn * xn + yn * yn
      let r4 = r2 * r2
      let r6 = r4 * r2
      let radial = 1.0 + cam.k1 * r2 + cam.k2 * r4 + cam.k3 * r6
      let xd = xn * radial +
        2.0 * cam.p1 * xn * yn +
        cam.p2 * (r2 + 2.0 * xn * xn)
      let yd = yn * radial +
        cam.p1 * (r2 + 2.0 * yn * yn) +
        2.0 * cam.p2 * xn * yn
      mx.set(y, x, xd * cam.fx + cam.cx)
      my.set(y, x, yd * cam.fy + cam.cy)
    }
  }
  @imgproc.remap(src, mx, my, interp=@imgproc.Bilinear)
}

///|
/// Planar/DLT Perspective-n-Point camera pose estimation.
pub fn solve_pnp(
  obj_pts : Array[@math64.Vec3],
  img_pts : Array[@imgproc.Point2f],
  cam : CameraIntrinsics,
) -> Pose raise @core.Refused {
  let n = obj_pts.length()
  if n < 4 || n != img_pts.length() {
    raise @core.Shape("solve_pnp requires >= 4 3D-2D point correspondences")
  }
  let norm_img = undistort_points(img_pts, cam)
  let p2d_src : Array[@imgproc.Point2f] = []
  let p2d_dst : Array[@imgproc.Point2f] = []
  for i = 0; i < n; i = i + 1 {
    p2d_src.push({ x: obj_pts[i].x, y: obj_pts[i].y, })
    p2d_dst.push({
      x: (norm_img[i].x - cam.cx) / cam.fx,
      y: (norm_img[i].y - cam.cy) / cam.fy,
    })
  }
  let (h, _) = find_homography(p2d_src, p2d_dst)
  let c1 = @math64.Vec3::new(h[0], h[3], h[6])
  let c2 = @math64.Vec3::new(h[1], h[4], h[7])
  let t0 = @math64.Vec3::new(h[2], h[5], h[8])
  let n1 = c1.length()
  let n2 = c2.length()
  let scale = 0.5 * (n1 + n2)
  if scale < 1.0e-12 {
    raise @core.Singular("degenerate PnP geometry")
  }
  let mut r1 = c1.scale(1.0 / n1)
  let mut r2 = c2.scale(1.0 / n2)
  let mut t = t0.scale(1.0 / scale)
  if t.z < 0.0 {
    r1 = r1.scale(-1.0)
    r2 = r2.scale(-1.0)
    t = t.scale(-1.0)
  }
  let r3 = r1.cross(r2).normalize()
  let r2_ortho = r3.cross(r1).normalize()
  let rmat = [
    r1.x,
    r2_ortho.x,
    r3.x,
    r1.y,
    r2_ortho.y,
    r3.y,
    r1.z,
    r2_ortho.z,
    r3.z,
  ]
  let trace = rmat[0] + rmat[4] + rmat[8]
  let raw_cos = (trace - 1.0) * 0.5
  let cos_a = if raw_cos < -1.0 {
    -1.0
  } else if raw_cos > 1.0 {
    1.0
  } else {
    raw_cos
  }
  let ang = @math.acos(cos_a)
  let rvec = if ang.abs() < 1.0e-9 {
    @math64.Vec3::new(0.0, 0.0, 0.0)
  } else {
    let k = ang / (2.0 * @math.sin(ang))
    @math64.Vec3::new(
      (rmat[7] - rmat[5]) * k,
      (rmat[2] - rmat[6]) * k,
      (rmat[3] - rmat[1]) * k,
    )
  }
  { rvec, tvec: t, rmat, }
}

///|
pub fn reprojection_error(
  obj_pts : Array[@math64.Vec3],
  img_pts : Array[@imgproc.Point2f],
  pose : Pose,
  cam : CameraIntrinsics,
) -> Double raise @core.Refused {
  if obj_pts.length() == 0 || obj_pts.length() != img_pts.length() {
    raise @core.Shape("reprojection_error point length mismatch")
  }
  let r = pose.rmat
  let t = pose.tvec
  let mut sum_sq = 0.0
  for i = 0; i < obj_pts.length(); i = i + 1 {
    let p = obj_pts[i]
    let xc = r[0] * p.x + r[1] * p.y + r[2] * p.z + t.x
    let yc = r[3] * p.x + r[4] * p.y + r[5] * p.z + t.y
    let zc = r[6] * p.x + r[7] * p.y + r[8] * p.z + t.z
    let u = cam.fx * (xc / zc) + cam.cx
    let v = cam.fy * (yc / zc) + cam.cy
    let du = u - img_pts[i].x
    let dv = v - img_pts[i].y
    sum_sq = sum_sq + du * du + dv * dv
  }
  (sum_sq / obj_pts.length().to_double()).sqrt()
}

///|
/// Block-matching stereo disparity map (SAD).
pub fn stereo_disparity_bm(
  left : @core.Mat,
  right : @core.Mat,
  num_disparities~ : Int32 = 16,
  block_size~ : Int32 = 5,
) -> @core.Mat raise @core.Refused {
  if left.rows != right.rows || left.cols != right.cols {
    raise @core.Shape("left and right images must match")
  }
  let h = left.rows.to_int()
  let w = left.cols.to_int()
  let half = block_size.to_int() / 2
  let disp = @core.Mat::zeros(left.rows, left.cols, channels=1, depth=@core.F64)
  for y = half; y < h - half; y = y + 1 {
    for x = half + num_disparities.to_int(); x < w - half; x = x + 1 {
      let mut best_d = 0
      let mut best_sad = 1.0e18
      for d = 0; d < num_disparities.to_int(); d = d + 1 {
        let mut sad = 0.0
        for ky = -half; ky <= half; ky = ky + 1 {
          for kx = -half; kx <= half; kx = kx + 1 {
            let lv = left.at(y + ky, x + kx)
            let rv = right.at(y + ky, x + kx - d)
            sad = sad + (lv - rv).abs()
          }
        }
        if sad < best_sad {
          best_sad = sad
          best_d = d
        }
      }
      disp.set(y, x, best_d.to_double())
    }
  }
  disp
}
