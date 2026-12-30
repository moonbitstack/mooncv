// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Rigid 6-DoF point-to-point Iterative Closest Point (ICP) registration via
// Kabsch SVD alignment with proper-rotation (`det(R) = +1`) enforcement.

///|
/// Result of rigid ICP alignment between a source and target point cloud.
#derive(Eq, @debug.Debug)
pub(all) struct IcpResult {
  rotation : Array[Double]
  translation : Point3d
  rmse : Double
  iterations : Int32
}

///|
fn mat3_mul(a : Array[Double], b : Array[Double]) -> Array[Double] {
  let out = Array::make(9, 0.0)
  for i in 0..<3 {
    for j in 0..<3 {
      let mut s = 0.0
      for k in 0..<3 {
        s = s + a[i * 3 + k] * b[k * 3 + j]
      }
      out[i * 3 + j] = s
    }
  }
  out
}

///|
fn mat3_det(m : Array[Double]) -> Double {
  m[0] * (m[4] * m[8] - m[5] * m[7]) -
  m[1] * (m[3] * m[8] - m[5] * m[6]) +
  m[2] * (m[3] * m[7] - m[4] * m[6])
}

///|
fn mat3_apply(r : Array[Double], p : Point3d) -> Point3d {
  Point3d::new(
    r[0] * p.x + r[1] * p.y + r[2] * p.z,
    r[3] * p.x + r[4] * p.y + r[5] * p.z,
    r[6] * p.x + r[7] * p.y + r[8] * p.z,
  )
}

///|
/// Runs 6-DoF rigid point-to-point ICP alignment (Kabsch SVD step per iteration)
/// for up to `max_iters` steps, stopping when delta RMSE drops below `tol`.
pub fn icp_align(
  src : PointCloud,
  dst : PointCloud,
  max_iters~ : Int32 = 20,
  tol~ : Double = 1.0e-6,
) -> IcpResult raise @core.Refused {
  if src.points.is_empty() || dst.points.is_empty() {
    raise @core.Shape("icp_align requires non-empty source and target clouds")
  }
  let mut r_tot = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
  let mut tx = 0.0
  let mut ty = 0.0
  let mut tz = 0.0
  let mut prev_rmse = 1.0e300
  let mut iters = 0
  let inv_n = 1.0 / src.points.length().to_double()
  for it in 1..<=max_iters {
    iters = it
    let matched_p : Array[Point3d] = []
    let matched_q : Array[Point3d] = []
    let mut err_sum = 0.0
    for p in src.points {
      let rp = mat3_apply(r_tot, p)
      let px = rp.x + tx
      let py = rp.y + ty
      let pz = rp.z + tz
      let mut best_d2 = 1.0e300
      let mut best_q = dst.points[0]
      for q in dst.points {
        let dx = px - q.x
        let dy = py - q.y
        let dz = pz - q.z
        let d2 = dx * dx + dy * dy + dz * dz
        if d2 < best_d2 {
          best_d2 = d2
          best_q = q
        }
      }
      matched_p.push(Point3d::new(px, py, pz))
      matched_q.push(best_q)
      err_sum = err_sum + best_d2
    }
    let rmse = (err_sum * inv_n).sqrt()
    // Centroids of current transformed source and matched target points
    let mut pmx = 0.0
    let mut pmy = 0.0
    let mut pmz = 0.0
    let mut qmx = 0.0
    let mut qmy = 0.0
    let mut qmz = 0.0
    for i in 0..<matched_p.length() {
      pmx = pmx + matched_p[i].x
      pmy = pmy + matched_p[i].y
      pmz = pmz + matched_p[i].z
      qmx = qmx + matched_q[i].x
      qmy = qmy + matched_q[i].y
      qmz = qmz + matched_q[i].z
    }
    pmx = pmx * inv_n
    pmy = pmy * inv_n
    pmz = pmz * inv_n
    qmx = qmx * inv_n
    qmy = qmy * inv_n
    qmz = qmz * inv_n
    // Cross-covariance H = sum (p - pm)(q - qm)^T
    let cov = Array::make(9, 0.0)
    for i in 0..<matched_p.length() {
      let px = matched_p[i].x - pmx
      let py = matched_p[i].y - pmy
      let pz = matched_p[i].z - pmz
      let qx = matched_q[i].x - qmx
      let qy = matched_q[i].y - qmy
      let qz = matched_q[i].z - qmz
      cov[0] = cov[0] + px * qx
      cov[1] = cov[1] + px * qy
      cov[2] = cov[2] + px * qz
      cov[3] = cov[3] + py * qx
      cov[4] = cov[4] + py * qy
      cov[5] = cov[5] + py * qz
      cov[6] = cov[6] + pz * qx
      cov[7] = cov[7] + pz * qy
      cov[8] = cov[8] + pz * qz
    }
    let h_mat = @moonvec.from_doubles(cov, [3, 3]) catch {
      _ => raise @core.Runtime("moonvec::from_doubles failed")
    }
    let (u, _, vt) = @linalg.svd(h_mat) catch {
      _ => raise @core.Singular("SVD failed in ICP")
    }
    let uv = u.to_doubles() catch {
      _ => raise @core.Runtime("to_doubles failed")
    }
    let vtv = vt.to_doubles() catch {
      _ => raise @core.Runtime("to_doubles failed")
    }
    // R = V * U^T
    let v = [
      vtv[0],
      vtv[3],
      vtv[6],
      vtv[1],
      vtv[4],
      vtv[7],
      vtv[2],
      vtv[5],
      vtv[8],
    ]
    let ut = [uv[0], uv[3], uv[6], uv[1], uv[4], uv[7], uv[2], uv[5], uv[8]]
    let mut r_step = mat3_mul(v, ut)
    if mat3_det(r_step) < 0.0 {
      let v_fix = [v[0], v[1], -v[2], v[3], v[4], -v[5], v[6], v[7], -v[8]]
      r_step = mat3_mul(v_fix, ut)
    }
    // Update composite transform: x' = r_step * (r_tot * x + t) + (qm - r_step * pm)
    let r_pm = mat3_apply(r_step, Point3d::new(pmx, pmy, pmz))
    let r_t = mat3_apply(r_step, Point3d::new(tx, ty, tz))
    r_tot = mat3_mul(r_step, r_tot)
    tx = r_t.x + (qmx - r_pm.x)
    ty = r_t.y + (qmy - r_pm.y)
    tz = r_t.z + (qmz - r_pm.z)
    if (prev_rmse - rmse).abs() < tol {
      return {
        rotation: r_tot,
        translation: Point3d::new(tx, ty, tz),
        rmse,
        iterations: iters,
      }
    }
    prev_rmse = rmse
  }
  {
    rotation: r_tot,
    translation: Point3d::new(tx, ty, tz),
    rmse: prev_rmse,
    iterations: iters,
  }
}

///|
/// Explicit alias for 6-DoF rigid point-to-point ICP alignment (rotation +
/// translation via Kabsch SVD with `det(R) = +1`).
pub fn icp_align_6dof(
  src : PointCloud,
  dst : PointCloud,
  max_iters~ : Int32 = 20,
  tol~ : Double = 1.0e-6,
) -> IcpResult raise @core.Refused {
  icp_align(src, dst, max_iters~, tol~)
}
