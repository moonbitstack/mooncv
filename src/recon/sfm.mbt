// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Multi-view triangulation and lightweight sparse bundle adjustment using `@moonvec/sparse`.

///|
/// Pinhole camera translation and focal parameters for sparse bundle adjustment.
#derive(Eq, @debug.Debug)
pub(all) struct SfmCamera {
  fx : Double
  fy : Double
  cx : Double
  cy : Double
  tx : Double
  ty : Double
  tz : Double
}

///|
/// A 2D observation linking `cam_idx` to 3D track `pt_idx`.
#derive(Eq, @debug.Debug)
pub(all) struct SfmObs {
  cam_idx : Int32
  pt_idx : Int32
  u : Double
  v : Double
}

///|
/// Mean pixel reprojection RMSE across all observations.
pub fn sfm_reprojection_rmse(
  cams : ArrayView[SfmCamera],
  pts : ArrayView[Point3d],
  obs : ArrayView[SfmObs],
) -> Double {
  if obs.is_empty() {
    return 0.0
  }
  let mut se = 0.0
  for o in obs {
    let c = cams[o.cam_idx.to_int()]
    let p = pts[o.pt_idx.to_int()]
    let z = p.z - c.tz
    if z.abs() < 1.0e-9 {
      continue
    }
    let pu = c.fx * (p.x - c.tx) / z + c.cx
    let pv = c.fy * (p.y - c.ty) / z + c.cy
    let du = pu - o.u
    let dv = pv - o.v
    se = se + du * du + dv * dv
  }
  (se / obs.length().to_double()).sqrt()
}

///|
/// Damped Gauss-Newton bundle adjustment refining 3D point positions for fixed
/// pinhole cameras using `@moonvec/sparse` normal equations `(J^T J + lambda I) dx = -J^T r`.
pub fn bundle_adjust_points(
  cams : ArrayView[SfmCamera],
  pts : Array[Point3d],
  obs : ArrayView[SfmObs],
  iters~ : Int32 = 8,
  damping~ : Double = 1.0e-3,
) -> Array[Point3d] {
  let n_pts = pts.length()
  if n_pts == 0 || obs.is_empty() {
    return pts.copy()
  }
  let cur = pts.copy()
  let dim = n_pts * 3
  for _ in 0..<iters.to_int() {
    let coo = @sparse.Coo::new(dim, dim)
    let rhs = Array::make(dim, 0.0)
    for k in 0..<dim {
      coo.push(k, k, damping)
    }
    for o in obs {
      let c = cams[o.cam_idx.to_int()]
      let pi = o.pt_idx.to_int()
      let p = cur[pi]
      let dx = p.x - c.tx
      let dy = p.y - c.ty
      let dz = p.z - c.tz
      if dz.abs() < 1.0e-6 {
        continue
      }
      let inv_z = 1.0 / dz
      let inv_z2 = inv_z * inv_z
      let ru = c.fx * dx * inv_z + c.cx - o.u
      let rv = c.fy * dy * inv_z + c.cy - o.v
      let ju = [c.fx * inv_z, 0.0, -c.fx * dx * inv_z2]
      let jv = [0.0, c.fy * inv_z, -c.fy * dy * inv_z2]
      let base = pi * 3
      for a in 0..<3 {
        rhs[base + a] = rhs[base + a] - (ju[a] * ru + jv[a] * rv)
        for b in 0..<3 {
          coo.push(base + a, base + b, ju[a] * ju[b] + jv[a] * jv[b])
        }
      }
    }
    let step = @sparse.cg(coo.to_csr(), rhs[:], tol=1.0e-8, max_iter=200)
    for i in 0..<n_pts {
      let base = i * 3
      cur[i] = Point3d::new(
        cur[i].x + step[base],
        cur[i].y + step[base + 1],
        cur[i].z + step[base + 2],
      )
    }
  }
  cur
}
