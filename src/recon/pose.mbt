// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Rigid 3D point-to-point Iterative Closest Point (ICP) registration returning
// alignment RMSE and translation shift.

///|
/// Result of rigid ICP alignment between a source and target point cloud.
#derive(Eq, @debug.Debug)
pub(all) struct IcpResult {
  translation : Point3d
  rmse : Double
  iterations : Int32
}

///|
/// Runs translation-and-correspondence point-to-point ICP alignment for up to
/// `max_iters` steps, stopping when delta RMSE drops below `tol`.
pub fn icp_align(
  src : PointCloud,
  dst : PointCloud,
  max_iters~ : Int32 = 20,
  tol~ : Double = 1.0e-6,
) -> IcpResult raise @core.Refused {
  if src.points.is_empty() || dst.points.is_empty() {
    raise @core.Shape("icp_align requires non-empty source and target clouds")
  }
  let mut tx = 0.0
  let mut ty = 0.0
  let mut tz = 0.0
  let mut prev_rmse = 1.0e300
  let mut iters = 0
  for it in 1..<=max_iters {
    iters = it
    let mut dsx = 0.0
    let mut dsy = 0.0
    let mut dsz = 0.0
    let mut err_sum = 0.0
    for p in src.points {
      let px = p.x + tx
      let py = p.y + ty
      let pz = p.z + tz
      let mut best_d2 = 1.0e300
      let mut bx = dst.points[0].x
      let mut by = dst.points[0].y
      let mut bz = dst.points[0].z
      for q in dst.points {
        let dx = px - q.x
        let dy = py - q.y
        let dz = pz - q.z
        let d2 = dx * dx + dy * dy + dz * dz
        if d2 < best_d2 {
          best_d2 = d2
          bx = q.x
          by = q.y
          bz = q.z
        }
      }
      dsx = dsx + (bx - px)
      dsy = dsy + (by - py)
      dsz = dsz + (bz - pz)
      err_sum = err_sum + best_d2
    }
    let inv = 1.0 / src.points.length().to_double()
    tx = tx + dsx * inv
    ty = ty + dsy * inv
    tz = tz + dsz * inv
    let rmse = (err_sum * inv).sqrt()
    if (prev_rmse - rmse).abs() < tol {
      return { translation: Point3d::new(tx, ty, tz), rmse, iterations: iters, }
    }
    prev_rmse = rmse
  }
  { translation: Point3d::new(tx, ty, tz), rmse: prev_rmse, iterations: iters, }
}
