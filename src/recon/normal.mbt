// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Surface normal estimation via local PCA and RANSAC/USAC 3D plane fitting.

///|
/// Computes the smallest eigenvector of a symmetric 3x3 matrix via Jacobi rotations.
fn smallest_eigvec3(
  xx : Double,
  xy : Double,
  xz : Double,
  yy : Double,
  yz : Double,
  zz : Double,
) -> Point3d {
  let a = [xx, xy, xz, xy, yy, yz, xz, yz, zz]
  let v = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
  for _ in 0..<15 {
    let mut p = 0
    let mut q = 1
    let mut mx = a[1].abs()
    if a[2].abs() > mx {
      p = 0
      q = 2
      mx = a[2].abs()
    }
    if a[5].abs() > mx {
      p = 1
      q = 2
      mx = a[5].abs()
    }
    if mx < 1.0e-15 {
      break
    }
    let app = a[p * 3 + p]
    let aqq = a[q * 3 + q]
    let apq = a[p * 3 + q]
    let phi = 0.5 * @math.atan2(2.0 * apq, aqq - app)
    let c = @math.cos(phi)
    let s = @math.sin(phi)
    for r in 0..<3 {
      let arp = a[r * 3 + p]
      let arq = a[r * 3 + q]
      a[r * 3 + p] = c * arp - s * arq
      a[r * 3 + q] = s * arp + c * arq
    }
    for r in 0..<3 {
      let apr = a[p * 3 + r]
      let aqr = a[q * 3 + r]
      a[p * 3 + r] = c * apr - s * aqr
      a[q * 3 + r] = s * apr + c * aqr
    }
    for r in 0..<3 {
      let vrp = v[r * 3 + p]
      let vrq = v[r * 3 + q]
      v[r * 3 + p] = c * vrp - s * vrq
      v[r * 3 + q] = s * vrp + c * vrq
    }
  }
  let mut min_i = 0
  if a[4] < a[0] {
    min_i = 1
  }
  if a[8] < a[min_i * 4] {
    min_i = 2
  }
  let nx = v[min_i]
  let ny = v[3 + min_i]
  let nz = v[6 + min_i]
  let len = (nx * nx + ny * ny + nz * nz).sqrt()
  if len < 1.0e-12 {
    Point3d::new(0.0, 0.0, 1.0)
  } else {
    Point3d::new(nx / len, ny / len, nz / len)
  }
}

///|
/// Estimates unit surface normals via local PCA over the `k` nearest neighbors.
pub fn PointCloud::estimate_normals(
  self : PointCloud,
  k~ : Int32 = 6,
) -> Array[Point3d] raise @core.Refused {
  if k < 3 {
    raise @core.Shape("estimate_normals requires k >= 3")
  }
  let n = self.points.length()
  let out : Array[Point3d] = []
  let kk = if k.to_int() < n { k.to_int() } else { n }
  for i in 0..<n {
    let pi = self.points[i]
    let idxs = Array::makei(n, fn(j) { j })
    idxs.sort_by(fn(a, b) {
      let pa = self.points[a]
      let pb = self.points[b]
      let da = (pa.x - pi.x) * (pa.x - pi.x) +
        (pa.y - pi.y) * (pa.y - pi.y) +
        (pa.z - pi.z) * (pa.z - pi.z)
      let db = (pb.x - pi.x) * (pb.x - pi.x) +
        (pb.y - pi.y) * (pb.y - pi.y) +
        (pb.z - pi.z) * (pb.z - pi.z)
      da.compare(db)
    })
    let mut mx = 0.0
    let mut my = 0.0
    let mut mz = 0.0
    for t in 0..<kk {
      let p = self.points[idxs[t]]
      mx = mx + p.x
      my = my + p.y
      mz = mz + p.z
    }
    let inv = 1.0 / kk.to_double()
    mx = mx * inv
    my = my * inv
    mz = mz * inv
    let mut cxx = 0.0
    let mut cxy = 0.0
    let mut cxz = 0.0
    let mut cyy = 0.0
    let mut cyz = 0.0
    let mut czz = 0.0
    for t in 0..<kk {
      let p = self.points[idxs[t]]
      let dx = p.x - mx
      let dy = p.y - my
      let dz = p.z - mz
      cxx = cxx + dx * dx
      cxy = cxy + dx * dy
      cxz = cxz + dx * dz
      cyy = cyy + dy * dy
      cyz = cyz + dy * dz
      czz = czz + dz * dz
    }
    out.push(smallest_eigvec3(cxx, cxy, cxz, cyy, cyz, czz))
  }
  out
}

///|
/// Result of RANSAC/USAC 3D plane fitting `dot(normal, p) + d = 0`.
#derive(Eq, @debug.Debug)
pub(all) struct PlaneFit {
  normal : Point3d
  d : Double
  inliers : Array[Int32]
}

///|
/// Fits a dominant 3D plane via deterministic RANSAC/USAC consensus scoring.
pub fn PointCloud::fit_plane_usac(
  self : PointCloud,
  dist_thresh~ : Double = 0.02,
  max_iters~ : Int32 = 64,
) -> PlaneFit? raise @core.Refused {
  if dist_thresh <= 0.0 {
    raise @core.Shape("fit_plane_usac requires dist_thresh > 0")
  }
  let n = self.points.length()
  if n < 3 {
    return None
  }
  let mut state : Int64 = 0x5EED_CAFE_1234L
  let next_idx = fn() -> Int32 {
    state = state * 6364136223846793005L + 1442695040888963407L
    let r = (state >> 16) & 0x7FFF_FFFFL
    (r % n.to_int64()).to_int()
  }
  let mut best : PlaneFit? = None
  for _ in 0..<max_iters {
    let i0 = next_idx()
    let i1 = next_idx()
    let i2 = next_idx()
    if i0 == i1 || i1 == i2 || i0 == i2 {
      continue
    }
    let p0 = self.points[i0]
    let p1 = self.points[i1]
    let p2 = self.points[i2]
    let ux = p1.x - p0.x
    let uy = p1.y - p0.y
    let uz = p1.z - p0.z
    let vx = p2.x - p0.x
    let vy = p2.y - p0.y
    let vz = p2.z - p0.z
    let nx = uy * vz - uz * vy
    let ny = uz * vx - ux * vz
    let nz = ux * vy - uy * vx
    let nl = (nx * nx + ny * ny + nz * nz).sqrt()
    if nl < 1.0e-12 {
      continue
    }
    let unit_n = Point3d::new(nx / nl, ny / nl, nz / nl)
    let d = -(unit_n.x * p0.x + unit_n.y * p0.y + unit_n.z * p0.z)
    let inliers : Array[Int32] = []
    for j in 0..<n {
      let pj = self.points[j]
      let dist = (unit_n.x * pj.x + unit_n.y * pj.y + unit_n.z * pj.z + d).abs()
      if dist <= dist_thresh {
        inliers.push(j)
      }
    }
    let better = match best {
      Some(b) => inliers.length() > b.inliers.length()
      None => true
    }
    if better {
      best = Some({ normal: unit_n, d, inliers, })
    }
  }
  best
}
