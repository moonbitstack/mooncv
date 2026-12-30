// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// 3D `PointCloud` container with centroid calculation, voxel-grid downsampling,
// and ASCII PLY encoding/decoding.

///|
/// A 3D point with coordinates `(x, y, z)`.
#derive(Eq, @debug.Debug)
pub(all) struct Point3d {
  x : Double
  y : Double
  z : Double
}

///|
/// Constructs a `Point3d`.
pub fn Point3d::new(x : Double, y : Double, z : Double) -> Point3d {
  { x, y, z, }
}

///|
/// Container for unorganized 3D point clouds.
#derive(Eq, @debug.Debug)
pub struct PointCloud {
  points : Array[Point3d]
}

///|
/// Creates a `PointCloud` from `points`.
pub fn PointCloud::new(points : Array[Point3d]) -> PointCloud {
  { points, }
}

///|
/// Number of points stored in the cloud.
pub fn PointCloud::len(self : PointCloud) -> Int32 {
  self.points.length()
}

///|
/// Computes the arithmetic centroid of all points (origin when empty).
pub fn PointCloud::centroid(self : PointCloud) -> Point3d {
  if self.points.is_empty() {
    return Point3d::new(0.0, 0.0, 0.0)
  }
  let mut sx = 0.0
  let mut sy = 0.0
  let mut sz = 0.0
  for p in self.points {
    sx = sx + p.x
    sy = sy + p.y
    sz = sz + p.z
  }
  let inv = 1.0 / self.points.length().to_double()
  Point3d::new(sx * inv, sy * inv, sz * inv)
}

///|
/// Downsamples the point cloud by averaging points falling in each cubic voxel
/// of side length `leaf_size`.
pub fn PointCloud::voxel_downsample(
  self : PointCloud,
  leaf_size : Double,
) -> PointCloud raise @core.Refused {
  if leaf_size <= 0.0 {
    raise @core.Shape("voxel_downsample requires positive leaf_size")
  }
  let buckets : Map[(Int32, Int32, Int32), (Double, Double, Double, Int32)] = Map([],
  )
  for p in self.points {
    let key = (
      (p.x / leaf_size).floor().to_int(),
      (p.y / leaf_size).floor().to_int(),
      (p.z / leaf_size).floor().to_int(),
    )
    match buckets.get(key) {
      Some((sx, sy, sz, n)) =>
        buckets[key] = (sx + p.x, sy + p.y, sz + p.z, n + 1)
      None => buckets[key] = (p.x, p.y, p.z, 1)
    }
  }
  let out : Array[Point3d] = []
  for entry in buckets {
    let (_, (sx, sy, sz, n)) = entry
    let inv = 1.0 / n.to_double()
    out.push(Point3d::new(sx * inv, sy * inv, sz * inv))
  }
  { points: out, }
}

///|
/// Encodes the point cloud as an ASCII PLY document string.
pub fn PointCloud::to_ply_ascii(self : PointCloud) -> String {
  let buf = StringBuilder()
  buf.write_string("ply\nformat ascii 1.0\nelement vertex ")
  buf.write_string(self.points.length().to_string())
  buf.write_string(
    "\nproperty float x\nproperty float y\nproperty float z\nend_header\n",
  )
  for p in self.points {
    buf.write_string(p.x.to_string())
    buf.write_string(" ")
    buf.write_string(p.y.to_string())
    buf.write_string(" ")
    buf.write_string(p.z.to_string())
    buf.write_string("\n")
  }
  buf.to_string()
}

///|
/// Returns the axis-aligned bounding box `(min_pt, max_pt)` of the cloud.
pub fn PointCloud::bounds(self : PointCloud) -> (Point3d, Point3d)? {
  if self.points.is_empty() {
    return None
  }
  let p0 = self.points[0]
  let mut min_x = p0.x
  let mut min_y = p0.y
  let mut min_z = p0.z
  let mut max_x = p0.x
  let mut max_y = p0.y
  let mut max_z = p0.z
  for p in self.points {
    if p.x < min_x {
      min_x = p.x
    }
    if p.y < min_y {
      min_y = p.y
    }
    if p.z < min_z {
      min_z = p.z
    }
    if p.x > max_x {
      max_x = p.x
    }
    if p.y > max_y {
      max_y = p.y
    }
    if p.z > max_z {
      max_z = p.z
    }
  }
  Some((Point3d::new(min_x, min_y, min_z), Point3d::new(max_x, max_y, max_z)))
}

///|
/// Filters out isolated points having fewer than `min_neighbors` other points
/// within Euclidean radius `radius`.
pub fn PointCloud::radius_outlier_filter(
  self : PointCloud,
  radius : Double,
  min_neighbors~ : Int32 = 2,
) -> PointCloud raise @core.Refused {
  if radius <= 0.0 || min_neighbors < 0 {
    raise @core.Shape(
      "radius_outlier_filter requires radius > 0 and min_neighbors >= 0",
    )
  }
  let r2 = radius * radius
  let out : Array[Point3d] = []
  let n = self.points.length()
  for i in 0..<n {
    let pi = self.points[i]
    let mut cnt = 0
    for j in 0..<n {
      if i == j {
        continue
      }
      let pj = self.points[j]
      let dx = pi.x - pj.x
      let dy = pi.y - pj.y
      let dz = pi.z - pj.z
      if dx * dx + dy * dy + dz * dz <= r2 {
        cnt = cnt + 1
        if cnt >= min_neighbors {
          break
        }
      }
    }
    if cnt >= min_neighbors {
      out.push(pi)
    }
  }
  { points: out, }
}

///|
/// Encodes the point cloud as an ASCII XYZ string (`x y z` per line).
pub fn PointCloud::to_xyz(self : PointCloud) -> String {
  let buf = StringBuilder()
  for p in self.points {
    buf.write_string("\{p.x} \{p.y} \{p.z}\n")
  }
  buf.to_string()
}

///|
/// Statistical outlier removal keeping points whose mean distance to their `k`
/// nearest neighbors is within `global_mean + std_ratio * global_std`.
pub fn PointCloud::stat_outlier_filter(
  self : PointCloud,
  k~ : Int32 = 8,
  std_ratio~ : Double = 1.0,
) -> PointCloud raise @core.Refused {
  if k <= 0 || std_ratio < 0.0 {
    raise @core.Shape("stat_outlier_filter requires k > 0 and std_ratio >= 0")
  }
  let n = self.points.length()
  if n <= 1 {
    return { points: self.points.copy(), }
  }
  let kk = if k.to_int() < n - 1 { k.to_int() } else { n - 1 }
  let means = Array::make(n, 0.0)
  for i in 0..<n {
    let pi = self.points[i]
    let d2s : Array[Double] = []
    for j in 0..<n {
      if i == j {
        continue
      }
      let pj = self.points[j]
      let dx = pi.x - pj.x
      let dy = pi.y - pj.y
      let dz = pi.z - pj.z
      d2s.push((dx * dx + dy * dy + dz * dz).sqrt())
    }
    d2s.sort()
    let mut s = 0.0
    for t in 0..<kk {
      s = s + d2s[t]
    }
    means[i] = s / kk.to_double()
  }
  let mut gm = 0.0
  for m in means {
    gm = gm + m
  }
  gm = gm / n.to_double()
  let mut var_s = 0.0
  for m in means {
    let d = m - gm
    var_s = var_s + d * d
  }
  let thresh = gm + std_ratio * (var_s / n.to_double()).sqrt()
  let out : Array[Point3d] = []
  for i in 0..<n {
    if means[i] <= thresh {
      out.push(self.points[i])
    }
  }
  { points: out, }
}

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
