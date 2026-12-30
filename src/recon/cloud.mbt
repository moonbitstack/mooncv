// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// 3D `PointCloud` container with centroid calculation, voxel-grid downsampling,
// outlier filtering, and ASCII PLY / XYZ encoding.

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
