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
