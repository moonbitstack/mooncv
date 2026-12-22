// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Truncated Signed Distance Field (TSDF) voxel fusion and RGB-D depth cleaning.

///|
/// Dense cubic TSDF voxel volume storing truncated signed distance and running weight.
pub struct TsdfVolume {
  dim_x : Int32
  dim_y : Int32
  dim_z : Int32
  voxel_size : Double
  trunc_dist : Double
  origin : Point3d
  tsdf : Array[Double]
  weight : Array[Double]
}

///|
/// Creates an empty TSDF volume initialized with `tsdf = 1.0`, `weight = 0.0`.
pub fn TsdfVolume::new(
  dim_x : Int32,
  dim_y : Int32,
  dim_z : Int32,
  voxel_size~ : Double = 0.05,
  trunc_dist~ : Double = 0.15,
  origin? : Point3d,
) -> TsdfVolume raise @core.Refused {
  if dim_x <= 0 ||
    dim_y <= 0 ||
    dim_z <= 0 ||
    voxel_size <= 0.0 ||
    trunc_dist <= 0.0 {
    raise @core.Shape("TsdfVolume::new requires positive dimensions and scales")
  }
  let n = dim_x.to_int() * dim_y.to_int() * dim_z.to_int()
  let org = match origin {
    Some(o) => o
    None => Point3d::new(0.0, 0.0, 0.0)
  }
  {
    dim_x,
    dim_y,
    dim_z,
    voxel_size,
    trunc_dist,
    origin: org,
    tsdf: Array::make(n, 1.0),
    weight: Array::make(n, 0.0),
  }
}

///|
/// Linear voxel index for `(x, y, z)`.
fn TsdfVolume::idx(self : TsdfVolume, x : Int32, y : Int32, z : Int32) -> Int32 {
  (z * self.dim_y.to_int() + y) * self.dim_x.to_int() + x
}

///|
/// Integrates a pinhole depth map (positive depths in world units) observed from
/// camera translation `cam_pos` with focal lengths `(fx, fy)` and principal point `(cx, cy)`.
pub fn TsdfVolume::integrate_depth(
  self : TsdfVolume,
  depth : @core.Mat,
  fx : Double,
  fy : Double,
  cx : Double,
  cy : Double,
  cam_pos? : Point3d,
  max_weight~ : Double = 100.0,
) -> Unit raise @core.Refused {
  let cp = match cam_pos {
    Some(p) => p
    None => Point3d::new(0.0, 0.0, 0.0)
  }
  let h = depth.rows.to_int()
  let w = depth.cols.to_int()
  for z in 0..<self.dim_z.to_int() {
    let wz = self.origin.z + (z.to_double() + 0.5) * self.voxel_size
    let dz = wz - cp.z
    if dz <= 1.0e-6 {
      continue
    }
    for y in 0..<self.dim_y.to_int() {
      let wy = self.origin.y + (y.to_double() + 0.5) * self.voxel_size
      let v = (fy * (wy - cp.y) / dz + cy).round().to_int()
      if v < 0 || v >= h {
        continue
      }
      for x in 0..<self.dim_x.to_int() {
        let wx = self.origin.x + (x.to_double() + 0.5) * self.voxel_size
        let u = (fx * (wx - cp.x) / dz + cx).round().to_int()
        if u < 0 || u >= w {
          continue
        }
        let d = depth.at(v, u, c=0)
        if d <= 0.0 {
          continue
        }
        let sdf = d - dz
        if sdf < -self.trunc_dist {
          continue
        }
        let norm_tsdf = if sdf > self.trunc_dist {
          1.0
        } else {
          sdf / self.trunc_dist
        }
        let i = self.idx(x, y, z)
        let old_w = self.weight[i]
        let new_w = if old_w + 1.0 < max_weight {
          old_w + 1.0
        } else {
          max_weight
        }
        self.tsdf[i] = (self.tsdf[i] * old_w + norm_tsdf) / (old_w + 1.0)
        self.weight[i] = new_w
      }
    }
  }
}

///|
/// Extracts surface points at zero-crossings along the voxel grid.
pub fn TsdfVolume::extract_surface(
  self : TsdfVolume,
  iso_tol~ : Double = 0.25,
) -> PointCloud {
  let pts : Array[Point3d] = []
  let dx = self.dim_x.to_int()
  let dy = self.dim_y.to_int()
  let dz = self.dim_z.to_int()
  for z in 0..<dz {
    for y in 0..<dy {
      for x in 0..<dx {
        let i = self.idx(x, y, z)
        if self.weight[i] <= 0.0 {
          continue
        }
        if self.tsdf[i].abs() <= iso_tol {
          pts.push(
            Point3d::new(
              self.origin.x + (x.to_double() + 0.5) * self.voxel_size,
              self.origin.y + (y.to_double() + 0.5) * self.voxel_size,
              self.origin.z + (z.to_double() + 0.5) * self.voxel_size,
            ),
          )
        }
      }
    }
  }
  PointCloud::new(pts)
}

///|
/// Edge-preserving bilateral cleaner removing flying pixels and invalid spikes from depth maps.
pub fn clean_depth(
  depth : @core.Mat,
  radius~ : Int32 = 1,
  sigma_depth~ : Double = 0.1,
) -> @core.Mat raise @core.Refused {
  let h = depth.rows.to_int()
  let w = depth.cols.to_int()
  let r = if radius > 0 { radius.to_int() } else { 1 }
  let inv_sd = 1.0 / (2.0 * sigma_depth * sigma_depth)
  let out = @core.Mat::zeros(h, w, channels=1, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let c_val = depth.at(y, x, c=0)
      if c_val <= 0.0 {
        continue
      }
      let mut num = 0.0
      let mut den = 0.0
      for dy = -r; dy <= r; dy = dy + 1 {
        let yy = y + dy
        if yy < 0 || yy >= h {
          continue
        }
        for dx = -r; dx <= r; dx = dx + 1 {
          let xx = x + dx
          if xx < 0 || xx >= w {
            continue
          }
          let v = depth.at(yy, xx, c=0)
          if v <= 0.0 {
            continue
          }
          let dd = v - c_val
          let wt = @math.exp(-(dd * dd) * inv_sd)
          num = num + wt * v
          den = den + wt
        }
      }
      out.set(y, x, if den > 0.0 { num / den } else { c_val }, c=0)
    }
  }
  out
}
