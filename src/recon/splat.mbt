// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Gaussian splat initialization bridge compatible with `@moon3d/splat`.

///|
/// Initialized 3D Gaussian splat primitive (position, log-scale, quaternion,
/// linear RGB color in `[0, 1]`, and opacity in `[0, 1]`).
#derive(Eq, @debug.Debug)
pub(all) struct GaussianSplat {
  x : Double
  y : Double
  z : Double
  scale_x : Double
  scale_y : Double
  scale_z : Double
  qw : Double
  qx : Double
  qy : Double
  qz : Double
  r : Double
  g : Double
  b : Double
  opacity : Double
}

///|
/// Initializes isotropic 3D Gaussian splats from sparse `ColmapScene` points
/// using the mean distance to the `k_nn` nearest neighbors as initial scale.
pub fn splats_from_scene(
  scene : ColmapScene,
  k_nn~ : Int32 = 3,
  opacity~ : Double = 0.8,
) -> Array[GaussianSplat] {
  let n = scene.points3d.length()
  let k = if k_nn > 0 { k_nn.to_int() } else { 1 }
  let out : Array[GaussianSplat] = []
  for i in 0..<n {
    let pi = scene.points3d[i]
    let dists : Array[Double] = []
    for j in 0..<n {
      if i == j {
        continue
      }
      let pj = scene.points3d[j]
      let dx = pi.x - pj.x
      let dy = pi.y - pj.y
      let dz = pi.z - pj.z
      dists.push((dx * dx + dy * dy + dz * dz).sqrt())
    }
    dists.sort()
    let take = if k < dists.length() { k } else { dists.length() }
    let mut scale = 0.01
    if take > 0 {
      let mut s = 0.0
      for t in 0..<take {
        s = s + dists[t]
      }
      scale = s / take.to_double()
      if scale < 1.0e-4 {
        scale = 1.0e-4
      }
    }
    out.push({
      x: pi.x,
      y: pi.y,
      z: pi.z,
      scale_x: scale,
      scale_y: scale,
      scale_z: scale,
      qw: 1.0,
      qx: 0.0,
      qy: 0.0,
      qz: 0.0,
      r: pi.r.to_double() / 255.0,
      g: pi.g.to_double() / 255.0,
      b: pi.b.to_double() / 255.0,
      opacity,
    })
  }
  out
}

///|
/// Serializes Gaussian splats to an ASCII PLY header compatible with 3DGS viewers.
pub fn splats_to_ply_ascii(splats : ArrayView[GaussianSplat]) -> String {
  let c0 = 0.28209479177387814
  let buf = StringBuilder()
  buf.write_string("ply\nformat ascii 1.0\nelement vertex ")
  buf.write_string(splats.length().to_string())
  buf.write_string("\nproperty float x\nproperty float y\nproperty float z\n")
  buf.write_string(
    "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n",
  )
  buf.write_string("property float opacity\n")
  buf.write_string(
    "property float scale_0\nproperty float scale_1\nproperty float scale_2\n",
  )
  buf.write_string(
    "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n",
  )
  buf.write_string("end_header\n")
  for s in splats {
    let sh0 = (s.r - 0.5) / c0
    let sh1 = (s.g - 0.5) / c0
    let sh2 = (s.b - 0.5) / c0
    buf.write_string(
      "\{s.x} \{s.y} \{s.z} \{sh0} \{sh1} \{sh2} \{s.opacity} \{s.scale_x} \{s.scale_y} \{s.scale_z} \{s.qw} \{s.qx} \{s.qy} \{s.qz}\n",
    )
  }
  buf.to_string()
}

///|
/// Initializes Gaussian splats from `scene` and serializes them to 3DGS PLY.
pub fn export_splat_init_ply(
  scene : ColmapScene,
  k_nn~ : Int32 = 3,
  opacity~ : Double = 0.8,
) -> String {
  splats_to_ply_ascii(splats_from_scene(scene, k_nn~, opacity~)[:])
}
