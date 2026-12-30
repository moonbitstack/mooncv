// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// COLMAP sparse reconstruction I/O (`cameras.txt`, `images.txt`, `points3D.txt`),
// NeRF / 3DGS `transforms.json` export, and Gaussian splat initialization bridge
// compatible with `@moon3d/splat`.

///|
/// COLMAP pinhole camera intrinsics record.
#derive(Eq, @debug.Debug)
pub(all) struct ColmapCamera {
  id : Int32
  model : String
  width : Int32
  height : Int32
  params : Array[Double]
}

///|
/// COLMAP registered image extrinsics (world-to-camera quaternion `(qw,qx,qy,qz)`
/// and translation `(tx,ty,tz)`).
#derive(Eq, @debug.Debug)
pub(all) struct ColmapImage {
  id : Int32
  qw : Double
  qx : Double
  qy : Double
  qz : Double
  tx : Double
  ty : Double
  tz : Double
  camera_id : Int32
  name : String
}

///|
/// COLMAP triangulated 3D point with RGB color in `[0, 255]` and mean error.
#derive(Eq, @debug.Debug)
pub(all) struct ColmapPoint3d {
  id : Int32
  x : Double
  y : Double
  z : Double
  r : Int32
  g : Int32
  b : Int32
  error : Double
}

///|
/// Complete COLMAP sparse scene container bridging `Sfm` to `@moon3d` 3DGS.
#derive(Eq, @debug.Debug)
pub(all) struct ColmapScene {
  cameras : Array[ColmapCamera]
  images : Array[ColmapImage]
  points3d : Array[ColmapPoint3d]
}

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
/// Converts unit quaternion `(qw, qx, qy, qz)` to row-major 3x3 rotation matrix.
pub fn quat_to_rot3(
  qw : Double,
  qx : Double,
  qy : Double,
  qz : Double,
) -> Array[Double] {
  let n = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt()
  let inv = if n > 1.0e-12 { 1.0 / n } else { 1.0 }
  let w = qw * inv
  let x = qx * inv
  let y = qy * inv
  let z = qz * inv
  [
    1.0 - 2.0 * (y * y + z * z),
    2.0 * (x * y - w * z),
    2.0 * (x * z + w * y),
    2.0 * (x * y + w * z),
    1.0 - 2.0 * (x * x + z * z),
    2.0 * (y * z - w * x),
    2.0 * (x * z - w * y),
    2.0 * (y * z + w * x),
    1.0 - 2.0 * (x * x + y * y),
  ]
}

///|
/// Computes camera center `C = -R^T * t` in world coordinates for a `ColmapImage`.
pub fn ColmapImage::camera_center(self : ColmapImage) -> Point3d {
  let r = quat_to_rot3(self.qw, self.qx, self.qy, self.qz)
  let cx = -(r[0] * self.tx + r[3] * self.ty + r[6] * self.tz)
  let cy = -(r[1] * self.tx + r[4] * self.ty + r[7] * self.tz)
  let cz = -(r[2] * self.tx + r[5] * self.ty + r[8] * self.tz)
  Point3d::new(cx, cy, cz)
}

///|
/// Computes camera-to-world 4x4 row-major transform matrix `[R^T | -R^T t; 0 0 0 1]`.
pub fn ColmapImage::c2w_matrix(self : ColmapImage) -> Array[Double] {
  let r = quat_to_rot3(self.qw, self.qx, self.qy, self.qz)
  let c = self.camera_center()
  [
    r[0],
    r[3],
    r[6],
    c.x,
    r[1],
    r[4],
    r[7],
    c.y,
    r[2],
    r[5],
    r[8],
    c.z,
    0.0,
    0.0,
    0.0,
    1.0,
  ]
}

///|
/// Builds a `ColmapScene` from `SfmCamera` and `Point3d` reconstruction output.
pub fn ColmapScene::from_sfm(
  cams : ArrayView[SfmCamera],
  pts : ArrayView[Point3d],
  width : Int32,
  height : Int32,
) -> ColmapScene {
  let cameras : Array[ColmapCamera] = []
  let images : Array[ColmapImage] = []
  for i in 0..<cams.length() {
    let c = cams[i]
    let cid = i + 1
    cameras.push({
      id: cid,
      model: "PINHOLE",
      width,
      height,
      params: [c.fx, c.fy, c.cx, c.cy],
    })
    images.push({
      id: cid,
      qw: 1.0,
      qx: 0.0,
      qy: 0.0,
      qz: 0.0,
      tx: -c.tx,
      ty: -c.ty,
      tz: -c.tz,
      camera_id: cid,
      name: "frame_\{cid}.png",
    })
  }
  let points3d : Array[ColmapPoint3d] = []
  for i in 0..<pts.length() {
    let p = pts[i]
    points3d.push({
      id: i + 1,
      x: p.x,
      y: p.y,
      z: p.z,
      r: 128,
      g: 128,
      b: 128,
      error: 0.0,
    })
  }
  { cameras, images, points3d, }
}

///|
/// Serializes cameras to standard COLMAP `cameras.txt` format.
pub fn ColmapScene::to_cameras_txt(self : ColmapScene) -> String {
  let buf = StringBuilder()
  buf.write_string("# Camera list with one line of data per camera:\n")
  buf.write_string("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
  for cam in self.cameras {
    buf.write_string("\{cam.id} \{cam.model} \{cam.width} \{cam.height}")
    for p in cam.params {
      buf.write_string(" \{p}")
    }
    buf.write_string("\n")
  }
  buf.to_string()
}

///|
/// Serializes images to standard COLMAP `images.txt` format.
pub fn ColmapScene::to_images_txt(self : ColmapScene) -> String {
  let buf = StringBuilder()
  buf.write_string("# Image list with two lines of data per image:\n")
  buf.write_string("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
  for img in self.images {
    buf.write_string(
      "\{img.id} \{img.qw} \{img.qx} \{img.qy} \{img.qz} \{img.tx} \{img.ty} \{img.tz} \{img.camera_id} \{img.name}\n\n",
    )
  }
  buf.to_string()
}

///|
/// Serializes 3D points to standard COLMAP `points3D.txt` format.
pub fn ColmapScene::to_points3d_txt(self : ColmapScene) -> String {
  let buf = StringBuilder()
  buf.write_string("# 3D point list with one line of data per point:\n")
  buf.write_string("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
  for p in self.points3d {
    buf.write_string(
      "\{p.id} \{p.x} \{p.y} \{p.z} \{p.r} \{p.g} \{p.b} \{p.error}\n",
    )
  }
  buf.to_string()
}

///|
/// Exports a NeRF / 3DGS compatible `transforms.json` string with camera
/// intrinsics and per-frame `transform_matrix` (`c2w` 4x4 row-major).
pub fn ColmapScene::to_transforms_json(self : ColmapScene) -> String {
  let buf = StringBuilder()
  let cam = if self.cameras.is_empty() { None } else { Some(self.cameras[0]) }
  let (fl_x, fl_y, cx, cy, w, h) = match cam {
    Some(c) => {
      let fx = if c.params.length() >= 1 { c.params[0] } else { 500.0 }
      let fy = if c.params.length() >= 2 { c.params[1] } else { fx }
      let ccx = if c.params.length() >= 3 {
        c.params[2]
      } else {
        c.width.to_double() * 0.5
      }
      let ccy = if c.params.length() >= 4 {
        c.params[3]
      } else {
        c.height.to_double() * 0.5
      }
      (fx, fy, ccx, ccy, c.width, c.height)
    }
    None => (500.0, 500.0, 320.0, 240.0, 640, 480)
  }
  buf.write_string("{\n")
  buf.write_string("  \"fl_x\": \{fl_x},\n")
  buf.write_string("  \"fl_y\": \{fl_y},\n")
  buf.write_string("  \"cx\": \{cx},\n")
  buf.write_string("  \"cy\": \{cy},\n")
  buf.write_string("  \"w\": \{w},\n")
  buf.write_string("  \"h\": \{h},\n")
  buf.write_string("  \"frames\": [\n")
  for i in 0..<self.images.length() {
    let img = self.images[i]
    let m = img.c2w_matrix()
    buf.write_string("    {\n")
    buf.write_string("      \"file_path\": \"\{img.name}\",\n")
    buf.write_string("      \"transform_matrix\": [\n")
    for r in 0..<4 {
      buf.write_string(
        "        [\{m[r * 4]}, \{m[r * 4 + 1]}, \{m[r * 4 + 2]}, \{m[r * 4 + 3]}]",
      )
      if r < 3 {
        buf.write_string(",")
      }
      buf.write_string("\n")
    }
    buf.write_string("      ]\n")
    buf.write_string("    }")
    if i + 1 < self.images.length() {
      buf.write_string(",")
    }
    buf.write_string("\n")
  }
  buf.write_string("  ]\n}\n")
  buf.to_string()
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
/// Encodes a `ColmapScene` into `(cameras_txt, images_txt, points3d_txt)`.
pub fn encode_colmap_txt(scene : ColmapScene) -> (String, String, String) {
  (scene.to_cameras_txt(), scene.to_images_txt(), scene.to_points3d_txt())
}

///|
fn parse_colmap_double(s : String) -> Double {
  let mut neg = false
  let mut i = 0
  let chars = s.to_array()
  if i < chars.length() && chars[i] == '-' {
    neg = true
    i = i + 1
  }
  let mut int_part = 0.0
  while i < chars.length() && chars[i] >= '0' && chars[i] <= '9' {
    int_part = int_part * 10.0 + (chars[i].to_int() - '0'.to_int()).to_double()
    i = i + 1
  }
  let mut frac = 0.0
  let mut scale = 0.1
  if i < chars.length() && chars[i] == '.' {
    i = i + 1
    while i < chars.length() && chars[i] >= '0' && chars[i] <= '9' {
      frac = frac + (chars[i].to_int() - '0'.to_int()).to_double() * scale
      scale = scale * 0.1
      i = i + 1
    }
  }
  let v = int_part + frac
  if neg {
    -v
  } else {
    v
  }
}

///|
/// Decodes COLMAP text files `(cameras_txt, images_txt, points3d_txt)` into a `ColmapScene`.
pub fn decode_colmap_txt(
  cameras_txt : String,
  images_txt : String,
  points3d_txt : String,
) -> ColmapScene {
  let split_ws = fn(line : String) -> Array[String] {
    let out : Array[String] = []
    for tok in line.split(" ") {
      let t = tok.trim().to_owned()
      if !t.is_empty() {
        out.push(t)
      }
    }
    out
  }
  let cameras : Array[ColmapCamera] = []
  for raw in cameras_txt.split("\n") {
    let line = raw.trim().to_owned()
    if line.is_empty() || line.has_prefix("#") {
      continue
    }
    let f = split_ws(line)
    if f.length() >= 4 {
      let params : Array[Double] = []
      for i in 4..<f.length() {
        params.push(parse_colmap_double(f[i]))
      }
      cameras.push({
        id: parse_colmap_double(f[0]).to_int(),
        model: f[1],
        width: parse_colmap_double(f[2]).to_int(),
        height: parse_colmap_double(f[3]).to_int(),
        params,
      })
    }
  }
  let images : Array[ColmapImage] = []
  for raw in images_txt.split("\n") {
    let line = raw.trim().to_owned()
    if line.is_empty() || line.has_prefix("#") {
      continue
    }
    let f = split_ws(line)
    if f.length() >= 10 {
      images.push({
        id: parse_colmap_double(f[0]).to_int(),
        qw: parse_colmap_double(f[1]),
        qx: parse_colmap_double(f[2]),
        qy: parse_colmap_double(f[3]),
        qz: parse_colmap_double(f[4]),
        tx: parse_colmap_double(f[5]),
        ty: parse_colmap_double(f[6]),
        tz: parse_colmap_double(f[7]),
        camera_id: parse_colmap_double(f[8]).to_int(),
        name: f[9],
      })
    }
  }
  let points3d : Array[ColmapPoint3d] = []
  for raw in points3d_txt.split("\n") {
    let line = raw.trim().to_owned()
    if line.is_empty() || line.has_prefix("#") {
      continue
    }
    let f = split_ws(line)
    if f.length() >= 8 {
      points3d.push({
        id: parse_colmap_double(f[0]).to_int(),
        x: parse_colmap_double(f[1]),
        y: parse_colmap_double(f[2]),
        z: parse_colmap_double(f[3]),
        r: parse_colmap_double(f[4]).to_int(),
        g: parse_colmap_double(f[5]).to_int(),
        b: parse_colmap_double(f[6]).to_int(),
        error: parse_colmap_double(f[7]),
      })
    }
  }
  { cameras, images, points3d, }
}

///|
/// Exports a `ColmapScene` directly to a NeRF / 3DGS `transforms.json` string.
pub fn to_transforms_json(scene : ColmapScene) -> String {
  scene.to_transforms_json()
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
