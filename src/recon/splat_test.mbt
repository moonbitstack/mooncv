// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "colmap camera center inverse identity" {
  let img : @recon.ColmapImage = {
    id: 1,
    qw: 0.9238795325112867,
    qx: 0.0,
    qy: 0.3826834323650898,
    qz: 0.0,
    tx: 1.5,
    ty: -2.0,
    tz: 3.25,
    camera_id: 1,
    name: "0001.png",
  }
  let c = img.camera_center()
  let r = @recon.quat_to_rot3(img.qw, img.qx, img.qy, img.qz)
  let rx = r[0] * c.x + r[1] * c.y + r[2] * c.z + img.tx
  let ry = r[3] * c.x + r[4] * c.y + r[5] * c.z + img.ty
  let rz = r[6] * c.x + r[7] * c.y + r[8] * c.z + img.tz
  assert_true(rx.abs() < 1.0e-9)
  assert_true(ry.abs() < 1.0e-9)
  assert_true(rz.abs() < 1.0e-9)
}

///|
test "colmap scene export and gaussian splat init" {
  let cams : Array[@recon.SfmCamera] = [
    { fx: 500.0, fy: 500.0, cx: 320.0, cy: 240.0, tx: 0.0, ty: 0.0, tz: 0.0, },
    { fx: 500.0, fy: 500.0, cx: 320.0, cy: 240.0, tx: 1.0, ty: 0.0, tz: 0.0, },
  ]
  let pts = [
    @recon.Point3d::new(0.0, 0.0, 5.0),
    @recon.Point3d::new(1.0, 0.0, 5.0),
    @recon.Point3d::new(0.0, 1.0, 5.0),
    @recon.Point3d::new(1.0, 1.0, 5.0),
  ]
  let scene = @recon.ColmapScene::from_sfm(cams[:], pts[:], 640, 480)
  assert_true(
    scene.to_cameras_txt().contains("PINHOLE 640 480 500 500 320 240"),
  )
  assert_true(scene.to_images_txt().contains("frame_1.png"))
  assert_true(scene.to_points3d_txt().contains("1 0 0 5"))
  let tj = scene.to_transforms_json()
  assert_true(tj.contains("\"fl_x\": 500"))
  assert_true(tj.contains("\"transform_matrix\""))
  let splats = @recon.splats_from_scene(scene, k_nn=2)
  assert_eq(splats.length(), 4)
  assert_true((splats[0].scale_x - 1.0).abs() < 1.0e-9)
  let ply = @recon.splats_to_ply_ascii(splats[:])
  assert_true(ply.contains("element vertex 4"))
  assert_true(ply.contains("property float f_dc_0"))
}

///|
test "point cloud bounds radius filter and xyz" {
  let cloud = @recon.PointCloud::new([
    @recon.Point3d::new(0.0, 0.0, 0.0),
    @recon.Point3d::new(0.1, 0.0, 0.0),
    @recon.Point3d::new(0.0, 0.1, 0.0),
    @recon.Point3d::new(10.0, 10.0, 10.0),
  ])
  match cloud.bounds() {
    Some((mn, mx)) => {
      assert_eq(mn.x, 0.0)
      assert_eq(mx.x, 10.0)
    }
    None => assert_true(false)
  }
  let clean = cloud.radius_outlier_filter(0.5, min_neighbors=2)
  assert_eq(clean.len(), 3)
  assert_true(clean.to_xyz().contains("0.1 0 0"))
}
