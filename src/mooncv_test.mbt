///|
fn assert_arr_close(
  got : Array[Double],
  want : Array[Double],
  tol : Double,
) -> Unit raise {
  assert_eq(got.length(), want.length())
  for i = 0; i < got.length(); i = i + 1 {
    let diff = (got[i] - want[i]).abs()
    if diff > tol {
      abort(
        "idx \{i}: expected \{want[i]}, got \{got[i]} (diff=\{diff} > \{tol})",
      )
    }
  }
}

///|
test "differential parity vs opencv 4.13.0: color, moontile gaussian, sobel, resize, otsu, homography, undistort, ncc" {
  let gray = @core.Mat::from_doubles(6, 6, 1, [
    10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 15.0, 25.0, 35.0, 200.0, 210.0, 220.0, 20.0,
    30.0, 40.0, 200.0, 220.0, 240.0, 25.0, 35.0, 45.0, 205.0, 215.0, 230.0, 30.0,
    40.0, 50.0, 60.0, 70.0, 80.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0,
  ])

  let rgb = @core.Mat::from_doubles(2, 2, 3, [
    255.0, 0.0, 0.0, 0.0, 255.0, 0.0, 0.0, 0.0, 255.0, 128.0, 128.0, 128.0,
  ])
  let g_out = @mooncv.cvt_color(rgb, @core.Rgb, @core.Gray)
  assert_arr_close(g_out.to_doubles(), [76.245, 149.685, 29.07, 128.0], 1.0e-9)

  let hsv_out = @mooncv.cvt_color(rgb, @core.Rgb, @core.Hsv)
  assert_arr_close(
    hsv_out.to_doubles(),
    [
      0.0, 255.0, 255.0, 60.0, 255.0, 255.0, 120.0, 255.0, 255.0, 0.0, 0.0, 128.0,
    ],
    1.0e-9,
  )

  let gauss = @mooncv.gaussian_blur(gray, ksize=3, sigma=1.0)
  assert_arr_close(
    gauss.to_doubles(),
    [
      18.222058571835912, 22.740686190611974, 56.02590465638655, 104.41673963380848,
      137.70195809958304, 142.22058571835913, 20.481372381223945, 25.0, 65.4624586818277,
      126.43769834792191, 168.88970714082046, 174.64674879112624, 25.48137238122394,
      30.000000000000004, 81.48586089895011, 161.12289622788563, 216.2645387538526,
      223.06860490433962, 30.48137238122394, 35.00000000000001, 74.84325166606283,
      134.79759155429875, 177.24960034719732, 183.40833475959653, 35.48137238122395,
      40.0, 61.26704119311674, 89.84325166606284, 111.48586089895012, 116.24812749372053,
      37.74068619061198, 42.25931380938803, 52.25931380938804, 62.25931380938803,
      72.25931380938805, 76.7779414281641,
    ],
    1.0e-9,
  )

  let sx = @mooncv.sobel(gray, 1, 0)
  assert_arr_close(
    sx.to_doubles(),
    [
      0.0, 80.0, 390.0, 390.0, 80.0, 0.0, 0.0, 80.0, 540.0, 550.0, 100.0, 0.0, 0.0,
      80.0, 685.0, 705.0, 125.0, 0.0, 0.0, 80.0, 530.0, 540.0, 110.0, 0.0, 0.0, 80.0,
      230.0, 230.0, 85.0, 0.0, 0.0, 80.0, 80.0, 80.0, 80.0, 0.0,
    ],
    1.0e-9,
  )

  let res = @mooncv.resize(gray, 4, 4, interp=@imgproc.Bilinear)
  assert_arr_close(
    res.to_doubles(),
    [
      13.75, 28.75, 82.5, 97.5, 21.25, 36.25, 204.375, 230.625, 28.75, 43.75, 171.25,
      189.0625, 36.25, 51.25, 66.25, 81.25,
    ],
    1.0e-9,
  )

  let (otsu_t, _) = @mooncv.threshold(gray, 0.0, kind=@imgproc.Otsu)
  assert_eq(otsu_t, 85.0)

  let src_pts : Array[@imgproc.Point2f] = [
    { x: 0.0, y: 0.0, },
    { x: 10.0, y: 0.0, },
    { x: 10.0, y: 10.0, },
    { x: 0.0, y: 10.0, },
    { x: 5.0, y: 5.0, },
    { x: 2.0, y: 8.0, },
    { x: 1.0, y: 1.0, },
  ]
  let dst_pts : Array[@imgproc.Point2f] = [
    { x: 2.0, y: 3.0, },
    { x: 14.0, y: 3.5, },
    { x: 14.5, y: 15.0, },
    { x: 1.5, y: 14.0, },
    { x: 8.0, y: 9.0, },
    { x: 4.0, y: 12.2, },
    { x: 90.0, y: 95.0, },
  ]
  let (h, mask) = @mooncv.find_homography(src_pts, dst_pts, ransac_thresh=3.0)
  assert_eq(mask, [true, true, true, true, true, true, false])
  assert_arr_close(
    h,
    [
      1.1755967291447074, -0.048924804681531445, 1.9318629712131818, 0.0397892370636953,
      1.0303048287827976, 3.0710453762206944, -0.002879721442357801, -0.005702862616218877,
      1.0,
    ],
    2.0e-2,
  )

  let cam = @calib3d.CameraIntrinsics::new(
    fx=500.0,
    fy=500.0,
    cx=320.0,
    cy=240.0,
    k1=-0.2,
    k2=0.05,
  )
  let undist = @mooncv.undistort_points(
    [{ x: 420.0, y: 340.0, }, { x: 200.0, y: 150.0, }],
    cam,
  )
  assert_true((undist[0].x - 421.64557338772613).abs() < 1.0e-6)
  assert_true((undist[0].y - 341.64557338772613).abs() < 1.0e-6)
  assert_true((undist[1].x - 197.77065020844427).abs() < 1.0e-6)
  assert_true((undist[1].y - 148.3279876563332).abs() < 1.0e-6)

  let templ = gray.roi(1, 3, 3, 3).clone()
  let ncc = @mooncv.match_template(gray, templ, method_=@imgproc.Ncc)
  assert_arr_close(
    ncc.to_doubles(),
    [
      0.9560544490814209, 0.7345215678215027, 0.8310070037841797, 0.9066252112388611,
      0.9705983996391296, 0.7852698564529419, 0.9068313241004944, 1.0, 0.9794448614120483,
      0.7856013178825378, 0.8589317202568054, 0.9219805002212524, 0.9851362705230713,
      0.8101999163627625, 0.8308674097061157, 0.8620237112045288,
    ],
    1.0e-5,
  )
}

///|
test "canny hysteresis connectivity, features, pnp, optical flow and onnx vision bridge" {
  // Canny hysteresis: strong vertical edge at x=4 on y=1..2, weaker connected continuation at y=3..4
  let step = @core.Mat::zeros(7, 9, channels=1)
  for y = 0; y <= 2; y = y + 1 {
    for x = 4; x < 9; x = x + 1 {
      step.set(y, x, 100.0)
    }
  }
  for y = 3; y <= 5; y = y + 1 {
    for x = 4; x < 9; x = x + 1 {
      step.set(y, x, 40.0)
    }
  }
  let edges = @mooncv.canny(step, 80.0, 250.0)
  // (1, 4) is strong (400 >= 250); (4, 4) is weak (160 in [80, 250)) connected via hysteresis
  assert_eq(edges.at(1, 4), 255.0)
  assert_eq(edges.at(4, 4), 255.0)

  // Mat <-> Image + moonrgba bridge
  let px = @core.Mat::from_doubles(2, 2, 3, [
    255.0, 0.0, 0.0, 0.0, 255.0, 0.0, 0.0, 0.0, 255.0, 128.0, 128.0, 128.0,
  ])
  let img = px.to_image()
  let back = @core.Mat::from_image(img)
  assert_eq(back.at(0, 0, c=0), 255.0)
  assert_eq(px.pixel_color(0, 0).rgb8(), (255, 0, 0))

  // ORB & SIFT & FLANN match on self
  let patch = @core.Mat::zeros(24, 24, channels=1)
  for y = 8; y < 16; y = y + 1 {
    for x = 8; x < 16; x = x + 1 {
      patch.set(y, x, 200.0)
    }
  }
  let (_, orb_d) = @mooncv.orb_detect_and_compute(patch, fast_thresh=15.0)
  assert_true(orb_d.length() > 0)
  let h_matches = @mooncv.bf_match_hamming(orb_d, orb_d)
  assert_true(h_matches.length() > 0)
  let (_, sift_d) = @mooncv.sift_detect_and_compute(patch)
  let flann = @mooncv.flann_match(sift_d, sift_d)
  assert_true(flann.length() > 0)

  // Kalman & line follow
  let kt = @mooncv.KalmanTracker2D::new(x0=10.0, y0=10.0)
  let _ = kt.predict()
  let upd = kt.update(12.0, 10.0)
  assert_true(upd.x > 10.0)
  let lf = @mooncv.line_follow_offset(patch, row_ratio=0.5, thresh=100.0)
  assert_true(lf.abs() < 0.2)

  // VisionModel ONNX -> GGML Relu smoke test
  let vi = @onnx_proto.ValueInfoProto::tensor(
    "x",
    @onnx_proto.DataType::Float,
    [2L, 2L, 1L],
  )
  let vo = @onnx_proto.ValueInfoProto::tensor(
    "y",
    @onnx_proto.DataType::Float,
    [2L, 2L, 1L],
  )
  let node = @onnx_proto.NodeProto::new(
    op_type="Relu",
    input=["x"],
    output=["y"],
    name="relu0",
  )
  let graph : @onnx_proto.GraphProto = {
    ..@onnx_proto.GraphProto::empty(name="relu_net"),
    node: [node],
    input: [vi],
    output: [vo],
  }
  let proto = @onnx_proto.ModelProto::new(graph~)
  let vm = @mooncv.VisionModel::from_onnx(
    proto,
    input_name="x",
    output_name="y",
  )
  let inp = @core.Mat::from_doubles(2, 2, 1, [-1.0, 2.0, -3.0, 4.0])
  let out = vm.forward(inp)
  assert_arr_close(out, [0.0, 2.0, 0.0, 4.0], 1.0e-5)
}

///|
test "site demos: warps, thresholds and extra filters" {
  let img = @core.Mat::from_doubles(4, 4, 1, [
    0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0,
    130.0, 140.0, 150.0,
  ])
  let same = @mooncv.warp_affine(img, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 4, 4)
  assert_true((same.at(1, 2) - img.at(1, 2)).abs() < 1.0e-6)
  let persp = @mooncv.warp_perspective(
    img,
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    4,
    4,
  )
  assert_true((persp.at(1, 2) - img.at(1, 2)).abs() < 1.0e-6)
  let boxed = @mooncv.box_blur(img, ksize=3)
  assert_eq(boxed.rows, 4)
  let med = @mooncv.median_blur(img, ksize=3)
  assert_eq(med.cols, 4)
  let bil = @mooncv.bilateral_filter(
    img,
    d=3,
    sigma_color=20.0,
    sigma_space=2.0,
  )
  assert_eq(bil.rows, 4)
  let sch = @mooncv.scharr(img, 1, 0)
  assert_eq(sch.rows, 4)
  let lap = @mooncv.laplacian(img)
  assert_eq(lap.cols, 4)
  let (_, inv) = @mooncv.threshold(img, 50.0, kind=@imgproc.BinaryInv)
  assert_eq(inv.at(2, 3), 0.0)
  assert_eq(inv.at(0, 0), 255.0)
  let (_, adap) = @mooncv.threshold(
    img,
    0.0,
    kind=@imgproc.AdaptiveMean,
    block_size=3,
    c_offset=0.0,
  )
  assert_eq(adap.rows, 4)
  let rs = @mooncv.resize(img, 2, 2, interp=@imgproc.Nearest)
  assert_eq(rs.rows, 2)
  let m = @mooncv.Mat::from_doubles(2, 2, 1, [0.0, 1.0, 1.0, 0.0])
  let remapped = @mooncv.remap(
    m,
    @mooncv.Mat::from_doubles(2, 2, 1, [0.0, 1.0, 0.0, 1.0]),
    @mooncv.Mat::from_doubles(2, 2, 1, [0.0, 0.0, 1.0, 1.0]),
  )
  assert_eq(remapped.at(0, 0), 0.0)
  assert_eq(remapped.at(1, 1), 0.0)
}

///|
test "site demos: points, contours and hough lines" {
  let square : Array[@imgproc.Point2f] = [
    { x: 10.0, y: 10.0, },
    { x: 0.0, y: 10.0, },
    { x: 10.0, y: 0.0, },
    { x: 0.0, y: 0.0, },
  ]
  let ordered = @mooncv.order_quad_points(square)
  assert_eq(ordered[0].x, 0.0)
  assert_eq(ordered[0].y, 0.0)
  assert_eq(ordered[1].x, 10.0)
  assert_eq(ordered[2].y, 10.0)
  let poly : Array[@imgproc.Point2i] = [
    { x: 0, y: 0, },
    { x: 5, y: 0, },
    { x: 10, y: 0, },
    { x: 10, y: 10, },
    { x: 0, y: 10, },
  ]
  let simp = @mooncv.approx_poly_dp(poly, 1.0)
  assert_true(simp.length() >= 2 && simp.length() < poly.length())
  let rect = @mooncv.bounding_rect(poly)
  assert_eq(rect.width, 11)
  assert_eq(rect.height, 11)
  let (_, rw, rh, _) = @mooncv.min_area_rect(poly)
  assert_true(rw > 0.0 && rh > 0.0)
  let line = @core.Mat::zeros(20, 20, channels=1)
  for x = 0; x < 20; x = x + 1 {
    line.set(10, x, 255.0)
  }
  let contours = @mooncv.find_contours(line)
  assert_eq(contours.length(), 1)
  let lr = @mooncv.bounding_rect(contours[0])
  assert_eq(lr.y, 10)
  assert_eq(lr.height, 1)
  let hl = @mooncv.hough_lines(line, threshold=8)
  assert_true(hl.length() > 0)
  let hc = @mooncv.hough_circles(line, 3, 6, threshold=10)
  assert_eq(hc.length() >= 0, true)
}

///|
test "site demos: pnp, matching, flow and stereo helpers" {
  let cam = @calib3d.CameraIntrinsics::new(
    fx=500.0,
    fy=500.0,
    cx=320.0,
    cy=320.0,
  )
  let obj : Array[@f64.Vec3] = [
    { x: 0.0, y: 0.0, z: 0.0, },
    { x: 10.0, y: 0.0, z: 0.0, },
    { x: 10.0, y: 10.0, z: 0.0, },
    { x: 0.0, y: 10.0, z: 0.0, },
  ]
  let img_pts : Array[@imgproc.Point2f] = [
    { x: 320.0, y: 320.0, },
    { x: 370.0, y: 320.0, },
    { x: 370.0, y: 370.0, },
    { x: 320.0, y: 370.0, },
  ]
  let pose = @mooncv.solve_pnp(obj, img_pts, cam)
  let err = @mooncv.reprojection_error(obj, img_pts, pose, cam)
  assert_true(err < 1.0e-3)
  let p1 : Array[@imgproc.Point2f] = [
    { x: 100.0, y: 120.0, },
    { x: 200.0, y: 130.0, },
    { x: 300.0, y: 140.0, },
    { x: 120.0, y: 220.0, },
    { x: 220.0, y: 230.0, },
    { x: 320.0, y: 240.0, },
    { x: 140.0, y: 320.0, },
    { x: 240.0, y: 330.0, },
  ]
  let p2 : Array[@imgproc.Point2f] = [
    { x: 110.0, y: 121.0, },
    { x: 210.0, y: 131.0, },
    { x: 310.0, y: 141.0, },
    { x: 130.0, y: 221.0, },
    { x: 230.0, y: 231.0, },
    { x: 330.0, y: 241.0, },
    { x: 150.0, y: 321.0, },
    { x: 250.0, y: 331.0, },
  ]
  let f = @mooncv.find_fundamental_mat(p1, p2)
  assert_eq(f.length(), 9)
  let descs : Array[Array[Double]] = [[1.0, 0.0], [0.0, 1.0]]
  let l2 = @mooncv.bf_match_l2(descs, descs, ratio=0.75)
  assert_eq(l2.length(), 2)
  let a = @core.Mat::zeros(20, 20, channels=1)
  for y = 4; y < 16; y = y + 1 {
    for x = 4; x < 16; x = x + 1 {
      a.set(y, x, 200.0)
    }
  }
  let corners = @mooncv.harris_corners(a, max_corners=20)
  assert_true(corners.length() > 0)
  let st = @mooncv.shi_tomasi_corners(a, max_corners=20)
  assert_true(st.length() > 0)
  let flow = @mooncv.calc_optical_flow_lk(
    a,
    a,
    [{ x: 8.0, y: 8.0, }],
    win_size=5,
  )
  assert_eq(flow.length(), 1)
  let left = @core.Mat::zeros(16, 16, channels=1)
  for y = 4; y < 12; y = y + 1 {
    for x = 4; x < 12; x = x + 1 {
      left.set(y, x, 200.0)
    }
  }
  let right = @core.Mat::zeros(16, 16, channels=1)
  for y = 4; y < 12; y = y + 1 {
    for x = 2; x < 10; x = x + 1 {
      right.set(y, x, 200.0)
    }
  }
  let disp = @mooncv.stereo_disparity_bm(
    left,
    right,
    num_disparities=4,
    block_size=3,
  )
  assert_eq(disp.rows, 16)
  assert_true(disp.at(8, 10) > 0.0)
}
