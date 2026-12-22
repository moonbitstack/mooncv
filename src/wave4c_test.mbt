// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "wave4c: D13 relocations (integral, cascade, flow, track)" {
  // imgproc integral/integral2/accumulate
  let img = @core.Mat::from_doubles(3, 3, 1, [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
  ])
  let sat = @imgproc.integral_image(img)
  assert_true((@imgproc.rect_sum(sat, 0, 0, 3, 3) - 45.0).abs() < 1.0e-9)
  assert_true((@imgproc.rect_sum(sat, 1, 1, 2, 2) - 28.0).abs() < 1.0e-9)
  let (s1, s2) = @imgproc.integral2(img)
  assert_true((@imgproc.rect_sum(s1, 0, 0, 3, 3) - 45.0).abs() < 1.0e-9)
  assert_true((@imgproc.rect_sum(s2, 0, 0, 3, 3) - 285.0).abs() < 1.0e-9)
  let _ = @imgproc.integral_tilted(img)
  let acc = @core.Mat::zeros(3, 3, channels=1, depth=@core.F64)
  @imgproc.accumulate(img, acc)
  assert_true((acc.at(2, 2) - 9.0).abs() < 1.0e-9)
  @imgproc.accumulate_weighted(img, acc, alpha=0.5)
  assert_true((acc.at(2, 2) - 9.0).abs() < 1.0e-9)

  // detect Haar-like response & Cascade
  let stripe = @core.Mat::zeros(4, 4, channels=1, depth=@core.F64)
  for y in 0..<2 {
    for x in 0..<4 {
      stripe.set(y, x, 100.0)
    }
  }
  let s_sat = @imgproc.integral_image(stripe)
  assert_true(
    (@detect.haar_like_response(s_sat, 0, 0, 4, 4) - 800.0).abs() < 1.0e-9,
  )
  let cascade = @detect.Cascade::new(win_w=4, win_h=4, [
    {
      threshold: 0.5,
      stumps: [
        {
          rects: [
            { x: 0, y: 0, w: 4, h: 2, weight: 1.0, },
            { x: 0, y: 2, w: 4, h: 2, weight: -1.0, },
          ],
          threshold: 500.0,
          left_val: 0.0,
          right_val: 1.0,
        },
      ],
    },
  ])
  let dets = cascade.detect_sat(s_sat, step=1)
  assert_eq(dets.length(), 1)

  // video flow_lk, update_mhi, flow_block, KalmanTracker2D, mean_shift
  let prev = @core.Mat::zeros(8, 8, channels=1, depth=@core.F64)
  let next = @core.Mat::zeros(8, 8, channels=1, depth=@core.F64)
  prev.set(3, 3, 255.0)
  next.set(3, 4, 255.0)
  let _ = @video.flow_lk(prev, next, [{ x: 3.0, y: 3.0, }], win_size=3)
  let fb = @video.flow_block(prev, next, radius=2, patch=0)
  assert_eq(fb.at(3, 3, c=0), 1.0)
  assert_eq(fb.at(3, 3, c=1), 0.0)
  let mhi = @core.Mat::zeros(8, 8, channels=1, depth=@core.F64)
  @video.update_mhi(prev, mhi, timestamp=2.0, duration=1.0)
  assert_eq(mhi.at(3, 3), 2.0)
  @video.update_mhi(next, mhi, timestamp=4.0, duration=1.0)
  assert_eq(mhi.at(3, 3), 0.0)
  assert_eq(mhi.at(3, 4), 4.0)

  let kt = @video.KalmanTracker2D::new(x0=0.0, y0=0.0)
  let _ = kt.predict(dt=1.0)
  let est = kt.update(2.0, 4.0)
  assert_true(est.x > 0.0 && est.y > 0.0)
  let prob = @core.Mat::zeros(10, 10, channels=1, depth=@core.F64)
  prob.set(5, 6, 100.0)
  let (mx, my) = @video.mean_shift(prob, 4, 3, 4, 4)
  assert_true(mx >= 3 && mx <= 5 && my >= 2 && my <= 4)
}

///|
test "wave4c: photo denoise/hdr/clone/ccm" {
  let flat = @core.Mat::zeros(5, 5, channels=1, depth=@core.F64)
  for y in 0..<5 {
    for x in 0..<5 {
      flat.set(y, x, 50.0)
    }
  }
  let nlm = @photo.nl_means(flat, h_param=5.0, patch_radius=1, search_radius=2)
  assert_true((nlm.at(2, 2) - 50.0).abs() < 1.0e-6)
  let tv = @photo.tv_denoise(flat, weight=2.0, iters=10)
  assert_true((tv.at(2, 2) - 50.0).abs() < 1.0e-6)
  flat.set(2, 2, 120.0)
  let (fg, bg) = @photo.rolling_ball(flat, radius=1)
  assert_true((fg.at(2, 2) - 70.0).abs() < 1.0e-9)
  assert_true((bg.at(2, 2) - 50.0).abs() < 1.0e-9)
  let psf = @core.Mat::from_doubles(1, 1, 1, [1.0])
  let deconv = @photo.richardson_lucy(flat, psf, iters=3)
  assert_true((deconv.at(2, 2) - 120.0).abs() < 1.0e-6)

  // HDR align_mtb, merge_mertens, tonemap
  let f0 = @core.Mat::zeros(6, 6, channels=1, depth=@core.F64)
  let f1 = @core.Mat::zeros(6, 6, channels=1, depth=@core.F64)
  f0.set(2, 2, 200.0)
  f0.set(2, 3, 200.0)
  f1.set(2, 3, 200.0)
  f1.set(2, 4, 200.0)
  let (dx, dy) = @photo.align_mtb(f1, f0, max_shift=2)
  assert_eq(dx, 1)
  assert_eq(dy, 0)
  let fused = @photo.merge_mertens([f0, f1])
  assert_eq(fused.rows, 6)
  let hdr = @core.Mat::from_doubles(1, 2, 1, [1.0, 10.0])
  let tm_r = @photo.tonemap_reinhard(hdr, gamma=1.0)
  assert_true((tm_r.at(0, 0) - 0.5).abs() < 1.0e-9)
  let tm_d = @photo.tonemap_drago(hdr, bias=0.85)
  assert_true(tm_d.at(0, 1) >= 0.0 && tm_d.at(0, 1) <= 1.0)

  // WB, decolor, oil_paint, ColorCardModel
  let rgb = @core.Mat::zeros(3, 3, channels=3, depth=@core.F64)
  for y in 0..<3 {
    for x in 0..<3 {
      rgb.set(y, x, 100.0, c=0)
      rgb.set(y, x, 50.0, c=1)
      rgb.set(y, x, 25.0, c=2)
    }
  }
  let wb = @photo.grayworld_wb(rgb)
  assert_true((wb.at(0, 0, c=0) - wb.at(0, 0, c=1)).abs() < 1.0e-6)
  let _ = @photo.simple_wb(rgb)
  let dec = @photo.decolor(rgb)
  assert_eq(dec.channels, 1)
  let oil = @photo.oil_paint(rgb, radius=1, levels=4)
  assert_eq(oil.channels, 3)

  let meas = [
    (10.0, 0.0, 0.0),
    (0.0, 20.0, 0.0),
    (0.0, 0.0, 30.0),
    (5.0, 10.0, 15.0),
  ]
  let refp = [
    (20.0, 0.0, 0.0),
    (0.0, 40.0, 0.0),
    (0.0, 0.0, 60.0),
    (10.0, 20.0, 30.0),
  ]
  let ccm = @photo.ColorCardModel::fit(meas, refp)
  assert_true(ccm.rmse(meas, refp) < 1.0e-9)
  let corrected = ccm.apply(rgb)
  assert_true((corrected.at(0, 0, c=0) - 200.0).abs() < 1.0e-6)
}

///|
test "wave4c: aug Sample/Replay/spatial/mix" {
  let img = @core.Mat::zeros(4, 6, channels=1, depth=@core.F64)
  img.set(0, 0, 100.0)
  let sample = @aug.Sample::new(
    img,
    boxes=[
      {
        x1: 0.0,
        y1: 0.0,
        x2: 2.0,
        y2: 2.0,
        score: 1.0,
        class_id: 1,
        tracker_id: None,
      },
    ],
    keypoints=[(0.0, 0.0)],
  )
  let fh = @aug.flip_h(sample)
  assert_eq(fh.image.at(0, 5), 100.0)
  assert_eq(fh.boxes[0].x1, 4.0)
  assert_eq(fh.boxes[0].x2, 6.0)
  assert_eq(fh.keypoints[0].0, 5.0)
  let fv = @aug.flip_v(sample)
  assert_eq(fv.image.at(3, 0), 100.0)
  let rep : @aug.Replay = {
    flip_h: true,
    flip_v: false,
    crop: Some((2, 0, 4, 4)),
  }
  let replayed = @aug.replay_sample(sample, rep)
  assert_eq(replayed.image.rows, 4)
  assert_eq(replayed.image.cols, 4)
  assert_eq(replayed.boxes[0].x1, 2.0)

  let b = @core.Mat::zeros(4, 6, channels=1, depth=@core.F64)
  for y in 0..<4 {
    for x in 0..<6 {
      b.set(y, x, 100.0)
    }
  }
  let zero = @core.Mat::zeros(4, 6, channels=1, depth=@core.F64)
  let mx = @aug.mixup(zero, b, 0.25)
  assert_true((mx.at(0, 0) - 75.0).abs() < 1.0e-9)
  let cm = @aug.cutmix(zero, b, 1, 1, 3, 3)
  assert_eq(cm.at(1, 1), 100.0)
  assert_eq(cm.at(0, 0), 0.0)

  let m4 = @aug.mosaic4(sample, sample, sample, sample)
  assert_eq(m4.image.rows, 8)
  assert_eq(m4.image.cols, 12)
  assert_eq(m4.boxes.length(), 4)
  assert_eq(m4.boxes[3].x1, 6.0)
  assert_eq(m4.boxes[3].y1, 4.0)
}
