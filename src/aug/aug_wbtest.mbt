// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "convert_box round-trips Xyxy <-> Xywh <-> Cxcywh <-> Yolo" {
  let b = @core.DetBox::new(10.0, 20.0, 50.0, 100.0)
  let (x, y, w, h) = convert_box(b, Xyxy, Xywh)
  assert_eq((x, y, w, h), (10.0, 20.0, 40.0, 80.0))
  let (cx, cy, cw, ch) = convert_box(
    @core.DetBox::new(x, y, w, h),
    Xywh,
    Cxcywh,
  )
  assert_eq((cx, cy, cw, ch), (30.0, 60.0, 40.0, 80.0))
  let (yx, yy, yw, yh) = convert_box(b, Xyxy, Yolo, img_w=100.0, img_h=200.0)
  assert_true((yx - 0.3).abs() < 1.0e-9)
  assert_true((yy - 0.3).abs() < 1.0e-9)
  assert_true((yw - 0.4).abs() < 1.0e-9)
  assert_true((yh - 0.4).abs() < 1.0e-9)
}

///|
test "Replay JSON round-trip and flip_h_swap" {
  let r : Replay = { flip_h: true, flip_v: false, crop: Some((1, 2, 4, 5)), }
  let restored = Replay::from_json(r.to_json())
  assert_eq(restored.flip_h, true)
  assert_eq(restored.flip_v, false)
  assert_eq(restored.crop, Some((1, 2, 4, 5)))
  let img = @core.Mat::zeros(6, 8, channels=1, depth=@core.F64)
  img.set(0, 1, 99.0)
  let s = Sample::new(img, keypoints=[(1.0, 2.0), (6.0, 2.0)])
  let swapped = flip_h_swap(s, [(0, 1)])
  assert_true((swapped.keypoints[0].0 - 1.0).abs() < 1.0e-9)
  assert_true((swapped.keypoints[1].0 - 6.0).abs() < 1.0e-9)
  assert_true((swapped.image.at(0, 6) - 99.0).abs() < 1.0e-9)
}

///|
test "rotate_sample, resize_sample, and coarse_dropout" {
  let img = @core.Mat::zeros(8, 8, channels=1, depth=@core.F64)
  for y in 0..<8 {
    for x in 0..<8 {
      img.set(y, x, (y * 8 + x).to_double())
    }
  }
  let s = Sample::new(img, boxes=[@core.DetBox::new(1.0, 1.0, 5.0, 5.0)], keypoints=[
    (2.0, 2.0),
  ])
  let rot0 = rotate_sample(s, 0.0)
  assert_true((rot0.image.at(3, 4) - img.at(3, 4)).abs() < 1.0e-9)
  let resized = resize_sample(s, 16, 16)
  assert_eq(resized.image.rows, 16)
  assert_eq(resized.image.cols, 16)
  assert_true((resized.keypoints[0].0 - 4.0).abs() < 1.0e-9)
  let k = @key.Key::new(42UL)
  let d1 = coarse_dropout(s, k, max_holes=2, hole_h=2, hole_w=2, fill=-1.0)
  let d2 = coarse_dropout(s, k, max_holes=2, hole_h=2, hole_w=2, fill=-1.0)
  assert_eq(d1.image.to_doubles(), d2.image.to_doubles())
}

///|
test "keyed pixel and policy augmentations are deterministic" {
  let img = @core.Mat::zeros(8, 8, channels=3, depth=@core.F64)
  for y in 0..<8 {
    for x in 0..<8 {
      img.set(y, x, 100.0 + x.to_double() * 5.0, c=0)
      img.set(y, x, 80.0 + y.to_double() * 4.0, c=1)
      img.set(y, x, 60.0 + (x + y).to_double() * 2.0, c=2)
    }
  }
  let k = @key.Key::new(123UL)
  let j1 = color_jitter(img, k)
  let j2 = color_jitter(img, k)
  assert_eq(j1.to_doubles(), j2.to_doubles())
  let p1 = add_poisson_noise(img, k)
  let p2 = add_poisson_noise(img, k)
  assert_eq(p1.to_doubles(), p2.to_doubles())
  let s = Sample::new(img)
  let ra1 = rand_aug_key(s, 3, 0.5, k)
  let ra2 = rand_aug_key(s, 3, 0.5, k)
  assert_eq(ra1.image.to_doubles(), ra2.image.to_doubles())
  let ta = trivial_aug_key(s, k)
  assert_eq(ta.image.rows, 8)
  let aa = auto_aug_key(s, k)
  assert_eq(aa.image.cols, 8)
  let am = aug_mix_key(img, k, width=2, depth=2)
  assert_eq(am.channels, 3)
  let mb = motion_blur(img, 3, 0.0)
  assert_eq(mb.rows, 8)
  let sh = random_shadow(img, k)
  assert_eq(sh.cols, 8)
}

///|
test "fda_adapt transfers DC mean while preserving shape" {
  let src = @core.Mat::zeros(4, 4, channels=1, depth=@core.F64)
  let tgt = @core.Mat::zeros(4, 4, channels=1, depth=@core.F64)
  for y in 0..<4 {
    for x in 0..<4 {
      src.set(y, x, 10.0 + (x % 2).to_double() * 20.0)
      tgt.set(y, x, 100.0 + (x % 2).to_double() * 20.0)
    }
  }
  let out = fda_adapt(src, tgt, beta=0.1)
  let (m_out, _) = @core.mean_std(out)
  let (m_tgt, _) = @core.mean_std(tgt)
  assert_true((m_out - m_tgt).abs() < 1.0)
}

///|
test "mosaic9, copy_paste, and collate_batch" {
  let a = @core.Mat::zeros(4, 4, channels=1, depth=@core.F64)
  a.set(1, 1, 50.0)
  let s = Sample::new(a, boxes=[@core.DetBox::new(1.0, 1.0, 3.0, 3.0)])
  let m9 = mosaic9([s, s, s, s, s, s, s, s, s][:])
  assert_eq(m9.image.rows, 12)
  assert_eq(m9.image.cols, 12)
  assert_eq(m9.boxes.length(), 9)
  let mask = @core.Mat::zeros(4, 4, channels=1, depth=@core.F64)
  mask.set(1, 1, 1.0)
  let cp = copy_paste(s, s, mask)
  assert_eq(cp.boxes.length(), 2)
  let batch = collate_batch([a, a][:])
  assert_eq(batch.shape(), [2, 1, 4, 4])
}

///|
test "GpuAugPipe fuses multiple transforms into one pass" {
  let img = @core.Mat::zeros(8, 8, channels=1, depth=@core.F64)
  for y in 0..<8 {
    for x in 0..<8 {
      img.set(y, x, (y * 10 + x).to_double())
    }
  }
  let batch = collate_batch([img, img][:])
  let pipe = GpuAugPipe::new()
    .add_transform(affine_matrix_2d(angle_rad=0.2, scale_x=1.1, scale_y=1.1))
    .add_transform(affine_matrix_2d(angle_rad=-0.2, tx=0.1, ty=-0.1))
  assert_eq(pipe.transform_count(), 2)
  let out = pipe.apply(
    batch,
    out_h=8,
    out_w=8,
    mode=Bilinear,
    padding=Border,
    color_key=@key.Key::new(7UL),
    brightness=0.1,
    contrast=0.1,
  )
  assert_eq(out.shape(), [2, 1, 8, 8])
  let id_pipe = GpuAugPipe::new()
  let same = id_pipe.apply(batch, out_h=8, out_w=8, mode=Nearest, padding=Zeros)
  assert_eq(same.shape(), [2, 1, 8, 8])
  let d_in = batch.to_doubles() catch { _ => [] }
  let d_out = same.to_doubles() catch { _ => [] }
  assert_true((d_in[27] - d_out[27]).abs() < 1.0e-9)
}

///|
test "split_sample_key determinism and GpuAugPipe fused vs single warp" {
  let root = @key.Key::new(99UL)
  let ks1 = split_sample_key(root, 4)
  let ks2 = split_sample_key(root, 4)
  assert_eq(ks1.length(), 4)
  assert_eq(ks1[2].uniform_f64(0UL), ks2[2].uniform_f64(0UL))
  assert_true(ks1[0].uniform_f64(0UL) != ks1[1].uniform_f64(0UL))

  let img = @core.Mat::zeros(10, 10, channels=1, depth=@core.F64)
  for y in 0..<10 {
    for x in 0..<10 {
      img.set(y, x, (y * 12 + x * 3).to_double())
    }
  }
  let batch = collate_batch([img][:])
  let m1 = affine_matrix_2d(angle_rad=0.15, scale_x=1.05, scale_y=0.95)
  let m2 = affine_matrix_2d(tx=0.12, ty=-0.08)
  let pipe = GpuAugPipe::new().add_transform(m1).add_transform(m2)
  let fused_m = pipe.fused_matrix()
  let out_pipe = pipe.apply(
    batch,
    out_h=10,
    out_w=10,
    mode=Bilinear,
    padding=Reflection,
  )
  let out_direct = batch_warp_affine(
    batch,
    [fused_m][:],
    out_h=10,
    out_w=10,
    mode=Bilinear,
    padding=Reflection,
  )
  let a = out_pipe.to_doubles() catch { _ => [] }
  let b = out_direct.to_doubles() catch { _ => [] }
  assert_eq(a.length(), b.length())
  for i in 0..<a.length() {
    assert_true((a[i] - b[i]).abs() < 1.0e-12)
  }
  // Determinism check
  let out_pipe2 = pipe.apply(
    batch,
    out_h=10,
    out_w=10,
    mode=Bilinear,
    padding=Reflection,
  )
  assert_eq(a, out_pipe2.to_doubles() catch { _ => [] })
}
