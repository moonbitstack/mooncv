// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "event stream refractory, hot pixel, time surface, cmax, spike tensor" {
  let st = @video.EventStream::new(32, 32)
  // Moving vertical edge moving at vx = 100 px/s over 0.1s
  for i in 0..<20 {
    let t_us = i.to_int64() * 5000L
    let x = (10.0 + 100.0 * t_us.to_double() * 1.0e-6).round().to_int()
    if x >= 0 && x < 32 {
      for y in 8..<24 {
        st.push(@video.Event::new(x.to_uint16(), y.to_uint16(), t_us, true))
      }
    }
  }
  assert_true(st.len() > 0)
  let sliced = st.slice_time(0L, 50000L)
  assert_true(sliced.len() > 0 && sliced.len() < st.len())
  let ref_st = st.filter_refractory(refractory_us=1000L)
  assert_true(ref_st.len() <= st.len())
  let ts = @video.TimeSurface::build(st, tau_us=30000.0)
  let sae = ts.sae_mat(100000L)
  assert_eq(sae.channels, 2)
  let (_, var_zero) = @video.cmax_warp(st, 0.0, 0.0, 0L)
  let (iwe_true, var_true) = @video.cmax_warp(st, 100.0, 0.0, 0L)
  assert_true(var_true > var_zero)
  assert_true((@video.focus_variance(iwe_true) - var_true).abs() < 1.0e-9)
  let denoised = @video.denoise_events(st)
  assert_true(denoised.len() <= st.len())
  let (shape, data) = st.to_spike_tensor()
  assert_eq(shape[0], 10)
  assert_eq(shape[1], 32)
  assert_eq(shape[2], 32)
  let mut sum = 0.0
  for v in data {
    sum = sum + v
  }
  assert_true(sum > 0.0)
}

///|
test "video mog2, cnt, keyframe, camshift, sort, stabilize_2d" {
  let bg = @core.Mat::zeros(16, 16, channels=1, depth=@core.U8)
  for y in 0..<16 {
    for x in 0..<16 {
      bg.set(y, x, 100.0)
    }
  }
  let fg = bg.clone()
  fg.set(8, 8, 220.0)
  let mog = @video.Mog2Bg::new(16, 16)
  let _ = mog.apply(bg)
  let m = mog.apply(fg)
  assert_eq(m.at(8, 8), 255.0)
  let cnt = @video.CntBg::new(16, 16)
  let _ = cnt.apply(bg)
  let mc = cnt.apply(fg)
  assert_eq(mc.at(8, 8), 255.0)
  let (cx, cy, rw, rh, _) = @video.cam_shift(fg, 4, 4, 8, 8)
  assert_true(cx >= 0.0 && cy >= 0.0 && rw >= 0.0 && rh >= 0.0)
  let sort = @video.SortTracker::new()
  let d0 = [@core.DetBox::new(10.0, 10.0, 20.0, 20.0, score=0.9)]
  let r0 = sort.update(d0[:])
  let r1 = sort.update(d0[:])
  assert_eq(r0[0].tracker_id, r1[0].tracker_id)
  let (ox, oy) = @video.stabilize_2d(
    [0.0, 10.0, 0.0, 10.0][:],
    [0.0, 5.0, 0.0, 5.0][:],
  )
  assert_eq(ox.length(), 4)
  assert_eq(oy.length(), 4)
  let (oc_out, oc_tracks) = @video.oc_sort_step(
    [],
    [@core.DetBox::new(10.0, 10.0, 20.0, 20.0, score=0.9)][:],
  )
  assert_eq(oc_out.length(), 1)
  let (oc_out2, _) = @video.oc_sort_step(
    oc_tracks,
    [@core.DetBox::new(11.0, 10.0, 21.0, 20.0, score=0.9)][:],
  )
  assert_eq(oc_out2[0].tracker_id, oc_out[0].tracker_id)
  let (bot_out, bot_tracks) = @video.bot_sort_step(
    [],
    [@core.DetBox::new(10.0, 10.0, 20.0, 20.0, score=0.9)][:],
  )
  let (bot_out2, _) = @video.bot_sort_step(
    bot_tracks,
    [@core.DetBox::new(12.0, 10.0, 22.0, 20.0, score=0.8)][:],
    cam_dx=2.0,
    cam_dy=0.0,
  )
  assert_eq(bot_out2[0].tracker_id, bot_out[0].tracker_id)
}
