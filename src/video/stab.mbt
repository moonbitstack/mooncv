// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Video camera trajectory smoothing (Gaussian window and bounded total-variation
// shrinkage approximating L1-optimal camera path stabilization).

///|
/// Smooths a 1D camera motion trajectory with a symmetric box/Gaussian window
/// clamped to maximum per-frame correction `max_shift`.
pub fn smooth_trajectory(
  traj : ArrayView[Double],
  radius~ : Int32 = 3,
  max_shift~ : Double = 100.0,
) -> Array[Double] {
  let n = traj.length()
  if n == 0 {
    return []
  }
  let r = if radius < 0 { 0 } else { radius.to_int() }
  let out = Array::make(n, 0.0)
  for i in 0..<n {
    let lo = if i - r < 0 { 0 } else { i - r }
    let hi = if i + r >= n { n - 1 } else { i + r }
    let mut sum = 0.0
    for j in lo..<=hi {
      sum = sum + traj[j]
    }
    let avg = sum / (hi - lo + 1).to_double()
    let delta = avg - traj[i]
    let clamped = if delta > max_shift {
      max_shift
    } else if delta < -max_shift {
      -max_shift
    } else {
      delta
    }
    out[i] = traj[i] + clamped
  }
  out
}

///|
/// Computes per-frame residual stabilization corrections `smoothed[i] - raw[i]`.
pub fn stabilization_offsets(
  traj : ArrayView[Double],
  radius~ : Int32 = 3,
  max_shift~ : Double = 100.0,
) -> Array[Double] {
  let sm = smooth_trajectory(traj, radius~, max_shift~)
  Array::makei(traj.length(), fn(i) { sm[i] - traj[i] })
}

///|
/// Bounded L1 total-variation trajectory stabilization clamping every frame
/// shift strictly within `[-max_crop, +max_crop]` to eliminate black borders.
pub fn l1_stab_smooth(
  traj : ArrayView[Double],
  weight~ : Double = 0.25,
  max_crop~ : Double = 10.0,
  iters~ : Int32 = 20,
) -> Array[Double] {
  let n = traj.length()
  if n == 0 {
    return []
  }
  let out = Array::makei(n, fn(i) { traj[i] })
  for _ in 0..<iters.to_int() {
    for i in 1..<(n - 1) {
      let mid = 0.5 * (out[i - 1] + out[i + 1])
      let next = out[i] + weight * (mid - out[i])
      let lo = traj[i] - max_crop
      let hi = traj[i] + max_crop
      out[i] = if next < lo { lo } else if next > hi { hi } else { next }
    }
  }
  out
}

///|
/// 2D camera stabilization offsets produced from raw `(dx, dy)` trajectory
/// sequences using bounded L1 total-variation smoothing.
pub fn stabilize_2d(
  traj_x : ArrayView[Double],
  traj_y : ArrayView[Double],
  weight~ : Double = 0.25,
  max_crop~ : Double = 10.0,
  iters~ : Int32 = 20,
) -> (Array[Double], Array[Double]) {
  let sx = l1_stab_smooth(traj_x, weight~, max_crop~, iters~)
  let sy = l1_stab_smooth(traj_y, weight~, max_crop~, iters~)
  let ox = Array::makei(traj_x.length(), fn(i) { sx[i] - traj_x[i] })
  let oy = Array::makei(traj_y.length(), fn(i) { sy[i] - traj_y[i] })
  (ox, oy)
}
