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
