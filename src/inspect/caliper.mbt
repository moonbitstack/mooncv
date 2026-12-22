// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// 1D subpixel caliper measurement locating rising/falling edge pairs along a
// sampled intensity profile.

///|
/// Measured edge-pair span from a 1D caliper probe.
#derive(Eq, @debug.Debug)
pub(all) struct CaliperPair {
  first : Double
  second : Double
  width : Double
}

///|
/// Measures subpixel rising-to-falling edge pairs across a 1D intensity profile.
pub fn measure_edge_pairs(
  profile : ArrayView[Double],
  min_amp~ : Double = 10.0,
) -> Array[CaliperPair] {
  let n = profile.length()
  if n < 5 {
    return []
  }
  let grad = Array::make(n, 0.0)
  let ag = Array::make(n, 0.0)
  for i in 1..<(n - 1) {
    let d = 0.5 * (profile[i + 1] - profile[i - 1])
    grad[i] = d
    ag[i] = d.abs()
  }
  let mut rising : Double? = None
  let pairs : Array[CaliperPair] = []
  for i in 2..<(n - 2) {
    if ag[i] >= min_amp && ag[i] >= ag[i - 1] && ag[i] > ag[i + 1] {
      let pos = subpix_peak_1d(ag[:], i)
      if grad[i] > 0.0 {
        rising = Some(pos)
      } else if rising is Some(r) {
        pairs.push({ first: r, second: pos, width: pos - r, })
        rising = None
      }
    }
  }
  pairs
}
