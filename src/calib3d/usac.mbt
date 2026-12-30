// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Generic robust model estimation (RANSAC & MAGSAC-style soft sigma-consensus
// scoring) with deterministic index sampling.

///|
/// Robust estimator scoring mode.
#derive(Eq, @debug.Debug)
pub(all) enum UsacScore {
  /// Hard inlier threshold count.
  Ransac
  /// Soft truncated quadratic consensus score (MAGSAC-style).
  Magsac
}

///|
/// Configuration for robust model estimation.
#derive(Debug)
pub(all) struct UsacConfig {
  score : UsacScore
  threshold : Double
  max_iters : Int32
}

///|
/// Default USAC configuration using MAGSAC-style scoring.
pub fn UsacConfig::default(
  threshold~ : Double = 3.0,
  max_iters~ : Int32 = 200,
) -> UsacConfig {
  { score: Magsac, threshold, max_iters, }
}

///|
/// Scores a residual vector under hard RANSAC inlier counting or soft
/// MAGSAC-style truncated quadratic scoring.
pub fn consensus_score(
  residuals : Array[Double],
  cfg : UsacConfig,
) -> (Int32, Double) {
  let th = if cfg.threshold > 1.0e-9 { cfg.threshold } else { 1.0 }
  let th2 = th * th
  let mut inliers = 0
  let mut score = 0.0
  for r in residuals {
    let ar = r.abs()
    if ar <= th {
      inliers = inliers + 1
      match cfg.score {
        Ransac => score = score + 1.0
        Magsac => score = score + (1.0 - ar * ar / th2)
      }
    }
  }
  (inliers, score)
}

///|
/// Fits a robust 2D line `a * x + b * y + c = 0` (`a^2 + b^2 = 1`) via
/// deterministic strided RANSAC/MAGSAC hypothesis sampling.
pub fn fit_line_usac(
  pts : Array[(Double, Double)],
  cfg~ : UsacConfig = UsacConfig::default(),
) -> ((Double, Double, Double), Array[Bool]) {
  let n = pts.length()
  if n < 2 {
    return ((0.0, 1.0, 0.0), Array::make(n, false))
  }
  let mut best_model = (0.0, 1.0, 0.0)
  let mut best_score = -1.0
  let mut best_inliers = Array::make(n, false)
  let mut seed = 0x9E3779B9U
  let next_idx = fn(m : Int32) -> Int32 {
    seed = seed * 1664525U + 1013904223U
    (seed % m.reinterpret_as_uint()).reinterpret_as_int()
  }
  for _it in 0..<cfg.max_iters {
    let i0 = next_idx(n)
    let mut i1 = next_idx(n)
    if i1 == i0 {
      i1 = (i0 + 1) % n
    }
    let dx = pts[i1].0 - pts[i0].0
    let dy = pts[i1].1 - pts[i0].1
    let len = (dx * dx + dy * dy).sqrt()
    if len < 1.0e-12 {
      continue
    }
    let a = -dy / len
    let b = dx / len
    let c = -(a * pts[i0].0 + b * pts[i0].1)
    let res = Array::makei(n, fn(k) { a * pts[k].0 + b * pts[k].1 + c })
    let (_, sc) = consensus_score(res, cfg)
    if sc > best_score {
      best_score = sc
      best_model = (a, b, c)
      best_inliers = Array::makei(n, fn(k) { res[k].abs() <= cfg.threshold })
    }
  }
  (best_model, best_inliers)
}

///|
/// Runs generic deterministic USAC/MAGSAC++ estimation using caller-supplied
/// minimal-sample solver `fit` and point-to-model `residual` callbacks.
pub fn[M, S] fit_robust_usac(
  samples : ArrayView[S],
  min_samples : Int32,
  fit : (ArrayView[S], ArrayView[Int32]) -> M?,
  residual : (M, S) -> Double,
  cfg~ : UsacConfig = UsacConfig::default(),
  seed~ : UInt32 = 0x9E3779B9U,
) -> (M?, Array[Bool], Double) {
  let n = samples.length()
  let k = min_samples.to_int()
  if n < k || k <= 0 {
    return (None, Array::make(n, false), 0.0)
  }
  let mut s = seed
  let next_idx = fn(m : Int32) -> Int32 {
    s = s * 1664525U + 1013904223U
    (s % m.reinterpret_as_uint()).reinterpret_as_int()
  }
  let mut best_model : M? = None
  let mut best_score = -1.0
  let mut best_inliers = Array::make(n, false)
  for _it in 0..<cfg.max_iters {
    let idxs : Array[Int32] = []
    for _j in 0..<k {
      let mut cand = next_idx(n)
      let mut tries = 0
      while tries < 8 {
        let mut dup = false
        for prev in idxs {
          if prev == cand {
            dup = true
            break
          }
        }
        if !dup {
          break
        }
        cand = (cand + 1) % n
        tries = tries + 1
      }
      idxs.push(cand)
    }
    match fit(samples, idxs[:]) {
      None => continue
      Some(m) => {
        let res = Array::makei(n, fn(i) { residual(m, samples[i]) })
        let (_, sc) = consensus_score(res, cfg)
        if sc > best_score {
          best_score = sc
          best_model = Some(m)
          best_inliers = Array::makei(n, fn(i) { res[i].abs() <= cfg.threshold })
        }
      }
    }
  }
  (best_model, best_inliers, if best_score > 0.0 { best_score } else { 0.0 })
}

///|
/// Computes MAGSAC-style soft truncated quadratic inlier weight in `[0.0, 1.0]`.
pub fn magsac_weight(residual : Double, threshold : Double) -> Double {
  let th = if threshold > 1.0e-9 { threshold } else { 1.0 }
  let ar = residual.abs()
  if ar >= th {
    0.0
  } else {
    let r = ar / th
    1.0 - r * r
  }
}

///|
/// Generates a progressive (`PROSAC`-style) sample of `k` distinct indices
/// biased toward higher-ranked correspondences as `iter` starts from `0`.
pub fn prosac_sample(
  n : Int32,
  k : Int32,
  iter : Int32,
  max_iters : Int32,
  seed : UInt32,
) -> (Array[Int32], UInt32) {
  let ni = n.to_int()
  let ki = k.to_int()
  if ni <= 0 || ki <= 0 || ki > ni {
    return ([], seed)
  }
  let denom = if max_iters > 1 { (max_iters - 1).to_double() } else { 1.0 }
  let frac = (iter.to_double() / denom).clamp(min=0.0, max=1.0)
  let pool_f = ki.to_double() + frac * (ni - ki).to_double()
  let pool = pool_f.round().to_int().clamp(min=ki, max=ni)
  let mut s = seed
  let idxs : Array[Int32] = []
  for _j in 0..<ki {
    s = s * 1664525U + 1013904223U
    let mut cand = (s % pool.reinterpret_as_uint()).reinterpret_as_int()
    let mut tries = 0
    while tries < pool {
      let mut dup = false
      for prev in idxs {
        if prev == cand {
          dup = true
          break
        }
      }
      if !dup {
        break
      }
      cand = (cand + 1) % pool
      tries = tries + 1
    }
    idxs.push(cand)
  }
  (idxs, s)
}

///|
/// Open robust model contract for USAC/MAGSAC++ estimation.
pub(open) trait RobustModel {
  fn min_samples(Self) -> Int32
  fn eval_residual(Self, Int32) -> Double
}
