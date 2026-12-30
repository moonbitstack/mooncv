// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Deterministic AutoAugment, RandAugment, TrivialAugmentWide, and AugMix policies.

///|
/// Elementary policy augmentation operators.
#derive(Eq, @debug.Debug)
pub(all) enum PolicyOp {
  Identity
  FlipH
  FlipV
  Solarize
  Posterize
  AutoContrast
  Brightness
}

///|
fn pick_byte(seed : BytesView, idx : Int32) -> Int32 {
  if seed.length() == 0 {
    idx & 0xFF
  } else {
    seed[idx % seed.length()].to_int()
  }
}

///|
fn op_from_idx(idx : Int32) -> PolicyOp {
  match idx % 7 {
    0 => Identity
    1 => FlipH
    2 => FlipV
    3 => Solarize
    4 => Posterize
    5 => AutoContrast
    _ => Brightness
  }
}

///|
fn apply_op(
  sample : Sample,
  op : PolicyOp,
  magnitude : Double,
) -> Sample raise @core.Refused {
  match op {
    Identity => sample
    FlipH => flip_h(sample)
    FlipV => flip_v(sample)
    Solarize =>
      {
        image: @core.solarize(sample.image, thresh=255.0 - magnitude * 128.0),
        mask: sample.mask,
        boxes: sample.boxes,
        keypoints: sample.keypoints,
      }
    Posterize => {
      let bits = 8 - (magnitude * 4.0).to_int()
      let b = if bits < 1 { 1 } else if bits > 8 { 8 } else { bits }
      {
        image: @core.posterize(sample.image, b),
        mask: sample.mask,
        boxes: sample.boxes,
        keypoints: sample.keypoints,
      }
    }
    AutoContrast =>
      {
        image: @core.autocontrast(sample.image),
        mask: sample.mask,
        boxes: sample.boxes,
        keypoints: sample.keypoints,
      }
    Brightness => {
      let h = sample.image.rows.to_int()
      let w = sample.image.cols.to_int()
      let ch = sample.image.channels.to_int()
      let factor = 0.5 + magnitude
      let out = @core.Mat::zeros(h, w, channels=ch, depth=sample.image.depth)
      for y in 0..<h {
        for x in 0..<w {
          for c in 0..<ch {
            let v = sample.image.at(y, x, c~) * factor
            let cl = if v < 0.0 { 0.0 } else if v > 255.0 { 255.0 } else { v }
            out.set(y, x, cl, c~)
          }
        }
      }
      {
        image: out,
        mask: sample.mask,
        boxes: sample.boxes,
        keypoints: sample.keypoints,
      }
    }
  }
}

///|
/// Deterministic `RandAugment(n, m)` applying `n` randomly sampled operations
/// at normalized severity `m` in `[0, 1]`.
pub fn rand_aug(
  sample : Sample,
  n_ops : Int32,
  magnitude : Double,
  seed : BytesView,
) -> Sample raise @core.Refused {
  let m = if magnitude < 0.0 {
    0.0
  } else if magnitude > 1.0 {
    1.0
  } else {
    magnitude
  }
  let mut cur = sample
  let n = if n_ops > 0 { n_ops.to_int() } else { 0 }
  for i in 0..<n {
    let op = op_from_idx(pick_byte(seed, i))
    cur = apply_op(cur, op, m)
  }
  cur
}

///|
/// Deterministic `TrivialAugmentWide` applying exactly one operation sampled
/// at a randomly chosen severity.
pub fn trivial_aug(
  sample : Sample,
  seed : BytesView,
) -> Sample raise @core.Refused {
  let op = op_from_idx(pick_byte(seed, 0))
  let mag = pick_byte(seed, 1).to_double() / 255.0
  apply_op(sample, op, mag)
}

///|
/// Deterministic `AutoAugment` picking one of four fixed two-stage sub-policies.
pub fn auto_aug(
  sample : Sample,
  seed : BytesView,
) -> Sample raise @core.Refused {
  let choice = pick_byte(seed, 0) % 4
  match choice {
    0 => {
      let s1 = apply_op(sample, FlipH, 0.5)
      apply_op(s1, AutoContrast, 0.5)
    }
    1 => {
      let s1 = apply_op(sample, Posterize, 0.4)
      apply_op(s1, Brightness, 0.6)
    }
    2 => {
      let s1 = apply_op(sample, Solarize, 0.3)
      apply_op(s1, FlipV, 0.5)
    }
    _ => {
      let s1 = apply_op(sample, AutoContrast, 0.5)
      apply_op(s1, Brightness, 0.4)
    }
  }
}

///|
/// Deterministic `AugMix` blending `width` augmented chains with the clean
/// input image via convex mixing weights.
pub fn aug_mix(
  src : @core.Mat,
  width~ : Int32 = 3,
  depth~ : Int32 = 2,
  seed : BytesView,
) -> @core.Mat raise @core.Refused {
  let k = if width > 0 { width.to_int() } else { 1 }
  let d = if depth > 0 { depth.to_int() } else { 1 }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let acc = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  let base_sample = Sample::new(src)
  let mut wsum = 0.0
  for i in 0..<k {
    let wt = (pick_byte(seed, i * 7) + 1).to_double()
    wsum = wsum + wt
    let mut cur = base_sample
    for j in 0..<d {
      let op = op_from_idx(pick_byte(seed, i * 13 + j + 1))
      let mag = pick_byte(seed, i * 17 + j + 2).to_double() / 255.0
      cur = apply_op(cur, op, mag)
    }
    for y in 0..<h {
      for x in 0..<w {
        for c in 0..<ch {
          acc.set(y, x, acc.at(y, x, c~) + wt * cur.image.at(y, x, c~), c~)
        }
      }
    }
  }
  let m = pick_byte(seed, 31).to_double() / 255.0 * 0.5 + 0.25
  let out = @core.Mat::zeros(h, w, channels=ch, depth=src.depth)
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        let mix_v = acc.at(y, x, c~) / wsum
        out.set(y, x, (1.0 - m) * src.at(y, x, c~) + m * mix_v, c~)
      }
    }
  }
  out
}

///|
/// Stateless `@moonrand/key.Key` variant of `rand_aug`.
pub fn rand_aug_key(
  sample : Sample,
  n_ops : Int32,
  magnitude : Double,
  rng_key : @key.Key,
) -> Sample raise @core.Refused {
  let m = if magnitude < 0.0 {
    0.0
  } else if magnitude > 1.0 {
    1.0
  } else {
    magnitude
  }
  let mut cur = sample
  let n = if n_ops > 0 { n_ops.to_int() } else { 0 }
  for i in 0..<n {
    let idx = (rng_key.hash_at(i.to_uint64()) % 7UL).to_int()
    cur = apply_op(cur, op_from_idx(idx), m)
  }
  cur
}

///|
/// Stateless `@moonrand/key.Key` variant of `trivial_aug`.
pub fn trivial_aug_key(
  sample : Sample,
  rng_key : @key.Key,
) -> Sample raise @core.Refused {
  let idx = (rng_key.hash_at(0UL) % 7UL).to_int()
  let mag = rng_key.uniform_f64(1UL)
  apply_op(sample, op_from_idx(idx), mag)
}

///|
/// Stateless `@moonrand/key.Key` variant of `auto_aug`.
pub fn auto_aug_key(
  sample : Sample,
  rng_key : @key.Key,
) -> Sample raise @core.Refused {
  let choice = (rng_key.hash_at(0UL) % 4UL).to_int()
  match choice {
    0 => {
      let s1 = apply_op(sample, FlipH, 0.5)
      apply_op(s1, AutoContrast, 0.5)
    }
    1 => {
      let s1 = apply_op(sample, Posterize, 0.4)
      apply_op(s1, Brightness, 0.6)
    }
    2 => {
      let s1 = apply_op(sample, Solarize, 0.3)
      apply_op(s1, FlipV, 0.5)
    }
    _ => {
      let s1 = apply_op(sample, AutoContrast, 0.5)
      apply_op(s1, Brightness, 0.4)
    }
  }
}

///|
/// Stateless `@moonrand/key.Key` variant of `aug_mix`.
pub fn aug_mix_key(
  src : @core.Mat,
  rng_key : @key.Key,
  width~ : Int32 = 3,
  depth~ : Int32 = 2,
) -> @core.Mat raise @core.Refused {
  let k = if width > 0 { width.to_int() } else { 1 }
  let d = if depth > 0 { depth.to_int() } else { 1 }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let acc = @core.Mat::zeros(h, w, channels=ch, depth=@core.F64)
  let base_sample = Sample::new(src)
  let chain_keys = rng_key.split_n(k)
  let mut wsum = 0.0
  for i in 0..<k {
    let ck = chain_keys[i]
    let wt = ck.uniform_f64(0UL) + 0.05
    wsum = wsum + wt
    let mut cur = base_sample
    for j in 0..<d {
      let idx = (ck.hash_at((j * 2 + 1).to_uint64()) % 7UL).to_int()
      let mag = ck.uniform_f64((j * 2 + 2).to_uint64())
      cur = apply_op(cur, op_from_idx(idx), mag)
    }
    for y in 0..<h {
      for x in 0..<w {
        for c in 0..<ch {
          acc.set(y, x, acc.at(y, x, c~) + wt * cur.image.at(y, x, c~), c~)
        }
      }
    }
  }
  let m = rng_key.uniform_f64(99UL) * 0.5 + 0.25
  let out = @core.Mat::zeros(h, w, channels=ch, depth=src.depth)
  for y in 0..<h {
    for x in 0..<w {
      for c in 0..<ch {
        let mix_v = acc.at(y, x, c~) / wsum
        out.set(y, x, (1.0 - m) * src.at(y, x, c~) + m * mix_v, c~)
      }
    }
  }
  out
}
