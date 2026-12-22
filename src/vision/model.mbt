// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// High-level multi-task vision model heads over `VisionModel` (`ClassifyModel`,
// `EmbedModel`, and softmax/L2 normalization helpers).

///|
/// Numerically stable softmax over logits.
pub fn softmax(logits : ArrayView[Double]) -> Array[Double] {
  if logits.is_empty() {
    return []
  }
  let mut m = logits[0]
  for v in logits {
    if v > m {
      m = v
    }
  }
  let exps : Array[Double] = []
  let mut sum = 0.0
  for v in logits {
    let e = @math.exp(v - m)
    exps.push(e)
    sum = sum + e
  }
  let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 }
  let out : Array[Double] = []
  for e in exps {
    out.push(e * inv)
  }
  out
}

///|
/// Returns the `(class_index, probability)` argmax classification result.
pub fn top1_class(probs : ArrayView[Double]) -> (Int32, Double) {
  if probs.is_empty() {
    return (-1, 0.0)
  }
  let mut best_i = 0
  let mut best_p = probs[0]
  for i in 1..<probs.length() {
    if probs[i] > best_p {
      best_p = probs[i]
      best_i = i
    }
  }
  (best_i, best_p)
}

///|
/// L2-normalizes a feature embedding vector for cosine-similarity retrieval.
pub fn l2_normalize(vec : ArrayView[Double]) -> Array[Double] {
  let mut s = 0.0
  for v in vec {
    s = s + v * v
  }
  let n = s.sqrt()
  let inv = if n > 1.0e-12 { 1.0 / n } else { 1.0 }
  let out : Array[Double] = []
  for v in vec {
    out.push(v * inv)
  }
  out
}

///|
/// Image classification head wrapping a `VisionModel` and `Letterbox` target size.
pub struct ClassifyModel {
  inner : VisionModel
  input_h : Int32
  input_w : Int32
}

///|
/// Constructs a `ClassifyModel` targeting `(input_h, input_w)`.
pub fn ClassifyModel::new(
  inner : VisionModel,
  input_h : Int32,
  input_w : Int32,
) -> ClassifyModel {
  { inner, input_h, input_w, }
}

///|
/// Letterboxes `img`, runs `inner.forward`, and returns `(class_id, probability)`.
pub fn ClassifyModel::predict(
  self : ClassifyModel,
  img : @core.Mat,
  backend? : &@backend.Backend,
) -> (Int32, Double) raise @core.Refused {
  let (lb, _) = letterbox(img, self.input_h, self.input_w)
  let logits = self.inner.forward(lb, backend?)
  top1_class(softmax(logits[:])[:])
}

///|
/// Feature-embedding head wrapping a `VisionModel` with L2 normalization.
pub struct EmbedModel {
  inner : VisionModel
  input_h : Int32
  input_w : Int32
}

///|
/// Constructs an `EmbedModel` targeting `(input_h, input_w)`.
pub fn EmbedModel::new(
  inner : VisionModel,
  input_h : Int32,
  input_w : Int32,
) -> EmbedModel {
  { inner, input_h, input_w, }
}

///|
/// Letterboxes `img`, runs `inner.forward`, and returns an L2-normalized embedding.
pub fn EmbedModel::encode(
  self : EmbedModel,
  img : @core.Mat,
  backend? : &@backend.Backend,
) -> Array[Double] raise @core.Refused {
  let (lb, _) = letterbox(img, self.input_h, self.input_w)
  let raw = self.inner.forward(lb, backend?)
  l2_normalize(raw[:])
}
