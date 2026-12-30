// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// High-level vision model bridge (`VisionModel`), multi-task heads
// (`ClassifyModel`, `EmbedModel`), softmax/L2 normalization helpers, and
// zero-duplication D13 delegations to `imgproc`, `detect`, and `video`.

///|
/// Sparse Lucas-Kanade optical flow (delegates to `@video.flow_lk`).
pub fn calc_optical_flow_lk(
  prev : @core.Mat,
  next : @core.Mat,
  pts : Array[@imgproc.Point2f],
  win_size~ : Int32 = 5,
) -> Array[(@imgproc.Point2f, Bool)] raise @core.Refused {
  @video.flow_lk(prev, next, pts, win_size~)
}

///|
/// Constant-velocity 2D Kalman tracker (re-exported from `@video`).
pub using @video {type KalmanTracker2D}

///|
/// Normalized lateral offset `[-1.0, 1.0]` of a dark/bright track along a scanline band.
pub fn line_follow_offset(
  src : @core.Mat,
  row_ratio~ : Double = 0.75,
  thresh~ : Double = 128.0,
) -> Double raise @core.Refused {
  let gray = if src.channels == 1 {
    src
  } else {
    @core.cvt_color(src, @core.Rgb, @core.Gray)
  }
  let y = ((gray.rows.to_double() - 1.0) * row_ratio).round().to_int()
  let cy = if y < 0 {
    0
  } else if y >= gray.rows.to_int() {
    gray.rows.to_int() - 1
  } else {
    y
  }
  let w = gray.cols.to_int()
  let mut sum_w = 0.0
  let mut sum_wx = 0.0
  for x = 0; x < w; x = x + 1 {
    if gray.at(cy, x) >= thresh {
      sum_w = sum_w + 1.0
      sum_wx = sum_wx + x.to_double()
    }
  }
  if sum_w == 0.0 {
    return 0.0
  }
  let cx = sum_wx / sum_w
  let mid = (w.to_double() - 1.0) * 0.5
  if mid <= 0.0 {
    0.0
  } else {
    (cx - mid) / mid
  }
}

///|
/// Computes the upright summed-area table (delegates to `@imgproc.integral_image`).
pub fn integral_image(src : @core.Mat) -> @core.Mat raise @core.Refused {
  @imgproc.integral_image(src)
}

///|
/// Evaluates a two-rectangle vertical Haar-like response (delegates to `@detect.haar_like_response`).
pub fn haar_like_response(
  sat : @core.Mat,
  y : Int32,
  x : Int32,
  h : Int32,
  w : Int32,
) -> Double raise @core.Refused {
  @detect.haar_like_response(sat, y, x, h, w)
}

///|
/// Vision model bridging `@onnx_proto.ModelProto` -> `@onnx_lower.to_ggml` -> `@sched.Sched`.
pub struct VisionModel {
  proto : @onnx_proto.ModelProto
  input_name : String
  output_name : String
}

///|
/// Constructs a `VisionModel` from an ONNX graph and input/output tensor names.
pub fn VisionModel::from_onnx(
  proto : @onnx_proto.ModelProto,
  input_name~ : String,
  output_name~ : String,
) -> VisionModel {
  { proto, input_name, output_name, }
}

///|
/// Runs inference on `img` through `moonggml` using the supplied or default CPU backend.
pub fn VisionModel::forward(
  self : VisionModel,
  img : @core.Mat,
  backend? : &@backend.Backend,
) -> Array[Double] raise @core.Refused {
  let flat = img.to_doubles()
  let shape = [img.rows, img.cols, img.channels]
  let f32_vals : Array[Float] = []
  for v in flat {
    f32_vals.push(Float::from_double(v))
  }
  let tin = @tensor.Tensor::from_f32(ne=shape, data=f32_vals) catch {
    _ => raise @core.Runtime("moonggml Tensor::from_f32 failed")
  }
  let runtime_inputs : Map[String, @tensor.Tensor] = Map([
    (self.input_name, tin),
  ])
  let lowered = @onnx_lower.to_ggml(self.proto, runtime_inputs~) catch {
    _ => raise @core.Runtime("moononnx to_ggml lowering failed")
  }
  let be : &@backend.Backend = match backend {
    Some(b) => b
    None => @ggml_cpu.Cpu::new()
  }
  let sched = @sched.Sched::fresh(backends=[be]) catch {
    _ => raise @core.Runtime("moonggml Sched::fresh failed")
  }
  sched.compute(graph=lowered.graph) catch {
    _ => raise @core.Runtime("moonggml Sched::compute failed")
  }
  let out_t = match lowered.outputs.get(self.output_name) {
    Some(t) => t
    None => raise @core.Runtime("missing output tensor \{self.output_name}")
  }
  let out_bytes = sched.read_back(out_t) catch {
    _ => raise @core.Runtime("moonggml Sched::read_back failed")
  }
  let out_arr = FixedArray::makei(out_bytes.length(), i => out_bytes[i])
  let n = out_bytes.length() / 4
  let out : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    out.push(@tensor.read_f32_at(out_arr, i).to_double())
  }
  out
}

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
