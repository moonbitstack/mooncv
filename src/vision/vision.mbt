///|
/// Sparse Lucas-Kanade optical flow for tracked 2D points.
pub fn calc_optical_flow_lk(
  prev : @core.Mat,
  next : @core.Mat,
  pts : Array[@imgproc.Point2f],
  win_size~ : Int32 = 5,
) -> Array[(@imgproc.Point2f, Bool)] raise @core.Refused {
  if prev.rows != next.rows || prev.cols != next.cols {
    raise @core.Shape("prev and next frames must have identical dimensions")
  }
  let g0 = if prev.channels == 1 {
    prev
  } else {
    @core.cvt_color(prev, @core.Rgb, @core.Gray)
  }
  let g1 = if next.channels == 1 {
    next
  } else {
    @core.cvt_color(next, @core.Rgb, @core.Gray)
  }
  let ix = @imgproc.sobel(g0, 1, 0)
  let iy = @imgproc.sobel(g0, 0, 1)
  let half = win_size.to_int() / 2
  let h = g0.rows.to_int()
  let w = g0.cols.to_int()
  let out : Array[(@imgproc.Point2f, Bool)] = []
  for p in pts {
    let cx = p.x.round().to_int()
    let cy = p.y.round().to_int()
    if cx - half < 0 || cx + half >= w || cy - half < 0 || cy + half >= h {
      out.push((p, false))
      continue
    }
    let mut sxx = 0.0
    let mut syy = 0.0
    let mut sxy = 0.0
    let mut sxt = 0.0
    let mut syt = 0.0
    for dy = -half; dy <= half; dy = dy + 1 {
      for dx = -half; dx <= half; dx = dx + 1 {
        let vx = ix.at(cy + dy, cx + dx)
        let vy = iy.at(cy + dy, cx + dx)
        let vt = g1.at(cy + dy, cx + dx) - g0.at(cy + dy, cx + dx)
        sxx = sxx + vx * vx
        syy = syy + vy * vy
        sxy = sxy + vx * vy
        sxt = sxt + vx * vt
        syt = syt + vy * vt
      }
    }
    let det = sxx * syy - sxy * sxy
    if det.abs() < 1.0e-6 {
      out.push((p, false))
    } else {
      let u = (-syy * sxt + sxy * syt) / det
      let v = (sxy * sxt - sxx * syt) / det
      out.push(({ x: p.x + u, y: p.y + v, }, true))
    }
  }
  out
}

///|
/// Constant-velocity 2D Kalman tracker `[x, y, vx, vy]`.
pub struct KalmanTracker2D {
  state : Array[Double]
  cov : Array[Double]
  q_noise : Double
  r_noise : Double
}

///|
pub fn KalmanTracker2D::new(
  x0~ : Double = 0.0,
  y0~ : Double = 0.0,
  q_noise~ : Double = 0.05,
  r_noise~ : Double = 0.5,
) -> KalmanTracker2D {
  let cov = Array::make(16, 0.0)
  for i = 0; i < 4; i = i + 1 {
    cov[i * 4 + i] = 1.0
  }
  { state: [x0, y0, 0.0, 0.0], cov, q_noise, r_noise, }
}

///|
pub fn KalmanTracker2D::predict(
  self : KalmanTracker2D,
  dt~ : Double = 1.0,
) -> @imgproc.Point2f {
  self.state[0] = self.state[0] + dt * self.state[2]
  self.state[1] = self.state[1] + dt * self.state[3]
  for i = 0; i < 4; i = i + 1 {
    self.cov[i * 4 + i] = self.cov[i * 4 + i] + self.q_noise
  }
  { x: self.state[0], y: self.state[1], }
}

///|
pub fn KalmanTracker2D::update(
  self : KalmanTracker2D,
  zx : Double,
  zy : Double,
) -> @imgproc.Point2f {
  let kx = self.cov[0] / (self.cov[0] + self.r_noise)
  let ky = self.cov[5] / (self.cov[5] + self.r_noise)
  let rx = zx - self.state[0]
  let ry = zy - self.state[1]
  self.state[0] = self.state[0] + kx * rx
  self.state[1] = self.state[1] + ky * ry
  self.state[2] = self.state[2] + 0.5 * kx * rx
  self.state[3] = self.state[3] + 0.5 * ky * ry
  self.cov[0] = (1.0 - kx) * self.cov[0]
  self.cov[5] = (1.0 - ky) * self.cov[5]
  { x: self.state[0], y: self.state[1], }
}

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
pub fn integral_image(src : @core.Mat) -> @core.Mat raise @core.Refused {
  let gray = if src.channels == 1 {
    src
  } else {
    @core.cvt_color(src, @core.Rgb, @core.Gray)
  }
  let h = gray.rows.to_int()
  let w = gray.cols.to_int()
  let sat = @core.Mat::zeros(h + 1, w + 1, channels=1, depth=@core.F64)
  for y = 1; y <= h; y = y + 1 {
    let mut row_sum = 0.0
    for x = 1; x <= w; x = x + 1 {
      row_sum = row_sum + gray.at(y - 1, x - 1)
      sat.set(y, x, sat.at(y - 1, x) + row_sum)
    }
  }
  sat
}

///|
fn rect_sum(
  sat : @core.Mat,
  y : Int32,
  x : Int32,
  h : Int32,
  w : Int32,
) -> Double raise @core.Refused {
  sat.at(y + h, x + w) - sat.at(y, x + w) - sat.at(y + h, x) + sat.at(y, x)
}

///|
pub fn haar_like_response(
  sat : @core.Mat,
  y : Int32,
  x : Int32,
  h : Int32,
  w : Int32,
) -> Double raise @core.Refused {
  let hh = h.to_int() / 2
  let top = rect_sum(sat, y.to_int(), x.to_int(), hh, w.to_int())
  let bot = rect_sum(sat, y.to_int() + hh, x.to_int(), hh, w.to_int())
  top - bot
}

///|
/// Vision model bridging `@onnx_proto.ModelProto` -> `@onnx_lower.to_ggml` -> `@sched.Sched`.
pub struct VisionModel {
  proto : @onnx_proto.ModelProto
  input_name : String
  output_name : String
}

///|
pub fn VisionModel::from_onnx(
  proto : @onnx_proto.ModelProto,
  input_name~ : String,
  output_name~ : String,
) -> VisionModel {
  { proto, input_name, output_name, }
}

///|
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
