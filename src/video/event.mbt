// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Asynchronous neuromorphic event-camera stream primitives: refractory and
// hot-pixel filtering, exponential time surfaces (SAE/HATS), contrast
// maximization motion compensation (Gallego TPAMI 2020), and bipolar spike
// tensor binning for downstream SNN backbones.

///|
/// Single asynchronous polarity event from a neuromorphic DVS sensor.
#derive(Eq, @debug.Debug)
pub(all) struct Event {
  x : UInt16
  y : UInt16
  t_us : Int64
  pol : Bool
}

///|
/// Constructs a DVS polarity event.
pub fn Event::new(x : UInt16, y : UInt16, t_us : Int64, pol : Bool) -> Event {
  { x, y, t_us, pol, }
}

///|
/// Configuration parameters for event-stream filtering, time surfaces, and
/// temporal voxel binning (Gallego et al., IEEE TPAMI 2020).
#derive(@debug.Debug)
pub(all) struct EventConfig {
  decay_tau_us : Double
  refractory_us : Int64
  hot_pixel_rate : Double
  bins : Int32
}

///|
/// Returns literature-default event processing parameters.
pub fn EventConfig::default(
  decay_tau_us~ : Double = 30000.0,
  refractory_us~ : Int64 = 1000L,
  hot_pixel_rate~ : Double = 500.0,
  bins~ : Int32 = 5,
) -> EventConfig {
  { decay_tau_us, refractory_us, hot_pixel_rate, bins, }
}

///|
/// Compact container of time-ordered asynchronous events for a `width x height`
/// sensor plane.
pub struct EventStream {
  width : Int32
  height : Int32
  events : Array[Event]
}

///|
/// Allocates an empty event stream for a sensor of size `width x height`.
pub fn EventStream::new(width : Int32, height : Int32) -> EventStream {
  { width, height, events: [], }
}

///|
/// Appends one event to the stream.
pub fn EventStream::push(self : EventStream, ev : Event) -> Unit {
  self.events.push(ev)
}

///|
/// Number of events in the stream.
pub fn EventStream::len(self : EventStream) -> Int32 {
  self.events.length()
}

///|
/// Whether the stream contains no events.
pub fn EventStream::is_empty(self : EventStream) -> Bool {
  self.events.is_empty()
}

///|
/// Returns a new stream containing only events in `[t_start_us, t_end_us)`.
pub fn EventStream::slice_time(
  self : EventStream,
  t_start_us : Int64,
  t_end_us : Int64,
) -> EventStream {
  let out = EventStream::new(self.width, self.height)
  for ev in self.events {
    if ev.t_us >= t_start_us && ev.t_us < t_end_us {
      out.push(ev)
    }
  }
  out
}

///|
/// Suppresses per-pixel events firing within `refractory_us` of the previous
/// event at the same pixel coordinate.
pub fn EventStream::filter_refractory(
  self : EventStream,
  refractory_us~ : Int64 = 1000L,
) -> EventStream {
  let w = self.width.to_int()
  let h = self.height.to_int()
  let last = Array::make(w * h, -1L)
  let out = EventStream::new(self.width, self.height)
  for ev in self.events {
    let x = ev.x.to_int()
    let y = ev.y.to_int()
    if x < 0 || x >= w || y < 0 || y >= h {
      continue
    }
    let idx = y * w + x
    let prev = last[idx]
    if prev < 0L || ev.t_us - prev >= refractory_us {
      last[idx] = ev.t_us
      out.push(ev)
    }
  }
  out
}

///|
/// Removes hot pixels whose firing rate exceeds `max_rate_hz` over the stream
/// duration.
pub fn EventStream::filter_hot_pixels(
  self : EventStream,
  max_rate_hz~ : Double = 500.0,
) -> EventStream {
  if self.events.is_empty() {
    return EventStream::new(self.width, self.height)
  }
  let w = self.width.to_int()
  let h = self.height.to_int()
  let mut t_min = self.events[0].t_us
  let mut t_max = self.events[0].t_us
  let counts = Array::make(w * h, 0)
  for ev in self.events {
    if ev.t_us < t_min {
      t_min = ev.t_us
    }
    if ev.t_us > t_max {
      t_max = ev.t_us
    }
    let x = ev.x.to_int()
    let y = ev.y.to_int()
    if x >= 0 && x < w && y >= 0 && y < h {
      let idx = y * w + x
      counts[idx] = counts[idx] + 1
    }
  }
  let dur_s = (t_max - t_min).to_double() * 1.0e-6
  if dur_s <= 1.0e-9 {
    let out = EventStream::new(self.width, self.height)
    for ev in self.events {
      out.push(ev)
    }
    return out
  }
  let max_count = max_rate_hz * dur_s
  let out = EventStream::new(self.width, self.height)
  for ev in self.events {
    let x = ev.x.to_int()
    let y = ev.y.to_int()
    if x >= 0 && x < w && y >= 0 && y < h {
      if counts[y * w + x].to_double() <= max_count {
        out.push(ev)
      }
    }
  }
  out
}

///|
/// Exponentially decaying Surface of Active Events (SAE) time surface.
pub struct TimeSurface {
  rows : Int32
  cols : Int32
  last_ts_pos : Array[Int64]
  last_ts_neg : Array[Int64]
  tau_us : Double
}

///|
/// Builds a dual-polarity `TimeSurface` from an `EventStream`.
pub fn TimeSurface::build(
  stream : EventStream,
  tau_us~ : Double = 30000.0,
) -> TimeSurface {
  let rows = stream.height
  let cols = stream.width
  let n = rows.to_int() * cols.to_int()
  let last_ts_pos = Array::make(n, -1L)
  let last_ts_neg = Array::make(n, -1L)
  for ev in stream.events {
    let x = ev.x.to_int()
    let y = ev.y.to_int()
    if x >= 0 && x < cols.to_int() && y >= 0 && y < rows.to_int() {
      let idx = y * cols.to_int() + x
      if ev.pol {
        if ev.t_us > last_ts_pos[idx] {
          last_ts_pos[idx] = ev.t_us
        }
      } else if ev.t_us > last_ts_neg[idx] {
        last_ts_neg[idx] = ev.t_us
      }
    }
  }
  { rows, cols, last_ts_pos, last_ts_neg, tau_us, }
}

///|
/// Renders the Surface of Active Events evaluated at `t_ref_us` as a 2-channel
/// `F64` `Mat` (channel 0: positive polarity, channel 1: negative polarity).
pub fn TimeSurface::sae_mat(
  self : TimeSurface,
  t_ref_us : Int64,
) -> @core.Mat raise @core.Refused {
  let h = self.rows.to_int()
  let w = self.cols.to_int()
  let out = @core.Mat::zeros(self.rows, self.cols, channels=2, depth=@core.F64)
  let inv_tau = if self.tau_us > 1.0e-6 { 1.0 / self.tau_us } else { 1.0 }
  for y in 0..<h {
    for x in 0..<w {
      let idx = y * w + x
      let tp = self.last_ts_pos[idx]
      if tp >= 0L && tp <= t_ref_us {
        let dt = (t_ref_us - tp).to_double()
        out.set(y, x, @math.exp(-dt * inv_tau), c=0)
      }
      let tn = self.last_ts_neg[idx]
      if tn >= 0L && tn <= t_ref_us {
        let dt = (t_ref_us - tn).to_double()
        out.set(y, x, @math.exp(-dt * inv_tau), c=1)
      }
    }
  }
  out
}

///|
/// Warps events back to reference time `t_ref_us` under constant linear velocity
/// `(vx, vy)` in pixels/second and computes the accumulated Image of Warped
/// Events (IWE) along with its variance (Gallego Contrast Maximization focus
/// objective).
pub fn cmax_warp(
  stream : EventStream,
  vx : Double,
  vy : Double,
  t_ref_us : Int64,
) -> (@core.Mat, Double) raise @core.Refused {
  let h = stream.height.to_int()
  let w = stream.width.to_int()
  let iwe = @core.Mat::zeros(
    stream.height,
    stream.width,
    channels=1,
    depth=@core.F64,
  )
  let n_pix = (w * h).to_double()
  if n_pix <= 0.0 {
    return (iwe, 0.0)
  }
  for ev in stream.events {
    let dt_s = (ev.t_us - t_ref_us).to_double() * 1.0e-6
    let wx = ev.x.to_double() - vx * dt_s
    let wy = ev.y.to_double() - vy * dt_s
    let ix = wx.floor().to_int()
    let iy = wy.floor().to_int()
    let fx = wx - ix.to_double()
    let fy = wy - iy.to_double()
    let pairs : Array[(Int32, Int32, Double)] = [
      (iy, ix, (1.0 - fx) * (1.0 - fy)),
      (iy, ix + 1, fx * (1.0 - fy)),
      (iy + 1, ix, (1.0 - fx) * fy),
      (iy + 1, ix + 1, fx * fy),
    ]
    for p in pairs {
      let py = p.0
      let px = p.1
      let wt = p.2
      if py >= 0 && py < h && px >= 0 && px < w && wt > 0.0 {
        iwe.set(py, px, iwe.at(py, px, c=0) + wt, c=0)
      }
    }
  }
  let mut sum = 0.0
  let mut sum2 = 0.0
  for y in 0..<h {
    for x in 0..<w {
      let v = iwe.at(y, x, c=0)
      sum = sum + v
      sum2 = sum2 + v * v
    }
  }
  let mean = sum / n_pix
  let variance = sum2 / n_pix - mean * mean
  (iwe, if variance > 0.0 { variance } else { 0.0 })
}

///|
/// Coarse-to-fine grid search maximizing the Contrast Maximization variance
/// objective to estimate constant linear motion `(vx, vy)` in pixels/second.
pub fn cmax_estimate_velocity(
  stream : EventStream,
  t_ref_us : Int64,
  max_speed~ : Double = 200.0,
  steps~ : Int32 = 9,
) -> (Double, Double, Double) raise @core.Refused {
  let s = if steps < 3 { 3 } else { steps.to_int() }
  let mut best_vx = 0.0
  let mut best_vy = 0.0
  let mut best_var = -1.0
  let step_v = 2.0 * max_speed / (s - 1).to_double()
  for iy in 0..<s {
    let vy = -max_speed + iy.to_double() * step_v
    for ix in 0..<s {
      let vx = -max_speed + ix.to_double() * step_v
      let (_, v) = cmax_warp(stream, vx, vy, t_ref_us)
      if v > best_var {
        best_var = v
        best_vx = vx
        best_vy = vy
      }
    }
  }
  // Fine local refinement around the coarse optimum.
  let fine = step_v * 0.5
  let mut cur_vx = best_vx
  let mut cur_vy = best_vy
  for dy = -2; dy <= 2; dy = dy + 1 {
    for dx = -2; dx <= 2; dx = dx + 1 {
      let vx = best_vx + dx.to_double() * fine * 0.5
      let vy = best_vy + dy.to_double() * fine * 0.5
      let (_, v) = cmax_warp(stream, vx, vy, t_ref_us)
      if v > best_var {
        best_var = v
        cur_vx = vx
        cur_vy = vy
      }
    }
  }
  (cur_vx, cur_vy, best_var)
}

///|
/// Encodes the event stream into a bipolar temporal-bin voxel grid of shape
/// `[2 * bins, height, width]` flattened in row-major order, ready for direct
/// consumption by SNN backbones.
pub fn EventStream::to_spike_tensor(
  self : EventStream,
  cfg~ : EventConfig = EventConfig::default(),
) -> (FixedArray[Int32], Array[Double]) {
  let b = if cfg.bins < 1 { 1 } else { cfg.bins.to_int() }
  let h = self.height.to_int()
  let w = self.width.to_int()
  let total = 2 * b * h * w
  let data = Array::make(total, 0.0)
  if self.events.is_empty() || h <= 0 || w <= 0 {
    return ([2 * b, h, w], data)
  }
  let mut t_min = self.events[0].t_us
  let mut t_max = self.events[0].t_us
  for ev in self.events {
    if ev.t_us < t_min {
      t_min = ev.t_us
    }
    if ev.t_us > t_max {
      t_max = ev.t_us
    }
  }
  let span = (t_max - t_min).to_double()
  for ev in self.events {
    let x = ev.x.to_int()
    let y = ev.y.to_int()
    if x < 0 || x >= w || y < 0 || y >= h {
      continue
    }
    let bin = if span <= 0.0 {
      0
    } else {
      let raw = ((ev.t_us - t_min).to_double() / span * b.to_double())
        .floor()
        .to_int()
      if raw >= b {
        b - 1
      } else if raw < 0 {
        0
      } else {
        raw
      }
    }
    let c = if ev.pol { bin } else { b + bin }
    let idx = (c * h + y) * w + x
    data[idx] = data[idx] + 1.0
  }
  ([2 * b, h, w], data)
}

///|
/// Denoises an `EventStream` by cascading refractory-period suppression and
/// hot-pixel rate filtering.
pub fn denoise_events(
  stream : EventStream,
  refractory_us~ : Int64 = 1000L,
  max_rate_hz~ : Double = 500.0,
) -> EventStream {
  stream.filter_refractory(refractory_us~).filter_hot_pixels(max_rate_hz~)
}

///|
/// Computes the spatial intensity variance of an accumulated Image of Warped
/// Events (`IWE`), used as the Contrast Maximization focus objective.
pub fn focus_variance(iwe : @core.Mat) -> Double raise @core.Refused {
  let h = iwe.rows.to_int()
  let w = iwe.cols.to_int()
  let n_pix = (h * w).to_double()
  if n_pix <= 0.0 {
    return 0.0
  }
  let mut sum = 0.0
  let mut sum2 = 0.0
  for y in 0..<h {
    for x in 0..<w {
      let v = iwe.at(y, x, c=0)
      sum = sum + v
      sum2 = sum2 + v * v
    }
  }
  let mean = sum / n_pix
  let v = sum2 / n_pix - mean * mean
  if v > 0.0 {
    v
  } else {
    0.0
  }
}
