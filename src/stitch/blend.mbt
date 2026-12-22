// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Feather alpha blending across horizontal panorama seams.

///|
/// Horizontally blends two equal-height `Mat` frames across an overlap band of
/// width `overlap` pixels using smooth linear feather weights.
pub fn feather_blend_x(
  left : @core.Mat,
  right : @core.Mat,
  overlap : Int32,
) -> @core.Mat raise @core.Refused {
  if left.rows != right.rows || left.channels != right.channels {
    raise @core.Shape("feather_blend_x requires matching height and channels")
  }
  let ov = if overlap < 0 {
    0
  } else if overlap > left.cols {
    left.cols
  } else if overlap > right.cols {
    right.cols
  } else {
    overlap
  }
  let out_w = left.cols + right.cols - ov
  let out = @core.Mat::zeros(
    left.rows,
    out_w,
    channels=left.channels,
    depth=left.depth,
  )
  let ch = left.channels.to_int()
  let lw = left.cols.to_int()
  let rw = right.cols.to_int()
  let ovi = ov.to_int()
  for y in 0..<left.rows.to_int() {
    for x in 0..<(lw - ovi) {
      for c in 0..<ch {
        out.set(y, x, left.at(y, x, c~), c~)
      }
    }
    for k in 0..<ovi {
      let alpha = (k.to_double() + 0.5) / ovi.to_double()
      let ox = lw - ovi + k
      for c in 0..<ch {
        let v = left.at(y, ox, c~) * (1.0 - alpha) + right.at(y, k, c~) * alpha
        out.set(y, ox, v, c~)
      }
    }
    for x in ovi..<rw {
      let ox = lw - ovi + x
      for c in 0..<ch {
        out.set(y, ox, right.at(y, x, c~), c~)
      }
    }
  }
  out
}

///|
fn downsample2(src : @core.Mat) -> @core.Mat raise @core.Refused {
  let nh = (src.rows.to_int() + 1) / 2
  let nw = (src.cols.to_int() + 1) / 2
  let ch = src.channels.to_int()
  let out = @core.Mat::zeros(nh, nw, channels=ch, depth=@core.F64)
  for y in 0..<nh {
    for x in 0..<nw {
      for c in 0..<ch {
        let mut s = 0.0
        let mut n = 0.0
        for dy in 0..<2 {
          let sy = y * 2 + dy
          if sy >= src.rows.to_int() {
            continue
          }
          for dx in 0..<2 {
            let sx = x * 2 + dx
            if sx >= src.cols.to_int() {
              continue
            }
            s = s + src.at(sy, sx, c~)
            n = n + 1.0
          }
        }
        out.set(y, x, s / n, c~)
      }
    }
  }
  out
}

///|
fn upsample_to(
  src : @core.Mat,
  target_h : Int32,
  target_w : Int32,
) -> @core.Mat raise @core.Refused {
  let ch = src.channels.to_int()
  let sh = src.rows.to_int()
  let sw = src.cols.to_int()
  let out = @core.Mat::zeros(target_h, target_w, channels=ch, depth=@core.F64)
  for y in 0..<target_h {
    let sy = y.to_double() * sh.to_double() / target_h.to_double()
    let y0 = sy.to_int()
    let y1 = if y0 + 1 < sh { y0 + 1 } else { sh - 1 }
    let fy = sy - y0.to_double()
    for x in 0..<target_w {
      let sx = x.to_double() * sw.to_double() / target_w.to_double()
      let x0 = sx.to_int()
      let x1 = if x0 + 1 < sw { x0 + 1 } else { sw - 1 }
      let fx = sx - x0.to_double()
      for c in 0..<ch {
        let v00 = src.at(y0, x0, c~)
        let v01 = src.at(y0, x1, c~)
        let v10 = src.at(y1, x0, c~)
        let v11 = src.at(y1, x1, c~)
        let v0 = v00 * (1.0 - fx) + v01 * fx
        let v1 = v10 * (1.0 - fx) + v11 * fx
        out.set(y, x, v0 * (1.0 - fy) + v1 * fy, c~)
      }
    }
  }
  out
}

///|
/// Multi-band Laplacian pyramid horizontal blending eliminating visible seams
/// across exposures and low-frequency shading transitions.
pub fn multi_band_blend_x(
  left : @core.Mat,
  right : @core.Mat,
  overlap : Int32,
  bands~ : Int32 = 3,
) -> @core.Mat raise @core.Refused {
  if left.rows != right.rows || left.channels != right.channels {
    raise @core.Shape(
      "multi_band_blend_x requires matching height and channels",
    )
  }
  let ov = if overlap < 0 {
    0
  } else if overlap > left.cols {
    left.cols
  } else if overlap > right.cols {
    right.cols
  } else {
    overlap
  }
  let h = left.rows.to_int()
  let lw = left.cols.to_int()
  let rw = right.cols.to_int()
  let ovi = ov.to_int()
  let out_w = lw + rw - ovi
  let ch = left.channels.to_int()
  let lvls = if bands > 0 { bands.to_int() } else { 1 }
  // Extend both frames into common canvas width and build binary seam mask.
  let canvas_l = @core.Mat::zeros(h, out_w, channels=ch, depth=@core.F64)
  let canvas_r = @core.Mat::zeros(h, out_w, channels=ch, depth=@core.F64)
  let mask = @core.Mat::zeros(h, out_w, channels=1, depth=@core.F64)
  let seam_x = lw - ovi / 2
  for y in 0..<h {
    for x in 0..<out_w {
      let lx = if x < lw { x } else { lw - 1 }
      let rx_raw = x - (lw - ovi)
      let rx = if rx_raw < 0 {
        0
      } else if rx_raw >= rw {
        rw - 1
      } else {
        rx_raw
      }
      for c in 0..<ch {
        canvas_l.set(y, x, left.at(y, lx, c~), c~)
        canvas_r.set(y, x, right.at(y, rx, c~), c~)
      }
      mask.set(y, x, if x < seam_x { 1.0 } else { 0.0 }, c=0)
    }
  }
  let gl : Array[@core.Mat] = [canvas_l]
  let gr : Array[@core.Mat] = [canvas_r]
  let gm : Array[@core.Mat] = [mask]
  for _ in 1..<=lvls {
    let prev_l = gl[gl.length() - 1]
    if prev_l.rows <= 2 || prev_l.cols <= 2 {
      break
    }
    gl.push(downsample2(prev_l))
    gr.push(downsample2(gr[gr.length() - 1]))
    gm.push(downsample2(gm[gm.length() - 1]))
  }
  let n_lvls = gl.length()
  let blended_pyr : Array[@core.Mat] = Array::make(n_lvls, canvas_l)
  let top = n_lvls - 1
  let top_h = gl[top].rows.to_int()
  let top_w = gl[top].cols.to_int()
  let top_out = @core.Mat::zeros(top_h, top_w, channels=ch, depth=@core.F64)
  for y in 0..<top_h {
    for x in 0..<top_w {
      let m = gm[top].at(y, x, c=0)
      for c in 0..<ch {
        top_out.set(
          y,
          x,
          m * gl[top].at(y, x, c~) + (1.0 - m) * gr[top].at(y, x, c~),
          c~,
        )
      }
    }
  }
  blended_pyr[top] = top_out
  for l = top - 1; l >= 0; l = l - 1 {
    let lh = gl[l].rows.to_int()
    let lw_l = gl[l].cols.to_int()
    let up_l = upsample_to(gl[l + 1], lh, lw_l)
    let up_r = upsample_to(gr[l + 1], lh, lw_l)
    let out_l = @core.Mat::zeros(lh, lw_l, channels=ch, depth=@core.F64)
    for y in 0..<lh {
      for x in 0..<lw_l {
        let m = gm[l].at(y, x, c=0)
        for c in 0..<ch {
          let lap_l = gl[l].at(y, x, c~) - up_l.at(y, x, c~)
          let lap_r = gr[l].at(y, x, c~) - up_r.at(y, x, c~)
          out_l.set(y, x, m * lap_l + (1.0 - m) * lap_r, c~)
        }
      }
    }
    blended_pyr[l] = out_l
  }
  let mut acc = blended_pyr[top]
  for l = top - 1; l >= 0; l = l - 1 {
    let up = upsample_to(
      acc,
      blended_pyr[l].rows.to_int(),
      blended_pyr[l].cols.to_int(),
    )
    let lh = up.rows.to_int()
    let lw_l = up.cols.to_int()
    let next = @core.Mat::zeros(lh, lw_l, channels=ch, depth=@core.F64)
    for y in 0..<lh {
      for x in 0..<lw_l {
        for c in 0..<ch {
          next.set(y, x, up.at(y, x, c~) + blended_pyr[l].at(y, x, c~), c~)
        }
      }
    }
    acc = next
  }
  acc
}

///|
/// Fixed-canvas timelapser placing warped frames at integer top-left offsets.
pub struct Timelapser {
  rows : Int32
  cols : Int32
  channels : Int32
}

///|
/// Creates a `Timelapser` writing frames onto a fixed canvas.
pub fn Timelapser::new(
  rows : Int32,
  cols : Int32,
  channels~ : Int32 = 3,
) -> Timelapser {
  { rows, cols, channels, }
}

///|
/// Pastes `frame` onto a fresh fixed-size canvas at offset `(top, left)`.
pub fn Timelapser::process(
  self : Timelapser,
  frame : @core.Mat,
  top : Int32,
  left : Int32,
) -> @core.Mat raise @core.Refused {
  let out = @core.Mat::zeros(
    self.rows,
    self.cols,
    channels=self.channels,
    depth=frame.depth,
  )
  let ch = if frame.channels < self.channels {
    frame.channels.to_int()
  } else {
    self.channels.to_int()
  }
  for y in 0..<frame.rows.to_int() {
    let dy = top.to_int() + y
    if dy < 0 || dy >= self.rows.to_int() {
      continue
    }
    for x in 0..<frame.cols.to_int() {
      let dx = left.to_int() + x
      if dx < 0 || dx >= self.cols.to_int() {
        continue
      }
      for c in 0..<ch {
        out.set(dy, dx, frame.at(y, x, c~), c~)
      }
    }
  }
  out
}
