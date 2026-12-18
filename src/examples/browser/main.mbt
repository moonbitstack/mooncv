// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// The plate the page is examining, kept decoded between calls so a hover
/// costs a window amount of work rather than decoding the whole photograph.
priv struct SceneCache {
  mut rgb : @core.Mat?
  mut gray : @core.Mat?
  mut warped_gray : @core.Mat?
  mut w : Int32
  mut h : Int32
}

///|
let scene : SceneCache = {
  rgb: None,
  gray: None,
  warped_gray: None,
  w: 0,
  h: 0,
}

///|
/// Decode the RGBA plate once for every later examination.
#export_name("load_scene")
pub fn load_scene(rgba : Bytes, w : Int32, h : Int32) -> Int32 {
  if w <= 0 || h <= 0 || rgba.length() < w * h * 4 {
    return 0
  }
  try {
    let rgb = mat_of_rgba(rgba, w, h)
    let gray = @core.cvt_color(rgb, @core.Rgb, @core.Gray)
    scene.rgb = Some(rgb)
    scene.gray = Some(gray)
    scene.warped_gray = None
    scene.w = w
    scene.h = h
    1
  } catch {
    _ => 0
  }
}

///|

///|
fn clamp_int(v : Int32, lo : Int32, hi : Int32) -> Int32 {
  if v < lo {
    lo
  } else if v > hi {
    hi
  } else {
    v
  }
}

///|
fn byte_of(v : Double) -> Byte {
  let r = v.round().to_int()
  if r <= 0 {
    b'\x00'
  } else if r >= 255 {
    b'\xff'
  } else {
    r.to_byte()
  }
}

///|
fn round1(v : Double) -> Double {
  @math.round(v * 10.0) / 10.0
}

///|
fn round4(v : Double) -> Double {
  @math.round(v * 10000.0) / 10000.0
}

///|
/// RGBA8 bytes to a three-channel RGB matrix.
fn mat_of_rgba(
  rgba : Bytes,
  w : Int32,
  h : Int32,
) -> @core.Mat raise @core.Refused {
  let n = w * h
  let data : Array[Double] = Array::make(n * 3, 0.0)
  for i = 0; i < n; i = i + 1 {
    let j = i * 4
    data[i * 3] = rgba[j].to_int().to_double()
    data[i * 3 + 1] = rgba[j + 1].to_int().to_double()
    data[i * 3 + 2] = rgba[j + 2].to_int().to_double()
  }
  @core.Mat::from_doubles(h, w, 3, data, depth=@core.U8)
}

///|
/// A one- or three-channel matrix written back as RGBA8 bytes.
fn rgba_of_mat(mat : @core.Mat) -> Bytes {
  let h = mat.rows.to_int()
  let w = mat.cols.to_int()
  let ch = mat.channels.to_int()
  let d = mat.to_doubles()
  let out = FixedArray::make(h * w * 4, b'\x00')
  let n = h * w
  for i = 0; i < n; i = i + 1 {
    let dst = i * 4
    if ch == 1 {
      let v = byte_of(d[i])
      out[dst] = v
      out[dst + 1] = v
      out[dst + 2] = v
    } else {
      out[dst] = byte_of(d[i * ch])
      out[dst + 1] = byte_of(d[i * ch + 1])
      out[dst + 2] = byte_of(d[i * ch + 2])
    }
    out[dst + 3] = b'\xff'
  }
  Bytes::from_array(out[:])
}

///|
fn sharpen_kernel() -> @core.Mat raise @core.Refused {
  @core.Mat::from_doubles(3, 3, 1, [
    0.0, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0,
  ])
}

///|
fn apply_op(src : @core.Mat, op : Int32) -> @core.Mat raise @core.Refused {
  match op {
    0 => @imgproc.gaussian_blur(src, ksize=3, sigma=1.0)
    1 => @imgproc.convolve2d_tile(src, sharpen_kernel())
    2 => @imgproc.morphology_ex(src, @imgproc.Erode, ksize=3)
    3 => @imgproc.canny(src, 50.0, 150.0)
    _ => src.clone()
  }
}

///|
/// Run one examination over the whole plate. `op` 0 blur, 1 sharpen, 2 erode,
/// 3 Canny edges. Answers RGBA bytes of the same size.
#export_name("process")
pub fn process(op : Int32) -> Bytes {
  match scene.rgb {
    Some(src) =>
      rgba_of_mat(apply_op(src, op)) catch {
        _ => Bytes::make(0, b'\x00')
      }
    None => Bytes::make(0, b'\x00')
  }
}

///|
/// Re-examine only the window `(x0, y0, ww, hh)`, padded so the kernel sees
/// its true neighbours. Answers RGBA bytes of `ww × hh`.
#export_name("window")
pub fn window(
  x0 : Int32,
  y0 : Int32,
  ww : Int32,
  hh : Int32,
  op : Int32,
) -> Bytes {
  match scene.rgb {
    Some(src) =>
      if ww <= 0 || hh <= 0 || scene.w <= 0 || scene.h <= 0 {
        Bytes::make(0, b'\x00')
      } else {
        let w = scene.w
        let h = scene.h
        let ax = clamp_int(x0, 0, w - 1)
        let ay = clamp_int(y0, 0, h - 1)
        let bx = clamp_int(x0 + ww, ax + 1, w)
        let by = clamp_int(y0 + hh, ay + 1, h)
        let cw = bx - ax
        let ch = by - ay
        let pad = 2
        let rx = clamp_int(ax - pad, 0, w)
        let ry = clamp_int(ay - pad, 0, h)
        let rx2 = clamp_int(bx + pad, 1, w)
        let ry2 = clamp_int(by + pad, 1, h)
        try {
          let roi = src.roi(ry, rx, ry2 - ry, rx2 - rx)
          let done = apply_op(roi, op)
          let sub = done.roi(ay - ry, ax - rx, ch, cw)
          rgba_of_mat(sub)
        } catch {
          _ => Bytes::make(0, b'\x00')
        }
      }
    None => Bytes::make(0, b'\x00')
  }
}

///|
/// Best NCC peak of a gray template inside a gray image, as `(x, y, score)`.
fn best_match(
  img : @core.Mat,
  templ : @core.Mat,
) -> (Int32, Int32, Double) raise @core.Refused {
  let res = @imgproc.match_template(img, templ, method_=@imgproc.Ncc)
  let rh = res.rows.to_int()
  let rw = res.cols.to_int()
  let mut bx = 0
  let mut by = 0
  let mut best = -2.0
  for y = 0; y < rh; y = y + 1 {
    for x = 0; x < rw; x = x + 1 {
      let v = res.at(y, x, c=0)
      if v > best {
        best = v
        bx = x
        by = y
      }
    }
  }
  (bx, by, best)
}

///|
/// Template matching frames for the face and the subject, plus FAST corners.
/// Both template boxes are given in the plate's own coordinates.
#export_name("detect")
pub fn detect(
  fx : Int32,
  fy : Int32,
  fw : Int32,
  fh : Int32,
  sx : Int32,
  sy : Int32,
  sw : Int32,
  sh : Int32,
) -> String {
  match scene.gray {
    Some(gray) =>
      try {
        let w = scene.w
        let h = scene.h
        let small_h = h / 4
        let small_w = w / 4
        let small = @imgproc.resize(
          gray,
          small_h,
          small_w,
          interp=@imgproc.Bilinear,
        )
        let scale_x = w.to_double() / small_w.to_double()
        let scale_y = h.to_double() / small_h.to_double()
        let fx0 = clamp_int(
          (fx.to_double() / scale_x).round().to_int(),
          0,
          small_w - 4,
        )
        let fy0 = clamp_int(
          (fy.to_double() / scale_y).round().to_int(),
          0,
          small_h - 4,
        )
        let fw0 = clamp_int(
          (fw.to_double() / scale_x).round().to_int(),
          4,
          small_w - fx0,
        )
        let fh0 = clamp_int(
          (fh.to_double() / scale_y).round().to_int(),
          4,
          small_h - fy0,
        )
        let sx0 = clamp_int(
          (sx.to_double() / scale_x).round().to_int(),
          0,
          small_w - 4,
        )
        let sy0 = clamp_int(
          (sy.to_double() / scale_y).round().to_int(),
          0,
          small_h - 4,
        )
        let sw0 = clamp_int(
          (sw.to_double() / scale_x).round().to_int(),
          4,
          small_w - sx0,
        )
        let sh0 = clamp_int(
          (sh.to_double() / scale_y).round().to_int(),
          4,
          small_h - sy0,
        )
        let face_t = small.roi(fy0, fx0, fh0, fw0)
        let face = best_match(small, face_t)
        let subj_t = small.roi(sy0, sx0, sh0, sw0)
        let subj = best_match(small, subj_t)
        let (px, py, pscore) = face
        let (qx, qy, qscore) = subj
        let kps = @features.fast_detect(gray, threshold=24.0, max_corners=80) catch {
          _ => []
        }
        let points : Array[Json] = []
        for kp in kps {
          points.push(
            Json([
              Json(round1(kp.x)),
              Json(round1(kp.y)),
              Json(round1(kp.response)),
            ]),
          )
        }
        let json : Json = {
          "ok": Json(true),
          "w": Json(w),
          "h": Json(h),
          "face": Json({
            "x": Json(round1(px.to_double() * scale_x)),
            "y": Json(round1(py.to_double() * scale_y)),
            "w": Json(round1(fw.to_double())),
            "h": Json(round1(fh.to_double())),
            "score": Json(round4(pscore)),
          }),
          "subject": Json({
            "x": Json(round1(qx.to_double() * scale_x)),
            "y": Json(round1(qy.to_double() * scale_y)),
            "w": Json(round1(sw.to_double())),
            "h": Json(round1(sh.to_double())),
            "score": Json(round4(qscore)),
          }),
          "keypoints": Json(points),
        }
        json.stringify()
      } catch {
        _ => Json({ "ok": Json(false) }).stringify()
      }
    None => Json({ "ok": Json(false) }).stringify()
  }
}

///|
/// The pixel microscope around `(x, y)`: the 5×5 neighbourhood with luma,
/// the 3×3 kernel in play, and the output the library computes there.
#export_name("probe")
pub fn probe(x : Int32, y : Int32, op : Int32) -> String {
  match (scene.gray, scene.rgb) {
    (Some(gray), Some(src)) => {
      let w = scene.w
      let h = scene.h
      let cx = clamp_int(x, 0, w - 1)
      let cy = clamp_int(y, 0, h - 1)
      let rgba = FixedArray::make(w * h * 4, b'\x00')
      // The colour cells come from the decoded RGB matrix itself.
      let rgbd = src.to_doubles()
      for i = 0; i < w * h; i = i + 1 {
        rgba[i * 4] = byte_of(rgbd[i * 3])
        rgba[i * 4 + 1] = byte_of(rgbd[i * 3 + 1])
        rgba[i * 4 + 2] = byte_of(rgbd[i * 3 + 2])
        rgba[i * 4 + 3] = b'\xff'
      }
      try {
        let cells : Array[Json] = []
        let lumas : Array[Double] = []
        for j = -2; j <= 2; j = j + 1 {
          for i = -2; i <= 2; i = i + 1 {
            let xx = clamp_int(cx + i, 0, w - 1)
            let yy = clamp_int(cy + j, 0, h - 1)
            let p = (yy * w + xx) * 4
            let r = rgba[p].to_int()
            let g = rgba[p + 1].to_int()
            let b = rgba[p + 2].to_int()
            let luma = gray.at(yy, xx, c=0)
            lumas.push(luma)
            cells.push(
              Json({
                "x": Json(xx),
                "y": Json(yy),
                "r": Json(r),
                "g": Json(g),
                "b": Json(b),
                "luma": Json(round1(luma)),
              }),
            )
          }
        }
        let p0 = (cy * w + cx) * 4
        let center_r = rgba[p0].to_int()
        let center_g = rgba[p0 + 1].to_int()
        let center_b = rgba[p0 + 2].to_int()
        let center_luma = gray.at(cy, cx, c=0)
        let kind = match op {
          2 => "min"
          3 => "sobel"
          4 => "ring"
          _ => "conv"
        }
        let kernel : Array[Json] = []
        for k = 0; k < 9; k = k + 1 {
          let v : Double = if op == 0 {
            let kern = @imgproc.gaussian_kernel(3, 1.0)
            kern.at(k / 3, k % 3, c=0)
          } else if op == 1 {
            [0.0, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0][k]
          } else if op == 2 {
            // The 3×3 support luma values, not weights.
            lumas[k + 6]
          } else if op == 3 {
            [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0][k]
          } else if k == 4 {
            0.0
          } else {
            0.125
          }
          kernel.push(Json(round4(v)))
        }
        // Output at the centre from the library's own operator on a padded ROI.
        let rx = clamp_int(cx - 2, 0, w)
        let ry = clamp_int(cy - 2, 0, h)
        let rx2 = clamp_int(cx + 3, 1, w)
        let ry2 = clamp_int(cy + 3, 1, h)
        let roi = gray.roi(ry, rx, ry2 - ry, rx2 - rx)
        let mut raw = center_luma
        if op == 4 {
          let mut ring = 0.0
          for j = 0; j < 3; j = j + 1 {
            for i = 0; i < 3; i = i + 1 {
              if i == 1 && j == 1 {
                continue
              }
              ring = ring + lumas[(j + 1) * 5 + (i + 1)] * 0.125
            }
          }
          raw = (center_luma - ring).abs()
        } else {
          let res = match op {
            0 => @imgproc.gaussian_blur(roi, ksize=3, sigma=1.0)
            1 => @imgproc.convolve2d_tile(roi, sharpen_kernel())
            2 => @imgproc.morphology_ex(roi, @imgproc.Erode, ksize=3)
            _ => @imgproc.sobel(roi, 1, 0)
          }
          raw = res.at(cy - ry, cx - rx, c=0)
        }
        let mag = if op == 3 { raw.abs() } else { raw }
        let out = clamp_int(mag.round().to_int(), 0, 255)
        let json : Json = {
          "ok": Json(true),
          "x": Json(cx),
          "y": Json(cy),
          "rgb": Json([Json(center_r), Json(center_g), Json(center_b)]),
          "luma": Json(round1(center_luma)),
          "cells": Json(cells),
          "kind": Json(kind),
          "kernel": Json(kernel),
          "raw": Json(round1(raw)),
          "out": Json(out),
          "delta": Json(round1(out.to_double() - center_luma)),
        }
        json.stringify()
      } catch {
        _ => Json({ "ok": Json(false) }).stringify()
      }
    }
    _ => Json({ "ok": Json(false) }).stringify()
  }
}

///|
/// A nudged copy of the plate, used by the matching bench: a small rotation
/// around the centre with a shift, computed by `warp_affine`.
#export_name("warp_scene")
pub fn warp_scene() -> Bytes {
  match scene.rgb {
    Some(src) => {
      let w = scene.w
      let h = scene.h
      try {
        let angle = 5.5 * 3.141592653589793 / 180.0
        let cs = @math.cos(angle)
        let sn = @math.sin(angle)
        let cx = w.to_double() * 0.5
        let cy = h.to_double() * 0.5
        let tx = cx - cs * cx + sn * cy + 6.0
        let ty = cy - sn * cx - cs * cy - 5.0
        let m = [cs, -sn, tx, sn, cs, ty]
        let warped = @imgproc.warp_affine(
          src,
          m,
          h,
          w,
          interp=@imgproc.Bilinear,
        )
        let gray = @core.cvt_color(warped, @core.Rgb, @core.Gray)
        scene.warped_gray = Some(gray)
        rgba_of_mat(warped)
      } catch {
        _ => Bytes::make(0, b'\x00')
      }
    }
    None => Bytes::make(0, b'\x00')
  }
}

///|
/// ORB keypoints on the plate and on its nudged copy, matched by Hamming
/// distance. Answers JSON with both point lists and the matched pairs.
#export_name("match_features")
pub fn match_features() -> String {
  match (scene.gray, scene.warped_gray) {
    (Some(a_full), Some(b_full)) => {
      let w = scene.w
      let h = scene.h
      try {
        let half_h = h / 2
        let half_w = w / 2
        let a = @imgproc.resize(
          a_full,
          half_h,
          half_w,
          interp=@imgproc.Bilinear,
        )
        let b = @imgproc.resize(
          b_full,
          half_h,
          half_w,
          interp=@imgproc.Bilinear,
        )
        let sx = w.to_double() / half_w.to_double()
        let sy = h.to_double() / half_h.to_double()
        let (kps_a, descs_a) = @features.orb_detect_and_compute(
          a,
          max_features=120,
          fast_thresh=16.0,
        )
        let (kps_b, descs_b) = @features.orb_detect_and_compute(
          b,
          max_features=120,
          fast_thresh=16.0,
        )
        let matches = @features.bf_match_hamming(descs_a, descs_b, ratio=0.8)
        let pa : Array[Json] = []
        for kp in kps_a {
          pa.push(Json([Json(round1(kp.x * sx)), Json(round1(kp.y * sy))]))
        }
        let pb : Array[Json] = []
        for kp in kps_b {
          pb.push(Json([Json(round1(kp.x * sx)), Json(round1(kp.y * sy))]))
        }
        let ms : Array[Json] = []
        for m in matches {
          ms.push(
            Json([
              Json(m.query_idx),
              Json(m.train_idx),
              Json(round1(m.distance)),
            ]),
          )
        }
        let json : Json = {
          "ok": Json(true),
          "a": Json(pa),
          "b": Json(pb),
          "matches": Json(ms),
          "kp_a": Json(kps_a.length()),
          "kp_b": Json(kps_b.length()),
        }
        json.stringify()
      } catch {
        _ => Json({ "ok": Json(false) }).stringify()
      }
    }
    _ => Json({ "ok": Json(false) }).stringify()
  }
}
