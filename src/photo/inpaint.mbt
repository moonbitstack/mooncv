// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Iterative neighbor-diffusion image hole inpainting for masked scratch and
// missing-region restoration.

///|
/// Fills masked pixels (`mask > 0`) by iterative weighted 4/8-neighbor diffusion
/// from known boundary pixels over `iters` sweeps.
pub fn inpaint_diffuse(
  src : @core.Mat,
  mask : @core.Mat,
  iters~ : Int32 = 24,
) -> @core.Mat raise @core.Refused {
  if src.rows != mask.rows || src.cols != mask.cols {
    raise @core.Shape("inpaint_diffuse requires matching image and mask dims")
  }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let out = src.clone()
  let unknown = Array::makei(h * w, fn(i) {
    let y = i / w
    let x = i % w
    let m = mask.at(y, x, c=0) catch { _ => 0.0 }
    m > 0.0
  })
  let dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
  for _it in 0..<iters {
    for y in 0..<h {
      for x in 0..<w {
        if !unknown[y * w + x] {
          continue
        }
        let mut cnt = 0.0
        for c in 0..<ch {
          let mut sum = 0.0
          cnt = 0.0
          for d in dirs {
            let ny = y + d.0
            let nx = x + d.1
            if ny >= 0 && ny < h && nx >= 0 && nx < w {
              sum = sum + out.at(ny, nx, c~)
              cnt = cnt + 1.0
            }
          }
          if cnt > 0.0 {
            out.set(y, x, sum / cnt, c~)
          }
        }
      }
    }
  }
  out
}
