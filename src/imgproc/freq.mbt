// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Slides `templ` across `img` producing a response map under `method_`.
pub fn match_template(
  img : @core.Mat,
  templ : @core.Mat,
  method_~ : MatchMethod = Ncc,
) -> @core.Mat raise @core.Refused {
  if templ.rows > img.rows ||
    templ.cols > img.cols ||
    templ.channels != img.channels {
    raise @core.Shape("template larger than image or channel mismatch")
  }
  let out_h = img.rows - templ.rows + 1
  let out_w = img.cols - templ.cols + 1
  let th = templ.rows.to_int()
  let tw = templ.cols.to_int()
  let ch = templ.channels.to_int()
  let dst = @core.Mat::zeros(out_h, out_w, channels=1, depth=@core.F64)
  let mut t_norm = 0.0
  for c = 0; c < ch; c = c + 1 {
    for ky = 0; ky < th; ky = ky + 1 {
      for kx = 0; kx < tw; kx = kx + 1 {
        let tv = templ.at(ky, kx, c~)
        t_norm = t_norm + tv * tv
      }
    }
  }
  for y = 0; y < out_h.to_int(); y = y + 1 {
    for x = 0; x < out_w.to_int(); x = x + 1 {
      let mut num = 0.0
      let mut i_norm = 0.0
      let mut sq = 0.0
      for c = 0; c < ch; c = c + 1 {
        for ky = 0; ky < th; ky = ky + 1 {
          for kx = 0; kx < tw; kx = kx + 1 {
            let iv = img.at(y + ky, x + kx, c~)
            let tv = templ.at(ky, kx, c~)
            match method_ {
              SqDiff => {
                let d = iv - tv
                sq = sq + d * d
              }
              Ncc => {
                num = num + iv * tv
                i_norm = i_norm + iv * iv
              }
            }
          }
        }
      }
      let score = match method_ {
        SqDiff => sq
        Ncc => {
          let denom = (i_norm * t_norm).sqrt()
          if denom < 1.0e-12 {
            0.0
          } else {
            num / denom
          }
        }
      }
      dst.set(y, x, score)
    }
  }
  dst
}
