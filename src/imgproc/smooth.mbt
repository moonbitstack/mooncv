// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Edge-preserving bilateral spatial/range smoothing filter.
pub fn bilateral_filter(
  src : @core.Mat,
  d~ : Int32 = 5,
  sigma_color~ : Double = 25.0,
  sigma_space~ : Double = 25.0,
) -> @core.Mat raise @core.Refused {
  let half = if d <= 1 { 1 } else { d.to_int() / 2 }
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let dst = @core.Mat::zeros(
    src.rows,
    src.cols,
    channels=src.channels,
    depth=src.depth,
  )
  let sc2 = 2.0 * sigma_color * sigma_color
  let ss2 = 2.0 * sigma_space * sigma_space
  for y = 0; y < h; y = y + 1 {
    for x = 0; x < w; x = x + 1 {
      for c = 0; c < ch; c = c + 1 {
        let center = src.at(y, x, c~)
        let mut wsum = 0.0
        let mut vsum = 0.0
        for ky = -half; ky <= half; ky = ky + 1 {
          let sy = reflect101(y + ky, h)
          for kx = -half; kx <= half; kx = kx + 1 {
            let sx = reflect101(x + kx, w)
            let val = src.at(sy, sx, c~)
            let ds2 = (ky * ky + kx * kx).to_double()
            let dc = val - center
            let wt = @math.exp(-ds2 / ss2 - dc * dc / sc2)
            wsum = wsum + wt
            vsum = vsum + wt * val
          }
        }
        dst.set(y, x, vsum / wsum, c~)
      }
    }
  }
  dst
}
