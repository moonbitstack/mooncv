// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Seamless Hann-windowed overlapping tile blending for tiled super-resolution.

///|
/// Computes a 2D separable Hann weight in `(0, 1]` at `(y, x)` within a tile of
/// height `th` and width `tw`.
fn hann2d(y : Int32, x : Int32, th : Int32, tw : Int32) -> Double {
  let pi = 3.141592653589793
  let wy = if th > 1 {
    0.5 * (1.0 - @math.cos(2.0 * pi * y.to_double() / (th - 1).to_double()))
  } else {
    1.0
  }
  let wx = if tw > 1 {
    0.5 * (1.0 - @math.cos(2.0 * pi * x.to_double() / (tw - 1).to_double()))
  } else {
    1.0
  }
  let w = wy * wx
  if w > 1.0e-4 {
    w
  } else {
    1.0e-4
  }
}

///|
/// Merges overlapping super-resolved tiles `(x0, y0, tile)` into an
/// `out_h x out_w` image using smooth 2D Hann-window feathering.
pub fn blend_tiles(
  out_h : Int32,
  out_w : Int32,
  channels : Int32,
  tiles : Array[(Int32, Int32, @core.Mat)],
) -> @core.Mat raise @core.Refused {
  let h = out_h.to_int()
  let w = out_w.to_int()
  let ch = channels.to_int()
  let acc = Array::make(h * w * ch, 0.0)
  let wsum = Array::make(h * w, 0.0)
  for t in tiles {
    let ox = t.0.to_int()
    let oy = t.1.to_int()
    let tile = t.2
    let th = tile.rows.to_int()
    let tw = tile.cols.to_int()
    for ty in 0..<th {
      let y = oy + ty
      if y < 0 || y >= h {
        continue
      }
      for tx in 0..<tw {
        let x = ox + tx
        if x < 0 || x >= w {
          continue
        }
        let wt = hann2d(ty, tx, th, tw)
        let idx = y * w + x
        wsum[idx] = wsum[idx] + wt
        for c in 0..<ch {
          acc[idx * ch + c] = acc[idx * ch + c] + wt * tile.at(ty, tx, c~)
        }
      }
    }
  }
  let out = @core.Mat::zeros(out_h, out_w, channels=ch, depth=@core.F64)
  for y in 0..<h {
    for x in 0..<w {
      let idx = y * w + x
      let denom = wsum[idx]
      for c in 0..<ch {
        out.set(
          y,
          x,
          if denom > 0.0 {
            acc[idx * ch + c] / denom
          } else {
            0.0
          },
          c~,
        )
      }
    }
  }
  out
}

///|
/// Computes overlapping tile windows `(x0, y0, w, h)` covering an `h x w` image
/// with tile side `tile_size` and fractional overlap `overlap` in `[0, 0.9]`.
pub fn tile_grid(
  h : Int32,
  w : Int32,
  tile_size : Int32,
  overlap~ : Double = 0.2,
) -> Array[(Int32, Int32, Int32, Int32)] {
  let hi = h.to_int()
  let wi = w.to_int()
  let ts = if tile_size > 0 { tile_size.to_int() } else { 64 }
  let ov = if overlap < 0.0 {
    0.0
  } else if overlap > 0.9 {
    0.9
  } else {
    overlap
  }
  let raw_step = (ts.to_double() * (1.0 - ov)).floor().to_int()
  let step = if raw_step > 0 { raw_step } else { 1 }
  let windows : Array[(Int32, Int32, Int32, Int32)] = []
  let mut y = 0
  while y < hi {
    let th = if y + ts <= hi { ts } else { hi - y }
    let mut x = 0
    while x < wi {
      let tw = if x + ts <= wi { ts } else { wi - x }
      windows.push((x, y, tw, th))
      if x + tw >= wi {
        break
      }
      x = x + step
    }
    if y + th >= hi {
      break
    }
    y = y + step
  }
  windows
}

///|
/// Returns a row-major `h x w` 2D separable Hann blending window in `(0, 1]`.
pub fn hann_window_2d(h : Int32, w : Int32) -> Array[Double] {
  let hi = h.to_int()
  let wi = w.to_int()
  let out = Array::make(hi * wi, 0.0)
  for y in 0..<hi {
    for x in 0..<wi {
      out[y * wi + x] = hann2d(y, x, h, w)
    }
  }
  out
}

///|
/// Tiled super-resolution runner applying an arbitrary upscaling callback over
/// overlapping tiles and merging them with 2D Hann feathering.
pub struct DnnSuperRes {
  scale : Int32
  tile_size : Int32
  overlap : Double
}

///|
/// Constructs a `DnnSuperRes` configuration.
pub fn DnnSuperRes::new(
  scale~ : Int32 = 2,
  tile_size~ : Int32 = 64,
  overlap~ : Double = 0.25,
) -> DnnSuperRes {
  { scale: if scale > 0 { scale } else { 2 }, tile_size, overlap, }
}

///|
/// Splits `src` into overlapping tiles, invokes `tile_fn` on each tile, and
/// blends the upscaled outputs seamlessly into a `scale*H x scale*W` image.
pub fn DnnSuperRes::upscale(
  self : DnnSuperRes,
  src : @core.Mat,
  tile_fn : (@core.Mat) -> @core.Mat raise @core.Refused,
) -> @core.Mat raise @core.Refused {
  let h = src.rows.to_int()
  let w = src.cols.to_int()
  let ch = src.channels.to_int()
  let sc = self.scale.to_int()
  let grid = tile_grid(src.rows, src.cols, self.tile_size, overlap=self.overlap)
  let tiles : Array[(Int32, Int32, @core.Mat)] = []
  for win in grid {
    let (ox, oy, tw, th) = win
    let patch = @core.Mat::zeros(th, tw, channels=ch, depth=@core.F64)
    for y in 0..<th.to_int() {
      for x in 0..<tw.to_int() {
        for c in 0..<ch {
          patch.set(y, x, src.at(oy.to_int() + y, ox.to_int() + x, c~), c~)
        }
      }
    }
    let up = tile_fn(patch)
    tiles.push((ox * self.scale, oy * self.scale, up))
  }
  blend_tiles(h * sc, w * sc, ch, tiles)
}
