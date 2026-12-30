// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Typed parameter presets for computer vision pipelines. All `*Config` types
// resolve via `@moonknob.Merge` (`Preset < Config < Flat`).

///|
#derive(Eq, @debug.Debug)
pub(all) struct ClaheConfig {
  clip_limit : Double
  grid_y : Int32
  grid_x : Int32
  bins : Int32
}

///|
pub fn ClaheConfig::default() -> ClaheConfig {
  { clip_limit: 2.0, grid_y: 8, grid_x: 8, bins: 256, }
}

///|
#callsite(autofill(loc))
pub fn ClaheConfig::resolve(
  config~ : ClaheConfig = ClaheConfig::default(),
  clip_limit? : Double,
  grid_y? : Int32,
  grid_x? : Int32,
  bins? : Int32,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[ClaheConfig] = Ignore,
  loc~ : SourceLoc,
) -> ClaheConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let cl = m.pick("clip_limit", config.clip_limit, clip_limit)
  let gy = m.pick("grid_y", config.grid_y, grid_y)
  let gx = m.pick("grid_x", config.grid_x, grid_x)
  let bn = m.pick("bins", config.bins, bins)
  if cl <= 0.0 || gy <= 0 || gx <= 0 || bn <= 0 {
    raise Shape("ClaheConfig parameters must be strictly positive")
  }
  let merged : ClaheConfig = {
    clip_limit: cl,
    grid_y: gy,
    grid_x: gx,
    bins: bn,
  }
  m.settle(clash, config, merged, "ClaheConfig::resolve", loc~)
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct SauvolaConfig {
  window_size : Int32
  k : Double
  r : Double
}

///|
pub fn SauvolaConfig::default() -> SauvolaConfig {
  { window_size: 15, k: 0.2, r: 128.0, }
}

///|
#callsite(autofill(loc))
pub fn SauvolaConfig::resolve(
  config~ : SauvolaConfig = SauvolaConfig::default(),
  window_size? : Int32,
  k? : Double,
  r? : Double,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[SauvolaConfig] = Ignore,
  loc~ : SourceLoc,
) -> SauvolaConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let ws = m.pick("window_size", config.window_size, window_size)
  let kv = m.pick("k", config.k, k)
  let rv = m.pick("r", config.r, r)
  if ws < 3 || rv <= 0.0 {
    raise Shape("SauvolaConfig requires window_size >= 3 and r > 0")
  }
  m.settle(
    clash,
    config,
    { window_size: ws, k: kv, r: rv, },
    "SauvolaConfig::resolve",
    loc~,
  )
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct L0SmoothConfig {
  lambda : Double
  kappa : Double
}

///|
pub fn L0SmoothConfig::default() -> L0SmoothConfig {
  { lambda: 0.02, kappa: 2.0, }
}

///|
#callsite(autofill(loc))
pub fn L0SmoothConfig::resolve(
  config~ : L0SmoothConfig = L0SmoothConfig::default(),
  lambda? : Double,
  kappa? : Double,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[L0SmoothConfig] = Ignore,
  loc~ : SourceLoc,
) -> L0SmoothConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let la = m.pick("lambda", config.lambda, lambda)
  let ka = m.pick("kappa", config.kappa, kappa)
  if la <= 0.0 || ka <= 1.0 {
    raise Shape("L0SmoothConfig requires lambda > 0 and kappa > 1")
  }
  m.settle(
    clash,
    config,
    { lambda: la, kappa: ka, },
    "L0SmoothConfig::resolve",
    loc~,
  )
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct Bm3dConfig {
  sigma : Double
  patch_size : Int32
  search_window : Int32
  max_matches : Int32
}

///|
pub fn Bm3dConfig::default() -> Bm3dConfig {
  { sigma: 25.0, patch_size: 8, search_window: 39, max_matches: 16, }
}

///|
#callsite(autofill(loc))
pub fn Bm3dConfig::resolve(
  config~ : Bm3dConfig = Bm3dConfig::default(),
  sigma? : Double,
  patch_size? : Int32,
  search_window? : Int32,
  max_matches? : Int32,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[Bm3dConfig] = Ignore,
  loc~ : SourceLoc,
) -> Bm3dConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let sg = m.pick("sigma", config.sigma, sigma)
  let ps = m.pick("patch_size", config.patch_size, patch_size)
  let sw = m.pick("search_window", config.search_window, search_window)
  let mm = m.pick("max_matches", config.max_matches, max_matches)
  if sg <= 0.0 || ps <= 0 || sw < ps || mm <= 0 {
    raise Shape("Bm3dConfig parameters out of range")
  }
  m.settle(
    clash,
    config,
    { sigma: sg, patch_size: ps, search_window: sw, max_matches: mm, },
    "Bm3dConfig::resolve",
    loc~,
  )
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct SiftConfig {
  octave_layers : Int32
  contrast_thresh : Double
  edge_thresh : Double
  sigma : Double
}

///|
pub fn SiftConfig::default() -> SiftConfig {
  { octave_layers: 3, contrast_thresh: 0.04, edge_thresh: 10.0, sigma: 1.6, }
}

///|
#callsite(autofill(loc))
pub fn SiftConfig::resolve(
  config~ : SiftConfig = SiftConfig::default(),
  octave_layers? : Int32,
  contrast_thresh? : Double,
  edge_thresh? : Double,
  sigma? : Double,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[SiftConfig] = Ignore,
  loc~ : SourceLoc,
) -> SiftConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let ol = m.pick("octave_layers", config.octave_layers, octave_layers)
  let ct = m.pick("contrast_thresh", config.contrast_thresh, contrast_thresh)
  let et = m.pick("edge_thresh", config.edge_thresh, edge_thresh)
  let sg = m.pick("sigma", config.sigma, sigma)
  if ol <= 0 || ct < 0.0 || et <= 0.0 || sg <= 0.0 {
    raise Shape("SiftConfig parameters out of range")
  }
  m.settle(
    clash,
    config,
    { octave_layers: ol, contrast_thresh: ct, edge_thresh: et, sigma: sg, },
    "SiftConfig::resolve",
    loc~,
  )
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct OrbConfig {
  max_features : Int32
  scale_factor : Double
  levels : Int32
  fast_thresh : Double
}

///|
pub fn OrbConfig::default() -> OrbConfig {
  { max_features: 500, scale_factor: 1.2, levels: 8, fast_thresh: 20.0, }
}

///|
#callsite(autofill(loc))
pub fn OrbConfig::resolve(
  config~ : OrbConfig = OrbConfig::default(),
  max_features? : Int32,
  scale_factor? : Double,
  levels? : Int32,
  fast_thresh? : Double,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[OrbConfig] = Ignore,
  loc~ : SourceLoc,
) -> OrbConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let mf = m.pick("max_features", config.max_features, max_features)
  let sf = m.pick("scale_factor", config.scale_factor, scale_factor)
  let lv = m.pick("levels", config.levels, levels)
  let ft = m.pick("fast_thresh", config.fast_thresh, fast_thresh)
  if mf <= 0 || sf <= 1.0 || lv <= 0 || ft < 0.0 {
    raise Shape("OrbConfig parameters out of range")
  }
  m.settle(
    clash,
    config,
    { max_features: mf, scale_factor: sf, levels: lv, fast_thresh: ft, },
    "OrbConfig::resolve",
    loc~,
  )
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct AsiftConfig {
  num_tilts : Int32
  tilt_step : Double
  base_rot_deg : Double
}

///|
pub fn AsiftConfig::default() -> AsiftConfig {
  { num_tilts: 7, tilt_step: 1.4142135623730951, base_rot_deg: 72.0, }
}

///|
#callsite(autofill(loc))
pub fn AsiftConfig::resolve(
  config~ : AsiftConfig = AsiftConfig::default(),
  num_tilts? : Int32,
  tilt_step? : Double,
  base_rot_deg? : Double,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[AsiftConfig] = Ignore,
  loc~ : SourceLoc,
) -> AsiftConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let nt = m.pick("num_tilts", config.num_tilts, num_tilts)
  let ts = m.pick("tilt_step", config.tilt_step, tilt_step)
  let br = m.pick("base_rot_deg", config.base_rot_deg, base_rot_deg)
  if nt <= 0 || ts <= 1.0 || br <= 0.0 {
    raise Shape("AsiftConfig parameters out of range")
  }
  m.settle(
    clash,
    config,
    { num_tilts: nt, tilt_step: ts, base_rot_deg: br, },
    "AsiftConfig::resolve",
    loc~,
  )
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct SgbmConfig {
  min_disp : Int32
  num_disp : Int32
  block_size : Int32
  p1_scale : Int32
  p2_scale : Int32
  uniqueness : Int32
}

///|
pub fn SgbmConfig::default() -> SgbmConfig {
  {
    min_disp: 0,
    num_disp: 64,
    block_size: 5,
    p1_scale: 8,
    p2_scale: 32,
    uniqueness: 10,
  }
}

///|
#callsite(autofill(loc))
pub fn SgbmConfig::resolve(
  config~ : SgbmConfig = SgbmConfig::default(),
  min_disp? : Int32,
  num_disp? : Int32,
  block_size? : Int32,
  p1_scale? : Int32,
  p2_scale? : Int32,
  uniqueness? : Int32,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[SgbmConfig] = Ignore,
  loc~ : SourceLoc,
) -> SgbmConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let md = m.pick("min_disp", config.min_disp, min_disp)
  let nd = m.pick("num_disp", config.num_disp, num_disp)
  let bs = m.pick("block_size", config.block_size, block_size)
  let p1 = m.pick("p1_scale", config.p1_scale, p1_scale)
  let p2 = m.pick("p2_scale", config.p2_scale, p2_scale)
  let uq = m.pick("uniqueness", config.uniqueness, uniqueness)
  if nd <= 0 || bs <= 0 || p1 <= 0 || p2 < p1 {
    raise Shape("SgbmConfig parameters out of range")
  }
  m.settle(
    clash,
    config,
    {
      min_disp: md,
      num_disp: nd,
      block_size: bs,
      p1_scale: p1,
      p2_scale: p2,
      uniqueness: uq,
    },
    "SgbmConfig::resolve",
    loc~,
  )
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct StegerConfig {
  sigma : Double
  low_response : Double
  high_response : Double
}

///|
pub fn StegerConfig::default() -> StegerConfig {
  { sigma: 1.2, low_response: 2.0, high_response: 6.0, }
}

///|
#callsite(autofill(loc))
pub fn StegerConfig::resolve(
  config~ : StegerConfig = StegerConfig::default(),
  sigma? : Double,
  low_response? : Double,
  high_response? : Double,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[StegerConfig] = Ignore,
  loc~ : SourceLoc,
) -> StegerConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let sg = m.pick("sigma", config.sigma, sigma)
  let lo = m.pick("low_response", config.low_response, low_response)
  let hi = m.pick("high_response", config.high_response, high_response)
  if sg <= 0.0 || lo < 0.0 || hi < lo {
    raise Shape("StegerConfig parameters out of range")
  }
  m.settle(
    clash,
    config,
    { sigma: sg, low_response: lo, high_response: hi, },
    "StegerConfig::resolve",
    loc~,
  )
}
