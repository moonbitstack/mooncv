// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Typed parameter presets for computer vision and industrial inspection pipelines.

///|
/// CLAHE local contrast-limited histogram equalization parameters.
#derive(Eq, @debug.Debug)
pub(all) struct ClaheConfig {
  clip_limit : Double
  grid_y : Int32
  grid_x : Int32
  bins : Int32
}

///|
/// Default CLAHE configuration (`clip_limit = 2.0`, `8x8` tiles, `256` bins).
pub fn ClaheConfig::default() -> ClaheConfig {
  { clip_limit: 2.0, grid_y: 8, grid_x: 8, bins: 256, }
}

///|
/// Merge preset, `config`, and flat overrides via `@moonknob` three-tier
/// precedence (`Preset < Config < Flat`), settling conflicts with `clash`.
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
  let merge = @moonknob.Merge::new(wins)
  let cl = merge.pick("clip_limit", config.clip_limit, clip_limit)
  let gy = merge.pick("grid_y", config.grid_y, grid_y)
  let gx = merge.pick("grid_x", config.grid_x, grid_x)
  let bn = merge.pick("bins", config.bins, bins)
  if cl <= 0.0 || gy <= 0 || gx <= 0 || bn <= 0 {
    raise Shape("ClaheConfig parameters must be strictly positive")
  }
  let merged : ClaheConfig = {
    clip_limit: cl,
    grid_y: gy,
    grid_x: gx,
    bins: bn,
  }
  merge.settle(clash, config, merged, "ClaheConfig::resolve", loc~)
}

///|
/// Sauvola adaptive document binarization parameters.
#derive(Eq, @debug.Debug)
pub(all) struct SauvolaConfig {
  window_size : Int32
  k : Double
  r : Double
}

///|
/// Default Sauvola configuration (`15x15`, `k = 0.2`, `r = 128.0`).
pub fn SauvolaConfig::default() -> SauvolaConfig {
  { window_size: 15, k: 0.2, r: 128.0, }
}

///|
/// L0 gradient minimization smoothing parameters.
#derive(Eq, @debug.Debug)
pub(all) struct L0SmoothConfig {
  lambda : Double
  kappa : Double
}

///|
/// Default L0 smoothing configuration.
pub fn L0SmoothConfig::default() -> L0SmoothConfig {
  { lambda: 0.02, kappa: 2.0, }
}

///|
/// BM3D collaborative transform-domain denoising parameters.
#derive(Eq, @debug.Debug)
pub(all) struct Bm3dConfig {
  sigma : Double
  patch_size : Int32
  search_window : Int32
  max_matches : Int32
}

///|
/// Default BM3D configuration.
pub fn Bm3dConfig::default() -> Bm3dConfig {
  { sigma: 25.0, patch_size: 8, search_window: 39, max_matches: 16, }
}

///|
/// SIFT scale-space feature extraction parameters.
#derive(Eq, @debug.Debug)
pub(all) struct SiftConfig {
  octave_layers : Int32
  contrast_thresh : Double
  edge_thresh : Double
  sigma : Double
}

///|
/// Default SIFT configuration.
pub fn SiftConfig::default() -> SiftConfig {
  { octave_layers: 3, contrast_thresh: 0.04, edge_thresh: 10.0, sigma: 1.6, }
}

///|
/// ORB multi-scale FAST and rotated BRIEF parameters.
#derive(Eq, @debug.Debug)
pub(all) struct OrbConfig {
  max_features : Int32
  scale_factor : Double
  levels : Int32
  fast_thresh : Double
}

///|
/// Default ORB configuration.
pub fn OrbConfig::default() -> OrbConfig {
  { max_features: 500, scale_factor: 1.2, levels: 8, fast_thresh: 20.0, }
}

///|
/// Affine-invariant ASIFT tilt sampling parameters.
#derive(Eq, @debug.Debug)
pub(all) struct AsiftConfig {
  num_tilts : Int32
  tilt_step : Double
  base_rot_deg : Double
}

///|
/// Default ASIFT configuration.
pub fn AsiftConfig::default() -> AsiftConfig {
  { num_tilts: 7, tilt_step: 1.4142135623730951, base_rot_deg: 72.0, }
}

///|
/// Semi-global block matching stereo parameters.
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
/// Default SGBM stereo configuration.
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
/// Steger subpixel curvilinear structure extraction parameters.
#derive(Eq, @debug.Debug)
pub(all) struct StegerConfig {
  sigma : Double
  low_response : Double
  high_response : Double
}

///|
/// Default Steger configuration.
pub fn StegerConfig::default() -> StegerConfig {
  { sigma: 1.2, low_response: 2.0, high_response: 6.0, }
}

///|
/// Shape-based industrial pattern matching parameters.
#derive(Eq, @debug.Debug)
pub(all) struct ShapeModelConfig {
  levels : Int32
  angle_start : Double
  angle_extent : Double
  min_score : Double
  greediness : Double
}

///|
/// Default shape-model configuration covering the full `[-pi, pi]` circle.
pub fn ShapeModelConfig::default() -> ShapeModelConfig {
  {
    levels: 4,
    angle_start: -3.141592653589793,
    angle_extent: 6.283185307179586,
    min_score: 0.7,
    greediness: 0.8,
  }
}

///|
/// Tiled small-object inference slicer configuration.
#derive(Eq, @debug.Debug)
pub(all) struct SlicerConfig {
  slice_w : Int32
  slice_h : Int32
  overlap : Double
  iou_thresh : Double
}

///|
/// Default tiled slicer configuration.
pub fn SlicerConfig::default() -> SlicerConfig {
  { slice_w: 640, slice_h: 640, overlap: 0.2, iou_thresh: 0.5, }
}

///|
/// Two-stage ByteTrack multi-object association parameters.
#derive(Eq, @debug.Debug)
pub(all) struct ByteTrackConfig {
  high_thresh : Double
  low_thresh : Double
  match_thresh : Double
  track_buffer : Int32
}

///|
/// Default ByteTrack configuration.
pub fn ByteTrackConfig::default() -> ByteTrackConfig {
  { high_thresh: 0.6, low_thresh: 0.1, match_thresh: 0.8, track_buffer: 30, }
}
