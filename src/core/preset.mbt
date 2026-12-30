// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Additional typed parameter presets (`ShapeModel`, `Slicer`, `ByteTrack`,
// `Event`, `Prompt`) resolved via `@moonknob.Merge`.

///|
#derive(Eq, @debug.Debug)
pub(all) struct ShapeModelConfig {
  levels : Int32
  angle_start : Double
  angle_extent : Double
  min_score : Double
  greediness : Double
}

///|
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
#callsite(autofill(loc))
pub fn ShapeModelConfig::resolve(
  config~ : ShapeModelConfig = ShapeModelConfig::default(),
  levels? : Int32,
  angle_start? : Double,
  angle_extent? : Double,
  min_score? : Double,
  greediness? : Double,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[ShapeModelConfig] = Ignore,
  loc~ : SourceLoc,
) -> ShapeModelConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let lv = m.pick("levels", config.levels, levels)
  let a0 = m.pick("angle_start", config.angle_start, angle_start)
  let ae = m.pick("angle_extent", config.angle_extent, angle_extent)
  let ms = m.pick("min_score", config.min_score, min_score)
  let gr = m.pick("greediness", config.greediness, greediness)
  if lv <= 0 || ms < 0.0 || ms > 1.0 || gr < 0.0 || gr > 1.0 {
    raise Shape("ShapeModelConfig parameters out of range")
  }
  m.settle(
    clash,
    config,
    {
      levels: lv,
      angle_start: a0,
      angle_extent: ae,
      min_score: ms,
      greediness: gr,
    },
    "ShapeModelConfig::resolve",
    loc~,
  )
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct SlicerConfig {
  slice_w : Int32
  slice_h : Int32
  overlap : Double
  iou_thresh : Double
}

///|
pub fn SlicerConfig::default() -> SlicerConfig {
  { slice_w: 640, slice_h: 640, overlap: 0.2, iou_thresh: 0.5, }
}

///|
#callsite(autofill(loc))
pub fn SlicerConfig::resolve(
  config~ : SlicerConfig = SlicerConfig::default(),
  slice_w? : Int32,
  slice_h? : Int32,
  overlap? : Double,
  iou_thresh? : Double,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[SlicerConfig] = Ignore,
  loc~ : SourceLoc,
) -> SlicerConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let sw = m.pick("slice_w", config.slice_w, slice_w)
  let sh = m.pick("slice_h", config.slice_h, slice_h)
  let ov = m.pick("overlap", config.overlap, overlap)
  let it = m.pick("iou_thresh", config.iou_thresh, iou_thresh)
  if sw <= 0 || sh <= 0 || ov < 0.0 || ov >= 1.0 || it < 0.0 || it > 1.0 {
    raise Shape("SlicerConfig parameters out of range")
  }
  m.settle(
    clash,
    config,
    { slice_w: sw, slice_h: sh, overlap: ov, iou_thresh: it, },
    "SlicerConfig::resolve",
    loc~,
  )
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct ByteTrackConfig {
  high_thresh : Double
  low_thresh : Double
  match_thresh : Double
  track_buffer : Int32
}

///|
pub fn ByteTrackConfig::default() -> ByteTrackConfig {
  { high_thresh: 0.6, low_thresh: 0.1, match_thresh: 0.8, track_buffer: 30, }
}

///|
#callsite(autofill(loc))
pub fn ByteTrackConfig::resolve(
  config~ : ByteTrackConfig = ByteTrackConfig::default(),
  high_thresh? : Double,
  low_thresh? : Double,
  match_thresh? : Double,
  track_buffer? : Int32,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[ByteTrackConfig] = Ignore,
  loc~ : SourceLoc,
) -> ByteTrackConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let ht = m.pick("high_thresh", config.high_thresh, high_thresh)
  let lt = m.pick("low_thresh", config.low_thresh, low_thresh)
  let mt = m.pick("match_thresh", config.match_thresh, match_thresh)
  let tb = m.pick("track_buffer", config.track_buffer, track_buffer)
  if lt < 0.0 || ht < lt || mt < 0.0 || tb < 0 {
    raise Shape("ByteTrackConfig parameters out of range")
  }
  m.settle(
    clash,
    config,
    { high_thresh: ht, low_thresh: lt, match_thresh: mt, track_buffer: tb, },
    "ByteTrackConfig::resolve",
    loc~,
  )
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct EventConfig {
  decay_tau_us : Double
  refractory_us : Int32
  hot_pixel_rate : Double
  bins : Int32
}

///|
pub fn EventConfig::default() -> EventConfig {
  {
    decay_tau_us: 30000.0,
    refractory_us: 1000,
    hot_pixel_rate: 500.0,
    bins: 5,
  }
}

///|
#callsite(autofill(loc))
pub fn EventConfig::resolve(
  config~ : EventConfig = EventConfig::default(),
  decay_tau_us? : Double,
  refractory_us? : Int32,
  hot_pixel_rate? : Double,
  bins? : Int32,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[EventConfig] = Ignore,
  loc~ : SourceLoc,
) -> EventConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let dt = m.pick("decay_tau_us", config.decay_tau_us, decay_tau_us)
  let rf = m.pick("refractory_us", config.refractory_us, refractory_us)
  let hp = m.pick("hot_pixel_rate", config.hot_pixel_rate, hot_pixel_rate)
  let bn = m.pick("bins", config.bins, bins)
  if dt <= 0.0 || rf < 0 || hp <= 0.0 || bn <= 0 {
    raise Shape("EventConfig parameters out of range")
  }
  m.settle(
    clash,
    config,
    { decay_tau_us: dt, refractory_us: rf, hot_pixel_rate: hp, bins: bn, },
    "EventConfig::resolve",
    loc~,
  )
}

///|
#derive(Eq, @debug.Debug)
pub(all) struct PromptConfig {
  mask_thresh : Double
  stability_offset : Double
  stability_thresh : Double
  max_memory : Int32
}

///|
pub fn PromptConfig::default() -> PromptConfig {
  {
    mask_thresh: 0.0,
    stability_offset: 1.0,
    stability_thresh: 0.92,
    max_memory: 7,
  }
}

///|
#callsite(autofill(loc))
pub fn PromptConfig::resolve(
  config~ : PromptConfig = PromptConfig::default(),
  mask_thresh? : Double,
  stability_offset? : Double,
  stability_thresh? : Double,
  max_memory? : Int32,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[PromptConfig] = Ignore,
  loc~ : SourceLoc,
) -> PromptConfig raise Refused {
  let m = @moonknob.Merge::new(wins)
  let mt = m.pick("mask_thresh", config.mask_thresh, mask_thresh)
  let so = m.pick("stability_offset", config.stability_offset, stability_offset)
  let st = m.pick("stability_thresh", config.stability_thresh, stability_thresh)
  let mm = m.pick("max_memory", config.max_memory, max_memory)
  if so < 0.0 || st < 0.0 || st > 1.0 || mm <= 0 {
    raise Shape("PromptConfig parameters out of range")
  }
  m.settle(
    clash,
    config,
    {
      mask_thresh: mt,
      stability_offset: so,
      stability_thresh: st,
      max_memory: mm,
    },
    "PromptConfig::resolve",
    loc~,
  )
}
