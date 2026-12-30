// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Lazy composable vision processing graph (`VisionGraph`) accepting arbitrary
// built-in or third-party `CustomFilter` and `TileOp` stages with static
// valid-region tracking and optional `DebugTap`.

///|
/// Open contract for tile-aware vision operators that advertise halo radius.
pub(open) trait TileOp {
  fn halo(Self) -> Int32
  fn apply_tile(Self, Mat) -> Mat raise Refused
}

///|
/// Valid interior region `(y0, x0, h, w)` after propagating filter halo radii.
#derive(Eq, @debug.Debug)
pub(all) struct ValidRegion {
  y0 : Int32
  x0 : Int32
  h : Int32
  w : Int32
}

///|
/// Composable lazy vision pipeline chaining `CustomFilter` / `TileOp` stages.
pub struct VisionGraph {
  stages : Array[(String, &CustomFilter, Int32)]
}

///|
/// Creates an empty `VisionGraph`.
pub fn VisionGraph::new() -> VisionGraph {
  { stages: [], }
}

///|
/// Appends a named `CustomFilter` stage with optional halo radius and returns `self`.
pub fn VisionGraph::add(
  self : VisionGraph,
  name : String,
  stage : &CustomFilter,
  halo~ : Int32 = 0,
) -> VisionGraph {
  self.stages.push((name, stage, if halo < 0 { 0 } else { halo }))
  self
}

///|
/// Returns the number of stages in the graph.
pub fn VisionGraph::len(self : VisionGraph) -> Int32 {
  self.stages.length()
}

///|
/// Returns the cumulative border halo radius across all stages.
pub fn VisionGraph::total_halo(self : VisionGraph) -> Int32 {
  let mut acc = 0
  for pair in self.stages {
    acc = acc + pair.2
  }
  acc
}

///|
/// Computes the statically valid interior rectangle for an input frame of `(rows, cols)`.
pub fn VisionGraph::valid_region(
  self : VisionGraph,
  rows : Int32,
  cols : Int32,
) -> ValidRegion raise Refused {
  let r = self.total_halo()
  if 2 * r >= rows || 2 * r >= cols {
    raise Shape("halo radius \{r} exceeds image bounds (\{rows}, \{cols})")
  }
  { y0: r, x0: r, h: rows - 2 * r, w: cols - 2 * r, }
}

///|
/// Executes every stage sequentially on `input`, optionally recording each
/// intermediate frame into `tap`.
pub fn VisionGraph::run(
  self : VisionGraph,
  input : Mat,
  tap? : &DebugTap,
) -> Mat raise Refused {
  let mut cur = input
  for pair in self.stages {
    cur = pair.1.apply(cur)
    if tap is Some(t) {
      t.on_stage(pair.0, cur)
    }
  }
  cur
}
