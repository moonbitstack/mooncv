// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Lazy composable vision processing graph (`VisionGraph`) accepting arbitrary
// built-in or third-party `CustomFilter` stages with optional `DebugTap`.

///|
/// Composable lazy vision pipeline chaining `CustomFilter` stages.
pub struct VisionGraph {
  stages : Array[(String, &CustomFilter)]
}

///|
/// Creates an empty `VisionGraph`.
pub fn VisionGraph::new() -> VisionGraph {
  { stages: [], }
}

///|
/// Appends a named `CustomFilter` stage to the graph and returns `self`.
pub fn VisionGraph::add(
  self : VisionGraph,
  name : String,
  stage : &CustomFilter,
) -> VisionGraph {
  self.stages.push((name, stage))
  self
}

///|
/// Returns the number of stages in the graph.
pub fn VisionGraph::len(self : VisionGraph) -> Int32 {
  self.stages.length()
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
