// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Zero-GUI-coupling diagnostic bypass hook (`DebugTap`) for inspecting
// intermediate pipeline stages without pulling in windowing dependencies.

///|
/// Open observer contract invoked after named stages inside `VisionGraph::run`.
pub(open) trait DebugTap {
  /// Called with stage name and its output `Mat`.
  fn on_stage(Self, String, Mat) -> Unit
}

///|
/// In-memory `DebugTap` recording stage names and dimensions for diagnostics.
pub struct StageRecorder {
  names : Array[String]
  shapes : Array[(Int32, Int32, Int32)]
}

///|
/// Creates an empty `StageRecorder`.
pub fn StageRecorder::new() -> StageRecorder {
  { names: [], shapes: [], }
}

///|
/// Recorded stage names in execution order.
pub fn StageRecorder::names(self : StageRecorder) -> Array[String] {
  self.names.copy()
}

///|
/// Implements `DebugTap` by logging each stage name and shape.
pub impl DebugTap for StageRecorder with fn on_stage(self, name, mat) {
  self.names.push(name)
  self.shapes.push((mat.rows, mat.cols, mat.channels))
}
