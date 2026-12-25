///|
test "ClaheConfig::resolve merges overrides via moonknob and validates bounds" {
  let base = @core.ClaheConfig::default()
  let merged = @core.ClaheConfig::resolve(
    config=base,
    clip_limit=3.5,
    grid_x=16,
  )
  assert_eq(merged.clip_limit, 3.5)
  assert_eq(merged.grid_x, 16)
  assert_eq(merged.grid_y, 8)
  let mut clashed : Array[String] = []
  let kept = @core.ClaheConfig::resolve(
    config=merged,
    clip_limit=9.0,
    wins=@moonknob.Base,
    clash=@moonknob.Handle(c => {
      clashed = c.names
      c.merged
    }),
  )
  assert_eq(kept.clip_limit, 3.5)
  assert_eq(clashed, ["clip_limit"])
  let mut bad_clip = false
  let _ = @core.ClaheConfig::resolve(clip_limit=-1.0) catch {
    @core.Shape(_) => {
      bad_clip = true
      base
    }
    _ => base
  }
  assert_true(bad_clip)
  // measure_ttf_label rejects non-positive px_size and invalid font payloads
  let mut bad_px = false
  let _ = @core.measure_ttf_label(b"not-a-font", "hi", 0) catch {
    @core.Shape(_) => {
      bad_px = true
      (0, 0)
    }
    _ => (0, 0)
  }
  assert_true(bad_px)
  let mut bad_font = false
  let _ = @core.measure_ttf_label(b"not-a-font", "hi", 16) catch {
    @core.Runtime(_) => {
      bad_font = true
      (0, 0)
    }
    _ => (0, 0)
  }
  assert_true(bad_font)
}
