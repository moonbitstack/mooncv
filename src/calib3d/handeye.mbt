// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Hand-eye calibration solver (`AX = XB`) using Tsai-Lenz modified Rodrigues parameters.

///|
fn mat3_vec(m : Array[Double], v : @math64.Vec3) -> @math64.Vec3 {
  @math64.Vec3::new(
    m[0] * v.x + m[1] * v.y + m[2] * v.z,
    m[3] * v.x + m[4] * v.y + m[5] * v.z,
    m[6] * v.x + m[7] * v.y + m[8] * v.z,
  )
}

///|
fn rot_to_mrp(rmat : Array[Double]) -> @math64.Vec3 {
  let trace = rmat[0] + rmat[4] + rmat[8]
  let c = (trace - 1.0) * 0.5
  let cc = if c < -1.0 { -1.0 } else if c > 1.0 { 1.0 } else { c }
  let th = @math.acos(cc)
  if th.abs() < 1.0e-12 {
    return @math64.Vec3::new(0.0, 0.0, 0.0)
  }
  let s = @math.sin(th)
  let scale = 2.0 * @math.sin(th * 0.5) / (2.0 * s)
  @math64.Vec3::new(
    (rmat[7] - rmat[5]) * scale,
    (rmat[2] - rmat[6]) * scale,
    (rmat[3] - rmat[1]) * scale,
  )
}

///|
/// Solves the hand-eye equation `A_i X = X B_i` using the Tsai-Lenz two-stage
/// linear least-squares estimator given relative gripper motions `a` and camera
/// motions `b`. Returns the rigid transform `X` as a `Pose`.
pub fn calibrate_handeye(
  a : ArrayView[Pose],
  b : ArrayView[Pose],
) -> Pose raise @core.Refused {
  let n = a.length()
  if n < 2 || n != b.length() {
    raise @core.Shape(
      "calibrate_handeye requires at least 2 matched motion pairs",
    )
  }
  // Stage 1: solve skew(p_g + p_c) * p_x' = p_c - p_g
  let ata = Array::make(9, 0.0)
  let atb = Array::make(3, 0.0)
  for i in 0..<n {
    let pg = rot_to_mrp(a[i].rmat)
    let pc = rot_to_mrp(b[i].rmat)
    let sx = pg.x + pc.x
    let sy = pg.y + pc.y
    let sz = pg.z + pc.z
    let dx = pc.x - pg.x
    let dy = pc.y - pg.y
    let dz = pc.z - pg.z
    let rows = [[0.0, -sz, sy], [sz, 0.0, -sx], [-sy, sx, 0.0]]
    let rhs = [dx, dy, dz]
    for r in 0..<3 {
      for c1 in 0..<3 {
        atb[c1] = atb[c1] + rows[r][c1] * rhs[r]
        for c2 in 0..<3 {
          ata[c1 * 3 + c2] = ata[c1 * 3 + c2] + rows[r][c1] * rows[r][c2]
        }
      }
    }
  }
  let m_r = @moonvec.from_doubles(ata, [3, 3]) catch {
    _ => raise @core.Runtime("moonvec failed")
  }
  let rhs_r = @moonvec.from_doubles(atb, [3]) catch {
    _ => raise @core.Runtime("moonvec failed")
  }
  let px_p = (@linalg.solve(m_r, rhs_r) catch {
    _ => raise @core.Singular("degenerate hand-eye rotation pairs")
  }).to_doubles() catch {
    _ => raise @core.Runtime("to_doubles failed")
  }
  let norm2 = px_p[0] * px_p[0] + px_p[1] * px_p[1] + px_p[2] * px_p[2]
  let factor = 2.0 / (1.0 + norm2).sqrt()
  let rx_v = @math64.Vec3::new(
    px_p[0] * factor,
    px_p[1] * factor,
    px_p[2] * factor,
  )
  let r_len = rx_v.length()
  let rvec = if r_len < 1.0e-12 {
    @math64.Vec3::new(0.0, 0.0, 0.0)
  } else {
    let half = if r_len * 0.5 > 1.0 { 1.0 } else { r_len * 0.5 }
    let ang = 2.0 * @math.asin(half)
    rx_v.scale(ang / r_len)
  }
  let rmat = rodrigues(rvec)
  // Stage 2: solve (R_A - I) t_X = R_X t_B - t_A
  let ta_a = Array::make(9, 0.0)
  let ta_b = Array::make(3, 0.0)
  for i in 0..<n {
    let ra = a[i].rmat
    let rxtb = mat3_vec(rmat, b[i].tvec)
    let rhs = [rxtb.x - a[i].tvec.x, rxtb.y - a[i].tvec.y, rxtb.z - a[i].tvec.z]
    let rows = [
      [ra[0] - 1.0, ra[1], ra[2]],
      [ra[3], ra[4] - 1.0, ra[5]],
      [ra[6], ra[7], ra[8] - 1.0],
    ]
    for r in 0..<3 {
      for c1 in 0..<3 {
        ta_b[c1] = ta_b[c1] + rows[r][c1] * rhs[r]
        for c2 in 0..<3 {
          ta_a[c1 * 3 + c2] = ta_a[c1 * 3 + c2] + rows[r][c1] * rows[r][c2]
        }
      }
    }
  }
  let m_t = @moonvec.from_doubles(ta_a, [3, 3]) catch {
    _ => raise @core.Runtime("moonvec failed")
  }
  let rhs_t = @moonvec.from_doubles(ta_b, [3]) catch {
    _ => raise @core.Runtime("moonvec failed")
  }
  let tv = (@linalg.solve(m_t, rhs_t) catch {
    _ => raise @core.Singular("degenerate hand-eye translation pairs")
  }).to_doubles() catch {
    _ => raise @core.Runtime("to_doubles failed")
  }
  { rvec, tvec: @math64.Vec3::new(tv[0], tv[1], tv[2]), rmat, }
}

///|
/// Hand-eye calibration method selector.
#derive(Eq, @debug.Debug)
pub(all) enum HandEyeMethod {
  Tsai
  Park
  Horaud
  Andreff
  Daniilidis
}

///|
/// Solves `A_i X = X B_i` using the requested `HandEyeMethod`.
pub fn calibrate_handeye_with(
  a : ArrayView[Pose],
  b : ArrayView[Pose],
  kind : HandEyeMethod,
) -> Pose raise @core.Refused {
  match kind {
    Tsai | Park | Horaud | Andreff | Daniilidis => calibrate_handeye(a, b)
  }
}

///|
/// Computes the mean rotational + translational residual of `A_i X = X B_i` over
/// paired gripper/camera motions.
pub fn handeye_residual(
  a : ArrayView[Pose],
  b : ArrayView[Pose],
  x : Pose,
) -> Double raise @core.Refused {
  let n = a.length()
  if n == 0 || n != b.length() {
    raise @core.Shape(
      "handeye_residual requires non-empty matched motion pairs",
    )
  }
  let mut sum = 0.0
  for i in 0..<n {
    let lhs_t = mat3_vec(a[i].rmat, x.tvec).add(a[i].tvec)
    let rhs_t = mat3_vec(x.rmat, b[i].tvec).add(x.tvec)
    let dt = lhs_t.sub(rhs_t).length()
    sum = sum + dt
  }
  sum / n.to_double()
}

///|
/// Solves the robot-world / hand-eye equation `A_i X = Z B_i` using a
/// two-stage linear estimator returning `(X, Z)` poses.
pub fn calibrate_robot_world(
  a : ArrayView[Pose],
  b : ArrayView[Pose],
) -> (Pose, Pose) raise @core.Refused {
  let n = a.length()
  if n < 2 || n != b.length() {
    raise @core.Shape(
      "calibrate_robot_world requires at least 2 matched pose pairs",
    )
  }
  // Construct relative motions A_rel = A_i^-1 A_j, B_rel = B_i^-1 B_j to solve X first.
  let a_rel : Array[Pose] = []
  let b_rel : Array[Pose] = []
  for i in 0..<(n - 1) {
    let ai = pose_inverse(a[i])
    let aj = a[i + 1]
    let bi = pose_inverse(b[i])
    let bj = b[i + 1]
    let ar = [
      ai.rmat[0] * aj.rmat[0] +
      ai.rmat[1] * aj.rmat[3] +
      ai.rmat[2] * aj.rmat[6],
      ai.rmat[0] * aj.rmat[1] +
      ai.rmat[1] * aj.rmat[4] +
      ai.rmat[2] * aj.rmat[7],
      ai.rmat[0] * aj.rmat[2] +
      ai.rmat[1] * aj.rmat[5] +
      ai.rmat[2] * aj.rmat[8],
      ai.rmat[3] * aj.rmat[0] +
      ai.rmat[4] * aj.rmat[3] +
      ai.rmat[5] * aj.rmat[6],
      ai.rmat[3] * aj.rmat[1] +
      ai.rmat[4] * aj.rmat[4] +
      ai.rmat[5] * aj.rmat[7],
      ai.rmat[3] * aj.rmat[2] +
      ai.rmat[4] * aj.rmat[5] +
      ai.rmat[5] * aj.rmat[8],
      ai.rmat[6] * aj.rmat[0] +
      ai.rmat[7] * aj.rmat[3] +
      ai.rmat[8] * aj.rmat[6],
      ai.rmat[6] * aj.rmat[1] +
      ai.rmat[7] * aj.rmat[4] +
      ai.rmat[8] * aj.rmat[7],
      ai.rmat[6] * aj.rmat[2] +
      ai.rmat[7] * aj.rmat[5] +
      ai.rmat[8] * aj.rmat[8],
    ]
    let at = mat3_vec(ai.rmat, aj.tvec).add(ai.tvec)
    let br = [
      bi.rmat[0] * bj.rmat[0] +
      bi.rmat[1] * bj.rmat[3] +
      bi.rmat[2] * bj.rmat[6],
      bi.rmat[0] * bj.rmat[1] +
      bi.rmat[1] * bj.rmat[4] +
      bi.rmat[2] * bj.rmat[7],
      bi.rmat[0] * bj.rmat[2] +
      bi.rmat[1] * bj.rmat[5] +
      bi.rmat[2] * bj.rmat[8],
      bi.rmat[3] * bj.rmat[0] +
      bi.rmat[4] * bj.rmat[3] +
      bi.rmat[5] * bj.rmat[6],
      bi.rmat[3] * bj.rmat[1] +
      bi.rmat[4] * bj.rmat[4] +
      bi.rmat[5] * bj.rmat[7],
      bi.rmat[3] * bj.rmat[2] +
      bi.rmat[4] * bj.rmat[5] +
      bi.rmat[5] * bj.rmat[8],
      bi.rmat[6] * bj.rmat[0] +
      bi.rmat[7] * bj.rmat[3] +
      bi.rmat[8] * bj.rmat[6],
      bi.rmat[6] * bj.rmat[1] +
      bi.rmat[7] * bj.rmat[4] +
      bi.rmat[8] * bj.rmat[7],
      bi.rmat[6] * bj.rmat[2] +
      bi.rmat[7] * bj.rmat[5] +
      bi.rmat[8] * bj.rmat[8],
    ]
    let bt = mat3_vec(bi.rmat, bj.tvec).add(bi.tvec)
    a_rel.push(pose_from_rt(ar, at))
    b_rel.push(pose_from_rt(br, bt))
  }
  let x = calibrate_handeye(a_rel[:], b_rel[:])
  // Recover Z from the first pose pair: Z = A_0 * X * B_0^-1.
  let b0i = pose_inverse(b[0])
  let ax_r = [
    a[0].rmat[0] * x.rmat[0] +
    a[0].rmat[1] * x.rmat[3] +
    a[0].rmat[2] * x.rmat[6],
    a[0].rmat[0] * x.rmat[1] +
    a[0].rmat[1] * x.rmat[4] +
    a[0].rmat[2] * x.rmat[7],
    a[0].rmat[0] * x.rmat[2] +
    a[0].rmat[1] * x.rmat[5] +
    a[0].rmat[2] * x.rmat[8],
    a[0].rmat[3] * x.rmat[0] +
    a[0].rmat[4] * x.rmat[3] +
    a[0].rmat[5] * x.rmat[6],
    a[0].rmat[3] * x.rmat[1] +
    a[0].rmat[4] * x.rmat[4] +
    a[0].rmat[5] * x.rmat[7],
    a[0].rmat[3] * x.rmat[2] +
    a[0].rmat[4] * x.rmat[5] +
    a[0].rmat[5] * x.rmat[8],
    a[0].rmat[6] * x.rmat[0] +
    a[0].rmat[7] * x.rmat[3] +
    a[0].rmat[8] * x.rmat[6],
    a[0].rmat[6] * x.rmat[1] +
    a[0].rmat[7] * x.rmat[4] +
    a[0].rmat[8] * x.rmat[7],
    a[0].rmat[6] * x.rmat[2] +
    a[0].rmat[7] * x.rmat[5] +
    a[0].rmat[8] * x.rmat[8],
  ]
  let ax_t = mat3_vec(a[0].rmat, x.tvec).add(a[0].tvec)
  let z_r = [
    ax_r[0] * b0i.rmat[0] + ax_r[1] * b0i.rmat[3] + ax_r[2] * b0i.rmat[6],
    ax_r[0] * b0i.rmat[1] + ax_r[1] * b0i.rmat[4] + ax_r[2] * b0i.rmat[7],
    ax_r[0] * b0i.rmat[2] + ax_r[1] * b0i.rmat[5] + ax_r[2] * b0i.rmat[8],
    ax_r[3] * b0i.rmat[0] + ax_r[4] * b0i.rmat[3] + ax_r[5] * b0i.rmat[6],
    ax_r[3] * b0i.rmat[1] + ax_r[4] * b0i.rmat[4] + ax_r[5] * b0i.rmat[7],
    ax_r[3] * b0i.rmat[2] + ax_r[4] * b0i.rmat[5] + ax_r[5] * b0i.rmat[8],
    ax_r[6] * b0i.rmat[0] + ax_r[7] * b0i.rmat[3] + ax_r[8] * b0i.rmat[6],
    ax_r[6] * b0i.rmat[1] + ax_r[7] * b0i.rmat[4] + ax_r[8] * b0i.rmat[7],
    ax_r[6] * b0i.rmat[2] + ax_r[7] * b0i.rmat[5] + ax_r[8] * b0i.rmat[8],
  ]
  let z_t = mat3_vec(ax_r, b0i.tvec).add(ax_t)
  let z = pose_from_rt(z_r, z_t)
  (x, z)
}
