///|
pub using @core {
  cvt_color,
  type ColorSpace,
  type Depth,
  type Mat,
  type Refused,
  trait CustomFilter,
}

///|
pub using @imgproc {
  approx_poly_dp,
  bilateral_filter,
  bounding_rect,
  box_blur,
  canny,
  convolve2d_tile,
  find_contours,
  gaussian_blur,
  gaussian_kernel,
  hough_circles,
  hough_lines,
  laplacian,
  match_template,
  median_blur,
  min_area_rect,
  morphology_ex,
  order_quad_points,
  rectify_document,
  remap,
  resize,
  scharr,
  sobel,
  threshold,
  warp_affine,
  warp_perspective,
  type Interp,
  type MatchMethod,
  type MorphOp,
  type Point2f,
  type Point2i,
  type Rect,
  type ThreshKind,
}

///|
pub using @features {
  bf_match_hamming,
  bf_match_l2,
  fast_detect,
  flann_match,
  harris_corners,
  orb_detect_and_compute,
  shi_tomasi_corners,
  sift_detect_and_compute,
  type DMatch,
  type KeyPoint,
}

///|
pub using @calib3d {
  find_fundamental_mat,
  find_homography,
  reprojection_error,
  solve_pnp,
  stereo_disparity_bm,
  undistort,
  undistort_points,
  type CameraIntrinsics,
  type Pose,
}

///|
pub using @vision {
  calc_optical_flow_lk,
  haar_like_response,
  integral_image,
  line_follow_offset,
  type KalmanTracker2D,
  type VisionModel,
}
