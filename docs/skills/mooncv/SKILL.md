---
name: mooncv
description: Pure MoonBit computer vision library (Mat, moontile imgproc, ORB/SIFT features, calib3d homography/PnP/undistort, optical flow and ONNX vision).
---

# mooncv

Use `moonbitstack/mooncv` for image processing, feature detection/matching, geometric vision, and ONNX vision inference.

```mbt
test "skill canny and resize" {
  let mat = @mooncv.Mat::zeros(8, 8, channels=1)
  for y = 2; y <= 5; y = y + 1 {
    for x = 2; x <= 5; x = x + 1 {
      mat.set(y, x, 200.0)
    }
  }
  let blurred = @mooncv.gaussian_blur(mat, ksize=3, sigma=1.0)
  let small = @mooncv.resize(blurred, 4, 4)
  assert_eq(small.rows, 4)
  assert_eq(small.cols, 4)
}
```
