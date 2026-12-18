<p>
  <img src="docs/assets/logo.svg" width="72" alt="mooncv focus frame and camera mark">
</p>

# mooncv

[Home](https://moonbitstack.github.io/mooncv/) ·
[Guide](https://moonbitstack.github.io/mooncv/guide.html) ·
[Lab](https://moonbitstack.github.io/mooncv/lab.html) ·
[API](https://moonbitstack.github.io/mooncv/api.html) ·
[mooncakes](https://mooncakes.io/docs/moonbitstack/mooncv)

---

Pure MoonBit computer vision library aligned with OpenCV (`Mat` backed by `moonvec.NDArray`, `moontile` 2D convolution filters, `features`, `calib3d`, and `moononnx`/`moonggml` vision inference).

## Packages

| Package | Responsibility |
| :---: | :--- |
| `core` | `Mat` (`[h, w, c]`, zero-copy `roi`), `moonimage`/`moonrgba` bridges, `cvt_color`, `CustomFilter` |
| `imgproc` | `convolve2d_tile` (`moontile`), Gaussian/Box/Median/Bilateral, Sobel/Scharr/Laplacian/Canny, Morphology, Threshold/Otsu, Resize/Warp/Remap, Contours/Hough/Document Rectification, `match_template` |
| `features` | Harris/Shi-Tomasi/FAST corners, ORB (256-bit rBRIEF), SIFT (128-D), BF Hamming/L2 & FLANN (`moonvec/index`) |
| `calib3d` | Normalized DLT + RANSAC `find_homography`, 8-point `find_fundamental_mat`, `solve_pnp`, `undistort_points`/`undistort`, stereo BM |
| `vision` | Lucas-Kanade optical flow, `KalmanTracker2D`, line following, Haar integral features, `VisionModel` (`moononnx` -> `moonggml`) |
| `laws` | Formally proved pixel bounds and coordinate clamping verified with `moon prove` |

## Quick Start

```mbt
test "readme quick start" {
  let img = @mooncv.Mat::zeros(12, 12, channels=1)
  for y = 3; y <= 8; y = y + 1 {
    for x = 3; x <= 8; x = x + 1 {
      img.set(y, x, 220.0)
    }
  }
  let blurred = @mooncv.gaussian_blur(img, ksize=3, sigma=1.0)
  let edges = @mooncv.canny(blurred, 50.0, 150.0)
  assert_eq(edges.rows, 12)
  assert_eq(edges.cols, 12)
}
```

## Consistency

| Operator | Reference | Max Error |
| :---: | :---: | :---: |
| `cvt_color` (RGB->Gray / HSV) | `OpenCV 4.13.0` | `< 1e-9` |
| `gaussian_blur` (via `moontile`) & `sobel` | `OpenCV 4.13.0` | `< 1e-9` |
| `resize` (Bilinear) & `threshold` (Otsu) | `OpenCV 4.13.0` | `< 1e-9` |
| `find_homography` (DLT + RANSAC) | `OpenCV 4.13.0` | `< 2e-2` |
| `undistort_points` | `OpenCV 4.13.0` | `< 1e-6` |
| `match_template` (NCC) | `OpenCV 4.13.0` | `< 1e-5` |

## Conformance

- Convolution, morphological ops, Canny/Sobel, contour/homography, and optical flow laws proved in `src/laws` (`moon prove src/laws`) and cross-checked against OpenCV (`scripts/verify_cv_ref.py`).

## Licence

Apache-2.0. See [LICENSE](LICENSE).
