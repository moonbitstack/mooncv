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

Pure MoonBit computer vision library covering 9-depth `Mat` containers, tiled `moontile` image processing, computational photography and matting, local features and ASIFT, 6 polymorphic camera models, 3D reconstruction, multi-band stitching, barcode/QR/OCR detection, subpixel industrial inspection, video tracking and L1 stabilization, deterministic augmentation, and ONNX vision inference across all four targets (`wasm`, `wasm-gc`, `js`, `native`).

## Packages

| Package | Responsibility |
| :---: | :--- |
| `core` | 9-depth `Mat`, 6-mode `BorderKind`/`copy_border`, `split`/`merge`/`flip`/`transpose`, `Lut3d`, `Oklab`/`LinearRgb` `cvt_color`, `apply_colormap`, raw YUV/Bayer, `Annotator`, `VisionGraph`, `DebugTap`, config presets |
| `imgproc` | `moontile` filters, ridge/smooth/integral/hist/morph/thresh/edge/warp/freq/subdiv/contour, `grab_cut` (`moongraph/flow`), `random_walker` (`moonvec/sparse`), `slic_labels` |
| `photo` | Inpaint, NLMeans/TV/RL denoise, AlignMTB/HDR/tonemap, white balance/decolor/oil paint, `ColorCardModel`, closed-form & info-flow matting (`moonvec/sparse`), PSNR/SSIM/focus |
| `features` | Harris/Shi-Tomasi/FAST/`corner_sub_pix`, `asift_orb`, ORB, SIFT/`root_sift`/`hog_descriptor`, line LSD/LBD, perceptual hashes, BF/FLANN/`match_gms` |
| `calib3d` | 6 `CameraModel` impls (`Pinhole`/`Fisheye`/`Omni`/`Telecentric`/`Scheimpflug`/`LineScan`), `rodrigues`, `triangulate_dlt`, `calibrate_handeye`, `find_saddle_corners`, `stereo_sgbm`/`wls_filter_disparity`/`filter_speckles`, `USAC`/`ECC` |
| `recon` | `PointCloud`, ICP, `TsdfVolume`/`clean_depth`, `LinemodTemplate`, sparse BA `bundle_adjust_points`, `LaserProfiler`, `deflectometry_slopes`, phase unwrap, photometric stereo |
| `stitch` | `StitchMode` (`Panorama`/`Scans`), `wave_correct`, 10 `WarperKind` projections, Voronoi/DP/graph-cut seams (`moongraph/flow`), gain/block compensation, `multi_band_blend_x`, `Timelapser` |
| `detect` | `nms_xyxy`/`merge_nmm`, COCO/YOLO, Haar `Cascade`, `GF(256)` Reed-Solomon, `grade_code`/barcodes/markers, `ear_score`/`iris_gaze`/`detect_horizon`/`subject_cutout`, `xy_cut_markdown`/`ocv_verify` |
| `inspect` | RLE `Region` boolean lattice, `edges_sub_pix`, Steger `lines_gauss`, `Fixture2d`, caliper pairs, `NccModel`/`ShapeModel`, `VariationModel` |
| `video` | `.flo` codec, `flow_lk`/`flow_block`, `BgModel`, `ByteTracker`, `KalmanTracker2D`, `mean_shift`, `smooth_trajectory`, `l1_stab_smooth` |
| `aug` | `Sample`/`Replay`, `flip_h`/`flip_v`/`crop_sample`, `mosaic4`/`mixup`/`cutmix`, `planckian_shift`, `synth_seg`, `flip_3d_z`, `rand_aug`/`trivial_aug`/`auto_aug`/`aug_mix` |
| `vision` | `letterbox`/`unletterbox_box`, `VisionModel`, `ClassifyModel`, `EmbedModel`, `softmax`/`top1_class`/`l2_normalize`, `blend_tiles` |
| `laws` | Formally proved bounds, all border mappings, nested ROI safety, tilted integral, `letterbox` monotonicity, `NMS` idempotency, and `Region` De Morgan duality (`moon prove src/laws`) |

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

- Bounds, border mappings, ROI offsets, integral identities, and region lattice laws are proved in `src/laws` (`moon prove src/laws`) and cross-checked against OpenCV (`scripts/verify_cv_ref.py`).

## Licence

Apache-2.0. See [LICENSE](LICENSE).
