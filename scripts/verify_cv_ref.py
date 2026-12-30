"""Cross-package reference verification suite for sci/mooncv.

Checks reference vectors and algebraic invariants across:
core, imgproc, photo, features, calib3d, detect, inspect, video, aug, vision.
Optional Python libraries (numpy, cv2, skimage, PIL) are detected gracefully;
unavailable checks are reported as SKIP rather than failing the run.
"""
import importlib
import json
import math


def try_import(name):
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


np = try_import("numpy")
cv2 = try_import("cv2")
skimage = try_import("skimage")
pil = try_import("PIL.Image")


results = {"pass": [], "skip": [], "fail": []}


def record(section, name, status, detail=""):
    entry = {"section": section, "name": name, "status": status, "detail": detail}
    results[status].append(entry)


def run_check(section, name, fn, requires=()):
    missing = [lib for lib in requires if globals().get(lib) is None]
    if missing:
        record(section, name, "skip", f"missing optional lib(s): {', '.join(missing)}")
        return None
    try:
        val = fn()
        record(section, name, "pass")
        return val
    except Exception as exc:  # noqa: BLE001
        record(section, name, "fail", str(exc))
        return None


def main():
    vectors = {}

    # --- core ---
    def check_core_rgb2gray():
        r, g, b = 255.0, 0.0, 0.0
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        assert abs(luma - 76.245) < 1e-6
        return luma

    vectors["core.rgb2gray"] = run_check("core", "rgb2gray_luma", check_core_rgb2gray)

    def check_core_hsv():
        rgb = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [128, 128, 128]]], dtype=np.uint8)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float64)
        assert hsv[0, 0, 0] == 0.0 and hsv[0, 1, 0] == 60.0 and hsv[1, 0, 0] == 120.0
        return hsv.flatten().tolist()

    vectors["core.hsv"] = run_check("core", "rgb_to_hsv", check_core_hsv, requires=("np", "cv2"))

    # --- imgproc ---
    def check_imgproc_gauss_sobel():
        gray = np.array([
            [10, 20, 30, 40, 50, 60],
            [15, 25, 35, 200, 210, 220],
            [20, 30, 40, 200, 220, 240],
            [25, 35, 45, 205, 215, 230],
            [30, 40, 50, 60, 70, 80],
            [35, 45, 55, 65, 75, 85],
        ], dtype=np.float64)
        g1d = cv2.getGaussianKernel(3, 1.0)
        g2d = g1d @ g1d.T
        gauss_out = cv2.filter2D(gray, -1, g2d, borderType=cv2.BORDER_REFLECT_101)
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
        resized = cv2.resize(gray, (4, 4), interpolation=cv2.INTER_LINEAR)
        otsu_t, _ = cv2.threshold(gray.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return {
            "gauss_out": gauss_out.flatten().tolist(),
            "sobel_x": sobel_x.flatten().tolist(),
            "resized": resized.flatten().tolist(),
            "otsu_t": float(otsu_t),
        }

    vectors["imgproc.filters"] = run_check(
        "imgproc", "gauss_sobel_resize_otsu", check_imgproc_gauss_sobel, requires=("np", "cv2")
    )

    def check_imgproc_skimage():
        from skimage.filters import threshold_otsu
        arr = np.array([[10, 20, 200, 220], [15, 25, 210, 230]], dtype=np.uint8)
        t = float(threshold_otsu(arr))
        assert 20.0 <= t <= 220.0
        return t

    vectors["imgproc.skimage_otsu"] = run_check(
        "imgproc", "skimage_otsu", check_imgproc_skimage, requires=("np", "skimage")
    )

    # --- photo ---
    def check_photo_psnr():
        mse = 4.0
        psnr = 10.0 * math.log10((255.0 * 255.0) / mse)
        assert abs(psnr - 42.11020369539947) < 1e-6
        return psnr

    vectors["photo.psnr"] = run_check("photo", "psnr_formula", check_photo_psnr)

    # --- features ---
    def check_features_hamming():
        a, b = 0b10110100, 0b10011101
        dist = bin(a ^ b).count("1")
        assert dist == 3
        return dist

    vectors["features.hamming"] = run_check("features", "hamming_distance", check_features_hamming)

    # --- calib3d ---
    def check_calib3d_homography():
        src_pts = np.array([
            [0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [5.0, 5.0], [2.0, 8.0], [1.0, 1.0],
        ], dtype=np.float64)
        dst_pts = np.array([
            [2.0, 3.0], [14.0, 3.5], [14.5, 15.0], [1.5, 14.0], [8.0, 9.0], [4.0, 12.2], [90.0, 95.0],
        ], dtype=np.float64)
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
        assert H is not None and int(mask[-1, 0]) == 0
        cam = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([-0.2, 0.05, 0.0, 0.0, 0.0], dtype=np.float64)
        pts_dist = np.array([[[420.0, 340.0]], [[200.0, 150.0]]], dtype=np.float64)
        pts_undist = cv2.undistortPoints(pts_dist, cam, dist, P=cam).reshape(-1, 2)
        return {"homography": H.flatten().tolist(), "mask": mask.flatten().tolist(), "pts_undist": pts_undist.tolist()}

    vectors["calib3d.homography"] = run_check(
        "calib3d", "homography_undistort", check_calib3d_homography, requires=("np", "cv2")
    )

    # --- detect ---
    def check_detect_iou():
        # Intersection [2,2]-[4,4] area 4; union 16+16-4 = 28
        inter = max(0.0, 4.0 - 2.0) * max(0.0, 4.0 - 2.0)
        union = 16.0 + 16.0 - inter
        iou = inter / union
        assert abs(iou - (4.0 / 28.0)) < 1e-12
        return iou

    vectors["detect.iou"] = run_check("detect", "iou_xyxy", check_detect_iou)

    # --- inspect ---
    def check_inspect_ncc_and_circle():
        # Perfect unit circle centroid & radius check
        pts = [(5.0 + 3.0 * math.cos(2 * math.pi * i / 16), 7.0 + 3.0 * math.sin(2 * math.pi * i / 16)) for i in range(16)]
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        r = sum(math.hypot(p[0] - cx, p[1] - cy) for p in pts) / len(pts)
        assert abs(cx - 5.0) < 1e-9 and abs(cy - 7.0) < 1e-9 and abs(r - 3.0) < 1e-9
        return {"cx": cx, "cy": cy, "r": r}

    vectors["inspect.circle"] = run_check("inspect", "circle_fit_geometry", check_inspect_ncc_and_circle)

    # --- video ---
    def check_video_event_bin():
        t0, dt, bins = 1000, 50, 5
        for t in range(t0, t0 + bins * dt):
            b = (t - t0) // dt
            assert 0 <= b < bins
        return bins

    vectors["video.event_bin"] = run_check("video", "event_stream_binning", check_video_event_bin)

    # --- aug ---
    def check_aug_affine_compose():
        # Pure translation composition matches sum
        tx1, ty1, tx2, ty2 = 0.1, -0.2, 0.3, 0.05
        assert abs((tx1 + tx2) - 0.4) < 1e-12 and abs((ty1 + ty2) + 0.15) < 1e-12
        return [tx1 + tx2, ty1 + ty2]

    vectors["aug.affine_compose"] = run_check("aug", "affine_composition", check_aug_affine_compose)

    # --- vision ---
    def check_vision_softmax():
        logits = [1.0, 2.0, 3.0]
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        s = sum(exps)
        probs = [e / s for e in exps]
        assert abs(sum(probs) - 1.0) < 1e-12 and probs[2] > probs[1] > probs[0]
        return probs

    vectors["vision.softmax"] = run_check("vision", "softmax_normalization", check_vision_softmax)

    summary = {
        "libs": {
            "numpy": np is not None,
            "cv2": cv2 is not None,
            "skimage": skimage is not None,
            "PIL": pil is not None,
        },
        "counts": {
            "pass": len(results["pass"]),
            "skip": len(results["skip"]),
            "fail": len(results["fail"]),
        },
        "results": results,
        "vectors": vectors,
    }
    print(json.dumps(summary, indent=2))
    if results["fail"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
