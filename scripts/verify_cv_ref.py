"""Generate OpenCV 4.13.0 reference vectors for sci/mooncv differential tests."""
import json
import cv2
import numpy as np

# 1. 6x6 deterministic grayscale & RGB test images
gray = np.array([
    [10, 20, 30, 40, 50, 60],
    [15, 25, 35, 200, 210, 220],
    [20, 30, 40, 200, 220, 240],
    [25, 35, 45, 205, 215, 230],
    [30, 40, 50, 60, 70, 80],
    [35, 45, 55, 65, 75, 85],
], dtype=np.float64)

rgb = np.array([
    [[255, 0, 0], [0, 255, 0]],
    [[0, 0, 255], [128, 128, 128]],
], dtype=np.uint8)

rgb2gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).flatten().tolist()
hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float64).flatten().tolist()

# 2. Gaussian 3x3 (sigma=1.0)
g1d = cv2.getGaussianKernel(3, 1.0)
g2d = g1d @ g1d.T
gauss_out = cv2.filter2D(gray, -1, g2d, borderType=cv2.BORDER_REFLECT_101).flatten().tolist()

# 3. Sobel dx=1, dy=0
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101).flatten().tolist()

# 4. Resize 6x6 -> 4x4 bilinear
resized = cv2.resize(gray, (4, 4), interpolation=cv2.INTER_LINEAR).flatten().tolist()

# 5. Otsu threshold on uint8 gray
otsu_t, otsu_img = cv2.threshold(gray.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# 6. Homography with 6 correspondences + 1 outlier
src_pts = np.array([
    [0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [5.0, 5.0], [2.0, 8.0],
    [1.0, 1.0], # outlier
], dtype=np.float64)
dst_pts = np.array([
    [2.0, 3.0], [14.0, 3.5], [14.5, 15.0], [1.5, 14.0], [8.0, 9.0], [4.0, 12.2],
    [90.0, 95.0], # outlier
], dtype=np.float64)
H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)

# 7. UndistortPoints
cam = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
dist = np.array([-0.2, 0.05, 0.0, 0.0, 0.0], dtype=np.float64)
pts_dist = np.array([[[420.0, 340.0]], [[200.0, 150.0]]], dtype=np.float64)
pts_undist = cv2.undistortPoints(pts_dist, cam, dist, P=cam).reshape(-1, 2).tolist()

# 8. MatchTemplate NCC
templ = gray[1:4, 3:6].astype(np.float32)
ncc = cv2.matchTemplate(gray.astype(np.float32), templ, cv2.TM_CCORR_NORMED).flatten().tolist()

print(json.dumps({
    "rgb2gray": rgb2gray,
    "hsv": hsv,
    "gauss_out": gauss_out,
    "sobel_x": sobel_x,
    "resized": resized,
    "otsu_t": float(otsu_t),
    "homography": H.flatten().tolist(),
    "mask": mask.flatten().tolist(),
    "pts_undist": pts_undist,
    "ncc": ncc,
}, indent=2))
