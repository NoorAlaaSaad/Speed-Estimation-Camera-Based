import os
import numpy as np
import cv2

# ---------------- SETTINGS ---------------- #
FRAME = 49
PPM = 80          # pixels per meter 
MARGIN_PX = 40    # padding around the BEV
OUT_DIR = f"outputs_fn{FRAME}"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- 1) LOAD SAVED POINTS + IMAGES ---------------- #
pts_dev0 = np.load(f"{OUT_DIR}/Dev0_points.npy").astype(np.float32)  # shape (6,2)
pts_dev3 = np.load(f"{OUT_DIR}/Dev3_points.npy").astype(np.float32)  # shape (6,2)

img0 = cv2.imread(f"{OUT_DIR}/Dev0_Image_w1920_h1200_fn{FRAME}.jpg")
img3 = cv2.imread(f"{OUT_DIR}/Dev3_Image_w1920_h1200_fn{FRAME}.jpg")

if img0 is None:
    raise FileNotFoundError(f"Could not read Dev0_Image_w1920_h1200_fn{FRAME}.jpg")
if img3 is None:
    raise FileNotFoundError(f"Could not read Dev3_Image_w1920_h1200_fn{FRAME}.jpg")

if pts_dev0.shape != (6, 2) or pts_dev3.shape != (6, 2):
    raise ValueError("Points must be shape (6,2). Expected 6 points in order: TL TR ML MR BL BR.")

# ---------------- 2) BUILD BEV TARGET POINTS ---------------- #
# Marker grid is 2 columns x 3 rows, edges are 3 meters.
# Point order MUST match your saved clicks: TL, TR, ML, MR, BL, BR
world_m = np.array([
    [0.0, 0.0],  # TL
    [3.0, 0.0],  # TR
    [0.0, 3.0],  # ML
    [3.0, 3.0],  # MR
    [0.0, 6.0],  # BL
    [3.0, 6.0],  # BR
], dtype=np.float32)

world_px = world_m * float(PPM)
world_px[:, 0] += MARGIN_PX
world_px[:, 1] += MARGIN_PX


bev_w = int(3.0 * PPM + 2 * MARGIN_PX)
bev_h = int(6.0 * PPM + 2 * MARGIN_PX)
bev_size = (bev_w, bev_h)  # (width, height) for OpenCV

# ---------------- 3) COMPUTE HOMOGRAPHIES TO BEV ---------------- #
H0_to_bev, _ = cv2.findHomography(pts_dev0, world_px)
H3_to_bev, _ = cv2.findHomography(pts_dev3, world_px)

if H0_to_bev is None or H3_to_bev is None:
    raise RuntimeError("Homography computation failed. Check point order / correctness.")

np.save(os.path.join(OUT_DIR, "H0_to_bev.npy"), H0_to_bev)
np.save(os.path.join(OUT_DIR, "H3_to_bev.npy"), H3_to_bev)

# ---------------- 4) (OPTIONAL) REPROJECTION ERROR SANITY CHECK ---------------- #
def mean_reproj_error(H, src_pts, dst_pts):
    proj = cv2.perspectiveTransform(src_pts.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(proj - dst_pts, axis=1)
    return float(err.mean()), err

m0, e0 = mean_reproj_error(H0_to_bev, pts_dev0, world_px)
m3, e3 = mean_reproj_error(H3_to_bev, pts_dev3, world_px)
print("DEV0 reprojection error per point (px):", np.round(e0, 2), "mean =", round(m0, 2))
print("DEV3 reprojection error per point (px):", np.round(e3, 2), "mean =", round(m3, 2))

# ---------------- 5) WARP IMAGES TO BEV ---------------- #
bev0 = cv2.warpPerspective(img0, H0_to_bev, bev_size)
bev3 = cv2.warpPerspective(img3, H3_to_bev, bev_size)

out_bev0 = os.path.join(OUT_DIR, f"bev_dev0_fn{FRAME}.jpg")
out_bev3 = os.path.join(OUT_DIR, f"bev_dev3_fn{FRAME}.jpg")
cv2.imwrite(out_bev0, bev0)
cv2.imwrite(out_bev3, bev3)
print("Saved:", out_bev0)
print("Saved:", out_bev3)

# ---------------- 6) PREVIEW ---------------- #
cv2.imshow(f"BEV DEV0 fn{FRAME}", bev0)
cv2.imshow(f"BEV DEV3 fn{FRAME}", bev3)
print("Press any key to close.")
cv2.waitKey(0)
cv2.destroyAllWindows()
