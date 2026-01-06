import numpy as np
import cv2
import os

# Create output directory if it doesn't exist
output_dir = 'outputs_fn49'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 1. Load the saved points 
# These manual annotations are used to find the homography 
pts_dev0 = np.load(f'{output_dir}/Dev0_points.npy').astype(np.float32)
pts_dev3 = np.load(f'{output_dir}/Dev3_points.npy').astype(np.float32)

# Calculate Homography matrix to stitch Dev0 and Dev3 [cite: 33]
H_stitch, status = cv2.findHomography(pts_dev0, pts_dev3)  # aggressive Homography

# --- SAVE THE HOMOGRAPHY MATRIX ---
# Saving as .npy for easy loading in future scripts
np.save(f'{output_dir}/H_stitch.npy', H_stitch)
print(f"Stitching Homography saved to {output_dir}/H_stitch.npy")
# -----------------------------------

# --- REPROJECTION ERROR CALCULATION ---
# Reshape points for perspectiveTransform: (N, 1, 2)
pts_dev0_reshaped = pts_dev0.reshape(-1, 1, 2)
# Project points from Dev0 to Dev3 space using the calculated H
projected_pts = cv2.perspectiveTransform(pts_dev0_reshaped, H_stitch)
# Reshape back to (N, 2)
projected_pts = projected_pts.reshape(-1, 2)

# Calculate Euclidean distance between projected points and actual Dev3 points
errors = np.sqrt(np.sum((pts_dev3 - projected_pts)**2, axis=1))
mean_error = np.mean(errors)

print(f"Reprojection Errors for each point (pixels): {errors}")
print(f"Mean Reprojection Error: {mean_error:.4f} pixels")
# ---------------------------------------

# 2. Load the images [cite: 8, 9]
img0 = cv2.imread('pictures/Dev0_Image_w1920_h1200_fn49.jpg') # frame 88
img3 = cv2.imread('pictures/Dev3_Image_w1920_h1200_fn49.jpg')

if img0 is None or img3 is None:
    print("Error: Images not found. Ensure 'pictures' folder is correct.")
    exit()

h, w = img3.shape[:2]

# 3. Create Panorama [cite: 33, 40]
# Use a wide canvas to accommodate the warped image
canvas_width = 2 * w 
panorama = cv2.warpPerspective(img0, H_stitch, (canvas_width, h))

# 4. Overlay Dev3 
# In this homography, Dev3 serves as the anchor/base coordinate system
panorama[0:h, 0:w] = img3

# 5. Display and Save Results [cite: 40, 42]
cv2.imshow("Panorama", cv2.resize(panorama, (1920, 1080)))
cv2.imwrite(f"{output_dir}/panorama.jpg", panorama)

print("Panorama created and saved. Press any key to exit.")
cv2.waitKey(0)
cv2.destroyAllWindows()



#####################################################################################################

# 1. Load the images
img0 = cv2.imread('pictures/Dev0_Image_w1920_h1200_fn49.jpg') # frame 88
img3 = cv2.imread('pictures/Dev3_Image_w1920_h1200_fn49.jpg')

def stitch_images(img0: np.ndarray, img3: np.ndarray) -> np.ndarray:
    """
    Stitch two images together using feature‑based homography.

    Parameters
    ----------
    img0 : ndarray
        The reference image (Dev0).
    img3 : ndarray
        The image to be warped into the reference frame (Dev3).

    Returns
    -------
    panorama : ndarray
        A simple panorama containing the warped Dev3 image and the original
        Dev0 image.
    """
    # Convert to grayscale for feature detection
    gray0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
    gray3 = cv2.cvtColor(img3, cv2.COLOR_BGR2GRAY)

    # Detect and compute ORB features and descriptors
    orb = cv2.ORB_create(nfeatures=3000)
    kp0, des0 = orb.detectAndCompute(gray0, None)
    kp3, des3 = orb.detectAndCompute(gray3, None)

    # Match features using the Hamming distance
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = matcher.knnMatch(des3, des0, k=2)

    # Lowe's ratio test to filter matches
    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    # Require a minimum number of good matches
    if len(good_matches) < 8:
        raise RuntimeError("Not enough matches were found to compute a homography.")

    # Extract matched keypoint coordinates
    src_pts = np.float32([kp3[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp0[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # Compute the homography matrix with RANSAC to handle outliers
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None:
        raise RuntimeError("Homography computation failed.")

    # Warp the second image to the coordinate space of the first
    h0, w0 = img0.shape[:2]
    h3, w3 = img3.shape[:2]

    # Determine the transformed corners of img3
    corners_img3 = np.float32([[0, 0], [w3, 0], [w3, h3], [0, h3]]).reshape(-1, 1, 2)
    warped_corners = cv2.perspectiveTransform(corners_img3, H)

    # Concatenate corners of img0 to compute the full panorama bounds
    corners_img0 = np.float32([[0, 0], [w0, 0], [w0, h0], [0, h0]]).reshape(-1, 1, 2)
    all_corners = np.concatenate((warped_corners, corners_img0), axis=0)

    [xmin, ymin] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [xmax, ymax] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    # Translation matrix to shift the warped image into a positive coordinate system
    translation = np.array([[1, 0, -xmin],
                            [0, 1, -ymin],
                            [0, 0, 1]])

    # Warp the second image into the panorama canvas
    panorama_size = (xmax - xmin, ymax - ymin)
    warped_img3 = cv2.warpPerspective(img3, translation @ H, panorama_size)

    # Place the reference image onto the canvas
    panorama = warped_img3.copy()
    # Overlay img0 at the appropriate location
    panorama[-ymin:h0 - ymin, -xmin:w0 - xmin] = img0
    return panorama


panorama = stitch_images(img0, img3)
cv2.imwrite("outputs_fn49/panorama_new_homography.jpg", panorama)
cv2.imshow("panorama", cv2.resize(panorama, (1920, 1080)))
cv2.waitKey(0)
cv2.destroyAllWindows()