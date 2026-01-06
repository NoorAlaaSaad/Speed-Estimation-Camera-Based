import numpy as np
import cv2
import os

# 1. Setup paths and load the pre-calculated Homography [cite: 33]
input_folder = 'pictures'
output_dir = 'outputs_fn49_149'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Load the H_stitch matrix you saved in the previous step
try:
    H_stitch = np.load('outputs_fn49/H_stitch.npy')
except FileNotFoundError:
    print("Error: H_stitch.npy not found. Please run the calibration script first.")
    exit()

# 2. Define frame range (100 consecutive frames) 
start_fn = 49
end_fn = 149  # This covers roughly 100 frames

# 3. Initialize Video Writer 
# We'll determine the size from the first processed frame
video_writer = None
fps = 4  # The assignment specifies images are taken at 4 FPS 

print(f"Starting video generation for frames {start_fn} to {end_fn}...")

for fn in range(start_fn, end_fn + 1):
    # Construct filenames
    file0 = f"{input_folder}/Dev0_Image_w1920_h1200_fn{fn}.jpg"
    file3 = f"{input_folder}/Dev3_Image_w1920_h1200_fn{fn}.jpg"
    
    img0 = cv2.imread(file0)
    img3 = cv2.imread(file3)
    
    if img0 is None or img3 is None:
        print(f"Warning: Missing frames at index {fn}. Skipping...")
        continue

    h, w = img3.shape[:2]
    canvas_width = 2 * w 

    # 4. Perform Stitching [cite: 33]
    # Warp Dev0 to match Dev3 perspective
    panorama = cv2.warpPerspective(img0, H_stitch, (canvas_width, h))
    
    # Overlay Dev3 as the anchor [cite: 33]
    panorama[0:h, 0:w] = img3

    # 5. Initialize VideoWriter on the first successful frame
    if video_writer is None:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_path = f"{output_dir}/panorama.mp4"
        video_writer = cv2.VideoWriter(video_path, fourcc, fps, (canvas_width, h))

    # Write the stitched frame to the video [cite: 40, 42]
    video_writer.write(panorama)
    
    # Optional: Display progress
    cv2.imshow("Processing Panorama", cv2.resize(panorama, (1280, 400)))
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 6. Cleanup
if video_writer:
    video_writer.release()
cv2.destroyAllWindows()
print(f"Video saved successfully to {output_dir}/panorama.mp4")