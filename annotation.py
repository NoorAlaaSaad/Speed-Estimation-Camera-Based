import cv2
import numpy as np
import os

# Configuration
CAMERA_NAME = "Dev3" # Change to "Dev3" for the second camera
FRAME = 49
IMAGE_PATH = f'outputs_fn{FRAME}/{CAMERA_NAME}_Image_w1920_h1200_fn{FRAME}.jpg'
SAVE_PATH = f'outputs_fn{FRAME}/{CAMERA_NAME}_points.npy'

points = []

def click_event(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"{CAMERA_NAME} Point {len(points)}: {x}, {y}")
        cv2.circle(img, (x, y), 5, (0, 255, 0), -1)
        cv2.putText(img, str(len(points)), (x+10, y+10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.imshow("Annotate", img)
        
        # Automatically close after 6 points are collected
        if len(points) == 6:
            print(f"Collected 6 points. Saving to {SAVE_PATH}...")
            np.save(SAVE_PATH, np.array(points))
            print("Done! Press any key to exit.")

if os.path.exists(IMAGE_PATH):
    img = cv2.imread(IMAGE_PATH)
    cv2.imshow("Annotate", img)
    cv2.setMouseCallback("Annotate", click_event)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print(f"Error: {IMAGE_PATH} not found.")