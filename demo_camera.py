import cv2
import matplotlib.pyplot as plt
import copy
import torch

from src import model
from src import util
from src.body import Body

# Load body model
body_estimation = Body('model/body_pose_model.pth')

# Show which device is used
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Torch device: {torch.device(device)}")

# Try using webcam index 0 (change to 1 if color doesn't work)
cap = cv2.VideoCapture(1)  # You can try cap = cv2.VideoCapture(1) if feed is black & white

# Set resolution
cap.set(3, 640)  # Width
cap.set(4, 480)  # Height

# Check if camera opened successfully
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

while True:
    ret, oriImg = cap.read()
    if not ret:
        print("Failed to grab frame from webcam.")
        break

    # -------- Make sure feed is in color (usually already BGR) ----------
    # Don't add cvtColor unless needed

    # Body pose estimation
    candidate, subset = body_estimation(oriImg)
    canvas = copy.deepcopy(oriImg)
    canvas = util.draw_bodypose(canvas, candidate, subset)

    # Display output
    cv2.imshow('OpenPose - Body Pose Only', canvas)

    # Quit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
