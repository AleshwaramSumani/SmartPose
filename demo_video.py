import cv2
import os
import argparse
import numpy as np

# --- OpenPose-related imports ---
from src.body import Body
from src.util import draw_bodypose

def process_video_final(video_path: str, output_path: str, display_height: int = 720):
    """
    This function processes a video file to detect and draw body poses.
    - It is optimized for CPU execution.
    - It provides a live, resizable preview window.
    - It can be stopped at any time by pressing 'q', saving a valid video of the progress.

    Args:
        video_path (str): The path to the input video file.
        output_path (str): The path where the processed video will be saved.
        display_height (int): The desired height in pixels for the preview window.
    """
    # 1. --- SETUP ---
    print("Loading the body pose estimation model...")
    body_estimation = Body('model/body_pose_model.pth')
    print("Model loaded successfully.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file at '{video_path}'")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # --- NEW: Calculate the dimensions for the small display window ---
    # We maintain the aspect ratio of the video.
    display_width = int((display_height / frame_height) * frame_width)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    # The writer still uses the ORIGINAL full resolution (frame_width, frame_height).
    writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    print(f"Original video resolution: {frame_width}x{frame_height}")
    print(f"Live preview window size: {display_width}x{display_height}")
    print(f"Output video will be saved to: {output_path}")
    print("--- Starting video processing ---")
    print("Press 'q' in the preview window to stop early.")

    try:
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("\nEnd of video reached.")
                break

            frame_count += 1
            print(f"Processing frame: {frame_count}", end='\r')

            # 2. --- PROCESS & DRAW ---
            candidate, subset = body_estimation(frame)
            # The canvas is at FULL resolution.
            canvas = draw_bodypose(frame, candidate, subset)

            # 3. --- RESIZE FOR DISPLAY ---
            # --- NEW: Create a smaller copy of the canvas just for the preview ---
            # We use INTER_AREA interpolation for shrinking, as it's generally the best.
            display_frame = cv2.resize(canvas, (display_width, display_height), interpolation=cv2.INTER_AREA)

            # 4. --- DISPLAY & SAVE ---
            # --- MODIFIED: Show the smaller 'display_frame' instead of the full 'canvas' ---
            cv2.imshow('Live Pose Estimation (Small Preview)', display_frame)

            # --- IMPORTANT: Write the original full-resolution 'canvas' to the file ---
            writer.write(canvas)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n'q' key pressed. Stopping processing.")
                break

    finally:
        # 5. --- CLEANUP ---
        print("\nReleasing resources and finalizing video...")
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        print(f"Processing finished. Video saved successfully to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A robust, CPU-optimized script for video pose estimation with a resizable live preview.")
    parser.add_argument('video_file', type=str, help='Path to the input video file (e.g., "my_video.mp4").')
    parser.add_argument('--output', type=str, default='output_posed_video.mp4', help='Path for the output video file.')
    # --- NEW: Add an argument to control the preview window size ---
    parser.add_argument('--preview-height', type=int, default=720, help='Set the height of the preview window (e.g., 540).')
    args = parser.parse_args()

    if not os.path.exists(args.video_file):
        print(f"Error: The file '{args.video_file}' was not found.")
    else:
        process_video_final(args.video_file, args.output, args.preview_height)