"""Generate a test video and ground truth for demonstration."""
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

# Create a simple test video (person doing a squat-like motion)
output_video = Path("data/mmfit/videos/test_squat.mp4")
output_csv = Path("data/mmfit/labels/test_squat.csv")

# Video parameters
fps = 30
duration = 2  # seconds
num_frames = fps * duration
width, height = 640, 480

# Create video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))

# COCO keypoints
joints = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

# Generate synthetic ground truth and video frames
gt_data = []

for frame_idx in range(num_frames):
    # Create blank frame
    frame = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # Simple stick figure with squat motion (up and down)
    t = frame_idx / num_frames
    squat_offset = int(50 * np.sin(2 * np.pi * t))  # Vertical motion
    
    # Define normalized keypoint positions (simulating a person)
    base_y = 0.3
    keypoints_normalized = {
        "nose": (0.5, base_y + squat_offset/height),
        "left_eye": (0.48, base_y - 0.02 + squat_offset/height),
        "right_eye": (0.52, base_y - 0.02 + squat_offset/height),
        "left_ear": (0.47, base_y + squat_offset/height),
        "right_ear": (0.53, base_y + squat_offset/height),
        "left_shoulder": (0.45, base_y + 0.08 + squat_offset/height),
        "right_shoulder": (0.55, base_y + 0.08 + squat_offset/height),
        "left_elbow": (0.42, base_y + 0.18 + squat_offset/height),
        "right_elbow": (0.58, base_y + 0.18 + squat_offset/height),
        "left_wrist": (0.40, base_y + 0.28 + squat_offset/height),
        "right_wrist": (0.60, base_y + 0.28 + squat_offset/height),
        "left_hip": (0.47, base_y + 0.25 + squat_offset/height),
        "right_hip": (0.53, base_y + 0.25 + squat_offset/height),
        "left_knee": (0.46, base_y + 0.40 + squat_offset/height + 0.05 * np.sin(4*np.pi*t)),
        "right_knee": (0.54, base_y + 0.40 + squat_offset/height + 0.05 * np.sin(4*np.pi*t)),
        "left_ankle": (0.45, base_y + 0.55 + squat_offset/height + 0.08 * np.sin(4*np.pi*t)),
        "right_ankle": (0.55, base_y + 0.55 + squat_offset/height + 0.08 * np.sin(4*np.pi*t)),
    }
    
    # Draw stick figure on frame
    for joint_name, (x_norm, y_norm) in keypoints_normalized.items():
        x = int(x_norm * width)
        y = int(y_norm * height)
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
    
    # Draw skeleton connections
    connections = [
        ("nose", "left_eye"), ("nose", "right_eye"),
        ("left_eye", "left_ear"), ("right_eye", "right_ear"),
        ("left_shoulder", "right_shoulder"),
        ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
        ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
        ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
        ("left_hip", "right_hip"),
        ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
        ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ]
    
    for joint1, joint2 in connections:
        x1 = int(keypoints_normalized[joint1][0] * width)
        y1 = int(keypoints_normalized[joint1][1] * height)
        x2 = int(keypoints_normalized[joint2][0] * width)
        y2 = int(keypoints_normalized[joint2][1] * height)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # Write frame
    out.write(frame)
    
    # Save ground truth
    for joint_name in joints:
        x_norm, y_norm = keypoints_normalized[joint_name]
        gt_data.append({
            "video": "test_squat.mp4",
            "frame_idx": frame_idx,
            "joint_name": joint_name,
            "x": x_norm,
            "y": y_norm
        })

out.release()

# Save ground truth CSV
gt_df = pd.DataFrame(gt_data)
gt_df.to_csv(output_csv, index=False)

print(f"✓ Created test video: {output_video}")
print(f"✓ Created ground truth: {output_csv}")
print(f"✓ Video: {num_frames} frames, {width}x{height}, {fps} FPS")
print(f"✓ Ground truth: {len(gt_data)} entries")
