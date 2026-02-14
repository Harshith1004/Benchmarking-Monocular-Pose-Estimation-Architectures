"""Configuration constants for MM-Fit pose benchmarking."""
from dataclasses import dataclass
from pathlib import Path


# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

# MM-Fit dataset paths
MMFIT_VIDEO_DIR = DATA_DIR / "mmfit" / "videos"
MMFIT_LABEL_DIR = DATA_DIR / "mmfit" / "labels"

# Results paths
RAW_PREDICTIONS_DIR = RESULTS_DIR / "raw_predictions"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

# Model configuration
YOLO_MODEL_WEIGHTS = "yolov8n-pose.pt"  # Lightweight YOLOv8 pose model
DEVICE = "cuda"  # Use "cpu" if no GPU available

# COCO 17-keypoint standard joint order
# This is the canonical order used throughout the entire pipeline
COCO_KEYPOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

# Joint used for temporal jitter analysis
JITTER_JOINT = "left_knee"
