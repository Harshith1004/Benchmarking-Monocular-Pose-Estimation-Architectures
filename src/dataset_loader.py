"""Dataset loader for MM-Fit ground truth data."""
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np

from . import config


def list_mmfit_videos() -> List[Path]:
    """
    List all .mp4 video files in the MM-Fit videos directory.
    
    Returns:
        List of Path objects pointing to video files, sorted alphabetically.
    """
    video_dir = config.MMFIT_VIDEO_DIR
    if not video_dir.exists():
        raise FileNotFoundError(f"MM-Fit video directory not found: {video_dir}")
    
    videos = sorted(video_dir.glob("*.mp4"))
    if not videos:
        raise ValueError(f"No .mp4 files found in {video_dir}")
    
    return videos


def load_ground_truth(video_path: Path) -> Dict[Tuple[int, str], Tuple[float, float]]:
    """
    Load ground truth keypoints for a specific MM-Fit video.
    
    Expected CSV format:
        Columns: video, frame_idx, joint_name, x, y
        - video: video filename (e.g., "subject01_squat.mp4")
        - frame_idx: 0-based frame index
        - joint_name: COCO joint name (e.g., "left_knee")
        - x, y: normalized [0,1] coordinates
    
    Args:
        video_path: Path to the video file (.mp4)
    
    Returns:
        Dictionary mapping (frame_idx, joint_name) -> (x, y)
        Returns empty dict if no ground truth CSV exists.
    """
    # Construct corresponding CSV path
    csv_path = config.MMFIT_LABEL_DIR / f"{video_path.stem}.csv"
    
    if not csv_path.exists():
        print(f"Warning: No ground truth found for {video_path.name}")
        return {}
    
    try:
        df = pd.read_csv(csv_path)
        
        # Validate expected columns
        required_cols = ["video", "frame_idx", "joint_name", "x", "y"]
        if not all(col in df.columns for col in required_cols):
            raise ValueError(f"CSV {csv_path.name} missing required columns: {required_cols}")
        
        # Build lookup dictionary
        gt_dict = {}
        for _, row in df.iterrows():
            key = (int(row["frame_idx"]), str(row["joint_name"]))
            value = (float(row["x"]), float(row["y"]))
            gt_dict[key] = value
        
        return gt_dict
    
    except Exception as e:
        print(f"Error loading ground truth from {csv_path.name}: {e}")
        return {}


def get_ground_truth_for_frame(
    gt_dict: Dict[Tuple[int, str], Tuple[float, float]],
    frame_idx: int
) -> np.ndarray:
    """
    Extract ground truth keypoints for a single frame in COCO order.
    
    Args:
        gt_dict: Ground truth dictionary from load_ground_truth()
        frame_idx: Frame index
    
    Returns:
        NumPy array of shape (17, 2) with normalized coordinates.
        Missing joints are filled with np.nan.
    """
    gt_array = np.full((17, 2), np.nan, dtype=np.float32)
    
    for i, joint_name in enumerate(config.COCO_KEYPOINTS):
        key = (frame_idx, joint_name)
        if key in gt_dict:
            gt_array[i] = gt_dict[key]
    
    return gt_array
