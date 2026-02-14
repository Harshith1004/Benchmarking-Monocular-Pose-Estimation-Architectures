"""YOLOv8-Pose inference wrapper."""
import numpy as np
from ultralytics import YOLO
import torch

from . import config


class YoloPoseRunner:
    """
    Wrapper for Ultralytics YOLOv8-Pose inference.
    
    YOLOv8-Pose natively outputs 17 keypoints in COCO format,
    so minimal mapping is required.
    """
    
    def __init__(self):
        """
        Initialize YOLOv8-Pose model.
        
        Downloads weights automatically if not cached.
        """
        # Set device
        self.device = config.DEVICE if torch.cuda.is_available() else "cpu"
        
        # Load model
        self.model = YOLO(config.YOLO_MODEL_WEIGHTS)
        self.model.to(self.device)
        
        print(f"YOLOv8-Pose loaded on device: {self.device}")
    
    def infer(self, frame: np.ndarray) -> np.ndarray:
        """
        Run pose estimation on a single frame.
        
        Args:
            frame: BGR image from OpenCV (H, W, 3)
        
        Returns:
            NumPy array of shape (17, 2) with normalized [0, 1] coordinates
            in COCO keypoint order. If no person detected, returns NaN array.
        """
        # Run inference
        results = self.model(frame, verbose=False, device=self.device)
        
        # Initialize output with NaNs
        keypoints = np.full((17, 2), np.nan, dtype=np.float32)
        
        # Extract keypoints from the first result
        if len(results) == 0:
            return keypoints
        
        result = results[0]
        
        # Check if any detections exist
        if result.keypoints is None or len(result.keypoints) == 0:
            return keypoints
        
        # If multiple people detected, select the one with highest confidence
        if len(result.boxes) > 0:
            # Get detection with highest box confidence
            confidences = result.boxes.conf.cpu().numpy()
            best_idx = np.argmax(confidences)
            
            # Extract keypoints for best detection
            kpts = result.keypoints.xy[best_idx].cpu().numpy()  # Shape: (17, 2)
            
            # Normalize coordinates to [0, 1]
            h, w = frame.shape[:2]
            kpts_normalized = kpts.copy()
            kpts_normalized[:, 0] /= w
            kpts_normalized[:, 1] /= h
            
            # YOLOv8-Pose already outputs in COCO order
            # Keypoints with zero confidence are already set to (0, 0) by YOLO
            # We keep them as-is; metrics will handle invalid points
            keypoints = kpts_normalized.astype(np.float32)
            
            # Replace (0, 0) points with NaN for consistency
            mask = (keypoints[:, 0] == 0) & (keypoints[:, 1] == 0)
            keypoints[mask] = np.nan
        
        return keypoints
