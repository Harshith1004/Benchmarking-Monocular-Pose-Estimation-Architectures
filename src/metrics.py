"""Evaluation metrics for pose estimation."""
import numpy as np
from typing import Optional


def compute_mpjpe(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    Compute Mean Per-Joint Position Error (MPJPE).
    
    Args:
        pred: Predicted keypoints, shape (17, 2), normalized coordinates
        gt: Ground truth keypoints, shape (17, 2), normalized coordinates
    
    Returns:
        Mean Euclidean distance across valid joints.
        Returns np.nan if no valid joints exist.
    """
    # Compute per-joint Euclidean distance
    diffs = pred - gt  # Shape: (17, 2)
    distances = np.linalg.norm(diffs, axis=1)  # Shape: (17,)
    
    # Filter out NaN values (missing keypoints)
    valid_distances = distances[~np.isnan(distances)]
    
    if len(valid_distances) == 0:
        return np.nan
    
    return float(np.mean(valid_distances))


def compute_per_joint_error(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """
    Compute per-joint position errors.
    
    Args:
        pred: Predicted keypoints, shape (17, 2)
        gt: Ground truth keypoints, shape (17, 2)
    
    Returns:
        Array of shape (17,) containing Euclidean error for each joint.
        Missing joints are set to np.nan.
    """
    diffs = pred - gt
    distances = np.linalg.norm(diffs, axis=1)
    return distances


def compute_jitter(joint_traj: np.ndarray) -> float:
    """
    Compute temporal jitter for a single joint trajectory.
    
    Jitter is measured as the standard deviation of frame-to-frame
    displacement (velocity magnitude).
    
    Args:
        joint_traj: Trajectory of shape (T, 2) where T is number of frames
    
    Returns:
        Jitter value (standard deviation of displacement magnitudes).
        Returns np.nan if insufficient valid points.
    """
    # Compute frame-to-frame displacement
    # displacement[i] = ||traj[i+1] - traj[i]||
    velocities = np.diff(joint_traj, axis=0)  # Shape: (T-1, 2)
    displacements = np.linalg.norm(velocities, axis=1)  # Shape: (T-1,)
    
    # Filter out NaNs
    valid_displacements = displacements[~np.isnan(displacements)]
    
    if len(valid_displacements) < 2:
        return np.nan
    
    # Jitter = standard deviation of displacement
    return float(np.std(valid_displacements))
