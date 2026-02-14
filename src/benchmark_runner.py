"""Main benchmarking pipeline for MM-Fit pose estimation comparison."""
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

from . import config
from .dataset_loader import list_mmfit_videos, load_ground_truth, get_ground_truth_for_frame
from .mediapipe_runner import MediaPipePoseRunner
from .yolo_runner import YoloPoseRunner
from .metrics import compute_mpjpe, compute_per_joint_error, compute_jitter


def run_benchmark():
    """
    Main benchmarking function.
    
    Processes all MM-Fit videos with both MediaPipe and YOLO,
    computes metrics, and saves results.
    """
    print("=" * 60)
    print("MM-Fit Pose Estimation Benchmark")
    print("=" * 60)
    
    # Ensure results directories exist
    config.RAW_PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Initialize models
    print("\nInitializing models...")
    mp_runner = MediaPipePoseRunner()
    yolo_runner = YoloPoseRunner()
    
    # Get all videos
    videos = list_mmfit_videos()
    print(f"\nFound {len(videos)} MM-Fit videos")
    
    # Global metrics accumulator
    global_metrics = []
    
    # Process each video
    for video_path in videos:
        print(f"\n{'=' * 60}")
        print(f"Processing: {video_path.name}")
        print(f"{'=' * 60}")
        
        # Load ground truth
        gt_dict = load_ground_truth(video_path)
        
        # Process video with both models
        video_results = process_video(
            video_path=video_path,
            gt_dict=gt_dict,
            mp_runner=mp_runner,
            yolo_runner=yolo_runner
        )
        
        # Aggregate and save results
        for model_name, results in video_results.items():
            # Save raw predictions
            save_raw_predictions(video_path, model_name, results)
            
            # Compute video-level metrics
            metrics = compute_video_metrics(video_path.name, model_name, results, gt_dict)
            global_metrics.append(metrics)
    
    # Save global metrics
    metrics_df = pd.DataFrame(global_metrics)
    metrics_path = config.METRICS_DIR / "mmfit_benchmark_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\n{'=' * 60}")
    print(f"Benchmark complete!")
    print(f"Metrics saved to: {metrics_path}")
    print(f"{'=' * 60}")


def process_video(
    video_path: Path,
    gt_dict: Dict,
    mp_runner: MediaPipePoseRunner,
    yolo_runner: YoloPoseRunner
) -> Dict[str, List[Dict]]:
    """
    Process a single video with both models.
    
    Returns:
        Dict mapping model_name -> list of per-frame results
    """
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Results storage
    mp_results = []
    yolo_results = []
    
    frame_idx = 0
    pbar = tqdm(total=total_frames, desc=f"  Frames")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        h, w = frame.shape[:2]
        
        # Get ground truth for this frame
        gt_keypoints = get_ground_truth_for_frame(gt_dict, frame_idx)
        
        # --- MediaPipe inference ---
        t0 = time.perf_counter()
        mp_keypoints = mp_runner.infer(frame)
        mp_latency = (time.perf_counter() - t0) * 1000  # milliseconds
        
        mp_mpjpe = compute_mpjpe(mp_keypoints, gt_keypoints)
        mp_per_joint = compute_per_joint_error(mp_keypoints, gt_keypoints)
        
        mp_results.append({
            "frame_idx": frame_idx,
            "keypoints": mp_keypoints,
            "gt_keypoints": gt_keypoints,
            "latency_ms": mp_latency,
            "mpjpe": mp_mpjpe,
            "per_joint_error": mp_per_joint
        })
        
        # --- YOLO inference ---
        t0 = time.perf_counter()
        yolo_keypoints = yolo_runner.infer(frame)
        yolo_latency = (time.perf_counter() - t0) * 1000  # milliseconds
        
        yolo_mpjpe = compute_mpjpe(yolo_keypoints, gt_keypoints)
        yolo_per_joint = compute_per_joint_error(yolo_keypoints, gt_keypoints)
        
        yolo_results.append({
            "frame_idx": frame_idx,
            "keypoints": yolo_keypoints,
            "gt_keypoints": gt_keypoints,
            "latency_ms": yolo_latency,
            "mpjpe": yolo_mpjpe,
            "per_joint_error": yolo_per_joint
        })
        
        frame_idx += 1
        pbar.update(1)
    
    pbar.close()
    cap.release()
    
    return {
        "MediaPipe": mp_results,
        "YOLO": yolo_results
    }


def save_raw_predictions(video_path: Path, model_name: str, results: List[Dict]):
    """
    Save per-frame predictions to CSV.
    
    Format: video, frame_idx, model, latency_ms, joint_name, x_pred, y_pred, x_gt, y_gt, error
    """
    rows = []
    
    for frame_result in results:
        frame_idx = frame_result["frame_idx"]
        keypoints = frame_result["keypoints"]
        gt_keypoints = frame_result["gt_keypoints"]
        latency_ms = frame_result["latency_ms"]
        per_joint_error = frame_result["per_joint_error"]
        
        for joint_idx, joint_name in enumerate(config.COCO_KEYPOINTS):
            pred_x, pred_y = keypoints[joint_idx]
            gt_x, gt_y = gt_keypoints[joint_idx]
            error = per_joint_error[joint_idx]
            
            rows.append({
                "video": video_path.name,
                "frame_idx": frame_idx,
                "model": model_name,
                "latency_ms": latency_ms,
                "joint_name": joint_name,
                "x_pred": pred_x,
                "y_pred": pred_y,
                "x_gt": gt_x,
                "y_gt": gt_y,
                "error": error
            })
    
    df = pd.DataFrame(rows)
    output_path = config.RAW_PREDICTIONS_DIR / f"{video_path.stem}_{model_name}.csv"
    df.to_csv(output_path, index=False)
    print(f"  Saved raw predictions: {output_path.name}")


def compute_video_metrics(
    video_name: str,
    model_name: str,
    results: List[Dict],
    gt_dict: Dict
) -> Dict:
    """
    Compute aggregated metrics for a single video and model.
    """
    # Extract trajectories and metrics
    latencies = [r["latency_ms"] for r in results]
    mpjpes = [r["mpjpe"] for r in results]
    
    # Compute jitter for left knee
    left_knee_idx = config.COCO_KEYPOINTS.index(config.JITTER_JOINT)
    left_knee_traj = np.array([r["keypoints"][left_knee_idx] for r in results])
    jitter = compute_jitter(left_knee_traj)
    
    # Compute mean MPJPE (ignoring NaNs from frames without GT)
    valid_mpjpes = [m for m in mpjpes if not np.isnan(m)]
    mean_mpjpe = np.mean(valid_mpjpes) if valid_mpjpes else np.nan
    
    # Compute FPS
    mean_latency = np.mean(latencies)
    fps = 1000.0 / mean_latency if mean_latency > 0 else np.nan
    
    return {
        "video": video_name,
        "model": model_name,
        "num_frames": len(results),
        "mean_mpjpe": mean_mpjpe,
        "mean_latency_ms": mean_latency,
        "fps": fps,
        "left_knee_jitter": jitter,
        "num_gt_frames": len(valid_mpjpes)
    }


if __name__ == "__main__":
    run_benchmark()
