"""Analysis and visualization of benchmark results."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from . import config


def run_analysis():
    """
    Load benchmark results and generate visualizations.
    """
    print("=" * 60)
    print("MM-Fit Benchmark Analysis")
    print("=" * 60)
    
    # Ensure figures directory exists
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load aggregated metrics
    metrics_path = config.METRICS_DIR / "mmfit_benchmark_metrics.csv"
    
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Metrics file not found: {metrics_path}\n"
            "Please run the benchmark first: python -m src.benchmark_runner"
        )
    
    metrics_df = pd.read_csv(metrics_path)
    print(f"\nLoaded metrics from: {metrics_path}")
    print(f"Total entries: {len(metrics_df)}")
    print(f"\nColumns: {list(metrics_df.columns)}")
    
    # Generate plots
    plot_latency_boxplot(metrics_df)
    plot_left_knee_trajectory(metrics_df)
    
    print(f"\n{'=' * 60}")
    print("Analysis complete! Figures saved to:")
    print(f"  {config.FIGURES_DIR}")
    print(f"{'=' * 60}")


def plot_latency_boxplot(metrics_df: pd.DataFrame):
    """
    Create a boxplot comparing latency between MediaPipe and YOLO.
    """
    plt.figure(figsize=(8, 6))
    
    # Prepare data
    models = metrics_df["model"].unique()
    latency_data = [
        metrics_df[metrics_df["model"] == model]["mean_latency_ms"].values
        for model in models
    ]
    
    # Create boxplot
    bp = plt.boxplot(
        latency_data,
        labels=models,
        patch_artist=True,
        showmeans=True,
        meanline=True
    )
    
    # Styling
    colors = ["#FF6B6B", "#4ECDC4"]
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    plt.ylabel("Latency (ms)", fontsize=12, fontweight='bold')
    plt.xlabel("Model", fontsize=12, fontweight='bold')
    plt.title("Inference Latency Comparison (MM-Fit Dataset)", fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add mean values as text
    for i, model in enumerate(models):
        mean_val = metrics_df[metrics_df["model"] == model]["mean_latency_ms"].mean()
        plt.text(i + 1, mean_val, f'{mean_val:.1f}ms', 
                ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    
    output_path = config.FIGURES_DIR / "mmfit_latency_boxplot.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {output_path.name}")


def plot_left_knee_trajectory(metrics_df: pd.DataFrame):
    """
    Plot left knee y-coordinate trajectory for one selected video.
    """
    # Select the first video alphabetically for reproducibility
    videos = sorted(metrics_df["video"].unique())
    
    if len(videos) == 0:
        print("Warning: No videos found in metrics")
        return
    
    selected_video = videos[0]
    print(f"\nPlotting left knee trajectory for: {selected_video}")
    
    # Load raw predictions for this video
    raw_preds_dir = config.RAW_PREDICTIONS_DIR
    video_stem = Path(selected_video).stem
    
    mp_pred_path = raw_preds_dir / f"{video_stem}_MediaPipe.csv"
    yolo_pred_path = raw_preds_dir / f"{video_stem}_YOLO.csv"
    
    if not mp_pred_path.exists() or not yolo_pred_path.exists():
        print(f"Warning: Raw predictions not found for {selected_video}")
        return
    
    mp_df = pd.read_csv(mp_pred_path)
    yolo_df = pd.read_csv(yolo_pred_path)
    
    # Filter for left knee
    mp_knee = mp_df[mp_df["joint_name"] == config.JITTER_JOINT].copy()
    yolo_knee = yolo_df[yolo_df["joint_name"] == config.JITTER_JOINT].copy()
    
    # Sort by frame index
    mp_knee = mp_knee.sort_values("frame_idx")
    yolo_knee = yolo_knee.sort_values("frame_idx")
    
    # Plot
    plt.figure(figsize=(12, 6))
    
    plt.plot(
        mp_knee["frame_idx"],
        mp_knee["y_pred"],
        label="MediaPipe",
        color="#FF6B6B",
        linewidth=2,
        alpha=0.8
    )
    
    plt.plot(
        yolo_knee["frame_idx"],
        yolo_knee["y_pred"],
        label="YOLO",
        color="#4ECDC4",
        linewidth=2,
        alpha=0.8
    )
    
    plt.xlabel("Frame Index", fontsize=12, fontweight='bold')
    plt.ylabel("Left Knee Y-Coordinate (Normalized)", fontsize=12, fontweight='bold')
    plt.title(f"Left Knee Trajectory Comparison\n{selected_video}", 
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='best')
    plt.grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    output_path = config.FIGURES_DIR / "mmfit_left_knee_trajectory.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {output_path.name}")


if __name__ == "__main__":
    run_analysis()
