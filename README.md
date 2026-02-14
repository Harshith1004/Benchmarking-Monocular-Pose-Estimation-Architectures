# Benchmarking Monocular Pose Estimation Architectures

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![YOLO](https://img.shields.io/badge/YOLOv8-Pose-red.svg)](https://github.com/ultralytics/ultralytics)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-BlazePose-orange.svg)](https://google.github.io/mediapipe/)

> A comprehensive benchmarking framework for evaluating state-of-the-art monocular pose estimation models on fitness exercise videos from the MM-Fit dataset.

## 📊 Overview

This project implements a complete benchmarking pipeline that systematically compares **MediaPipe BlazePose** and **YOLOv8-Pose** on the **MM-Fit dataset** of fitness/exercise videos.

**Key Features:**
- Processes MM-Fit fitness videos with two state-of-the-art pose estimation models
- Extracts 17 COCO-format keypoints from each frame
- Computes accuracy (MPJPE), latency, FPS, and temporal jitter metrics
- Generates comparative visualizations and detailed CSV reports

## Project Structure

```
pose_benchmark_mmfit/
│
├── README.md                    # This file
├── requirements.txt             # Python dependencies
│
├── src/                         # Source code
│   ├── __init__.py
│   ├── config.py                # Configuration and constants
│   ├── dataset_loader.py        # MM-Fit data loading
│   ├── mediapipe_runner.py      # MediaPipe BlazePose wrapper
│   ├── yolo_runner.py           # YOLOv8-Pose wrapper
│   ├── metrics.py               # Evaluation metrics (MPJPE, jitter)
│   ├── benchmark_runner.py      # Main benchmarking pipeline
│   └── analysis.py              # Visualization and plotting
│
├── data/                        # Dataset (user must populate)
│   └── mmfit/
│       ├── videos/              # .mp4 video files
│       └── labels/              # Ground truth CSV files
│
└── results/                     # Generated outputs
    ├── raw_predictions/         # Per-frame predictions
    ├── metrics/                 # Aggregated metrics CSV
    └── figures/                 # Plots and visualizations
```

## Requirements

- Python 3.10 or higher
- CUDA-capable GPU (recommended; CPU execution also supported)
- MM-Fit dataset (see Data Preparation below)

## Installation

### 1. Environment Setup

Create and activate a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

The first time you run the benchmark, YOLOv8 weights (`yolov8n-pose.pt`) will be downloaded automatically.

## Data Preparation

### MM-Fit Dataset Structure

You must organize the MM-Fit dataset as follows:

1. **Videos**: Place all `.mp4` exercise videos in:
   ```
   ./data/mmfit/videos/
   ```
   Example: `subject01_squat.mp4`, `subject02_deadlift.mp4`

2. **Ground Truth Labels**: Place corresponding CSV files in:
   ```
   ./data/mmfit/labels/
   ```
   Each CSV must be named **exactly** like its video but with `.csv` extension.
   
   Example: For `subject01_squat.mp4`, create `subject01_squat.csv`

### Ground Truth CSV Format

Each ground truth CSV **must** have the following columns:

| Column      | Type    | Description                                    |
|-------------|---------|------------------------------------------------|
| `video`     | string  | Video filename (e.g., `"subject01_squat.mp4"`) |
| `frame_idx` | int     | 0-based frame index                            |
| `joint_name`| string  | COCO joint name (see list below)               |
| `x`         | float   | Normalized x-coordinate [0, 1]                 |
| `y`         | float   | Normalized y-coordinate [0, 1]                 |

**COCO Joint Names** (exact strings required):
```
nose, left_eye, right_eye, left_ear, right_ear,
left_shoulder, right_shoulder, left_elbow, right_elbow,
left_wrist, right_wrist, left_hip, right_hip,
left_knee, right_knee, left_ankle, right_ankle
```

## Usage

### Run the Benchmark

Execute the full benchmarking pipeline:

```bash
python -m src.benchmark_runner
```

**What it does:**
- Loads all videos from `./data/mmfit/videos/`
- Runs MediaPipe and YOLOv8-Pose on every frame
- Computes MPJPE, per-joint errors, latency, FPS, and jitter
- Saves raw predictions to `./results/raw_predictions/`
- Saves aggregated metrics to `./results/metrics/mmfit_benchmark_metrics.csv`

**Expected runtime:** Depends on video count and GPU availability. Progress bars show real-time status.

### Run the Analysis

Generate visualizations from benchmark results:

```bash
python -m src.analysis
```

**What it does:**
- Loads `./results/metrics/mmfit_benchmark_metrics.csv`
- Creates a **latency boxplot** comparing MediaPipe vs YOLO
- Creates a **left knee trajectory plot** for one selected video
- Saves figures to `./results/figures/`

## Output Files

### 1. Raw Predictions
**Location:** `./results/raw_predictions/`

One CSV per video and model, e.g., `subject01_squat_MediaPipe.csv`

**Columns:**
- `video`: Video filename
- `frame_idx`: Frame number
- `model`: Model name (MediaPipe or YOLO)
- `latency_ms`: Inference time for this frame
- `joint_name`: COCO joint name
- `x_pred`, `y_pred`: Predicted coordinates
- `x_gt`, `y_gt`: Ground truth coordinates
- `error`: Euclidean error for this joint

### 2. Aggregated Metrics
**Location:** `./results/metrics/mmfit_benchmark_metrics.csv`

One row per (video, model) pair.

**Columns:**
- `video`: Video filename
- `model`: Model name
- `num_frames`: Total frames processed
- `mean_mpjpe`: Mean Per-Joint Position Error
- `mean_latency_ms`: Average inference latency (ms)
- `fps`: Frames per second
- `left_knee_jitter`: Temporal jitter metric
- `num_gt_frames`: Number of frames with ground truth

### 3. Figures
**Location:** `./results/figures/`

- `mmfit_latency_boxplot.png`: Inference latency comparison
- `mmfit_left_knee_trajectory.png`: Left knee y-coordinate over time

## Configuration

Edit `src/config.py` to customize:

- **Device selection**: Set `DEVICE = "cpu"` if no GPU available
- **YOLO model**: Change `YOLO_MODEL_WEIGHTS` (e.g., `"yolov8l-pose.pt"` for higher accuracy)
- **Jitter joint**: Modify `JITTER_JOINT` to analyze a different keypoint

## Troubleshooting

### "No .mp4 files found"
Ensure videos are placed in `./data/mmfit/videos/` and have `.mp4` extension.

### "No ground truth found for [video]"
Check that corresponding CSV exists in `./data/mmfit/labels/` with matching filename.

### CUDA out of memory
Set `DEVICE = "cpu"` in `src/config.py` or use a smaller YOLO model (`yolov8n-pose.pt`).

### Metrics file not found
Run `python -m src.benchmark_runner` before running the analysis script.

## Technical Details

### Keypoint Mapping

- **MediaPipe**: 33 landmarks → mapped to 17 COCO keypoints
- **YOLO**: Native 17 COCO keypoints (no mapping required)

Both models output normalized `[0, 1]` coordinates.

### Metrics Definitions

- **MPJPE**: Mean Per-Joint Position Error (Euclidean distance, normalized units)
- **Jitter**: Standard deviation of frame-to-frame displacement for left knee
- **Latency**: Per-frame inference time in milliseconds
- **FPS**: 1000 / mean_latency_ms

All metrics handle missing keypoints (NaN values) gracefully.

## Citation

If using MM-Fit dataset, please cite the original paper:

```
[Add MM-Fit citation here]
```

## License

This benchmarking code is provided as-is for research purposes.

---

**Questions or issues?** Check that your MM-Fit data follows the exact format specified above.
