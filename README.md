# Badminton Broadcast CV Pipeline

Real-broadcast computer vision pipeline for badminton doubles rallies using YOLOv11m-Pose, BWF court homography (`6.1 m × 13.4 m`), Kalman shuttle tracking, and SwingVision-style 2D tactical overlays.

## Quick Start

Run the full pipeline (downloads the 16s All England clip if `data/rally.mp4` is missing, analyzes telemetry, and renders the broadcast MP4):

```bash
uv run python run.py
```

## Custom Videos

```bash
uv run python run.py --input path/to/match.mp4 --output output/custom.mp4
```

### CLI Options

- `--input`: Input video path (default: `data/rally.mp4`)
- `--output`: Output broadcast MP4 path (default: `output/badminton_broadcast.mp4`)
- `--url`: YouTube source URL when `--input` is absent
- `--start`: Clip start timestamp (default: `0:04`)
- `--end`: Clip end timestamp (default: `0:20`)

## Outputs

- `output/badminton_broadcast.mp4` — 1080p60 H.264 + AAC broadcast render
- `output/telemetry.json` — Per-frame player court coordinates, jump height, shuttle trajectory, smash events, and performance metrics
