# Changelog

## [0.1.0] - 2026-12-04

### Added
- 450-LOC badminton broadcast computer vision pipeline (`vision.py`, `render.py`, `run.py`).
- `YOLO11m-Pose` + `BoT-SORT` multi-player tracking with BWF doubles court homography (`6.1 m × 13.4 m`), Hungarian slot assignment, and jump-height estimation.
- 3-frame temporal difference + HSV + `cv2.KalmanFilter` shuttlecock tracker and smash event detection.
- SwingVision-style 2D court radar & broadcast overlay renderer (`PIL` + `ffmpeg` 1080p60 H.264/AAC) with `#4F4ED2` predicted landing zone markers.
- One-command CLI (`uv run python run.py`) and pytest unit/smoke tests.
