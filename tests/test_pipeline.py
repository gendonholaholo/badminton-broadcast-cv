"""Unit and smoke tests for badminton CV homography, filtering, and rendering."""

from __future__ import annotations

import json
import sys
from math import hypot
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import render
import vision


class _A:
    def __init__(self, d: Any) -> None:
        self._a = np.asarray(d, dtype=np.float32)

    def cpu(self) -> _A:
        return self

    def numpy(self) -> np.ndarray:
        return self._a


def test_homography_corners_roundtrip() -> None:
    """Verify all 4 BWF court corners map within 0.02 m of exact dimensions."""
    H = vision.build_homography(vision.DEFAULT_CORNERS)
    dst = [(0.0, 0.0), (6.1, 0.0), (6.1, 13.4), (0.0, 13.4)]
    for px, (ex, ey) in zip(vision.DEFAULT_CORNERS, dst, strict=True):
        assert hypot(vision.pixel_to_court(px, H)[0] - ex, vision.pixel_to_court(px, H)[1] - ey) < 0.02


def test_court_filtering_and_clamping() -> None:
    """Reject out-of-court detections and clamp jump height, bounds, and shuttle speed."""
    H, dm = vision.build_homography(vision.DEFAULT_CORNERS), {"INA": 0.0, "KOR": 0.0}
    b = [[400.0, 150.0, 460.0, 400.0], [910.0, 810.0, 1020.0, 1075.0]]
    b += [[1700.0, 580.0, 1840.0, 880.0], [950.0, 660.0, 1050.0, 1040.0]]
    k0, k1 = np.zeros((4, 17, 3), dtype=np.float32), np.zeros((4, 17, 3), dtype=np.float32)
    k0[3, 15] = k0[3, 16] = [1000.0, 1040.0, 0.9]
    k1[3, 15] = k1[3, 16] = [1000.0, 960.0, 0.9]
    bx = SimpleNamespace(xyxy=_A(b), id=_A([1, 2, 3, 4]))
    slots: dict[str, list[float]] = {}
    p1, _ = vision._players(SimpleNamespace(boxes=bx, keypoints=SimpleNamespace(data=_A(k0))), H, slots, dm)
    assert len(p1) == 1 and p1[0]["team"] == "KOR" and p1[0]["jump_cm"] == 0.0
    slots["KOR-1"][6] = 120.0
    p2, _ = vision._players(SimpleNamespace(boxes=bx, keypoints=SimpleNamespace(data=_A(k1))), H, slots, dm)
    assert p2[0]["jump_cm"] == 95.0 and -0.8 <= p2[0]["court_m"][0] <= 6.9 and -0.6 <= p2[0]["court_m"][1] <= 14.0
    if (tel := Path("output/telemetry.json")).exists():
        evs = [f["event"] for f in json.loads(tel.read_text())["frames"] if f.get("event")]
        assert all(120 <= e["speed_kmh"] <= 380 and 0 <= e["jump_cm"] <= 95 for e in evs)


def test_render_frame_smoke() -> None:
    """Smoke-test render_frame on 1080p black BGR frame with <4 players and null/active events."""
    black, fonts = np.zeros((1080, 1920, 3), dtype=np.uint8), render.load_fonts()
    pls = [{"id": "INA-1", "name": "ARDIANTO", "team": "INA", "foot_px": [350.0, 840.0], "court_m": [1.5, 2.0]}]
    pls[0].update({"jump_cm": 0.0, "airborne_y_px": 840.0})
    fd0: dict[str, Any] = {"i": 0, "players": pls, "shuttle_px": [500.0, 420.0], "rally_shots": 3}
    fd0 |= {"shuttle_trail_px": [[450, 400], [500, 420]], "dist_m": {"INA": 12.1, "KOR": 10.4}, "event": None}
    out0 = render.render_frame(black, fd0, {}, fonts)
    assert out0.shape == (1080, 1920, 3) and out0.dtype == np.uint8 and int(out0.sum()) > 0
    ev = {"type": "JUMP SMASH", "player": "ARDIANTO", "team": "INA", "speed_kmh": 342, "jump_cm": 68}
    ev |= {"apex_px": [350.0, 360.0], "target_px": [850.0, 820.0], "target_m": [4.1, 9.6], "alpha": 1.0}
    out1 = render.render_frame(black, fd0 | {"event": ev}, {}, fonts)
    assert out1.shape == (1080, 1920, 3) and out1.dtype == np.uint8 and int(out1.sum()) > int(out0.sum())
