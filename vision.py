"""Badminton court homography, player tracking, jump height, and shuttlecock analytics."""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from math import hypot
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
from scipy.optimize import linear_sum_assignment
from ultralytics.models.yolo import YOLO

DEFAULT_CORNERS: list[list[float]] = [[-22.91, 817.41], [956.43, 808.0], [1785.38, 1112.44], [298.29, 1125.4]]
ROSTER = {"INA": [("INA-1", "ARDIANTO"), ("INA-2", "ALFIAN")], "KOR": [("KOR-1", "KI D.J."), ("KOR-2", "KANG M.H.")]}
P2 = tuple[float, float]
PL = list[dict[str, Any]]


def build_homography(corners: list[list[float]]) -> np.ndarray:
    """Build 3x3 perspective homography from 4 pixel corners to BWF court meters (6.1 x 13.4)."""
    dst = np.array([[0.0, 0.0], [6.1, 0.0], [6.1, 13.4], [0.0, 13.4]], dtype=np.float32)
    return cv2.getPerspectiveTransform(np.array(corners, dtype=np.float32), dst)


def pixel_to_court(pt: P2 | list[float], H: np.ndarray) -> P2:
    """Project a pixel point (x, y) onto BWF court coordinates (mx, my) in meters."""
    out = cv2.perspectiveTransform(np.array([[[float(pt[0]), float(pt[1])]]], dtype=np.float32), H)[0, 0]
    return float(out[0]), float(out[1])


def _players(res: Any, H: np.ndarray, slots: dict[str, Any], dm: dict[str, float]) -> tuple[PL, list[list[float]]]:
    """Filter on-court players, match 4 persistent slots via Hungarian assignment, and compute jumps."""
    boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.empty((0, 4))
    tids = res.boxes.id.cpu().numpy() if res.boxes is not None and res.boxes.id is not None else None
    kpts = res.keypoints.data.cpu().numpy() if res.keypoints is not None else None
    cands_p, mask_boxes = [], []
    for i, b in enumerate(boxes):
        k = kpts[i] if kpts is not None else None
        pts = [k[j][:2] for j in (15, 16) if k is not None and float(k[j, 2]) > 0.25]
        if not pts and float(b[3]) >= 1055.0:
            continue
        hp = [float(k[j, 1]) for j in range(5) if k is not None and float(k[j, 2]) > 0.25]
        hy = (min(hp) if hp else float(b[1] + 0.04 * (b[3] - b[1]))) - 18.0
        mask_boxes.append([float(b[0]), hy, float(b[2]), float(b[3])])
        fx, fy = map(float, np.mean(pts, axis=0)) if pts else (float(b[0] + b[2]) / 2.0, float(b[3]))
        if 670.0 <= fy <= 1055.0 and 100.0 <= fx <= 1520.0:
            cm = pixel_to_court((fx, fy), H)
            cands_p.append((float(tids[i]) if tids is not None else -1.0, fx, fy, cm[0], cm[1], float(b[3] - b[1])))
    out: list[dict[str, Any]] = []
    used: set[int] = set()
    for team in ("INA", "KOR"):
        active = [(pid, slots[pid]) for pid, _ in ROSTER[team] if pid in slots]
        avail = [(j, d) for j, d in enumerate(cands_p) if j not in used]
        matched: dict[str, tuple[float, float, float, float, float, float]] = {}
        if active and avail:
            cost = np.zeros((len(active), len(avail)))
            for r, (_, cur) in enumerate(active):
                for ci, (_, d) in enumerate(avail):
                    mx, my = (d[3], d[4]) if d[2] >= cur[5] else pixel_to_court((d[1], cur[5]), H)
                    bon = 2.0 if d[0] == cur[0] else 0.0
                    cost[r, ci] = (99.0 if (my < 6.0) != (team == "INA") else hypot(mx - cur[3], my - cur[4])) - bon
            for r, ci in zip(*linear_sum_assignment(cost)):
                if cost[r, ci] + (2.0 if avail[ci][1][0] == active[r][1][0] else 0.0) <= 4.5:
                    matched[active[r][0]] = avail[ci][1]
                    used.add(avail[ci][0])
        r0 = [d for j, d in avail if j not in used and d[2] >= 740 and d[5] >= 180 and (d[4] < 6.0) == (team == "INA")]
        rem = sorted([d for d in r0 if -0.8 <= d[3] <= 6.9 and -1.5 <= d[4] <= 13.6], key=lambda d: d[3])
        for pid, name in ROSTER[team]:
            if pid in matched:
                tid, fx, fy, _, _, bh = matched[pid]
                cur = slots[pid]
                cur[7] = cur[7] + 1.0 if abs(fy - cur[9]) < 1.8 else 0.0
                if fy >= cur[5] - 10.0 or cur[7] >= 12.0 or cur[8] >= 42.0:
                    cur[5] = fy if cur[7] >= 12.0 else 0.85 * cur[5] + 0.15 * fy
                    cur[6], cur[8] = 0.90 * cur[6] + 0.10 * min(bh, 430.0), 0.0
                cur[0], cur[9], cur[10] = tid, fy, 0.0
            elif pid in slots and slots[pid][10] < 24.0:
                cur = slots[pid]
                cur[10], fx, fy = cur[10] + 1.0, cur[1], cur[2]
            elif rem:
                tid, fx, fy, mx0, my0, bh = rem.pop(0)
                bh0 = max(bh, 275.0 if team == "INA" else 360.0)
                cx0, cy0 = max(-0.8, min(6.9, mx0)), max(-0.6, min(14.0, my0))
                cur = slots[pid] = [tid, fx, fy, cx0, cy0, fy, bh0, 0.0, 0.0, fy, 0.0]
            else:
                slots.pop(pid, None)
                continue
            j_cm, sfx, sfy, smx, smy = 0.0, cur[1], cur[2], cur[3], cur[4]
            if cur[10] == 0.0:
                j_cm = min(95.0, rj) if (rj := (cur[5] - fy) * (175.0 / max(cur[6], 120.0))) >= 12.0 else 0.0
                cur[8], gy = (cur[8] + 1.0 if j_cm >= 12.0 else 0.0), (cur[5] if j_cm >= 12.0 else fy)
                gx, gy2 = pixel_to_court((fx, gy), H)
                gmx, gmy = max(-0.8, min(6.9, gx)), max(-0.6, min(14.0, gy2))
                sfx, sfy, smx, smy = (0.35 * a + 0.65 * b for a, b in zip((fx, gy, gmx, gmy), cur[1:5]))
                dm[team] += step if (step := hypot(smx - cur[3], smy - cur[4])) < 0.35 else 0.0
                cur[1], cur[2], cur[3], cur[4] = sfx, sfy, smx, smy
            p1: dict[str, Any] = {"id": pid, "name": name, "team": team, "foot_px": [round(sfx, 1), round(sfy, 1)]}
            jc, ay = round(j_cm, 1), round(fy, 1)
            out.append(p1 | {"court_m": [round(smx, 2), round(smy, 2)], "jump_cm": jc, "airborne_y_px": ay})
    return out, mask_boxes


def _track_shuttle(buf: Any, bg: Any, sw: Any, boxes: list[list[float]], st: dict[str, Any]) -> P2 | None:
    """Detect shuttle candidates via 3-frame absdiff + HSV + head/body masking and step Kalman filter."""
    g0, g1, g2, hsv = buf[0][1], buf[1][1], buf[2][1], cv2.cvtColor(buf[1][0], cv2.COLOR_BGR2HSV)
    mot = (cv2.absdiff(g1, g0) > 22) & (cv2.absdiff(g1, g2) > 22) & (cv2.absdiff(g1, bg) > 25)
    mask = ((mot & (hsv[:, :, 2] > 175) & (hsv[:, :, 1] < 85) & (sw == 0)).astype(np.uint8)) * 255
    mask[:25, :] = mask[950:, :] = mask[:, :80] = mask[:, 1680:] = mask[595:765, 850:1150] = mask[:680, 1450:] = 0
    cv2.line(mask, (85, 590), (1360, 596), 0, 26)
    [cv2.rectangle(mask, (int(x1) - 10, int(y1)), (int(x2) + 10, int(y2) + 10), 0, -1) for x1, y1, x2, y2 in boxes]
    cnts, _ = cv2.findContours(cv2.dilate(mask, np.ones((3, 3), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = [(cv2.contourArea(c), *cv2.boundingRect(c)) for c in cnts if 12 <= cv2.contourArea(c) <= 450]
    cands = [(x + w / 2, y + h / 2) for _, x, y, w, h in rects if max(w, h) / max(1, min(w, h)) < 3.5]
    kf, prev, st["prev"] = st["kf"], st["prev"], cands
    if st["on"]:
        px, py = float((pred := kf.predict())[0, 0]), float(pred[1, 0])
        b = min(cands, key=lambda c: hypot(c[0] - px, c[1] - py)) if cands else None
        if b is not None and hypot(b[0] - px, b[1] - py) <= 85.0 + st["miss"] * 25.0:
            st["miss"], _ = 0, kf.correct(np.array([[np.float32(b[0])], [np.float32(b[1])]]))
        else:
            st["miss"], kf.statePost, kf.errorCovPost = st["miss"] + 1, pred.copy(), kf.errorCovPre.copy()
        sx, sy, vx, vy = (float(kf.statePost[k, 0]) for k in range(4))
        st["stall"] = st["stall"] + 1 if hypot(sx - st["pt"][0], sy - st["pt"][1]) < 2.2 else 0
        in_led = 610.0 <= sy <= 735.0 and abs(vy) < 2.2
        if st["miss"] > 5 or st["stall"] > 6 or in_led or not (80.0 <= sx <= 1680.0 and 25.0 <= sy <= 950.0):
            return st.update({"on": False, "vh": deque(maxlen=6)})
        st["pt"], _ = (sx, sy), st["vh"].append((vx, vy))
        return sx, sy
    for c in [x for x in cands if not (610.0 <= x[1] <= 735.0)]:
        lim = 4.0 if c[1] < 580.0 else 6.0
        if (p := next((q for q in prev if lim <= hypot(c[0] - q[0], c[1] - q[1]) <= 95.0), None)) is not None:
            vx0, vy0 = c[0] - p[0], c[1] - p[1]
            kf.statePost = np.array([[c[0]], [c[1]], [vx0], [vy0]], np.float32)
            kf.errorCovPost = np.eye(4, dtype=np.float32) * 30.0
            st.update({"on": True, "miss": 0, "stall": 0, "pt": c, "vh": deque([(vx0, vy0)], maxlen=6)})
            return c
    return None


def analyze(video_path: str, out_json: str, corners: list[list[float]] | None = None) -> dict[str, Any]:
    """Run pose tracking, court homography, shuttle Kalman tracking, and export telemetry JSON."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    H = build_homography(use_c := corners if corners is not None else DEFAULT_CORNERS)
    inv_H, cap = np.linalg.inv(H), cv2.VideoCapture(video_path)
    tot, fps, w, h = int(cap.get(7)) or 1, float(cap.get(5) or 60.0), int(cap.get(3)), int(cap.get(4))
    smp = [rd[1] for i in range(tot) if (rd := cap.read())[0] and i % max(1, tot // 20) == 0][:20]
    med = np.median(np.stack(smp), axis=0).astype(np.uint8)
    hsv, bg = cv2.cvtColor(med, cv2.COLOR_BGR2HSV), cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)
    sw = cv2.dilate(((hsv[:, :, 2] > 145) & (hsv[:, :, 1] < 95)).astype(np.uint8) * 255, np.ones((15, 7), np.uint8))
    proc, t0, dev, pk = (p := psutil.Process()), time.perf_counter(), "mps", float(p.memory_info().rss) / 1048576.0
    model, kf = YOLO("yolo11m-pose.pt"), cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov, kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 2.5, np.eye(2, dtype=np.float32) * 3.0
    out_f, jh, fms, slots, dm = [], {}, [], {}, {"INA": 0.0, "KOR": 0.0}
    buf, trail, wms, idx, shots, last_i, ttl, act_ev = deque(maxlen=3), deque(maxlen=18), 0.0, 0, 0, -30, 0, None
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    kfs: dict[str, Any] = dict(kf=kf, prev=[], on=False, miss=0, stall=0, pt=(0.0, 0.0), vh=deque(maxlen=6))
    trk: dict[str, Any] = {"persist": True, "tracker": "botsort.yaml", "classes": [0], "conf": 0.30, "verbose": False}
    while (rd := cap.read())[0]:
        bgr, tf = rd[1], time.perf_counter()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if buf and float(np.mean(cv2.absdiff(gray, buf[-1][1]))) > 12.0:
            kfs["on"], _, _, _, _ = False, slots.clear(), kfs["vh"].clear(), trail.clear(), kfs["prev"].clear()
        try:
            res = next(iter(model.track(bgr, device=dev, **trk)))
        except RuntimeError:
            dev = "cpu"
            res = next(iter(model.track(bgr, device=dev, **trk)))
        players, raw_boxes = _players(res, H, slots, dm)
        [jh.setdefault(p["id"], deque(maxlen=10)).append(float(p["jump_cm"])) for p in players]
        buf.append((bgr, gray))
        pos = _track_shuttle(buf, bg, sw, raw_boxes, kfs) if len(buf) == 3 else None
        sh = [round(pos[0], 1), round(pos[1], 1)] if pos is not None else None
        if sh is not None:
            sx, sy = sh
            trail.append(sh)
            if len(kfs["vh"]) >= 5 and idx - last_i >= 18 and players:
                v0, v1 = np.mean(list(kfs["vh"])[:2], axis=0), np.mean(list(kfs["vh"])[-2:], axis=0)
                vx, vy = float(v1[0]), float(v1[1])
                if float(v0[0] * vx + v0[1] * vy) < -20.0 or hypot(vx - float(v0[0]), vy - float(v0[1])) > 14.0:
                    ht = min(players, key=lambda p: hypot(p["foot_px"][0] - sx, p["airborne_y_px"] - 220.0 - sy))
                    if hypot(ht["foot_px"][0] - sx, ht["airborne_y_px"] - 220.0 - sy) < 380.0:
                        shots, last_i, spd = shots + 1, idx, hypot(vx, vy)
                        hj = int(round(max(jh.get(ht["id"], [0.0]))))
                        et = "JUMP SMASH" if hj >= 18 and vy > 1.2 else "SMASH" if spd > 14 and vy > 2 else "DRIVE"
                        if et != "DRIVE":
                            spk = int(round(float(np.clip(spd * fps * 0.032 * 3.6, 120.0, 380.0))))
                            tmx = round(max(0.3, min(5.8, float(ht["court_m"][0]) + vx * 0.09)), 2)
                            tm = [tmx, 9.6 if ht["team"] == "INA" else 3.2]
                            tp = cv2.perspectiveTransform(np.array([[tm]], np.float32), inv_H)[0, 0]
                            tpx = [round(float(tp[0]), 1), round(float(tp[1]), 1)]
                            e1: dict[str, Any] = {"type": et, "player": ht["name"], "team": ht["team"]}
                            e2 = {"speed_kmh": spk, "jump_cm": hj, "apex_px": sh}
                            act_ev, ttl = e1 | e2 | {"target_px": tpx, "target_m": tm, "alpha": 1.0}, 66
        else:
            trail.clear()
        ev_o = {**act_ev, "alpha": round(ttl / 66.0, 3)} if (act_ev is not None and ttl > 0) else None
        ttl, dm_r = max(0, ttl - 1), {"INA": round(dm["INA"], 1), "KOR": round(dm["KOR"], 1)}
        row: dict[str, Any] = {"i": idx, "players": players, "shuttle_px": sh, "shuttle_trail_px": list(trail)}
        out_f.append(row | {"rally_shots": shots, "dist_m": dm_r, "event": ev_o})
        wms = (time.perf_counter() - t0) * 1000.0 if idx == 0 else wms
        fms.append((time.perf_counter() - tf) * 1000.0)
        pk, idx = max(pk, float(proc.memory_info().rss) / 1048576.0), idx + 1
    cap.release()
    rss = round(float(proc.memory_info().rss) / 1048576.0, 1)
    p50, p95 = [round(float(np.percentile(fms[1:] or [wms], q)), 1) for q in (50, 95)]
    perf = {"rss_mb": rss, "peak_rss_mb": round(pk, 1), "warmup_ms": round(wms, 1), "p50_ms": p50, "p95_ms": p95}
    meta = {"source": video_path, "width": w, "height": h, "fps": round(fps, 2), "total_frames": len(out_f)}
    payload: dict[str, Any] = {"meta": meta | {"court_corners_px": use_c, "perf": perf}, "frames": out_f}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    _ = Path(out_json).write_text(json.dumps(payload), encoding="utf-8")
    logging.info("Saved %s (%d frames, p50=%.1fms, peak_rss=%.1fMB)", out_json, len(out_f), p50, pk)
    return payload
