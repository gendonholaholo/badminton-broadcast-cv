"""Broadcast-grade 2D SwingVision & Hawk-Eye renderer for badminton."""

from __future__ import annotations

import json
import subprocess
from math import hypot
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

FontObj = ImageFont.FreeTypeFont | ImageFont.ImageFont
FONTS = ("/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/SFNS.ttf")
INA_R, INA_T = (56, 189, 248), (2, 132, 199)
KOR_R, KOR_T = (251, 113, 133), (225, 29, 72)
DARK, BDR = (14, 16, 20, 214), (255, 255, 255, 31)
YLW, LAND, MUTED, WHT = (250, 204, 21), (79, 78, 210), (148, 163, 184, 235), (255, 255, 255, 245)


def load_fonts() -> dict[str, FontObj]:
    """Load native macOS Helvetica Neue / SF fonts with clean fallback."""
    sp = [("r10", 10, 0), ("r11", 11, 0), ("b10", 10, 1)]
    sp += [("b11", 11, 1), ("b13", 13, 1), ("b22", 22, 1)]
    for p in (*FONTS, "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            i = 1 if p.endswith(".ttc") else 0
            return {k: ImageFont.truetype(p, s, index=x & i) for k, s, x in sp}
    return {k: ImageFont.load_default() for k, _, _ in sp}


def _court_2d(d: ImageDraw.ImageDraw, cx: int, cy: int, fd: Any) -> None:
    cw, ch, pls, ev = 112, 246, fd.get("players", []), fd.get("event")
    sx, sy = cw / 6.1, ch / 13.4

    def m2p(xm: float, ym: float) -> tuple[float, float]:
        return cx + min(6.1, max(0.0, xm)) * sx, cy + min(13.4, max(0.0, ym)) * sy

    d.rectangle([cx, cy, cx + cw, cy + ch], (255, 255, 255, 10), (255, 255, 255, 175))
    segs = [(0.46, 0, 0.46, 13.4), (5.64, 0, 5.64, 13.4), (3.05, 0, 3.05, 4.72)]
    segs += [(3.05, 8.68, 3.05, 13.4), *[(0, y, 6.1, y) for y in (0.76, 4.72, 8.68, 12.64)]]
    for x0, y0, x1, y1 in segs:
        d.line([m2p(x0, y0), m2p(x1, y1)], (255, 255, 255, 115), 1)
    d.line([m2p(0, 6.7), m2p(6.1, 6.7)], (255, 255, 255, 235), 2)
    if ev and float(ev.get("alpha", 0)) > 0 and ev.get("target_m"):
        hit = next((p for p in pls if p.get("name") == ev.get("player")), None)
        if hit and hit.get("court_m"):
            p0, p1 = m2p(*hit["court_m"]), m2p(*ev["target_m"])
            dx, dy, col = p1[0] - p0[0], p1[1] - p0[1], (*YLW, int(230 * ev["alpha"]))
            for s in range(0, 12, 2):
                a, b = s / 12.0, (s + 1) / 12.0
                d.line([(p0[0] + dx * a, p0[1] + dy * a), (p0[0] + dx * b, p0[1] + dy * b)], col, 2)
            d.ellipse([p1[0] - 5, p1[1] - 5, p1[0] + 5, p1[1] + 5], (*LAND, int(255 * ev["alpha"])), WHT)
    for p in pls:
        if cm := p.get("court_m"):
            px, py = m2p(float(cm[0]), float(cm[1]))
            col = INA_R if p.get("team") == "INA" else KOR_R
            d.ellipse([px - 5, py - 5, px + 5, py + 5], (*col, 255), WHT)


def _top_bars(d: ImageDraw.ImageDraw, f: dict[str, FontObj], fd: Any, w: int) -> None:
    d.rounded_rectangle([32, 28, 124, 54], 4, WHT)
    d.text((78, 41), "ALL ENGLAND", (14, 16, 20, 255), f["b11"], anchor="mm")
    d.rounded_rectangle([130, 28, 434, 54], 4, DARK, BDR)
    for x, c, lbl in ((142, INA_R, "INA · ALFIAN / ARDIANTO"), (310, KOR_R, "KOR · KANG / KI")):
        d.ellipse([x, 37, x + 8, 45], (*c, 255))
        d.text((x + 14, 41), lbl, WHT, f["b10"], anchor="lm")
    d.line([(298, 34), (298, 48)], (255, 255, 255, 65), 1)
    mx, my, mw = w - 284, 28, 256
    d.rounded_rectangle([mx, my, mx + mw, my + 404], 10, DARK, BDR)
    d.text((mx + 14, my + 18), "2D COURT MAP", MUTED, f["b10"], anchor="lm")
    d.text((mx + mw - 14, my + 18), "13.4 × 6.1 M", MUTED, f["r10"], anchor="rm")
    _court_2d(d, mx + 72, my + 34, fd)
    pls, ev, yd = fd.get("players", []), fd.get("event"), my + 292
    d.line([(mx + 14, yd), (mx + mw - 14, yd)], BDR, 1)
    act = bool(ev and float(ev.get("alpha", 0)) > 0)
    et = str(ev.get("type", "Rally")).title() if act and ev else "Rally"
    tc = (74, 222, 128, 255) if "Jump" in et else ((*YLW, 255) if act else WHT)
    pl = str(ev.get("player", "")).title() if act and ev else ""
    sub = f"{pl} · {ev.get('team', '')}" if act and ev else "Live Tracking"
    spd = str(int(round(float(ev.get("speed_kmh", 0))))) if act and ev else "--"
    d.text((mx + 14, yd + 17), et, tc, f["b13"], anchor="lm")
    d.text((mx + 14, yd + 34), sub, MUTED, f["r10"], anchor="lm")
    d.text((mx + mw - 14, yd + 17), spd, WHT, f["b22"], anchor="rm")
    d.text((mx + mw - 14, yd + 37), "KM/H", MUTED, f["r10"], anchor="rm")
    d.line([(mx + 14, yd + 49), (mx + mw - 14, yd + 49)], BDR, 1)
    evj = float(ev.get("jump_cm", 0)) if act and ev else 0.0
    mj = max([float(p.get("jump_cm", 0)) for p in pls] + [evj])
    dm = fd.get("dist_m") or {}
    j_s = f"{int(round(mj))} cm" if mj >= 12 else "0 cm"
    d_s = f"{float(dm.get('INA', 0)):.1f} / {float(dm.get('KOR', 0)):.1f} m"
    rows = (("Jump Height", j_s), ("Rally Shots", str(fd.get("rally_shots", 0))))
    for i, (lbl, val) in enumerate((*rows, ("Distance INA / KOR", d_s))):
        d.text((mx + 14, yd + 63 + i * 18), lbl, MUTED, f["r11"], anchor="lm")
        d.text((mx + mw - 14, yd + 63 + i * 18), val, WHT, f["b11"], anchor="rm")


def render_frame(
    frame_bgr: NDArray[np.uint8], frame_data: Any, _meta: Any, fonts: dict[str, FontObj]
) -> NDArray[np.uint8]:
    """Composite anti-slop real-broadcast telemetry graphics onto one BGR frame."""
    f, (h, w) = fonts or load_fonts(), frame_bgr.shape[:2]
    base = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    ov = Image.new("RGBA", (w, h), 0)
    d = ImageDraw.Draw(ov, "RGBA")
    for p in frame_data.get("players", []):
        fx, fy = float(p["foot_px"][0]), float(p["foot_px"][1])
        my = float(p.get("court_m", [3.0, 6.7])[1])
        rc, tc = (INA_R, INA_T) if p.get("team") == "INA" else (KOR_R, KOR_T)
        rx, ry = (r := int(48 + 2.0 * max(0.0, min(13.4, my)))), max(9, int(r * 0.18))
        d.ellipse([fx - rx, fy - ry, fx + rx, fy + ry], (*rc, 28), (*rc, 235), 2)
        nm, tw = str(p.get("name", "")), d.textlength(str(p.get("name", "")), f["b10"])
        box = [fx - tw / 2 - 9, fy + ry + 5, fx + tw / 2 + 9, fy + ry + 23]
        d.rounded_rectangle(box, 4, (*tc, 240))
        d.text((fx, fy + ry + 14), nm, WHT, f["b10"], anchor="mm")
        jcm, ay = float(p.get("jump_cm", 0)), float(p.get("airborne_y_px", fy))
        if jcm >= 18 and ay < fy - 6:
            cx, mid = max(72.0, fx - rx - 10), (ay + fy) / 2
            d.line([(cx, ay), (cx, fy)], WHT, 2)
            for ty in (ay, fy):
                d.line([(cx - 5, ty), (cx + 5, ty)], WHT, 2)
            d.rounded_rectangle([cx - 56, mid - 11, cx - 8, mid + 11], 4, DARK, BDR)
            d.text((cx - 32, mid), f"{int(round(jcm))} cm", WHT, f["b10"], anchor="mm")
    tr = frame_data.get("shuttle_trail_px") or []
    for i in range(1, len(tr)):
        if hypot(tr[i][0] - tr[i - 1][0], tr[i][1] - tr[i - 1][1]) <= 140:
            t = i / max(1, len(tr) - 1)
            col = (255, int(255 - 51 * t), int(255 - 234 * t), int(115 + 135 * t))
            d.line([tuple(tr[i - 1]), tuple(tr[i])], col, max(1, int(1.5 + 3.0 * t)))
    if spx := frame_data.get("shuttle_px"):
        d.ellipse([spx[0] - 5, spx[1] - 5, spx[0] + 5, spx[1] + 5], (*YLW, 240), WHT)
    if (ev := frame_data.get("event")) and float(ev.get("alpha", 0)) > 0:
        a, k = (v := max(0.0, min(1.0, float(ev["alpha"])))), int(255 * v)
        if tpx := ev.get("target_px"):
            rng = [tpx[0] - 32, tpx[1] - 10, tpx[0] + 32, tpx[1] + 10]
            d.ellipse(rng, (*LAND, int(115 * a)), (*LAND, k), 3)
            d.ellipse([tpx[0] - 5, tpx[1] - 5, tpx[0] + 5, tpx[1] + 5], (*LAND, k), (255, 255, 255, int(245 * a)))
        ax, ay = ev.get("apex_px") or (w * 0.4, h * 0.3)
        bx, by = int(max(24, min(w - 424, ax + 18))), int(max(72, min(h - 90, ay - 46)))
        lbl = str(ev.get("type", "SMASH")).upper()
        ct, cb = (True, True, False, False), (False, False, True, True)
        d.rounded_rectangle([bx, by, bx + 124, by + 22], 5, (*KOR_T, k), corners=ct)
        d.text((bx + 62, by + 11), lbl, (255, 255, 255, k), f["b10"], anchor="mm")
        d.rounded_rectangle([bx, by + 22, bx + 124, by + 54], 5, (14, 16, 20, int(230 * a)), corners=cb)
        spd = str(int(round(float(ev.get("speed_kmh", 0)))))
        d.text((bx + 68, by + 38), spd, (255, 255, 255, k), f["b22"], anchor="rm")
        d.text((bx + 73, by + 40), "KM/H", (148, 163, 184, k), f["r10"], anchor="lm")
    _top_bars(d, f, frame_data, w)
    out = np.asarray(Image.alpha_composite(base, ov).convert("RGB"))
    return np.asarray(cv2.cvtColor(out, cv2.COLOR_RGB2BGR), dtype=np.uint8)


def render(video_path: str, telemetry_path: str, out_mp4: str) -> str:
    """Render annotated broadcast MP4 with H.264 video and muxed AAC audio."""
    data = json.loads(Path(telemetry_path).read_text())
    meta, frms, cap = data["meta"], data["frames"], cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or meta["width"])
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or meta["height"])
    fps = float(cap.get(cv2.CAP_PROP_FPS) or meta["fps"])
    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    enc = "-map 0:v:0 -map 1:a? -c:v libx264 -crf 18 -preset medium -pix_fmt yuv420p"
    enc += " -c:a aac -b:a 192k -shortest"
    pre = f"ffmpeg -y -f rawvideo -pix_fmt bgr24 -s {w}x{h} -r {fps:.3f} -i - -i"
    cmd = [*pre.split(), video_path, *enc.split(), out_mp4]
    p, n = subprocess.PIPE, subprocess.DEVNULL
    with subprocess.Popen(cmd, stdin=p, stdout=n, stderr=p) as proc:
        fonts, idx = load_fonts(), 0
        while (res := cap.read())[0]:
            fd = frms[idx] if idx < len(frms) else (frms[-1] if frms else {})
            if proc.stdin:
                proc.stdin.write(render_frame(np.asarray(res[1], dtype=np.uint8), fd, meta, fonts).tobytes())
            idx += 1
        cap.release()
        if proc.stdin:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed (code {proc.returncode})")
    return out_mp4
