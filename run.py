"""CLI entry point for the badminton broadcast CV & rendering pipeline."""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import render
import vision

DEFAULT_URL = "https://www.youtube.com/watch?v=u8NxzdugCDo"
FMT = "299+140/bestvideo[height<=1080][fps>=50]+bestaudio/best[height<=1080]"


def main() -> None:
    """Download clip if missing, run CV analysis, and render broadcast MP4."""
    ap = argparse.ArgumentParser(description="Badminton broadcast CV pipeline")
    ap.add_argument("--input", default="data/rally.mp4")
    ap.add_argument("--output", default="output/badminton_broadcast.mp4")
    for k, v in (("--url", DEFAULT_URL), ("--start", "0:04"), ("--end", "0:20")):
        ap.add_argument(k, default=v)
    args = ap.parse_args()
    in_path = Path(args.input)
    if not in_path.exists():
        in_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["yt-dlp", "-f", FMT, "--merge-output-format", "mp4"]
        cmd += ["--download-sections", f"*{args.start}-{args.end}", "-o", str(in_path)]
        subprocess.run([*cmd, args.url], check=True)
    t0 = time.perf_counter()
    tel_path = str(Path(args.output).parent / "telemetry.json")
    data = vision.analyze(str(in_path), tel_path)
    out_mp4 = render.render(str(in_path), tel_path, args.output)
    meta, p = (m := data.get("meta", {})), m.get("perf", {})
    dur = float(meta.get("total_frames") or 0) / float(meta.get("fps") or 60.0)
    base = Path(__file__).resolve().parent
    loc = sum(len((base / f).read_text().splitlines()) for f in ("vision.py", "render.py", "run.py"))
    print(f"Output: {out_mp4} | Clip: {dur:.2f}s | Time: {time.perf_counter() - t0:.2f}s")
    print(
        f"RSS/Peak: {p.get('rss_mb', 0):.1f}/{p.get('peak_rss_mb', 0):.1f} MB | Warmup: {p.get('warmup_ms', 0):.1f} ms"
    )
    print(f"P50/P95: {p.get('p50_ms', 0):.1f}/{p.get('p95_ms', 0):.1f} ms | LOC: {loc}")


if __name__ == "__main__":
    main()
