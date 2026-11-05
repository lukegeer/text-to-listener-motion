# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Cut the pilot v2 clips with ffmpeg, two crops per clip from the dataset's 2D keypoints (COCO wholebody, pixel x y
confidence per frame): head.mp4, a square around the nose 1.6 shoulder widths wide scaled to 448 px, and body.mp4, the
upper body from the top of the head to the hips scaled to 768 px tall. 15 fps, at most --max-s seconds from the start
of the annotated moment, 0.5 s pad before. Writes <dir>/clips/<clip>_{head,body}.mp4.

    uv run analyses/vlm_cut_head.py --dir ~/Documents/research/backbone_data/vlm_pilot2/
"""
import argparse, csv, subprocess
from pathlib import Path

import numpy as np

NOSE, LSH, RSH, LHIP, RHIP = 0, 5, 6, 11, 12
FPS = 30


def crop(k, s, e, mode):
    """x, y, w, h in pixels, even, inside the 1080 x 1920 frame; keypoints over the clip's frames with confidence over 0.5"""
    f = k[int(s * FPS):int(e * FPS)]
    ok = lambda i: f[:, i, 2] > 0.5  # noqa: E731
    nose = f[ok(NOSE), NOSE, :2].mean(0) if ok(NOSE).any() else np.array([540.0, 500.0])
    sw = np.abs(f[ok(LSH) & ok(RSH), LSH, 0] - f[ok(LSH) & ok(RSH), RSH, 0]).mean() if (ok(LSH) & ok(RSH)).any() else 250.0
    if mode == "head":
        w = h = 1.6 * sw; cx, cy = nose
    else:
        mh = ok(LHIP) & ok(RHIP)
        hip = f[mh][:, [LHIP, RHIP], 1].mean() if mh.any() else nose[1] + 2.6 * sw
        top = nose[1] - 1.1 * sw; h = hip - top + 0.3 * sw; w = h * 9 / 16; cx, cy = nose[0], top + h / 2
    x, y = int(max(0, min(1080 - w, cx - w / 2))), int(max(0, min(1920 - h, cy - h / 2)))
    w, h = int(min(w, 1080 - x)) // 2 * 2, int(min(h, 1920 - y)) // 2 * 2
    return x, y, w, h


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--video", type=Path, default=Path("~/Documents/research/backbone_data/seamless_video").expanduser())
    ap.add_argument("--max-s", type=float, default=5.0)
    a = ap.parse_args()
    (a.dir / "clips").mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(a.dir / "clips.csv")))
    kp = {}
    for r in rows:
        fid = r["file_id"]
        if not (a.video / f"{fid}.mp4").exists():
            print(r["clip"], "no video", flush=True); continue
        if fid not in kp:
            kp[fid] = np.load(a.video / f"{fid}_keypoints.npy", mmap_mode="r")
        s0 = max(0.0, float(r["start_s"]) - 0.5); e0 = min(float(r["end_s"]), float(r["start_s"]) + a.max_s)
        for mode, scale in (("head", "scale=448:448"), ("body", "scale=-2:768")):
            x, y, w, h = crop(kp[fid], s0, e0, mode)
            out = a.dir / "clips" / f"{r['clip']}_{mode}.mp4"
            if out.exists():
                continue
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{s0:.2f}", "-to", f"{e0:.2f}", "-i", str(a.video / f"{fid}.mp4"),
                            "-vf", f"crop={w}:{h}:{x}:{y},{scale},fps=15", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)], check=True)
        print(r["clip"], r["label"], f"{e0 - s0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
