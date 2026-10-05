# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib", "pillow"]
# ///
"""Render pose windows from the labeling dataset as stick-figure strips or GIFs (plan step 2).

Reads frames.npy and windows.csv from --windows. A strip is 8 evenly spaced frames, front view
(x right, y up) with the side view (z right) underneath; a GIF plays the window at 10 fps.

    uv run analyses/render_strips.py --windows <dir> --ids V00_..@13.5:masked --out <dir>
    uv run analyses/render_strips.py --windows <dir> --ids ... --gif --out <dir>
"""
import argparse, csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]  # SMPL-X body
TIPS = {"left": (20, [60, 61, 62, 63, 64]), "right": (21, [65, 66, 67, 68, 69])}
NOSE = 55
FPS = 30


def load(windows):
    F = np.load(windows / "frames.npy", mmap_mode="r")
    rows = {r["window_id"]: r for r in csv.DictReader(open(windows / "windows.csv"))}
    return F, rows


def window_joints(F, r):
    o, n = int(r["frame_offset"]), int(r["n_frames"])
    return np.asarray(F[o:o + n, 156:]).astype(np.float32).reshape(n, 70, 3)


def draw(ax, j, view):
    x = j[:, 0] if view == "front" else j[:, 2]
    y = -j[:, 1]
    for c in range(1, 22):
        ax.plot([x[c], x[PARENTS[c]]], [y[c], y[PARENTS[c]]], "k-", lw=1.4)
    for col, (w, tips) in zip("br", TIPS.values()):
        for t in tips:
            ax.plot([x[w], x[t]], [y[w], y[t]], col + "-", lw=0.8)
    ax.plot(x[NOSE], y[NOSE], "o", c="orange", ms=3)
    ax.set_aspect("equal"); ax.axis("off")


def limits(J):
    lo, hi = J.reshape(-1, 3).min(0), J.reshape(-1, 3).max(0)
    return (lo[0] - .1, hi[0] + .1), (-hi[1] - .1, -lo[1] + .1), (lo[2] - .1, hi[2] + .1)


def strip(J, title, path):
    idx = np.linspace(0, len(J) - 1, 8).astype(int)
    xl, yl, zl = limits(J)
    fig, axes = plt.subplots(2, 8, figsize=(16, 6))
    for k, f in enumerate(idx):
        for row, view, lim in ((0, "front", xl), (1, "side", zl)):
            ax = axes[row, k]
            draw(ax, J[f], view)
            ax.set_xlim(lim); ax.set_ylim(yl)
            if row == 0:
                ax.set_title(f"{f / FPS:.1f} s", fontsize=9)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def gif(J, title, path, fps=10):
    xl, yl, zl = limits(J)
    fig, axes = plt.subplots(1, 2, figsize=(5, 3.2))
    fig.suptitle(title, fontsize=8)

    def frame(f):
        for ax, view, lim in ((axes[0], "front", xl), (axes[1], "side", zl)):
            ax.cla(); draw(ax, J[f], view); ax.set_xlim(lim); ax.set_ylim(yl)
        axes[0].set_title(f"{f / FPS:.1f} s", fontsize=8)
    step = FPS // fps
    anim = FuncAnimation(fig, frame, frames=range(0, len(J), step))
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--windows", type=Path, default=Path("~/Documents/research/backbone_data/seamless_windows").expanduser())
    ap.add_argument("--ids", nargs="+", required=True, help="window_id values from windows.csv")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--blind", action="store_true", help="title is the file name only, not the label")
    ap.add_argument("--names", nargs="*", help="output file stems, one per id (default: the id)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    F, rows = load(a.windows)
    names = a.names or [i.replace(":", "_") for i in a.ids]
    for wid, name in zip(a.ids, names):
        r = rows[wid]
        J = window_joints(F, r)
        title = name if a.blind else f"{wid}  {r['categories'] or '(masked)'}  {r['annotation'][:90]}"
        if a.gif:
            gif(J, title, a.out / f"{name}.gif")
        else:
            strip(J, title, a.out / f"{name}.png")
        print(name, flush=True)


if __name__ == "__main__":
    main()
