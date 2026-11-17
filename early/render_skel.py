# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "matplotlib"]
# ///
"""Stick-figure videos of listener diffuser demo clips, real beside one or more checkpoints, when the GPU machine cannot render meshes.

Each clip id has <id>_gt.npz (real) and <id>_gen.npz per checkpoint directory (amuse_finetune.py --demo output, EMAGE
layout: poses (n, 165) axis-angle, 30 fps). Joints come from forward kinematics over the SMPL-X template joints and
parents in --skel (J and parents, extracted from SMPLX_NEUTRAL_2020.npz). Panels: one column per source, front view on
top (x right, y up) and side view below (z right, so a nod is a visible tilt of the nose line drawn from the head joint).
Writes <out>/<id>.mp4.

    uv run analyses/render_skel.py --skel ~/Documents/research/backbone_data/demo_cmp/smplx_skel.npz \
        --dirs real=~/Documents/research/backbone_data/demo_cmp/ep190 ep190=~/Documents/research/backbone_data/demo_cmp/ep190 \
               ep200=~/Documents/research/backbone_data/demo_cmp/ep200 --out ~/Documents/research/backbone_data/demo_cmp/videos
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--skel", required=True); ap.add_argument("--dirs", nargs="+", required=True, help="name=dir; the first is drawn from _gt.npz, the others from _gen.npz")
ap.add_argument("--out", required=True); ap.add_argument("--ids", nargs="*", help="clip ids, default every id in the first dir"); ap.add_argument("--fps", type=int, default=30)
a = ap.parse_args()
sk = np.load(a.skel); J, PAR = sk["J"], sk["parents"]; PAR[0] = -1
NJ = 25  # body 0-21, jaw 22, eyes 23-24
HEAD, NOSE = 15, np.array([0, 0, 0.12])
BONES = [(c, PAR[c]) for c in range(1, NJ) if PAR[c] >= 0]


def fk(poses):  # (n, 165) axis-angle -> (n, NJ, 3) joint positions, root fixed at the origin
    n = len(poses); rot = R.from_rotvec(poses[:, :NJ * 3].reshape(-1, 3)).as_matrix().reshape(n, NJ, 3, 3)
    G = np.zeros((n, NJ, 3, 3)); P = np.zeros((n, NJ, 3))
    G[:, 0] = rot[:, 0]
    for j in range(1, NJ):
        p = PAR[j]; G[:, j] = G[:, p] @ rot[:, j]; P[:, j] = P[:, p] + (G[:, p] @ (J[j] - J[p]))
    nose = P[:, HEAD] + np.einsum("nij,j->ni", G[:, HEAD], NOSE)
    return P, nose


dirs = [d.split("=", 1) for d in a.dirs]; dirs = [(k, Path(v).expanduser()) for k, v in dirs]
ids = a.ids or sorted(p.name[:-7] for p in dirs[0][1].glob("*_gt.npz"))
out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
for cid in ids:
    seqs = []
    for i, (name, d) in enumerate(dirs):
        f = d / f"{cid}_{'gt' if i == 0 else 'gen'}.npz"
        P, nose = fk(np.load(f, allow_pickle=True)["poses"]); seqs.append((name, P, nose))
    n = min(len(s[1]) for s in seqs)
    fig, axes = plt.subplots(2, len(seqs), figsize=(3.4 * len(seqs), 7.2)); axes = np.array(axes).reshape(2, -1)
    arts = []
    for c, (name, P, nose) in enumerate(seqs):
        for r, (ix, iy) in enumerate([(0, 1), (2, 1)]):
            ax = axes[r, c]; ax.set_aspect("equal"); ax.set_xlim(-0.55, 0.55); ax.set_ylim(-0.95, 0.85); ax.axis("off")
            if r == 0: ax.set_title(f"{name}  {'front' if r == 0 else 'side'}", fontsize=9)
            else: ax.text(0, 0.85, "side", ha="center", fontsize=8)
            lines = [ax.plot([], [], "-", color="C0", lw=2)[0] for _ in BONES]
            hd = ax.plot([], [], "-", color="C3", lw=3)[0]
            arts.append((lines, hd, P, nose, ix, iy))
    fig.suptitle(cid, fontsize=9); fig.tight_layout()
    w = FFMpegWriter(fps=a.fps)
    with w.saving(fig, out / f"{cid}.mp4", dpi=100):
        for t in range(n):
            for lines, hd, P, nose, ix, iy in arts:
                for ln, (cj, pj) in zip(lines, BONES): ln.set_data([P[t, cj, ix], P[t, pj, ix]], [P[t, cj, iy], P[t, pj, iy]])
                hd.set_data([P[t, HEAD, ix], nose[t, ix]], [P[t, HEAD, iy], nose[t, iy]])
            w.grab_frame()
    plt.close(fig); print(cid, n, "frames", flush=True)
