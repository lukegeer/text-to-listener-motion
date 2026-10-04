# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch", "smplx", "matplotlib"]
# ///
"""Check that Seamless's annotated moments line up with its SMPL-H skeleton.

Poses one recording's SMPL-H joint angles through the SMPL-X neutral model (same 22 body and
30 hand joints; SMPL-H itself is not on this machine) to get joint positions, then draws
(a) stick figures across one annotated moment and (b) right/left index fingertip distance to
the nose and lower lip over the whole recording, with every 3P-V moment shaded.

    uv run scripts/analyses/skeleton_check.py \
        --pose-dir ~/Documents/research/backbone_data/seamless_pose/<file_id> \
        --annotations ~/Documents/research/backbone_data/seamless_annotations/3P-V/<file_id>.json \
        --model ~/smplx/SMPLX_NEUTRAL.npz \
        --moment 40 --out <dir>
"""
import argparse, json, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import smplx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import FPS  # noqa: E402

NOSE, LIP, R_INDEX, L_INDEX = 55, 116, 72, 67  # smplx joint order: 55 body/hand, 21 extra, 51 face landmarks


def joints(pose_dir, model_path, chunk=2000, frames=None):
    p = {n: np.load(pose_dir / f"{n}.npy") for n in
         ["body_pose", "global_orient", "left_hand_pose", "right_hand_pose", "is_valid"]}
    if frames is not None:
        p = {n: v[frames] for n, v in p.items()}
    # flat_hand_mean: Seamless hand angles look absolute (mean pose is already curled)
    model = smplx.SMPLX(model_path=str(model_path), use_pca=False, flat_hand_mean=True)
    out = []
    for i in range(0, len(p["body_pose"]), chunk):
        b = slice(i, i + chunk)
        n = len(p["body_pose"][b])
        z = lambda k: torch.zeros(n, k)
        with torch.no_grad():
            j = model(global_orient=torch.tensor(p["global_orient"][b]),
                      body_pose=torch.tensor(p["body_pose"][b]).reshape(n, -1),
                      left_hand_pose=torch.tensor(p["left_hand_pose"][b]).reshape(n, -1),
                      right_hand_pose=torch.tensor(p["right_hand_pose"][b]).reshape(n, -1),
                      betas=z(10), expression=z(10), jaw_pose=z(3), leye_pose=z(3),
                      reye_pose=z(3), transl=z(3)).joints
        out.append(j.numpy())
    return np.concatenate(out), p["is_valid"], model.parents[:22].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-dir", type=Path, required=True)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--moment", type=int, required=True, help="start_ts (s) of the moment to draw")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    J, valid, parents = joints(a.pose_dir.expanduser(), a.model.expanduser())
    assert J.shape[1] == 127, J.shape
    moments = [json.loads(l) for l in open(a.annotations.expanduser())]
    m = next(x for x in moments if x["start_ts"] == a.moment)
    t = np.arange(len(J)) / FPS
    d = {f"{h} index to {f}": np.linalg.norm(J[:, hi] - J[:, fi], axis=1) * 100
         for h, hi in [("right", R_INDEX), ("left", L_INDEX)] for f, fi in [("nose", NOSE), ("lip", LIP)]}
    for v in d.values():
        v[~valid] = np.nan

    fig = plt.figure(figsize=(12, 7))
    # (a) stick figures from 1 s before to 1 s after the moment, camera view (x right, y down)
    s0, s1 = max(0, (m["start_ts"] - 1) * FPS), min(len(J), (m["end_ts"] + 2) * FPS)
    frames = np.linspace(s0, s1 - 1, 6).astype(int)
    for k, f in enumerate(frames):
        ax = fig.add_subplot(2, 6, k + 1)
        x, y = J[f, :, 0], -J[f, :, 1]
        for c in range(1, 22):
            ax.plot([x[c], x[parents[c]]], [y[c], y[parents[c]]], "k-", lw=1.5)
        ax.plot(x[[21, R_INDEX]], y[[21, R_INDEX]], "r-", lw=2)
        ax.plot(x[[20, L_INDEX]], y[[20, L_INDEX]], "b-", lw=2)
        ax.plot(x[NOSE], y[NOSE], "o", c="orange", ms=4)
        ax.set_title(f"{f / FPS:.1f} s", fontsize=9)
        ax.set_aspect("equal"); ax.axis("off")
    # (b) fingertip-to-face distance across the recording
    ax = fig.add_subplot(2, 1, 2)
    for (k, v), st in zip(d.items(), ["r-", "r:", "b-", "b:"]):
        ax.plot(t, v, st, lw=0.8, label=k)
    for x in moments:
        ax.axvspan(x["start_ts"], x["end_ts"] + 1, color="0.85" if x is not m else "gold", zorder=0)
    ax.set_ylim(0, 60); ax.set_xlabel("time (s)"); ax.set_ylabel("distance (cm)")
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    fig.suptitle(f"{a.pose_dir.name} @ {m['start_ts']}-{m['end_ts']} s: {m['annotation']}", fontsize=9, wrap=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / f"skeleton_check.{ext}", dpi=150)

    w = slice(m["start_ts"] * FPS, (m["end_ts"] + 1) * FPS)
    lo = max(0, (m["start_ts"] - 3) * FPS)
    for k, v in d.items():
        near = v[lo:(m["end_ts"] + 4) * FPS]
        tmin = (lo + np.nanargmin(near)) / FPS
        print(f"{k}: min in moment {np.nanmin(v[w]):.1f} cm, min within 3 s {np.nanmin(near):.1f} cm "
              f"at {tmin:.1f} s, median whole recording {np.nanmedian(v):.1f} cm")


if __name__ == "__main__":
    main()
