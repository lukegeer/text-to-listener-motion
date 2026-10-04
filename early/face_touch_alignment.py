# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch", "smplx", "matplotlib"]
# ///
"""Does the skeleton show each annotated face touch, and when?

For every FACE_TOUCH moment in the behavior labels, pose the recording's SMPL-H angles (via
skeleton_check.joints, SMPL-X neutral) and take the closest any fingertip of the named hand
(both hands if no side) gets to any face point (nose, eyes, ears, 51 face landmarks), inside
the annotated window [start_ts, end_ts + 1) s and within 5 s either side. Control: one random
window of the same length per moment, same recording, at least 5 s from any face-touch moment.
Outputs: tables/moments.csv, figures/distance.png/pdf, figures/onset.png/pdf, results.json, run.json.

    uv run analyses/face_touch_alignment.py --out ../docs/reports/<date>-skeleton-alignment/
"""
import argparse, collections, csv, json, math, subprocess, sys, time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from skeleton_check import FPS, joints

D = Path("~/Documents/research/backbone_data").expanduser()
TIPS = {"left": list(range(66, 71)), "right": list(range(71, 76))}
FACE = list(range(55, 60)) + list(range(76, 127))
PAD = 5  # s searched either side of the window
THRESH = (10, 15, 20)  # cm


def wilson(k, n, z=1.96):
    if n == 0:
        return [math.nan, math.nan]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def side_of(variants):
    sides = {s for v in variants for s in ("right", "left") if s in v.split(" · ")}
    return sides.pop() if len(sides) == 1 else "both"


def min_dist(J, valid, tips):
    """Per frame, closest fingertip-to-face distance in cm (NaN where tracking is invalid)."""
    d = np.linalg.norm(J[:, tips, None] - J[:, None, FACE], axis=-1).min(axis=(1, 2)) * 100
    d[~valid] = np.nan
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--moments", type=Path, default=D / "seamless_behaviors.jsonl")
    ap.add_argument("--annotations", type=Path, default=D / "seamless_annotations")
    ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--model", type=Path,
                    default=Path("~/smplx/SMPLX_NEUTRAL.npz").expanduser())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="first 10 face-touch moments only")
    a = ap.parse_args()
    t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    by_rec = collections.defaultdict(list)
    for l in open(a.moments):
        r = json.loads(l)
        v = [b["variant"] for b in r["behaviors"] if b["category"] == "FACE_TOUCH"]
        if v:
            f, s = r["id"].split("@")
            by_rec[f].append((int(s), v))
    if a.smoke:
        by_rec = dict([kv for kv in by_rec.items() if (a.poses / kv[0] / "translation.npy").exists()][:10])

    rows, missing = [], []
    for f, ms in by_rec.items():
        pd = a.poses / f
        if not (pd / "translation.npy").exists():  # fetched last
            missing.append(f)
            continue
        ends = {}
        for l in open(a.annotations / "3P-V" / f"{f}.json"):
            x = json.loads(l)
            ends.setdefault(x["start_ts"], x["end_ts"])
        n = len(np.load(pd / "is_valid.npy"))
        busy = np.zeros(n, bool)  # frames within PAD of any face-touch moment
        for s, _ in ms:
            busy[max(0, (s - PAD) * FPS):(ends[s] + 1 + PAD) * FPS] = True
        wins = []  # (kind, start, end, side, variants) in seconds
        for s, v in ms:
            e = ends[s] + 1
            wins.append(("touch", s, e, side_of(v), v))
            L = (e - s) * FPS
            ok = [i for i in range(PAD * FPS, n - L - PAD * FPS, FPS) if not busy[i:i + L].any()]
            if ok:
                c = int(rng.choice(ok)) // FPS
                wins.append(("control", c, c + e - s, side_of(v), v))
        frames = np.unique(np.concatenate([np.arange(max(0, (s - PAD) * FPS), min(n, (e + PAD) * FPS))
                                           for _, s, e, _, _ in wins]))
        J, valid, _ = joints(pd, a.model, frames=frames)
        pos = {fr: i for i, fr in enumerate(frames)}
        for kind, s, e, side, v in wins:
            tips = TIPS["left"] + TIPS["right"] if side == "both" else TIPS[side]
            near = [pos[i] for i in range(max(0, (s - PAD) * FPS), min(n, (e + PAD) * FPS))]
            d = min_dist(J[near], valid[near], tips)
            t = frames[near] / FPS
            inw = (t >= s) & (t < e)
            if np.isnan(d).all() or np.isnan(d[inw]).all():
                continue
            k = np.nanargmin(d)
            off = 0.0 if s <= t[k] < e else (t[k] - s if t[k] < s else t[k] - e)
            under = np.flatnonzero(d < 15)
            onset = float(t[under[0]] - s) if len(under) else math.nan
            rows.append({"file_id": f, "kind": kind, "start": s, "end": e, "side": side,
                         "variants": " | ".join(v), "min_window_cm": round(float(np.nanmin(d[inw])), 1),
                         "min_near_cm": round(float(d[k]), 1), "t_closest": round(float(t[k]), 2),
                         "offset_s": round(float(off), 2), "onset_s": round(onset, 2)})
        print(f"{len(rows)} rows, {f}", flush=True)

    with open(a.out / "tables" / "moments.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    T = [r for r in rows if r["kind"] == "touch"]
    C = [r for r in rows if r["kind"] == "control"]
    res = {"moments": sum(len(m) for m in by_rec.values()), "recordings": len(by_rec),
           "recordings_missing_skeleton": len(missing), "touch_scored": len(T), "control_scored": len(C)}
    for th in THRESH:
        for name, R in (("touch", T), ("control", C)):
            for col in ("min_window_cm", "min_near_cm"):
                k = sum(r[col] < th for r in R)
                res[f"{name}_{col}_under_{th}"] = {"rate": round(k / len(R), 3), "ci95": wilson(k, len(R)), "k": k}
    hit = [r for r in T if r["min_near_cm"] < 15]
    offs = np.array([r["offset_s"] for r in hit])
    res["offset_of_closest_approach_hits_under_15cm"] = {
        "n": len(hit), "inside_window": round(float((offs == 0).mean()), 3),
        "early": round(float((offs < 0).mean()), 3), "late": round(float((offs > 0).mean()), 3),
        "median_s_when_outside": round(float(np.median(offs[offs != 0])), 2) if (offs != 0).any() else None}
    on = np.array([r["onset_s"] for r in hit])
    res["onset_hits_under_15cm"] = {"n": len(hit), "median_s": round(float(np.median(on)), 2),
                                    "iqr_s": [round(float(q), 2) for q in np.percentile(on, [25, 75])],
                                    "before_start": round(float((on < 0).mean()), 3)}
    res["onset_hits_under_15cm"]["already_near_at_search_start"] = int((on <= -PAD + 0.01).sum())
    late = on[on > -PAD + 0.01]
    res["onset_hits_under_15cm"]["median_s_excluding_those"] = round(float(np.median(late)), 2)
    res["onset_hits_under_15cm"]["within_2s_excluding_those"] = round(float((np.abs(late) <= 2).mean()), 3)
    res["touch_min_window_cm_under_15_by_side"] = {
        sd: {"n": len(R), "rate": round(sum(r["min_window_cm"] < 15 for r in R) / len(R), 3)}
        for sd in ("right", "left", "both") for R in [[r for r in T if r["side"] == sd]] if R}
    res["median_min_window_cm"] = {"touch": float(np.median([r["min_window_cm"] for r in T])),
                                   "control": float(np.median([r["min_window_cm"] for r in C]))}
    (a.out / "results.json").write_text(json.dumps(res, indent=1))

    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.arange(0, 80, 2.5)
    ax.hist([r["min_window_cm"] for r in T], bins, alpha=0.6, label=f"annotated face touch (n={len(T)})")
    ax.hist([r["min_window_cm"] for r in C], bins, alpha=0.6, label=f"random window, same recording (n={len(C)})")
    ax.set_xlabel("closest fingertip-to-face distance in the window (cm)"); ax.set_ylabel("moments"); ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"distance.{ext}", dpi=200)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(on, np.arange(-PAD, PAD + 3.25, 0.25))
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("hand first within 15 cm of face, seconds after annotated start")
    ax.set_ylabel(f"face touches within 15 cm (n={len(hit)})")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"onset.{ext}", dpi=200)

    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({
        "argv": sys.argv, "commit": git("rev-parse", "HEAD"), "moments": str(a.moments),
        "annotations": str(a.annotations), "poses": str(a.poses), "model": str(a.model), "seed": a.seed,
        "missing_skeleton": missing, "seconds": round(time.time() - t0, 1)}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
