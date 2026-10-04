# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "matplotlib"]
# ///
"""Does the skeleton's head move as the notes say, for nods and head turns?

Head rotation relative to the torso = neck joint rotation composed with head joint rotation
(SMPL joints 12 and 15, body_pose rows 11 and 14), as Euler angles: pitch (about x, nodding),
yaw (about y, turning). Per NOD / HEAD_TURN moment: the range (max - min, degrees) of pitch and
yaw inside the annotated window [start, end + 1) s, the same within 5 s either side, and the
time of peak angular speed of the behavior's own angle relative to the window (chance level: window
length over the searched span, which is +-5 s clipped at the recording ends). Also whether the
behavior's own angle moved more than the other angle inside the window. Control: one
random same-length window per moment from the same recording, at least 5 s from any moment of
that category (lib/seamless.py). Also the
number of direction reversals of the behavior's own angle inside the window (peaks plus troughs of
the 5-frame-median-smoothed trace with prominence >= 2 degrees), per second, and the most reversals
in any one second of the window (burst), the latter also at minimum swings of 1, 2, 4 and 6 degrees. Outputs: tables/moments.csv,
figures/range.png/pdf, figures/peak.png/pdf, figures/reversals.png/pdf, results.json, run.json.

    uv run analyses/head_alignment.py --out ../docs/reports/<date>-head-alignment/
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS, PAD, wilson, windows  # noqa: E402

NECK, HEAD = 11, 14  # body_pose rows (joint index - 1)
ANGLE = {"NOD": "pitch", "HEAD_TURN": "yaw"}  # the angle each behavior should move
THRESH = (5, 10, 15, 20)  # degrees
REV_THRESH = (0.5, 1, 1.5, 2)  # reversals per second
MIN_SWING = 2  # degrees a swing must reach to count as a reversal (default; --min-swing)
SWING_SWEEP = (1, 2, 4, 6)  # burst rates are also reported at these minimum swings


def burst(x, swing=None):
    """Most direction reversals in any one-second stretch of the trace (same peaks as reversals)."""
    swing = MIN_SWING if swing is None else swing
    x = median_filter(np.nan_to_num(x, nan=np.nanmedian(x)), 5)
    idx = np.sort(np.concatenate([find_peaks(x, prominence=swing)[0], find_peaks(-x, prominence=swing)[0]]))
    return int(max((np.sum((idx >= i) & (idx < i + FPS)) for i in idx), default=0))


def reversals(x):
    """Direction reversals of a trace: peaks plus troughs of the 5-frame-median-smoothed trace
    with prominence >= MIN_SWING degrees. NaNs are filled with the trace median."""
    x = median_filter(np.nan_to_num(x, nan=np.nanmedian(x)), 5)
    return len(find_peaks(x, prominence=MIN_SWING)[0]) + len(find_peaks(-x, prominence=MIN_SWING)[0])


def head_angles(pose_dir):
    """(pitch, yaw) of the head relative to the torso in degrees, per frame; NaN where invalid."""
    bp = np.load(pose_dir / "body_pose.npy")
    valid = np.load(pose_dir / "is_valid.npy")
    rot = R.from_rotvec(bp[:, NECK]) * R.from_rotvec(bp[:, HEAD])
    eul = rot.as_euler("xyz", degrees=True)
    eul[~valid] = np.nan
    return eul[:, 0], eul[:, 1]


def main():
    global MIN_SWING
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--moments", type=Path, default=D / "seamless_behaviors.jsonl")
    ap.add_argument("--annotations", type=Path, default=D / "seamless_annotations")
    ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-swing", type=float, default=MIN_SWING, help="degrees a swing must reach to count as a reversal")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="first 10 recordings only")
    a = ap.parse_args()
    MIN_SWING = a.min_swing
    t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    by_rec = collections.defaultdict(lambda: collections.defaultdict(list))  # rec -> cat -> [(s, variants)]
    for l in open(a.moments):
        r = json.loads(l)
        f, s = r["id"].split("@")
        for cat in ANGLE:
            v = [b["variant"] for b in r["behaviors"] if b["category"] == cat]
            if v:
                by_rec[f][cat].append((int(s), v))
    if a.smoke:
        by_rec = dict(list(by_rec.items())[:10])

    rows, missing = [], []
    for f, cats in by_rec.items():
        pd = a.poses / f
        if not (pd / "translation.npy").exists():
            missing.append(f)
            continue
        pitch, yaw = head_angles(pd)
        n = len(pitch)
        t = np.arange(n) / FPS
        for cat, ms in cats.items():
            own = pitch if ANGLE[cat] == "pitch" else yaw
            speed = np.abs(np.gradient(own, 1 / FPS))  # deg/s
            for kind, s, e, v in windows(ms, a.annotations / "3P-V" / f"{f}.json", n, rng, cat):
                w = slice(s * FPS, e * FPS)
                near = slice(max(0, (s - PAD) * FPS), min(n, (e + PAD) * FPS))
                if np.isnan(own[w]).all() or np.isnan(own[near]).all():
                    continue
                rng_ = lambda x: float(np.nanmax(x) - np.nanmin(x))
                k = near.start + int(np.nanargmax(speed[near]))
                tk = t[k]
                off = 0.0 if s <= tk < e else (tk - s if tk < s else tk - e)
                rows.append({"file_id": f, "category": cat, "kind": kind, "start": s, "end": e,
                             "variants": " | ".join(v),
                             "pitch_range_window": round(rng_(pitch[w]), 1), "yaw_range_window": round(rng_(yaw[w]), 1),
                             "pitch_range_near": round(rng_(pitch[near]), 1), "yaw_range_near": round(rng_(yaw[near]), 1),
                             "peak_speed_deg_s": round(float(speed[k]), 1), "t_peak": round(float(tk), 2),
                             "span_s": round((near.stop - near.start) / FPS, 2),
                             "rev_window": reversals(own[w]), "rev_per_s_window": round(reversals(own[w]) / (e - s), 2),
                             "burst_1s_window": burst(own[w]),
                             **{f"burst_1s_window_swing{sw}": burst(own[w], sw) for sw in SWING_SWEEP},
                             "peak_offset_s": round(float(off), 2)})
        print(f"{len(rows)} rows, {f}", flush=True)

    with open(a.out / "tables" / "moments.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)

    res = {"recordings": len(by_rec), "recordings_missing_skeleton": len(missing)}
    for cat, ang in ANGLE.items():
        A_ = [r for r in rows if r["category"] == cat and r["kind"] == cat]
        C = [r for r in rows if r["category"] == cat and r["kind"] == "control"]
        other = "yaw" if ang == "pitch" else "pitch"
        d = {"moments": sum(len(c[cat]) for c in by_rec.values()), "scored": len(A_), "control_scored": len(C),
             "angle": ang,
             "median_range_window": {f"{nm}_{g}": float(np.median([r[f"{g}_range_window"] for r in S]))
                                     for nm, S in (("annotated", A_), ("control", C)) for g in (ang, other)}}
        for th in THRESH:
            for nm, S in (("annotated", A_), ("control", C)):
                for col in (f"{ang}_range_window", f"{ang}_range_near"):
                    k = sum(r[col] > th for r in S)
                    d[f"{nm}_{col}_over_{th}"] = {"rate": round(k / len(S), 3), "ci95": wilson(k, len(S)), "k": k}
        d["own_angle_moves_more_than_other_in_window"] = {
            nm: round(sum(r[f"{ang}_range_window"] > r[f"{other}_range_window"] for r in S) / len(S), 3)
            for nm, S in (("annotated", A_), ("control", C))}
        offs = np.array([r["peak_offset_s"] for r in A_])
        L = np.array([r["end"] - r["start"] for r in A_])
        span = np.array([r["span_s"] for r in A_])  # +-PAD, clipped at the recording ends
        chance = float(np.mean(L / span))  # if the peak fell uniformly in the searched span
        d["median_rev_per_s_window"] = {nm: float(np.median([r["rev_per_s_window"] for r in S]))
                                        for nm, S in (("annotated", A_), ("control", C))}
        for th in REV_THRESH:
            for nm, S in (("annotated", A_), ("control", C)):
                k = sum(r["rev_per_s_window"] >= th for r in S)
                d[f"{nm}_rev_per_s_window_at_least_{th}"] = {"rate": round(k / len(S), 3), "ci95": wilson(k, len(S)), "k": k}
        for th in (2, 3, 4):
            for nm, S in (("annotated", A_), ("control", C)):
                k = sum(r["burst_1s_window"] >= th for r in S)
                d[f"{nm}_burst_1s_window_at_least_{th}"] = {"rate": round(k / len(S), 3), "ci95": wilson(k, len(S)), "k": k}
        d["burst_1s_window_swing_sweep"] = {
            f"swing_{sw}_at_least_{th}": {nm: round(sum(r[f"burst_1s_window_swing{sw}"] >= th for r in S) / len(S), 3)
                                         for nm, S in (("annotated", A_), ("control", C))}
            for sw in SWING_SWEEP for th in (2, 3)}
        d["peak_speed_offset"] = {"inside_window": round(float((offs == 0).mean()), 3),
                                  "chance_inside": round(chance, 3),
                                  "ratio_to_chance": round(float((offs == 0).mean()) / chance, 2),
                                  "median_window_s": float(np.median(L)),
                                  "early": round(float((offs < 0).mean()), 3), "late": round(float((offs > 0).mean()), 3),
                                  "median_s_when_outside": round(float(np.median(offs[offs != 0])), 2) if (offs != 0).any() else None}
        res[cat] = d
    (a.out / "results.json").write_text(json.dumps(res, indent=1))

    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=False)
    bins = np.arange(0, 62, 2)
    for ax, (cat, ang) in zip(axes, ANGLE.items()):
        A_ = [r[f"{ang}_range_window"] for r in rows if r["category"] == cat and r["kind"] == cat]
        C = [r[f"{ang}_range_window"] for r in rows if r["category"] == cat and r["kind"] == "control"]
        ax.hist(np.clip(A_, 0, 60), bins, alpha=0.6, label=f"annotated {cat.lower().replace('_', ' ')} (n={len(A_)})")
        ax.hist(np.clip(C, 0, 60), bins, alpha=0.6, label=f"random window (n={len(C)})")
        ax.set_xlabel(f"head {ang} range in the window (degrees, 60 = 60 or more)"); ax.legend()
    axes[0].set_ylabel("moments")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"range.{ext}", dpi=200)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, (cat, ang) in zip(axes, ANGLE.items()):
        offs = [r["peak_offset_s"] for r in rows if r["category"] == cat and r["kind"] == cat]
        ax.hist(offs, np.arange(-PAD, PAD + 0.25, 0.25))
        ax.set_xlabel(f"{cat.lower().replace('_', ' ')}: peak {ang} speed, s outside the window (0 = inside)")
    axes[0].set_ylabel("moments")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"peak.{ext}", dpi=200)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    bins = np.arange(-0.5, 7.5, 1)
    for ax, (cat, ang) in zip(axes, ANGLE.items()):
        A_ = [r["burst_1s_window"] for r in rows if r["category"] == cat and r["kind"] == cat]
        C = [r["burst_1s_window"] for r in rows if r["category"] == cat and r["kind"] == "control"]
        ax.hist(np.clip(A_, 0, 6), bins, alpha=0.6, label=f"annotated {cat.lower().replace('_', ' ')} (n={len(A_)})")
        ax.hist(np.clip(C, 0, 6), bins, alpha=0.6, label=f"random window (n={len(C)})")
        ax.set_xlabel(f"most head {ang} reversals in any 1 s of the window (6 = 6 or more)"); ax.legend()
    axes[0].set_ylabel("moments")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"reversals.{ext}", dpi=200)

    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({
        "argv": sys.argv, "commit": git("rev-parse", "HEAD"), "moments": str(a.moments),
        "annotations": str(a.annotations), "poses": str(a.poses), "seed": a.seed, "min_swing": a.min_swing,
        "missing_skeleton": missing, "seconds": round(time.time() - t0, 1)}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
