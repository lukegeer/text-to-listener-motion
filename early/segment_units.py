# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "scikit-learn", "matplotlib"]
# ///
"""Cut every cached Seamless recording into movement units (plan 2026-10-16-codebook, step 1).

Energy per frame: sum of the speeds of wrists, elbows, nose, shoulders and neck relative to the
pelvis, divided by the recording's median shoulder width (shoulder widths per second), smoothed
with a 0.25 s moving average; untracked frames (is_valid false) get zero energy. Units by
hysteresis: a unit starts when the energy crosses --hi and ends at the first frame of a stretch
that stays under --lo for at least --settle s. Units shorter than --min-dur are dropped, units
longer than --max-dur are split at their lowest-energy interior frame until all fit. The two
thresholds are the --hi-pct and --lo-pct percentiles of the energy over --sample recordings
(valid frames). Units with under half their frames tracked are dropped (label_corpus rule).
Per unit: file_id, participant, split (test people from windows.csv), start_s, end_s,
duration_s, peak_energy, valid_frac, the energy share of head (nose), hands (wrists, elbows)
and torso (shoulders, neck), and the 94 features of train_labeler.features + head_rhythm.
Outputs: <units-dir>/units.csv, units_features.npy (float32, one row per csv row) and
units_feature_names.json; under --out: results.json, run.json,
figures/unit_duration_hist.png/pdf, figures/units_per_minute_hist.png/pdf.

    uv run analyses/segment_units.py --out ../docs/reports/<date>-codebook-preview/segment/
    uv run analyses/segment_units.py --smoke --out <scratch> --units-dir <scratch>/units   # 5 recordings
"""
import argparse, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS, participant  # noqa: E402
from train_labeler import features, head_rhythm  # noqa: E402

PART = {"head": [55], "hands": [20, 21, 18, 19], "torso": [16, 17, 12]}  # nose; wrists, elbows; shoulders, neck
PELVIS = 0
SHOULDER = (16, 17)


def energy(J, valid, smooth):
    """Per-frame energy (shoulder widths / s) and per-part energy, both (n,) / (n, 3). J float32 (n, 70, 3)."""
    rel = J - J[:, [PELVIS]]
    sw = float(np.median(np.linalg.norm(J[valid, SHOULDER[0]] - J[valid, SHOULDER[1]], axis=1))) if valid.sum() else 0.0
    sw = max(sw, 1e-3)
    parts = []
    for idx in PART.values():
        v = np.linalg.norm(np.diff(rel[:, idx], axis=0), axis=-1).sum(1) * FPS / sw
        v = np.concatenate([[0.0], v])
        v[~valid] = 0.0
        v[1:][~valid[:-1]] = 0.0  # a speed computed across an untracked frame is not a speed
        parts.append(v)
    parts = np.stack(parts, 1)
    e = parts.sum(1)
    k = np.ones(smooth) / smooth
    return np.convolve(e, k, mode="same"), parts


def runs(mask):
    """(start, end) of each True run in a boolean array, end exclusive."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def cut(e, hi, lo, settle, min_len, max_len):
    """Unit (start, end) frames by hysteresis on the smoothed energy e."""
    settled = np.zeros(len(e), bool)
    for s, t in runs(e < lo):
        if t - s >= settle:
            settled[s:t] = True
    units = []
    for s, t in runs(~settled):
        above = np.flatnonzero(e[s:t] > hi)
        if len(above):
            units.append((s + int(above[0]), t))
    out = []
    stack = units[::-1]
    while stack:
        s, t = stack.pop()
        if t - s < min_len:
            continue
        if t - s > max_len:
            inner = e[s + min_len:t - min_len]
            if len(inner) == 0:
                continue
            m = s + min_len + int(np.argmin(inner))
            stack.append((m, t)); stack.append((s, m))
            continue
        out.append((s, t))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--joints", type=Path, default=D / "seamless_joints")
    ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--units-dir", type=Path, default=D / "seamless_units")
    ap.add_argument("--hi-pct", type=float, default=70, help="high threshold: energy percentile over the sample")
    ap.add_argument("--lo-pct", type=float, default=40, help="low threshold: energy percentile over the sample")
    ap.add_argument("--sample", type=int, default=20, help="recordings used to pick the thresholds")
    ap.add_argument("--smooth", type=float, default=0.25, help="moving average, s")
    ap.add_argument("--settle", type=float, default=0.3, help="time under --lo that ends a unit, s")
    ap.add_argument("--min-dur", type=float, default=0.4, help="s")
    ap.add_argument("--max-dur", type=float, default=6.0, help="s")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="5 recordings only")
    a = ap.parse_args()
    t0 = time.time()
    (a.out / "figures").mkdir(parents=True, exist_ok=True)
    a.units_dir.mkdir(parents=True, exist_ok=True)
    smooth, settle = max(1, int(a.smooth * FPS)), int(round(a.settle * FPS))
    min_len, max_len = int(round(a.min_dur * FPS)), int(round(a.max_dur * FPS))

    test_people = {r["participant"] for r in csv.DictReader(open(a.windows)) if r["split"] == "test"}
    recs = sorted(f.stem for f in a.joints.glob("*.npy"))
    if a.smoke:
        recs = recs[:5]

    def load(f):
        J = np.load(a.joints / f"{f}.npy").astype(np.float32)
        valid = np.load(a.poses / f / "is_valid.npy").astype(bool)
        return J, valid

    rng = np.random.default_rng(a.seed)
    sample = [recs[i] for i in rng.choice(len(recs), min(a.sample, len(recs)), replace=False)]
    pool = []
    for f in sample:
        J, valid = load(f)
        e, _ = energy(J, valid, smooth)
        pool.append(e[valid])
    pool = np.concatenate(pool)
    hi, lo = float(np.percentile(pool, a.hi_pct)), float(np.percentile(pool, a.lo_pct))
    print(f"thresholds from {len(sample)} recordings: hi {hi:.3f} lo {lo:.3f}", flush=True)

    rows, X, names = [], [], None
    per_rec, minutes, frames_in, frames_all = [], 0.0, 0, 0
    t_rec = time.time()
    for ri, f in enumerate(recs):
        J, valid = load(f)
        e, parts = energy(J, valid, smooth)
        units = cut(e, hi, lo, settle, min_len, max_len)
        n_kept = 0
        for s, t in units:
            if valid[s:t].mean() < 0.5:
                continue
            fe, names = features(J[s:t])
            f2, n2 = head_rhythm(J[s:t])
            X.append(fe + f2)
            tot = parts[s:t].sum()
            share = parts[s:t].sum(0) / tot if tot > 0 else np.full(3, np.nan)
            rows.append({"file_id": f, "participant": participant(f), "split": "test" if participant(f) in test_people else "train",
                         "start_s": round(s / FPS, 3), "end_s": round(t / FPS, 3), "duration_s": round((t - s) / FPS, 3),
                         "peak_energy": round(float(e[s:t].max()), 4), "valid_frac": round(float(valid[s:t].mean()), 3),
                         "share_head": round(float(share[0]), 4), "share_hands": round(float(share[1]), 4), "share_torso": round(float(share[2]), 4)})
            frames_in += t - s
            n_kept += 1
        names = names + n2
        mins = len(J) / FPS / 60
        minutes += mins; frames_all += len(J)
        per_rec.append(n_kept / mins)
        if (ri + 1) % 50 == 0 or a.smoke:
            print(f"{ri + 1}/{len(recs)} {f}: {n_kept} units, {n_kept / mins:.1f}/min, {(time.time() - t_rec) / (ri + 1):.2f} s/rec", flush=True)

    X = np.array(X, dtype=np.float32)
    np.save(a.units_dir / "units_features.npy", X)
    (a.units_dir / "units_feature_names.json").write_text(json.dumps(names))
    with open(a.units_dir / "units.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    dur = np.array([r["duration_s"] for r in rows])
    res = {"recordings": len(recs), "participants": len({r["participant"] for r in rows}), "minutes": round(minutes, 1),
           "units": len(rows), "units_train": sum(r["split"] == "train" for r in rows), "units_test": sum(r["split"] == "test" for r in rows),
           "units_per_minute": round(len(rows) / minutes, 2),
           "units_per_minute_per_recording": {k: round(float(np.percentile(per_rec, q)), 2) for k, q in (("p10", 10), ("median", 50), ("p90", 90))},
           "duration_s_quantiles": {k: round(float(np.percentile(dur, q)), 2) for k, q in (("p10", 10), ("p25", 25), ("median", 50), ("p75", 75), ("p90", 90), ("max", 100))},
           "duration_s_mean": round(float(dur.mean()), 2),
           "share_frames_in_units": round(frames_in / frames_all, 4),
           "share_units_at_max_dur": round(float((dur >= a.max_dur - 1 / FPS).mean()), 4),
           "mean_part_share": {p: round(float(np.nanmean([r[f"share_{p}"] for r in rows])), 4) for p in PART},
           "thresholds": {"hi": round(hi, 4), "lo": round(lo, 4), "hi_pct": a.hi_pct, "lo_pct": a.lo_pct, "sample_recordings": sample,
                          "smooth_s": a.smooth, "settle_s": a.settle, "min_dur_s": a.min_dur, "max_dur_s": a.max_dur},
           "features": len(names), "seconds": round(time.time() - t0, 1), "seconds_per_recording": round((time.time() - t_rec) / len(recs), 3)}
    (a.out / "results.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    for name, vals, xlabel, bins in (("unit_duration_hist", dur, "unit duration (s)", np.arange(0, a.max_dur + 0.2, 0.2)),
                                     ("units_per_minute_hist", np.array(per_rec), "units per minute of recording", 30)):
        fig, ax = plt.subplots()
        ax.hist(vals, bins=bins)
        ax.set_xlabel(xlabel); ax.set_ylabel("units" if name.startswith("unit_") else "recordings")
        ax.axvline(float(np.median(vals)), color="k", lw=0.8, ls="--", label=f"median {np.median(vals):.2f}")
        ax.legend()
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(a.out / "figures" / f"{name}.{ext}")

    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "repo_commit": None,
                                                 "joints": str(a.joints), "poses": str(a.poses), "windows": str(a.windows), "units_dir": str(a.units_dir),
                                                 "thresholds": res["thresholds"], "seed": a.seed, "seconds": res["seconds"]}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
