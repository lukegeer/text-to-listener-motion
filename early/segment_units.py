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
units_feature_names.json; under --out: results.json (with the share of human moments per category
that overlap a unit and that anchor one by cluster_codebook's half-overlap rule), run.json,
figures/unit_duration_hist.png/pdf, figures/units_per_minute_hist.png/pdf.

--part head (two codebook streams): the energy is the head's rotation speed
relative to the shoulders (|d pitch| + |d yaw| + |d roll| of lib.seamless.head_pose, degrees per
second, the three angles are the "parts"), thresholds the --hi-pct / --lo-pct percentiles (default
75 / 45 for head, picked so units run 8 to 15 per minute (14.9) and nod moments are covered (0.81 against 0.68 for the whole-body cut)), min 0.3 s, max 4 s, features the head_*
columns of train_labeler.features plus head_rhythm plus mean and range of pitch, yaw and roll
(degrees), no share columns, written to seamless_units_head/. --part body: the whole-body energy
without the head term (hands and torso), features without the head_* columns, seamless_units_body/.
--head-signal tracker (head stream only, 2026-10-18 head-signal report): the three head angles come from
the face tracker's alignment_head_rotation under --movement (fetch_movement.py, V00 recordings only)
instead of lib.seamless.head_pose; frames the tracker marks invalid count as untracked; recordings
without the file are skipped; written to seamless_units_head_trk/ by default.

    uv run analyses/segment_units.py --out ../docs/reports/<date>-codebook-preview/segment/
    uv run analyses/segment_units.py --part head --out ../docs/reports/<date>-codebook-streams/head/segment/
    uv run analyses/segment_units.py --part head --head-signal tracker --out ../docs/reports/<date>-head-tracker/segment/
    uv run analyses/segment_units.py --smoke --out <scratch> --units-dir <scratch>/units   # 5 recordings
"""
import argparse, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS, head_pose, participant  # noqa: E402
from train_labeler import features, head_rhythm  # noqa: E402
from cluster_codebook import anchor  # noqa: E402

PART = {"head": [55], "hands": [20, 21, 18, 19], "torso": [16, 17, 12]}  # nose; wrists, elbows; shoulders, neck
PARTS_OF = {"whole": PART, "body": {p: PART[p] for p in ("hands", "torso")}, "head": {"pitch": None, "yaw": None, "roll": None}}
UNITS_DIR = {"whole": "seamless_units", "head": "seamless_units_head", "body": "seamless_units_body"}
DEFAULTS = {"whole": dict(hi_pct=70, lo_pct=40, min_dur=0.4, max_dur=6.0), "body": dict(hi_pct=70, lo_pct=40, min_dur=0.4, max_dur=6.0),
            "head": dict(hi_pct=75, lo_pct=45, min_dur=0.3, max_dur=4.0)}
PELVIS = 0
SHOULDER = (16, 17)


def energy(J, valid, smooth, part="whole", eul=None):
    """Per-frame energy (shoulder widths / s, or degrees / s for head) and per-part energy, (n,) / (n, parts).
    J float32 (n, 70, 3); eul the head_pose angles in radians for part head."""
    if part == "head":
        parts = np.concatenate([np.zeros((1, 3)), np.abs(np.diff(np.degrees(eul), axis=0)) * FPS])
    else:
        rel = J - J[:, [PELVIS]]
        sw = float(np.median(np.linalg.norm(J[valid, SHOULDER[0]] - J[valid, SHOULDER[1]], axis=1))) if valid.sum() else 0.0
        sw = max(sw, 1e-3)
        parts = np.stack([np.concatenate([[0.0], np.linalg.norm(np.diff(rel[:, idx], axis=0), axis=-1).sum(1) * FPS / sw])
                          for idx in PARTS_OF[part].values()], 1)
    parts[~valid] = 0.0
    parts[1:][~valid[:-1]] = 0.0  # a speed computed across an untracked frame is not a speed
    e = parts.sum(1)
    k = np.ones(smooth) / smooth
    return np.convolve(e, k, mode="same"), parts


def unit_features(Ju, part, eul=None):
    """Feature row and names for one unit's frames Ju (m, 70, 3); eul (m, 3) head angles for part head."""
    fe, names = features(Ju)
    f2, n2 = head_rhythm(Ju)
    if part == "whole":
        return fe + f2, names + n2
    if part == "body":
        keep = [i for i, n in enumerate(names) if not n.startswith("head_")]
        return [fe[i] for i in keep], [names[i] for i in keep]
    keep = [i for i, n in enumerate(names) if n.startswith("head_")]
    deg = np.degrees(eul)
    f3 = [float(x) for ang in range(3) for x in (deg[:, ang].mean(), np.ptp(deg[:, ang]))]
    n3 = [f"{a}_{s}" for a in ("pitch", "yaw", "roll") for s in ("mean", "range")]
    return [fe[i] for i in keep] + f2 + f3, [names[i] for i in keep] + n2 + n3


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
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement", help="fetch_movement.py output, for --head-signal tracker")
    ap.add_argument("--head-signal", choices=["skeleton", "tracker"], default="skeleton", help="head stream: head angles from the skeleton (lib.seamless.head_pose) or the face tracker's alignment_head_rotation")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--part", choices=list(PARTS_OF), default="whole", help="whole body (default), head only (rotation vs shoulders) or body with the head term dropped")
    ap.add_argument("--units-dir", type=Path, default=None, help="default ~/Documents/research/backbone_data/<seamless_units | seamless_units_head | seamless_units_body>")
    ap.add_argument("--hi-pct", type=float, default=None, help="high threshold: energy percentile over the sample (whole/body 70, head 75)")
    ap.add_argument("--lo-pct", type=float, default=None, help="low threshold: energy percentile over the sample (whole/body 40, head 45)")
    ap.add_argument("--sample", type=int, default=20, help="recordings used to pick the thresholds")
    ap.add_argument("--smooth", type=float, default=0.25, help="moving average, s")
    ap.add_argument("--settle", type=float, default=0.3, help="time under --lo that ends a unit, s")
    ap.add_argument("--min-dur", type=float, default=None, help="s (whole/body 0.4, head 0.3)")
    ap.add_argument("--max-dur", type=float, default=None, help="s (whole/body 6, head 4)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="5 recordings only")
    a = ap.parse_args()
    for k, v in DEFAULTS[a.part].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    tracker = a.part == "head" and a.head_signal == "tracker"
    a.units_dir = a.units_dir or D / (UNITS_DIR[a.part] + ("_trk" if tracker else ""))
    parts = list(PARTS_OF[a.part])
    t0 = time.time()
    (a.out / "figures").mkdir(parents=True, exist_ok=True)
    a.units_dir.mkdir(parents=True, exist_ok=True)
    smooth, settle = max(1, int(a.smooth * FPS)), int(round(a.settle * FPS))
    min_len, max_len = int(round(a.min_dur * FPS)), int(round(a.max_dur * FPS))

    test_people = {r["participant"] for r in csv.DictReader(open(a.windows)) if r["split"] == "test"}
    recs = sorted(f.stem for f in a.joints.glob("*.npy"))
    if tracker:
        recs = [f for f in recs if (a.movement / "alignment_head_rotation" / f"{f}.npy").exists()]
    if a.smoke:
        recs = recs[:5]

    def load(f):
        J = np.load(a.joints / f"{f}.npy").astype(np.float32)
        valid = np.load(a.poses / f / "is_valid.npy").astype(bool)
        if tracker:
            eul = np.nan_to_num(np.load(a.movement / "alignment_head_rotation" / f"{f}.npy").astype(np.float32))
            tv = np.load(a.movement / "is_valid" / f"{f}.npy").astype(bool).ravel()
            n = min(len(J), len(eul), len(tv))
            return J[:n], valid[:n] & tv[:n], eul[:n]
        return J, valid, head_pose(J)[0] if a.part == "head" else None

    rng = np.random.default_rng(a.seed)
    sample = [recs[i] for i in rng.choice(len(recs), min(a.sample, len(recs)), replace=False)]
    pool = []
    for f in sample:
        J, valid, eul = load(f)
        e, _ = energy(J, valid, smooth, a.part, eul)
        pool.append(e[valid])
    pool = np.concatenate(pool)
    hi, lo = float(np.percentile(pool, a.hi_pct)), float(np.percentile(pool, a.lo_pct))
    print(f"thresholds from {len(sample)} recordings: hi {hi:.3f} lo {lo:.3f}", flush=True)

    rows, X, names = [], [], None
    per_rec, minutes, frames_in, frames_all = [], 0.0, 0, 0
    t_rec = time.time()
    shares = []
    for ri, f in enumerate(recs):
        J, valid, eul = load(f)
        e, pe = energy(J, valid, smooth, a.part, eul)
        units = cut(e, hi, lo, settle, min_len, max_len)
        n_kept = 0
        for s, t in units:
            if valid[s:t].mean() < 0.5:
                continue
            fe, names = unit_features(J[s:t], a.part, eul[s:t] if eul is not None else None)
            X.append(fe)
            tot = pe[s:t].sum()
            share = pe[s:t].sum(0) / tot if tot > 0 else np.full(len(parts), np.nan)
            shares.append(share)
            row = {"file_id": f, "participant": participant(f), "split": "test" if participant(f) in test_people else "train",
                   "start_s": round(s / FPS, 3), "end_s": round(t / FPS, 3), "duration_s": round((t - s) / FPS, 3),
                   "peak_energy": round(float(e[s:t].max()), 4), "valid_frac": round(float(valid[s:t].mean()), 3)}
            if a.part != "head":
                row.update({f"share_{p}": round(float(x), 4) for p, x in zip(parts, share)})
            rows.append(row)
            frames_in += t - s
            n_kept += 1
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

    # share of human moments (windows.csv) that overlap any unit and that anchor one (half-overlap rule), per category
    recset = set(recs)
    moments = [{"file_id": r["file_id"], "split": r["split"], "s": float(r["annot_start_s"]), "e": float(r["annot_end_s"]),
                "cats": {c for c in r["categories"].split("|") if c}}
               for r in csv.DictReader(open(a.windows)) if r["kind"] == "annotated" and r["file_id"] in recset]
    _, m_units, m_overlap = anchor(rows, moments)
    cov = {}
    for cat in sorted({c for m in moments for c in m["cats"]}):
        idx = [i for i, m in enumerate(moments) if cat in m["cats"]]
        cov[cat] = {"moments": len(idx), "overlapped": round(float(np.mean([m_overlap[i] for i in idx])), 4),
                    "anchored": round(float(np.mean([bool(m_units[i]) for i in idx])), 4)}
    cov = dict(sorted(cov.items(), key=lambda kv: -kv[1]["moments"]))

    dur = np.array([r["duration_s"] for r in rows])
    res = {"part": a.part, "head_signal": a.head_signal if a.part == "head" else None, "recordings": len(recs), "participants": len({r["participant"] for r in rows}), "minutes": round(minutes, 1),
           "units": len(rows), "units_train": sum(r["split"] == "train" for r in rows), "units_test": sum(r["split"] == "test" for r in rows),
           "units_per_minute": round(len(rows) / minutes, 2),
           "units_per_minute_per_recording": {k: round(float(np.percentile(per_rec, q)), 2) for k, q in (("p10", 10), ("median", 50), ("p90", 90))},
           "duration_s_quantiles": {k: round(float(np.percentile(dur, q)), 2) for k, q in (("p10", 10), ("p25", 25), ("median", 50), ("p75", 75), ("p90", 90), ("max", 100))},
           "duration_s_mean": round(float(dur.mean()), 2),
           "share_frames_in_units": round(frames_in / frames_all, 4),
           "share_units_at_max_dur": round(float((dur >= a.max_dur - 1 / FPS).mean()), 4),
           "mean_part_share": {p: round(float(np.nanmean([s[i] for s in shares])), 4) for i, p in enumerate(parts)},
           "thresholds": {"hi": round(hi, 4), "lo": round(lo, 4), "hi_pct": a.hi_pct, "lo_pct": a.lo_pct, "sample_recordings": sample,
                          "smooth_s": a.smooth, "settle_s": a.settle, "min_dur_s": a.min_dur, "max_dur_s": a.max_dur},
           "features": len(names), "moment_coverage": cov,
           "seconds": round(time.time() - t0, 1), "seconds_per_recording": round((time.time() - t_rec) / len(recs), 3)}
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
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "repo_commit": None, "part": a.part, "head_signal": res["head_signal"],
                                                 "joints": str(a.joints), "poses": str(a.poses), "windows": str(a.windows), "units_dir": str(a.units_dir),
                                                 "thresholds": res["thresholds"], "seed": a.seed, "seconds": res["seconds"]}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
