# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "scikit-learn", "matplotlib"]
# ///
"""Label every cached Seamless recording with the family labeler (plan 2026-10-04, step 5).

Per recording: 3 s windows at a 1 s hop over the cached 70-joint positions, features from
train_labeler.features plus train_labeler.head_rhythm (the model's feature_names pick which are
used, so v0 and v1 models both work), one probability per family (illustrator, self_contact,
hands_together, posture, head) from --model (default labeler_v1_headrhythm_families.joblib, the
head-rhythm trees of docs/reports/2026-10-13-labeler-v1). Windows with under half their frames tracked
are skipped. Windows passing the build_windows nothing-notable mask (mean wrist speed under
--speed, every fingertip farther than --contact cm from face/head/neck/body, lean change under
--lean degrees) are not scored for the event families; posture is a state and is scored
everywhere. A family fires when its probability reaches its threshold (best-F1 on the
held-out people, the test_people rows of --thresholds, the labeler report's family
per_category.csv); consecutive firing windows merge into one event.
Per event: side (self_contact: the hand(s) whose fingertip comes within 3 cm of the closest;
illustrator / hands_together: both if the smaller wrist displacement is at least half the
larger, else the larger hand), size (mean over frames of the larger wrist's distance from its
rest position, the recording's median wrist position, divided by shoulder width), size bin by
terciles over the hand-family events of the whole corpus, contact target (closest region when
a fingertip comes within --contact cm, self_contact only).
Outputs: <events-dir>/<file_id>.csv and events_all.csv; under --out: results.json, run.json,
tables/per_family.csv, figures/events_per_minute_hist.png/pdf.

    uv run analyses/label_corpus.py --out ../docs/reports/<date>-corpus-labels/
    uv run analyses/label_corpus.py --smoke --out <scratch> --events-dir <scratch>/events   # 5 recordings
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS  # noqa: E402
from train_labeler import REGION, TIPS, WRIST, SHOULDER, features, head_rhythm, tracker_rhythm, tracker_window  # noqa: E402

CONTACT_REGIONS = ("face", "head", "neck", "body")
HAND_FAMILIES = ("illustrator", "self_contact", "hands_together")
KIND = {"face_touch": "self_contact", "hand_gesture": "illustrator"}  # the five hand-picked classes (labeler v2) reuse the family logic for side, size and target


def hand(fam):
    return KIND.get(fam, fam) in HAND_FAMILIES
THRESHOLD = {}  # family -> probability, filled from --thresholds in main
REPORTS = Path(__file__).resolve().parents[2] / "docs" / "reports"
WIN, HOP = 3, 1  # s


def participant(file_id):
    return file_id.split("_")[-1].rstrip("AB")


def contact(j):
    """Per hand: (closest region, distance cm) over frames j (n, 70, 3)."""
    out = {}
    for h in TIPS:
        best = min(((r, float(np.linalg.norm(j[:, TIPS[h], None] - j[:, None, REGION[r]], axis=-1).min() * 100))
                    for r in CONTACT_REGIONS), key=lambda t: t[1])
        out[h] = best
    return out


def label_recording(J, valid, models, a, file_id=""):
    """Events for one recording: list of dicts without the size bin."""
    n = len(J)
    starts = list(range(0, n // FPS - WIN + 1, HOP))
    X, keep, masked = [], [], []
    for st in starts:
        sl = slice(st * FPS, (st + WIN) * FPS)
        if valid[sl].mean() < 0.5:
            continue
        f, names = features(J[sl].astype(np.float32))
        f2, n2 = head_rhythm(J[sl].astype(np.float32))
        f = dict(zip(names + n2, f + f2))
        if a.tracker:
            f3, n3 = tracker_rhythm(tracker_window({"file_id": file_id, "start_s": st, "n_frames": WIN * FPS}, a.tracker))
            f.update(zip(n3, f3))
        quiet = (max(f["left_wrist_speed_mean"], f["right_wrist_speed_mean"]) < a.speed and f["lean_change_mean"] < a.lean
                 and min(f[f"{h}_tip_to_{r}_min"] for h in TIPS for r in CONTACT_REGIONS) * 100 > a.contact)
        X.append([f[k] for k in a.feature_names]); keep.append(st); masked.append(quiet)
    stats = {"windows": len(starts), "scored": len(keep), "masked": int(sum(masked))}
    if not keep:
        return [], stats
    X, masked = np.array(X, dtype=np.float32), np.array(masked)
    P = {fam: m.predict_proba(X)[:, 1] for fam, m in models.items()}
    for fam in P:
        if fam != "posture":
            P[fam][masked] = 0.0
    v = valid.astype(bool)
    rest = {h: np.median(J[v][:, WRIST[h]].astype(np.float32), axis=0) for h in WRIST}
    sw = float(np.median(np.linalg.norm((J[v][:, SHOULDER["left"]] - J[v][:, SHOULDER["right"]]).astype(np.float32), axis=1)))
    events = []
    for fam, p in P.items():
        fire = p >= THRESHOLD[fam]
        i = 0
        while i < len(keep):
            if not fire[i]:
                i += 1; continue
            k = i
            while k + 1 < len(keep) and fire[k + 1] and keep[k + 1] == keep[k] + HOP:
                k += 1
            s, e = keep[i], keep[k] + WIN
            j = J[s * FPS:e * FPS].astype(np.float32)
            side, target = "", ""
            if KIND.get(fam, fam) == "self_contact":
                c = contact(j)
                best_h = min(c, key=lambda h: c[h][1])
                if c[best_h][1] < a.contact:
                    target = c[best_h][0]
                near = [h for h in c if c[h][1] <= c[best_h][1] + 3]
                side = "both" if len(near) == 2 else near[0]
            elif hand(fam):
                disp = {h: float(np.linalg.norm(np.ptp(j[:, WRIST[h]], axis=0))) for h in WRIST}
                lo, hi = min(disp, key=disp.get), max(disp, key=disp.get)
                side = "both" if disp[hi] == 0 or disp[lo] / disp[hi] >= 0.5 else hi
            travel = np.max([np.linalg.norm(j[:, WRIST[h]] - rest[h], axis=1) for h in WRIST], axis=0)
            events.append({"start_s": s, "end_s": e, "family": fam, "probability": round(float(p[i:k + 1].max()), 3),
                           "side": side, "size": round(float(travel.mean() / sw), 3) if sw > 0 else "", "target": target,
                           "n_windows": k - i + 1})
            i = k + 1
    events.sort(key=lambda e: (e["start_s"], e["family"]))
    return events, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--joints", type=Path, default=D / "seamless_joints")
    ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--model", type=Path, default=D / "labeler" / "labeler_v1_headrhythm_families.joblib")
    ap.add_argument("--thresholds", type=Path, default=REPORTS / "2026-10-13-labeler-v1" / "headrhythm_families" / "tables" / "per_category.csv",
                    help="family per_category.csv of the labeler report; the test_people threshold per family is used")
    ap.add_argument("--events-dir", type=Path, default=D / "seamless_events")
    ap.add_argument("--tracker", type=Path, default=None, help="seamless_movement dir, for a model whose feature_names include the trk_* features (labeler v2)")
    ap.add_argument("--speed", type=float, default=0.05, help="mask: max mean wrist speed, m/s")
    ap.add_argument("--contact", type=float, default=12, help="mask / target: fingertip-to-body distance, cm")
    ap.add_argument("--lean", type=float, default=5, help="mask: max torso lean change, degrees")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="5 recordings only")
    a = ap.parse_args()
    t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    a.events_dir.mkdir(parents=True, exist_ok=True)
    import joblib
    bundle = joblib.load(a.model)
    models, a.feature_names = bundle["models"], bundle["feature_names"]
    THRESHOLD.update({r["category"]: float(r["threshold"]) for r in csv.DictReader(open(a.thresholds)) if r["setting"] == "test_people"})
    assert set(THRESHOLD) == set(models), (set(THRESHOLD), set(models))

    recs = sorted(f.stem for f in a.joints.glob("*.npy"))
    if a.smoke:
        recs = recs[:5]
    all_events, totals, minutes = [], collections.Counter(), 0.0
    for ri, f in enumerate(recs):
        J = np.load(a.joints / f"{f}.npy")
        valid = np.load(a.poses / f / "is_valid.npy")
        ev, st = label_recording(J, valid, models, a, f)
        for k, v in st.items():
            totals[k] += v
        minutes += len(J) / FPS / 60
        for e in ev:
            all_events.append({"file_id": f, "participant": participant(f), **e})
        print(f"{ri + 1}/{len(recs)} {f}: {len(ev)} events, {st}", flush=True)

    sizes = np.array([e["size"] for e in all_events if hand(e["family"]) and e["size"] != ""])
    cuts = [float(np.percentile(sizes, q)) for q in (100 / 3, 200 / 3)] if len(sizes) else [np.nan, np.nan]
    for e in all_events:
        e["size_bin"] = "" if e["size"] == "" else ("small", "medium", "large")[int(np.searchsorted(cuts, e["size"], side="right"))]
    cols = ["file_id", "participant", "start_s", "end_s", "family", "probability", "side", "size", "size_bin", "target", "n_windows"]
    by_rec = collections.defaultdict(list)
    for e in all_events:
        by_rec[e["file_id"]].append(e)
    for f in recs:
        with open(a.events_dir / f"{f}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(by_rec[f])
    with open(a.events_dir / "events_all.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(all_events)

    fam_count = collections.Counter(e["family"] for e in all_events)
    per_fam = {}
    for fam in THRESHOLD:
        ev = [e for e in all_events if e["family"] == fam]
        per_fam[fam] = {"threshold": THRESHOLD[fam], "events": len(ev),
                        "events_per_minute": round(len(ev) / minutes, 3) if minutes else None,
                        "mean_duration_s": round(float(np.mean([e["end_s"] - e["start_s"] for e in ev])), 2) if ev else None,
                        "median_probability": round(float(np.median([e["probability"] for e in ev])), 3) if ev else None,
                        "with_target": sum(bool(e["target"]) for e in ev), "side_both": sum(e["side"] == "both" for e in ev)}
    with open(a.out / "tables" / "per_family.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["family", *next(iter(per_fam.values()))])
        for fam, d in per_fam.items():
            w.writerow([fam, *d.values()])
    rate_rec = {fam: [sum(e["family"] == fam for e in by_rec[f]) / (len(np.load(a.joints / f"{f}.npy", mmap_mode="r")) / FPS / 60) for f in recs]
                for fam in THRESHOLD}
    rate_rec["all"] = [sum(r) for r in zip(*rate_rec.values())]
    rate_rec["hand_families"] = [sum(r) for r in zip(*(rate_rec[f] for f in THRESHOLD if hand(f)))]
    res = {"recordings": len(recs), "participants": len({participant(f) for f in recs}), "minutes": round(minutes, 1),
           "windows": dict(totals), "events": len(all_events), "events_per_family": dict(fam_count),
           "events_per_minute": round(len(all_events) / minutes, 3) if minutes else None,
           "hand_events_per_minute": round(sum(fam_count[f] for f in THRESHOLD if hand(f)) / minutes, 3) if minutes else None,
           "events_per_minute_per_recording": {k: {"median": round(float(np.median(v)), 2), "p10": round(float(np.percentile(v, 10)), 2),
                                                   "p90": round(float(np.percentile(v, 90)), 2)} for k, v in rate_rec.items()},
           "per_family": per_fam, "size_cut_points": [round(c, 3) for c in cuts], "size_bin_basis": "terciles over hand-family events",
           "target_counts": dict(collections.Counter(e["target"] for e in all_events if KIND.get(e["family"], e["family"]) == "self_contact")),
           "mask": {"speed_m_s": a.speed, "contact_cm": a.contact, "lean_deg": a.lean}, "window_s": WIN, "hop_s": HOP,
           "seconds": round(time.time() - t0, 1)}
    (a.out / "results.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    bins = np.linspace(0, max(max(rate_rec["all"]), 1), 31)
    for k in [*THRESHOLD, "all"]:
        ax.hist(rate_rec[k], bins=bins, histtype="step", label=k)
    ax.set_xlabel("events per minute of recording"); ax.set_ylabel("recordings"); ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"events_per_minute_hist.{ext}")

    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "repo_commit": None,
                                                 "joints": str(a.joints), "poses": str(a.poses), "model": str(a.model),
                                                 "events_dir": str(a.events_dir), "thresholds_table": str(a.thresholds), "thresholds": THRESHOLD, "features": len(a.feature_names),
                                                 "seconds": round(time.time() - t0, 1)}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
