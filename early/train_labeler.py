# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "scikit-learn", "matplotlib"]
# ///
"""Small motion labeler on the pose-window dataset (plan 2026-10-04, step 3).

Features per window, all length-invariant (mean / max / min over frames, never the frame
count): wrist speed and displacement per hand, hand height relative to the shoulders, hand
separation, fingertip distance to face / head / neck / body / lap per hand, finger motion
relative to the wrist, torso lean and its change, head pitch/yaw range (from joint positions).
One gradient-boosted classifier per category (one-vs-rest). Event categories train against all
other windows including masked and still negatives; state categories (held postures) train only
on annotated and still windows, since a masked window's posture is unknown.
Evaluation: 5-fold cross-validation grouped by participant on the train split, then the fixed
test split; per category precision, recall, average precision, with the masked-vs-still
distinction for events. Also a clip-level split of the training people, to show how much the
labeler gains from having seen the person.
Outputs under --out: tables/per_category.csv, figures/pr.png/pdf, results.json, run.json, and
the fitted models under --models (joblib, named by --name).
--head-rhythm (labeler v1 candidate 3, 2026-10-13) adds eight head-rhythm features: for head pitch
and yaw (nose 55 relative to neck 12, degrees, mean removed) the power in the 1 to 4 Hz band, that
band's share of the total power, the number of peaks plus valleys per second with prominence 2
degrees, and the dominant frequency above 0.5 Hz.

    uv run analyses/train_labeler.py --out ../docs/reports/<date>-labeler/
    uv run analyses/train_labeler.py --families --head-rhythm --name labeler_v1_headrhythm --out <dir>
"""
import argparse, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS  # noqa: E402

TIPS = {"left": [60, 61, 62, 63, 64], "right": [65, 66, 67, 68, 69]}
WRIST = {"left": 20, "right": 21}
SHOULDER = {"left": 16, "right": 17}
REGION = {"face": [55, 56, 57], "head": [15, 58, 59], "neck": [12], "body": [3, 6, 9, 13, 14, 16, 17], "lap": [1, 2, 4, 5]}
STATE = {"ARMS_CROSSED", "HANDS_CLASPED", "HANDS_ON_HIPS", "HANDS_AT_REST", "LEAN_FORWARD", "LEAN_BACK", "LEAN_SIDE",
         "SLUMP_HUNCH", "STRAIGHTEN", "STILL", "LEGS_CROSSED", "FACE_PARTNER"}
FAMILY = {"illustrator": ["GESTURE_UNSPECIFIED", "OPEN_PALMS", "HANDS_RAISE", "POINT_OUTWARD", "POINT_SELF", "DEPICT", "BEAT"],
          "self_contact": ["FACE_TOUCH", "HEAD_HAIR_TOUCH", "NECK_TOUCH", "BODY_TOUCH"],
          "hands_together": ["HANDS_CLASPED", "HANDS_RUB_TAP"],
          "posture": ["ARMS_CROSSED", "HANDS_ON_HIPS", "HANDS_AT_REST", "LEAN_FORWARD", "LEAN_BACK", "LEAN_SIDE", "SLUMP_HUNCH", "STRAIGHTEN"]}
CLASSES = {"nod": ["NOD"], "head_shake": ["HEAD_SHAKE"], "face_touch": ["FACE_TOUCH"], "hand_gesture": ["OPEN_PALMS", "HANDS_CLASPED"]}
MIN_POS = 30  # categories with fewer positives in the train split are skipped


def stats(x):
    return [float(np.nanmean(x)), float(np.nanmax(x)), float(np.nanmin(x))]


def features(J):
    """J: (n, 70, 3) float32 joint positions. Returns a flat feature list and its names."""
    f, names = [], []
    def add(name, vals):
        f.extend(vals); names.extend([f"{name}_{s}" for s in ("mean", "max", "min")][:len(vals)])
    up = -J[:, :, 1]  # y points down in this frame
    shoulder_mid = (J[:, 16] + J[:, 17]) / 2
    for h in ("left", "right"):
        w = J[:, WRIST[h]]
        v = np.linalg.norm(np.diff(w, axis=0), axis=1) * FPS
        add(f"{h}_wrist_speed", stats(v))
        add(f"{h}_wrist_disp", [float(np.linalg.norm(w.max(0) - w.min(0)))])
        add(f"{h}_hand_height", stats(up[:, WRIST[h]] - (-shoulder_mid[:, 1])))
        add(f"{h}_hand_forward", stats(J[:, WRIST[h], 2] - shoulder_mid[:, 2]))
        add(f"{h}_hand_lateral", stats((J[:, WRIST[h], 0] - shoulder_mid[:, 0]) * (1 if h == "right" else -1)))
        rel = J[:, TIPS[h]] - J[:, [WRIST[h]]]
        add(f"{h}_finger_speed", stats(np.linalg.norm(np.diff(rel, axis=0), axis=-1).mean(1) * FPS))
        add(f"{h}_finger_spread", stats(np.linalg.norm(rel, axis=-1).mean(1)))
        for r, idx in REGION.items():
            d = np.linalg.norm(J[:, TIPS[h], None] - J[:, None, idx], axis=-1).min(axis=(1, 2))
            add(f"{h}_tip_to_{r}", stats(d))
    sep = np.linalg.norm(J[:, WRIST["left"]] - J[:, WRIST["right"]], axis=1)
    add("hand_sep", stats(sep))
    tipsep = np.linalg.norm(J[:, TIPS["left"], None] - J[:, None, TIPS["right"]], axis=-1).min(axis=(1, 2))
    add("tip_sep", stats(tipsep))
    cross = (J[:, WRIST["left"], 0] - J[:, WRIST["right"], 0])  # left wrist right of right wrist = crossed (camera x)
    add("wrist_cross", stats(cross))
    lean = J[:, 9] - J[:, 0]
    lean = lean / np.linalg.norm(lean, axis=1, keepdims=True)
    add("lean_forward", stats(lean[:, 2]))
    add("lean_side", stats(lean[:, 0]))
    ang = np.degrees(np.arccos(np.clip((lean * lean[0]).sum(1), -1, 1)))
    add("lean_change", [float(ang.max())])
    head = J[:, 55] - J[:, 12]  # nose minus neck: head direction
    head = head / np.linalg.norm(head, axis=1, keepdims=True)
    add("head_pitch_range", [float(np.ptp(np.degrees(np.arcsin(np.clip(-head[:, 1], -1, 1)))))])
    add("head_yaw_range", [float(np.ptp(np.degrees(np.arctan2(head[:, 0], head[:, 2]))))])
    return f, names


def head_rhythm(J):
    """Rhythm of head pitch and yaw over the window: 1 to 4 Hz band power (deg^2), its share of the
    total power, peaks plus valleys per second (prominence 2 deg), dominant frequency (Hz)."""
    head = J[:, 55] - J[:, 12]
    head = head / np.linalg.norm(head, axis=1, keepdims=True)
    series = {"pitch": np.degrees(np.arcsin(np.clip(-head[:, 1], -1, 1))), "yaw": np.degrees(np.arctan2(head[:, 0], head[:, 2]))}
    return rhythm(series, "head")


def tracker_window(r, movement):
    """The face tracker's head rotation over a window, or None when the recording has no tracker file or the tracker
    did not run there (is_valid 0, the rotation written as zeros)."""
    fp = movement / "alignment_head_rotation" / f"{r['file_id']}.npy"
    if not fp.exists():
        return None
    s0, n = int(round(float(r["start_s"]) * FPS)), int(r["n_frames"])
    R = np.asarray(np.load(fp, mmap_mode="r")[s0:s0 + n], dtype=np.float32)
    iv = movement / "is_valid" / f"{r['file_id']}.npy"
    valid = float(np.load(iv, mmap_mode="r")[s0:s0 + n].mean()) if iv.exists() else float(R.std(0).max() > 1e-6)
    return R if len(R) >= 15 and valid > 0.5 else None


def tracker_rhythm(R):
    """The same rhythm features on the face tracker's head rotation (3 axes, radians, 30 Hz); NaN when the
    recording has no tracker file, which the gradient-boosted trees take as a missing value."""
    names = [f"trk_{k}_{n}" for k in "xyz" for n in ("band_1_4hz", "band_frac", "peaks_per_s", "dom_hz", "swing_half_s", "speed_max", "n_peaks")]
    if R is None:
        return [float("nan")] * len(names), names
    f = []
    for i, k in enumerate("xyz"):
        d = np.degrees(R[:, i])
        f += rhythm({k: d}, "trk")[0]
        w = int(FPS // 2)  # the nod's own time scale: the largest swing inside any half second, the fastest frame step, how many dips
        win = np.lib.stride_tricks.sliding_window_view(d, w) if len(d) >= w else d[None]
        from scipy.signal import find_peaks
        f += [float((win.max(1) - win.min(1)).max()), float(np.abs(np.diff(d)).max() * FPS), float(len(find_peaks(d, prominence=2)[0]) + len(find_peaks(-d, prominence=2)[0]))]
    return f, names


def rhythm(series, prefix):
    from scipy.signal import find_peaks
    f, names = [], []
    for k, s in series.items():
        s = s - s.mean()
        n = len(s)
        P = np.abs(np.fft.rfft(s)) ** 2 * 2 / n ** 2  # one-sided power, sums to the variance
        fr = np.fft.rfftfreq(n, 1 / FPS)
        band = P[(fr >= 1) & (fr <= 4)].sum()
        above = fr >= 0.5
        dom = float(fr[above][np.argmax(P[above])]) if above.any() else 0.0
        peaks = len(find_peaks(s, prominence=2)[0]) + len(find_peaks(-s, prominence=2)[0])
        f += [float(band), float(band / max(P.sum(), 1e-9)), peaks * FPS / n, dom]
        names += [f"{prefix}_{k}_band_1_4hz", f"{prefix}_{k}_band_frac", f"{prefix}_{k}_peaks_per_s", f"{prefix}_{k}_dom_hz"]
    return f, names


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows")
    ap.add_argument("--models", type=Path, default=D / "labeler")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="500 windows, 3 categories")
    ap.add_argument("--families", action="store_true", help="label at the family level (illustrator, self_contact, hands_together, posture, head) instead of the 39 categories")
    ap.add_argument("--classes", action="store_true", help="the four hand-picked classes (plan 2026-10-29) plus other: every annotated window that is none of them")
    ap.add_argument("--head-rhythm", action="store_true", help="add the eight head-rhythm features (labeler v1 candidate 3)")
    ap.add_argument("--tracker", type=Path, default=None, help="seamless_movement dir: add the twelve rhythm features of the face tracker's head rotation (NaN where missing)")
    ap.add_argument("--name", default="labeler_v0", help="model file stem under --models")
    a = ap.parse_args()
    t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, precision_recall_curve
    from sklearn.model_selection import GroupKFold
    import joblib

    rows = list(csv.DictReader(open(a.windows / "windows.csv")))
    if a.smoke:
        rows = rows[:500]
    F = np.load(a.windows / "frames.npy", mmap_mode="r")
    X, names, has_trk = [], None, []
    for r in rows:
        o, n = int(r["frame_offset"]), int(r["n_frames"])
        J = np.asarray(F[o:o + n, 156:]).astype(np.float32).reshape(n, 70, 3)
        f, names = features(J)
        if a.head_rhythm:
            f2, n2 = head_rhythm(J)
            f, names = f + f2, names + n2
        if a.tracker:
            R = tracker_window(r, a.tracker)
            f3, n3 = tracker_rhythm(R)
            f, names = f + f3, names + n3
            has_trk.append(R is not None)
        X.append(f)
    X = np.array(X, dtype=np.float32)
    has_trk = np.array(has_trk) if has_trk else np.ones(len(rows), bool)
    cats = sorted({c for r in rows for c in r["categories"].split("|") if c})
    min_pos = 5 if a.smoke else MIN_POS
    if a.smoke:
        cats = ["FACE_TOUCH", "HANDS_CLASPED", "OPEN_PALMS"]
    Y = {c: np.array([c in r["categories"].split("|") for r in rows]) for c in cats}
    if a.families:
        fam_all = dict(FAMILY, head=["NOD", "HEAD_SHAKE", "HEAD_TILT", "HEAD_TURN", "HEAD_DOWN", "HEAD_UP", "HEAD_OTHER"])
        Y = {f: np.array([bool(set(r["categories"].split("|")) & set(m)) for r in rows]) for f, m in fam_all.items()}
        cats = list(Y)
        STATE.add("posture")
    if a.classes:
        picked = {c for m in CLASSES.values() for c in m}
        Y = {k: np.array([bool(set(r["categories"].split("|")) & set(m)) for r in rows]) for k, m in CLASSES.items()}
        Y["other"] = np.array([r["kind"] == "annotated" and not (set(r["categories"].split("|")) & picked) for r in rows])
        cats = list(Y)
    kind = np.array([r["kind"] for r in rows])
    split = np.array([r["split"] for r in rows])
    groups = np.array([r["participant"] for r in rows])
    valid_frac = np.array([float(r["valid_frac"]) for r in rows])
    usable = valid_frac >= 0.5

    def fit(Xtr, ytr):
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
                                              class_weight="balanced", random_state=a.seed).fit(Xtr, ytr)

    def evaluate(y, p, mask):
        y, p = y[mask], p[mask]
        if y.sum() == 0 or (~y).sum() == 0:
            return None
        ap_ = float(average_precision_score(y, p))
        pr, rc, th = precision_recall_curve(y, p)
        f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
        k = int(np.argmax(f1[:-1])) if len(th) else 0
        return {"ap": round(ap_, 3), "precision": round(float(pr[k]), 3), "recall": round(float(rc[k]), 3),
                "threshold": round(float(th[k]), 3) if len(th) else None, "n_pos": int(y.sum()), "n_neg": int((~y).sum())}

    per_cat, models, preds = {}, {}, {}
    tr = (split == "train") & usable
    te = (split == "test") & usable
    for c in cats:
        y = Y[c]
        rows_ok = usable & ((kind != "masked") if c in STATE else np.ones(len(rows), bool))
        if (y & tr & rows_ok).sum() < min_pos:
            per_cat[c] = {"skipped": f"only {int((y & tr & rows_ok).sum())} train positives"}
            continue
        # 5-fold by participant on the train split
        p_cv = np.full(len(rows), np.nan)
        idx = np.flatnonzero(tr & rows_ok)
        for fold_tr, fold_te in GroupKFold(5).split(idx, groups=groups[idx]):
            m = fit(X[idx[fold_tr]], y[idx[fold_tr]])
            p_cv[idx[fold_te]] = m.predict_proba(X[idx[fold_te]])[:, 1]
        cv_mask = ~np.isnan(p_cv)
        # clip-level split of the same training people (5 folds ignoring participant)
        p_clip = np.full(len(rows), np.nan)
        rng = np.random.default_rng(a.seed)
        perm = rng.permutation(idx)
        for k in range(5):
            fold_te = perm[k::5]; fold_tr = np.setdiff1d(idx, fold_te)
            m = fit(X[fold_tr], y[fold_tr])
            p_clip[fold_te] = m.predict_proba(X[fold_te])[:, 1]
        # final model on all train people, scored on the held-out test people
        m = fit(X[idx], y[idx])
        models[c] = m
        p_te = np.full(len(rows), np.nan)
        tidx = np.flatnonzero(te & rows_ok)
        p_te[tidx] = m.predict_proba(X[tidx])[:, 1]
        d = {"cv_by_participant": evaluate(y, p_cv, cv_mask),
             "cv_by_clip_same_people": evaluate(y, p_clip, ~np.isnan(p_clip)),
             "test_people": evaluate(y, p_te, ~np.isnan(p_te))}
        if a.tracker:
            d["test_people_tracker_only"] = evaluate(y, p_te, ~np.isnan(p_te) & has_trk)
        if c not in STATE:
            d["test_people_vs_masked_only"] = evaluate(y, p_te, ~np.isnan(p_te) & (y | (kind == "masked")))
            d["test_people_vs_annotated_only"] = evaluate(y, p_te, ~np.isnan(p_te) & (kind != "masked"))
        per_cat[c] = d
        preds[c] = p_te
        print(c, d["test_people"], flush=True)

    a.models.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "feature_names": names, "state": sorted(STATE)}, a.models / (f"{a.name}_families.joblib" if a.families else f"{a.name}_classes.joblib" if a.classes else f"{a.name}.joblib"))

    with open(a.out / "tables" / "test_predictions.csv", "w", newline="") as fh:  # held-out people: one row per window, the score of every class
        w = csv.writer(fh); cs = list(preds)
        w.writerow(["window_id", "kind", "has_tracker", "categories"] + cs)
        for i in np.flatnonzero(te):
            w.writerow([rows[i]["window_id"], kind[i], int(has_trk[i]), rows[i]["categories"]] + [round(float(preds[c][i]), 4) for c in cs])
    with open(a.out / "tables" / "per_category.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "state", "setting", "ap", "precision", "recall", "threshold", "n_pos", "n_neg"])
        for c, d in per_cat.items():
            if "skipped" in d:
                w.writerow([c, c in STATE, "skipped", d["skipped"], "", "", "", "", ""]); continue
            for setting, e in d.items():
                if e:
                    w.writerow([c, c in STATE, setting, e["ap"], e["precision"], e["recall"], e["threshold"], e["n_pos"], e["n_neg"]])
    fam = {}
    for name, members in FAMILY.items():
        members = [name] if a.families else members
        aps = [per_cat[c]["test_people"]["ap"] for c in members if c in per_cat and "test_people" in per_cat[c] and per_cat[c]["test_people"]]
        fam[name] = {"mean_ap_test_people": round(float(np.mean(aps)), 3) if aps else None, "categories_scored": len(aps)}
    res = {"windows_used": int(usable.sum()), "train_windows": int(tr.sum()), "test_windows": int(te.sum()),
           "features": len(names), "categories_scored": sum("skipped" not in d for d in per_cat.values()),
           "categories_skipped": [c for c, d in per_cat.items() if "skipped" in d],
           "per_category": per_cat, "families": fam,
           "mean_ap_test_people": round(float(np.mean([d["test_people"]["ap"] for d in per_cat.values() if "test_people" in d and d["test_people"]])), 3),
           "mean_ap_cv_participant": round(float(np.mean([d["cv_by_participant"]["ap"] for d in per_cat.values() if "cv_by_participant" in d and d["cv_by_participant"]])), 3),
           "mean_ap_cv_clip_same_people": round(float(np.mean([d["cv_by_clip_same_people"]["ap"] for d in per_cat.values() if "cv_by_clip_same_people" in d and d["cv_by_clip_same_people"]])), 3)}
    (a.out / "results.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    scored = [(c, d["test_people"]["ap"], d["cv_by_clip_same_people"]["ap"]) for c, d in per_cat.items()
              if "test_people" in d and d["test_people"] and d["cv_by_clip_same_people"]]
    scored.sort(key=lambda t: -t[1])
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(scored) + 1.2))
    yy = np.arange(len(scored))
    ax.barh(yy + 0.2, [t[2] for t in scored], 0.4, label="same people, held-out clips")
    ax.barh(yy - 0.2, [t[1] for t in scored], 0.4, label="held-out people")
    ax.set_yticks(yy); ax.set_yticklabels([t[0] for t in scored], fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("average precision (1 = perfect ranking; chance = share of positives)"); ax.set_xlim(0, 1); ax.legend(loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"pr.{ext}", dpi=200)

    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "windows": str(a.windows),
                                                 "models": str(a.models), "seed": a.seed, "seconds": round(time.time() - t0, 1)}, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_category"}, indent=1))


if __name__ == "__main__":
    main()
