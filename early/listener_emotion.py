# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "scikit-learn", "matplotlib"]
# ///
"""Is emotion visible in listener behavior at all, label-free?

Listening windows: 3 s at a 1.5 s hop over every V00 recording with movement files, kept when the partner has a timed
word overlapping the window and the person has none (seamless_pose transcripts, partner by lib.seamless.partner_id),
every skeleton frame valid (seamless_pose/<file_id>/is_valid.npy). The face tracker counts as present when its
is_valid mean over the window is above 0.5 (train_labeler.tracker_window's rule), and the HEAD features are computed only
when it is valid on at least 90% of the frames (else NaN, which the trees and the nan-means skip); windows without it keep their body
features (has_tracker 0) but carry no emotion and no head features, so they only enter the counts.
Emotion per window: mean valence and mean arousal of the listener's own face over the tracker-valid frames, centered
per person by that person's median over their listening windows, then terciles within person (low, mid, high).
Features per window, label-free, in groups: HEAD (tracker pitch / yaw / roll std in degrees, 1 to 4 Hz share of the
pitch and yaw power, angular speed mean and max in degrees per s, count of pitch reversals, prominence 2 degrees);
HANDS (wrist speed mean and max over both wrists, wrist excursion, the smallest fingertip to face distance, share of
frames with a fingertip within 12 cm of the face joints); POSTURE (torso lean from vertical mean and change, shoulder
and head height above the pelvis); STILLNESS (share of frames with the mean body-joint speed under --still m/s,
whole-body speed mean); ALL86 (train_labeler.features, the labeler's 86 window features).
Analyses: (a) within-person effect per feature, mean(high) minus mean(low) over the person's sd, people with at
least 30 windows, 95% bootstrap over people; (b) held-out AUC of a HistGradientBoostingClassifier (sklearn defaults with early
stopping on, so the seed moves its validation split; train people to test people, windows.csv split) telling high from
low tercile per group, five seeds, a 95% bootstrap interval over the test people on the seed-averaged scores, with labels shuffled within
person as the floor; (c) R^2 per feature from person identity and from the person-centered (valence, arousal) linear
fit; (d) per person and tercile, pitch reversals per minute and face-contact share.
Writes tables/windows.csv, effects.csv, auc.csv, r2.csv, rates.csv, figures/effects, auc, rates (png, pdf),
results.json, run.json.

Default run: a seeded pick of --cap 200 recordings (round-robin over people, so as many distinct people as possible,
the first --min-test 40 from test-split people); --all runs every recording.

    uv run analyses/listener_emotion.py --out ../docs/reports/2026-11-05-listener-emotion/   (--smoke: 20 recordings, --all: 1,123)
"""
import argparse, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D, FPS, participant, partner_id, words  # noqa: E402
from train_labeler import features as features86, TIPS, WRIST  # noqa: E402

FACE = [55, 56, 57, 15, 58, 59]  # nose, eyes, head, ears
BODY = list(range(22))
WIN, HOP = 3.0, 1.5
HEAD_VALID = 0.9  # HEAD features only when the tracker is valid on this share of the window's frames (emotion needs 0.5)
GROUPS = {"HEAD": ["head_pitch_std", "head_yaw_std", "head_roll_std", "head_pitch_band_frac", "head_yaw_band_frac",
                   "head_speed_mean", "head_speed_max", "head_pitch_reversals"],
          "HANDS": ["wrist_speed_mean", "wrist_speed_max", "wrist_excursion", "tip_face_min", "face_contact_share"],
          "POSTURE": ["lean_mean", "lean_change", "shoulder_height", "head_height"],
          "STILLNESS": ["still_share", "body_speed_mean"]}
UNITS = {"std": "deg", "band_frac": "fraction", "speed_mean": "deg/s", "speed_max": "deg/s", "reversals": "count",
         "wrist_speed": "m/s", "excursion": "m", "tip_face": "m", "share": "fraction", "lean": "deg", "height": "m", "body_speed": "m/s"}


def band_frac(s):
    s = s - s.mean()
    P = np.abs(np.fft.rfft(s)) ** 2; fr = np.fft.rfftfreq(len(s), 1 / FPS)
    return float(P[(fr >= 1) & (fr <= 4)].sum() / max(P.sum(), 1e-9))


def head_feats(R):
    """R (n, 3) tracker head rotation in radians: pitch x, yaw y, roll z."""
    from scipy.signal import find_peaks
    d = np.degrees(R)
    sp = np.linalg.norm(np.diff(d, axis=0), axis=1) * FPS
    rev = len(find_peaks(d[:, 0], prominence=2)[0]) + len(find_peaks(-d[:, 0], prominence=2)[0])
    return [float(d[:, 0].std()), float(d[:, 1].std()), float(d[:, 2].std()), band_frac(d[:, 0]), band_frac(d[:, 1]),
            float(sp.mean()), float(sp.max()), float(rev)]


def body_feats(J, still):
    """J (n, 70, 3) float32; y points down. HANDS, POSTURE and STILLNESS features."""
    up = -J[:, :, 1]
    w = J[:, [WRIST["left"], WRIST["right"]]]
    v = np.linalg.norm(np.diff(w, axis=0), axis=2) * FPS  # (n-1, 2)
    exc = float(max(np.linalg.norm(w[:, k].max(0) - w[:, k].min(0)) for k in range(2)))
    tips = J[:, TIPS["left"] + TIPS["right"]]
    d = np.linalg.norm(tips[:, :, None] - J[:, None, FACE], axis=-1).min(axis=(1, 2))
    lean = J[:, 9] - J[:, 0]; lean = lean / np.linalg.norm(lean, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(-lean[:, 1], -1, 1)))  # from vertical
    rel = np.degrees(np.arccos(np.clip((lean * lean[0]).sum(1), -1, 1)))
    bs = np.linalg.norm(np.diff(J[:, BODY], axis=0), axis=2).mean(1) * FPS
    return [float(v.mean()), float(v.max()), exc, float(d.min()), float((d < 0.12).mean()),
            float(ang.mean()), float(rel.max()), float((up[:, [16, 17]].mean(1) - up[:, 0]).mean()), float((up[:, 15] - up[:, 0]).mean()),
            float((bs < still).mean()), float(bs.mean())]


def overlaps(ws, s, e):
    return any(w["start"] < e and w["end"] > s for w in ws)


def collect(file_ids, poses, joints_dir, movement, still, log):
    rows, X86, names86, skipped = [], [], None, {"no_partner": 0, "no_joints": 0}
    for i, f in enumerate(file_ids):
        p = partner_id(f, poses); jp = joints_dir / f"{f}.npy"
        if p is None:
            skipped["no_partner"] += 1; continue
        if not jp.exists():
            skipped["no_joints"] += 1; continue
        own = [w for w in words(poses / f) if w.get("end") is not None]; other = [w for w in words(poses / p) if w.get("end") is not None]
        J = np.load(jp, mmap_mode="r"); n = len(J)
        sv = np.load(poses / f / "is_valid.npy") if (poses / f / "is_valid.npy").exists() else np.ones(n, bool)
        val = np.load(movement / "emotion_valence" / f"{f}.npy", mmap_mode="r"); aro = np.load(movement / "emotion_arousal" / f"{f}.npy", mmap_mode="r")
        R = np.load(movement / "alignment_head_rotation" / f"{f}.npy", mmap_mode="r"); tv = np.load(movement / "is_valid" / f"{f}.npy", mmap_mode="r")
        L = int(WIN * FPS); person = participant(f)
        for s0 in range(0, n - L + 1, int(HOP * FPS)):
            s, e = s0 / FPS, (s0 + L) / FPS
            if not overlaps(other, s, e) or overlaps(own, s, e) or not sv[s0:s0 + L].all():
                continue
            Jw = np.asarray(J[s0:s0 + L], dtype=np.float32)
            m = np.asarray(tv[s0:s0 + L]).reshape(-1) > 0.5
            has = float(m.mean()) > 0.5; head_ok = float(m.mean()) >= HEAD_VALID
            r = dict(file_id=f, participant=person, start_s=round(s, 1), end_s=round(e, 1), has_tracker=int(has), tracker_frac=round(float(m.mean()), 3),
                     valence=float(np.asarray(val[s0:s0 + L]).reshape(-1)[m].mean()) if has else np.nan,
                     arousal=float(np.asarray(aro[s0:s0 + L]).reshape(-1)[m].mean()) if has else np.nan)
            hf = head_feats(np.asarray(R[s0:s0 + L], dtype=np.float64)) if head_ok else [np.nan] * len(GROUPS["HEAD"])
            r.update(zip(GROUPS["HEAD"], hf)); r.update(zip(sum([GROUPS[g] for g in ("HANDS", "POSTURE", "STILLNESS")], []), body_feats(Jw, still)))
            f86, names86 = features86(Jw)
            rows.append(r); X86.append(f86)
        if (i + 1) % 100 == 0:
            log(f"{i + 1}/{len(file_ids)} recordings, {len(rows)} windows")
    return rows, np.array(X86, np.float32), names86, skipped


def pick(file_ids, split, cap, min_test, rng):
    """Round-robin over people in a seeded order, test people first until min_test recordings, then everyone."""
    by = {}
    for f in file_ids:
        by.setdefault(participant(f), []).append(f)
    people = list(by); rng.shuffle(people)
    for p in people:
        rng.shuffle(by[p])
    def rr(ps, k, taken):
        out, i = [], 0
        while len(out) < k and any(len(by[p]) > i for p in ps):
            for p in ps:
                if len(by[p]) > i and by[p][i] not in taken and len(out) < k:
                    out.append(by[p][i])
            i += 1
        return out
    chosen = rr([p for p in people if split.get(p) == "test"], min_test, set())
    chosen += rr(people, cap - len(chosen), set(chosen))
    return sorted(chosen)


def boot_mean(x, rng, n_boot):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return [np.nan, np.nan]
    bs = rng.choice(x, (n_boot, len(x))).mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement"); ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--joints", type=Path, default=D / "seamless_joints"); ap.add_argument("--windows-csv", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--still", type=float, default=0.02, help="mean body-joint speed (m/s) under which a frame counts as still")
    ap.add_argument("--min-windows", type=int, default=30); ap.add_argument("--n-boot", type=int, default=1000); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--cap", type=int, default=200, help="recordings in the seeded pick"); ap.add_argument("--min-test", type=int, default=40, help="of them from test-split people")
    ap.add_argument("--all", action="store_true", help="every recording instead of the pick")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--smoke", action="store_true", help="20 recordings, 50 bootstraps, 2 seeds")
    a = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(0)
    if a.smoke:
        a.n_boot, a.seeds, a.min_windows = 50, 2, 5
    (a.out / "tables").mkdir(parents=True, exist_ok=True); (a.out / "figures").mkdir(exist_ok=True)
    log = lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import roc_auc_score

    all_ids = sorted(p.stem for p in (a.movement / "emotion_valence").glob("*.npy"))
    split = {}
    for r in csv.DictReader(open(a.windows_csv)):
        split[r["participant"]] = r["split"]
    file_ids = all_ids if a.all else pick(all_ids, split, 20 if a.smoke else a.cap, 5 if a.smoke else a.min_test, rng)
    log(f"{len(file_ids)} of {len(all_ids)} recordings, {len({participant(f) for f in file_ids})} people, {sum(split.get(participant(f)) == 'test' for f in file_ids)} from test people")
    rows, X86, names86, skipped = collect(file_ids, a.poses, a.joints, a.movement, a.still, log)
    log(f"{len(rows)} listening windows from {len(file_ids)} recordings, skipped {skipped}")
    feat_names = sum(GROUPS.values(), [])
    pid = np.array([r["participant"] for r in rows]); has = np.array([r["has_tracker"] for r in rows], bool)
    F = np.array([[r[k] for k in feat_names] for r in rows], np.float32)
    E = {t: np.array([r[t] for r in rows], float) for t in ("valence", "arousal")}
    # person-centering and terciles over the tracker windows only
    C, T = {}, {}
    for t in E:
        c = np.full(len(rows), np.nan); lab = np.full(len(rows), -1)
        for p in np.unique(pid):
            m = (pid == p) & has
            if m.sum() == 0:
                continue
            c[m] = E[t][m] - np.median(E[t][m])
            lo, hi = np.percentile(c[m], [100 / 3, 200 / 3])
            lab[m] = np.where(c[m] >= hi, 2, np.where(c[m] <= lo, 0, 1))
        C[t], T[t] = c, lab
    for i, r in enumerate(rows):
        r["split"] = split.get(r["participant"], "")
        for t in E:
            r[f"{t}_centered"] = round(float(C[t][i]), 4) if not np.isnan(C[t][i]) else ""; r[f"{t}_tercile"] = int(T[t][i])
    res = dict(n_recordings=len(file_ids), n_recordings_available=len(all_ids), n_recordings_test_people=int(sum(split.get(participant(f)) == "test" for f in file_ids)), cap=None if a.all else a.cap, n_windows=len(rows), n_windows_tracker=int(has.sum()), n_people=int(len(np.unique(pid))),
               n_people_tracker=int(len(np.unique(pid[has]))), skipped=skipped, still_threshold_m_s=a.still,
               n_windows_by_split={s: int((np.array([r["split"] for r in rows]) == s).sum()) for s in ("train", "test", "")},
               emotion_sd_within={t: round(float(np.nanstd(C[t])), 4) for t in E})
    res["n_recordings_no_tracker"] = int(sum(1 for f in file_ids if not any(r["has_tracker"] for r in rows if r["file_id"] == f)))
    Fall = np.concatenate([F, X86], 1); names_all = feat_names + names86
    groups = dict(GROUPS); groups["ALL"] = feat_names; groups["ALL86"] = names86
    col = {n: i for i, n in enumerate(names_all)}

    # (a) within-person effect sizes
    eff_rows, res["effects"] = [], {}
    counts = {p: int(((pid == p) & has).sum()) for p in np.unique(pid)}
    people = [p for p, k in counts.items() if k >= a.min_windows]
    res["n_people_effects"] = len(people)
    for t in E:
        for n in names_all:
            x = Fall[:, col[n]]; ds = []
            for p in people:
                m = pid == p; hi, lo = m & (T[t] == 2), m & (T[t] == 0)
                sd = np.nanstd(x[m & has])
                if sd > 0 and hi.sum() > 0 and lo.sum() > 0:
                    ds.append((np.nanmean(x[hi]) - np.nanmean(x[lo])) / sd)
            ci = boot_mean(ds, rng, a.n_boot)
            eff_rows.append(dict(target=t, feature=n, group=next((g for g in GROUPS if n in GROUPS[g]), "ALL86"), effect=round(float(np.mean(ds)), 4) if ds else np.nan,
                                 ci_lo=round(ci[0], 4), ci_hi=round(ci[1], 4), n_people=len(ds), n_windows=int((np.isin(pid, people) & has).sum() if ds else 0)))
    for t in E:
        top = sorted([r for r in eff_rows if r["target"] == t and r["feature"] in feat_names], key=lambda r: -abs(r["effect"]))[:5]
        res["effects"][t] = [dict(feature=r["feature"], effect=r["effect"], ci=[r["ci_lo"], r["ci_hi"]], n_people=r["n_people"]) for r in top]
        top86 = sorted([r for r in eff_rows if r["target"] == t and r["feature"] in names86], key=lambda r: -abs(r["effect"]))[:3]
        res["effects"][f"{t}_all86"] = [dict(feature=r["feature"], effect=r["effect"], ci=[r["ci_lo"], r["ci_hi"]]) for r in top86]
    log("effects done")

    # (b) held-out AUC per group, high vs low tercile, train people to test people
    sp = np.array([r["split"] for r in rows]); auc_rows, res["auc"] = [], {}
    for t in E:
        keep = has & (T[t] != 1); y = (T[t] == 2).astype(int)
        tr, te = keep & (sp == "train"), keep & (sp == "test")
        res["auc"][t] = dict(n_train=int(tr.sum()), n_test=int(te.sum()), n_people_train=int(len(np.unique(pid[tr]))), n_people_test=int(len(np.unique(pid[te]))))
        for g, fs in groups.items():
            Z = Fall[:, [col[n] for n in fs]]; aucs, flo, P = [], [], np.zeros(int(te.sum()))
            for seed in range(a.seeds):
                clf = HistGradientBoostingClassifier(early_stopping=True, random_state=seed).fit(Z[tr], y[tr])
                pr = clf.predict_proba(Z[te])[:, 1]; P += pr / a.seeds; aucs.append(roc_auc_score(y[te], pr))
                ys = y.copy(); r2 = np.random.default_rng(seed)
                for p in np.unique(pid[tr]):
                    m = tr & (pid == p); ys[m] = r2.permutation(ys[m])
                clf = HistGradientBoostingClassifier(early_stopping=True, random_state=seed).fit(Z[tr], ys[tr])
                flo.append(roc_auc_score(y[te], clf.predict_proba(Z[te])[:, 1]))
            # interval over test people: resample the people, AUC of their pooled windows on the seed-averaged scores
            yt, pt = y[te], pid[te]; tp = np.unique(pt); bs = []
            for _ in range(a.n_boot):
                mm = np.concatenate([np.flatnonzero(pt == p) for p in rng.choice(tp, len(tp))])
                if yt[mm].min() != yt[mm].max():
                    bs.append(roc_auc_score(yt[mm], P[mm]))
            row = dict(target=t, group=g, n_features=len(fs), auc=round(float(np.mean(aucs)), 3), auc_sd=round(float(np.std(aucs)), 3),
                       auc_people_lo=round(float(np.percentile(bs, 2.5)), 3), auc_people_hi=round(float(np.percentile(bs, 97.5)), 3),
                       auc_shuffled=round(float(np.mean(flo)), 3), auc_shuffled_sd=round(float(np.std(flo)), 3), n_train=int(tr.sum()), n_test=int(te.sum()))
            auc_rows.append(row); res["auc"][t][g] = {k: row[k] for k in ("auc", "auc_sd", "auc_people_lo", "auc_people_hi", "auc_shuffled", "auc_shuffled_sd", "n_features")}
        log(f"auc {t} done")

    # (c) R^2 from person identity and from the within-person (valence, arousal) fit, tracker windows
    r2_rows, res["r2"] = [], {}
    m = has & ~np.isnan(C["valence"]) & ~np.isnan(C["arousal"]); Em = np.stack([C["valence"][m], C["arousal"][m]], 1); pm = pid[m]
    for n in names_all:
        x = Fall[m, col[n]].astype(float); ok = ~np.isnan(x)
        if ok.sum() < 10 or np.nanstd(x) == 0:
            continue
        x, Ei, pi = x[ok], Em[ok], pm[ok]
        xc = x.copy()
        for p in np.unique(pi):
            xc[pi == p] -= x[pi == p].mean()
        sst = ((x - x.mean()) ** 2).sum(); ssw = (xc ** 2).sum()
        r2p = 1 - ssw / sst
        r2w = LinearRegression().fit(Ei, xc).score(Ei, xc)
        r2r = LinearRegression().fit(Ei, x).score(Ei, x)
        r2_rows.append(dict(feature=n, group=next((g for g in GROUPS if n in GROUPS[g]), "ALL86"), r2_person=round(float(r2p), 4), r2_emotion_within=round(float(r2w), 4),
                            r2_emotion_of_total=round(float(r2w * (1 - r2p)), 4), r2_emotion_raw=round(float(r2r), 4), n_windows=int(len(x))))
    for g in list(GROUPS) + ["ALL86"]:
        rs = [r for r in r2_rows if r["group"] == g]
        res["r2"][g] = dict(median_r2_person=round(float(np.median([r["r2_person"] for r in rs])), 4), median_r2_emotion_within=round(float(np.median([r["r2_emotion_within"] for r in rs])), 4),
                            max_r2_emotion_within=max(rs, key=lambda r: r["r2_emotion_within"])["feature"] + f" {max(r['r2_emotion_within'] for r in rs):.4f}", n_features=len(rs))
    log("r2 done")

    # (d) rates per person and tercile
    rate_rows, res["rates"] = [], {}
    for t in E:
        for name, x, scale in (("head_reversals_per_min", Fall[:, col["head_pitch_reversals"]], 60 / WIN), ("face_contact_share", Fall[:, col["face_contact_share"]], 1)):
            per = {k: [] for k in (0, 1, 2)}; diff = []
            for p in people:
                vals = {}
                for k in (0, 1, 2):
                    mm = (pid == p) & has & (T[t] == k)
                    if mm.sum():
                        vals[k] = float(np.nanmean(x[mm]) * scale); per[k].append(vals[k])
                if 0 in vals and 2 in vals:
                    diff.append(vals[2] - vals[0])
            ci = boot_mean(diff, rng, a.n_boot)
            row = dict(target=t, rate=name, low=round(float(np.mean(per[0])), 4), mid=round(float(np.mean(per[1])), 4), high=round(float(np.mean(per[2])), 4),
                       high_minus_low=round(float(np.mean(diff)), 4), ci_lo=round(ci[0], 4), ci_hi=round(ci[1], 4), n_people=len(diff))
            rate_rows.append(row); res["rates"][f"{t}_{name}"] = row

    for fn, rs in (("windows.csv", rows), ("effects.csv", eff_rows), ("auc.csv", auc_rows), ("r2.csv", r2_rows), ("rates.csv", rate_rows)):
        keys = list(dict.fromkeys(k for r in rs for k in r))
        with open(a.out / "tables" / fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rs)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    sha = lambda cwd: subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=cwd).stdout.strip()
    json.dump(dict(argv=sys.argv, commit_repo=sha(Path(__file__).resolve().parent),
                   inputs=[str(a.movement / f) for f in ("emotion_valence", "emotion_arousal", "alignment_head_rotation", "is_valid")] + [str(a.joints), str(a.poses / "<file_id>" / "transcript.jsonl"), str(a.poses / "<file_id>" / "is_valid.npy"), str(a.windows_csv)],
                   start=t0, end=time.time(), seconds=res["seconds"]), open(a.out / "run.json", "w"), indent=1)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sty = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"
    if sty.exists():
        plt.style.use(sty)
    gcol = dict(zip(GROUPS, ["C0", "C1", "C2", "C3"]))
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), sharex=True)
    for ax, lab, t in zip(axes, "ab", ("arousal", "valence")):
        rs = sorted([r for r in eff_rows if r["target"] == t and r["feature"] in feat_names], key=lambda r: r["effect"])
        ys = np.arange(len(rs))
        for y_, r in zip(ys, rs):
            ax.plot([r["ci_lo"], r["ci_hi"]], [y_, y_], color=gcol[r["group"]], lw=1.2); ax.plot(r["effect"], y_, "o", color=gcol[r["group"]], ms=4)
        ax.axvline(0, color="gray", lw=0.8, ls="--"); ax.set_yticks(ys); ax.set_yticklabels([r["feature"] for r in rs], fontsize=7)
        ax.set_xlabel(f"high minus low {t} tercile, in within-person sd"); ax.set_title(f"({lab}) {t}, n people {res['n_people_effects']}", loc="left", fontsize=9)
    for g, c in gcol.items():
        axes[1].plot([], [], "o", color=c, label=g)
    axes[1].legend(fontsize=7, loc="lower right"); fig.tight_layout()
    fig.savefig(a.out / "figures" / "effects.png", dpi=200); fig.savefig(a.out / "figures" / "effects.pdf"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True); gs = list(groups); xs = np.arange(len(gs))
    for ax, lab, t in zip(axes, "ab", ("arousal", "valence")):
        rs = [next(r for r in auc_rows if r["target"] == t and r["group"] == g) for g in gs]
        ax.bar(xs, [r["auc"] for r in rs], yerr=[r["auc_sd"] for r in rs], color="C0", width=0.6, label="features")
        ax.plot(xs, [r["auc_shuffled"] for r in rs], "k_", ms=12, label="labels shuffled within person")
        ax.axhline(0.5, color="gray", lw=0.8, ls="--"); ax.set_xticks(xs); ax.set_xticklabels(gs, fontsize=8); ax.set_ylim(0.4, 0.75)
        ax.set_title(f"({lab}) {t}, test windows {res['auc'][t]['n_test']}, people {res['auc'][t]['n_people_test']}", loc="left", fontsize=9)
    axes[0].set_ylabel("held-out AUC, high vs low tercile"); axes[1].legend(fontsize=7); fig.tight_layout()
    fig.savefig(a.out / "figures" / "auc.png", dpi=200); fig.savefig(a.out / "figures" / "auc.pdf"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, lab, (name, unit) in zip(axes, "ab", (("head_reversals_per_min", "pitch reversals per minute"), ("face_contact_share", "share of frames, fingertip within 12 cm of face"))):
        for k, t in enumerate(("arousal", "valence")):
            r = res["rates"][f"{t}_{name}"]; xs = np.arange(3) + (k - 0.5) * 0.35
            ax.bar(xs, [r["low"], r["mid"], r["high"]], width=0.35, label=t)
        ax.set_xticks(range(3)); ax.set_xticklabels(["low", "mid", "high"]); ax.set_xlabel("emotion tercile within person"); ax.set_ylabel(unit)
        ax.set_title(f"({lab}) mean over {res['n_people_effects']} people", loc="left", fontsize=9)
    axes[0].legend(fontsize=7); fig.tight_layout()
    fig.savefig(a.out / "figures" / "rates.png", dpi=200); fig.savefig(a.out / "figures" / "rates.pdf"); plt.close(fig)
    log("done")


if __name__ == "__main__":
    main()
