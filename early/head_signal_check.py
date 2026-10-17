# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "scikit-learn", "matplotlib"]
# ///
"""Which head signal tells a nod from a head shake, the skeleton's head angles or the face tracker's head rotation
(seamless_movement/alignment_head_rotation, fetched by fetch_movement.py)?

A nod is an up-down oscillation and a shake a left-right one, so on a clean signal the two should separate almost
perfectly. On the head stream's units (seamless_units_head) the 16 skeleton-based head features separate the
human-labeled nod-only from shake-only units at 58% against a 61% chance rate (2026-10-17, scratch), which caps
every clustering of the head stream. This script computes the same oscillation features from both signals for
every unit anchored to a single-label head moment (anchoring as cluster_codebook.anchor, labels restricted to
HEAD_CATS), and also over the whole human moment, and reports per signal: the AUC of a pitch-vs-yaw dominance
score for nod vs shake, a logistic regression's held-out accuracy (train people to test people) on the
oscillation features, the 8-way head label accuracy, and per-axis variance per label. Writes results.json,
tables/separability.csv, tables/per_label_axis.csv, figures/nod_shake.png/pdf.

    uv run analyses/head_signal_check.py --out ../docs/reports/2026-10-18-head-signal/
    uv run analyses/head_signal_check.py --smoke --out <scratch>    # 60 recordings
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D, FPS, head_pose  # noqa: E402
from cluster_codebook import HEAD_CATS, anchor  # noqa: E402

AXES = ("a0", "a1", "a2")


def osc_features(ang, fps=FPS):
    """ang (n, 3) angles in radians. Per axis: range (deg), peaks per second of the detrended signal, share of power
    in the 1 to 4 Hz band, dominant frequency; plus the pitch-vs-yaw dominance proxies for every axis pair."""
    from scipy.signal import find_peaks
    n = len(ang)
    out = {}
    if n < 4:
        for a in AXES:
            out.update({f"{a}_range": 0.0, f"{a}_peaks_s": 0.0, f"{a}_band": 0.0, f"{a}_dom_hz": 0.0})
        return out
    x = ang - ang.mean(0)
    for k, a in enumerate(AXES):
        s = x[:, k]
        out[f"{a}_range"] = float(np.degrees(s.max() - s.min()))
        pk, _ = find_peaks(s, prominence=np.radians(1.5))
        out[f"{a}_peaks_s"] = float(len(pk) / (n / fps))
        f = np.fft.rfftfreq(n, 1 / fps); P = np.abs(np.fft.rfft(s)) ** 2
        tot = P[1:].sum() or 1.0
        out[f"{a}_band"] = float(P[(f >= 1) & (f <= 4)].sum() / tot)
        out[f"{a}_dom_hz"] = float(f[1:][P[1:].argmax()]) if n > 2 else 0.0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--units-dir", type=Path, default=D / "seamless_units_head")
    ap.add_argument("--joints", type=Path, default=D / "seamless_joints")
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="60 recordings")
    a = ap.parse_args()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = list(csv.DictReader(open(a.units_dir / "units.csv")))
    moments = [{"file_id": r["file_id"], "split": r["split"], "s": float(r["annot_start_s"]), "e": float(r["annot_end_s"]),
                "cats": {c for c in r["categories"].split("|") if c} & HEAD_CATS}
               for r in csv.DictReader(open(a.windows)) if r["kind"] == "annotated"]
    moments = [m for m in moments if m["cats"]]
    cats, m_units, _ = anchor(rows, moments)
    files = sorted({m["file_id"] for m in moments})
    if a.smoke:
        files = files[:60]
    have = [f for f in files if (a.movement / "alignment_head_rotation" / f"{f}.npy").exists()]
    print(f"{len(files)} recordings with head moments, {len(have)} with the face tracker file", flush=True)

    # one record per (segment, signal): segment = anchored unit or whole moment
    recs = []  # dict(kind, signal, file_id, split, label, feats)
    for n, f in enumerate(have):
        J = np.load(a.joints / f"{f}.npy").astype(np.float32)
        eul_skel, _, _ = head_pose(np.nan_to_num(J))
        trk = np.load(a.movement / "alignment_head_rotation" / f"{f}.npy").astype(np.float32)
        valid = np.load(a.movement / "is_valid" / f"{f}.npy").astype(bool).ravel() if (a.movement / "is_valid" / f"{f}.npy").exists() else np.ones(len(trk), bool)
        trk = np.where(valid[:, None], trk, np.nan)
        # fill short gaps by hold
        for k in range(3):
            s = trk[:, k]; idx = np.where(~np.isnan(s), np.arange(len(s)), 0); np.maximum.accumulate(idx, out=idx); trk[:, k] = s[idx]
        trk = np.nan_to_num(trk)
        segs = []
        for mi, m in enumerate(moments):
            if m["file_id"] != f or len(m["cats"]) != 1:
                continue
            lab = next(iter(m["cats"]))
            segs.append(("moment", m["split"], lab, int(round(m["s"] * FPS)), int(round(m["e"] * FPS))))
            for ui in m_units[mi]:
                r = rows[ui]
                segs.append(("unit", r["split"], lab, int(round(float(r["start_s"]) * FPS)), int(round(float(r["end_s"]) * FPS))))
        for kind, split, lab, s, e in segs:
            for sig, ang in (("skeleton", eul_skel), ("tracker", trk)):
                seg = ang[max(0, s):min(len(ang), e)]
                recs.append(dict(kind=kind, signal=sig, file_id=f, split=split, label=lab, feats=osc_features(seg)))
        if n % 200 == 0:
            print(f"{n}/{len(have)} ({time.time() - t0:.0f} s)", flush=True)

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    res = dict(recordings=len(have), per=dict())
    fnames = list(recs[0]["feats"]) if recs else []
    table = []
    axis_rows = []
    for kind in ("unit", "moment"):
        for sig in ("skeleton", "tracker"):
            R = [r for r in recs if r["kind"] == kind and r["signal"] == sig]
            X = np.array([[r["feats"][k] for k in fnames] for r in R]); y = np.array([r["label"] for r in R]); tr = np.array([r["split"] == "train" for r in R])
            entry = dict(n_train=int(tr.sum()), n_test=int((~tr).sum()))
            # per label per axis mean range and peaks
            for lab in sorted(set(y)):
                sel = y == lab
                axis_rows.append(dict(kind=kind, signal=sig, label=lab, n=int(sel.sum()), **{f"{ax}_range": round(float(X[sel, fnames.index(f"{ax}_range")].mean()), 2) for ax in AXES},
                                      **{f"{ax}_peaks_s": round(float(X[sel, fnames.index(f"{ax}_peaks_s")].mean()), 2) for ax in AXES}))
            # nod vs shake: which axis pair separates best? try every ordered pair as (pitch, yaw) and take the best on TRAIN only
            ns = np.isin(y, ["NOD", "HEAD_SHAKE"])
            if ns.sum() > 20 and (ns & tr).sum() > 10 and (ns & ~tr).sum() > 10:
                best = None
                for p in range(3):
                    for q in range(3):
                        if p == q:
                            continue
                        score = (X[:, fnames.index(f"a{p}_peaks_s")] - X[:, fnames.index(f"a{q}_peaks_s")]) + (X[:, fnames.index(f"a{p}_range")] - X[:, fnames.index(f"a{q}_range")]) / 10
                        auc_tr = roc_auc_score((y[ns & tr] == "NOD").astype(int), score[ns & tr])
                        if best is None or auc_tr > best[0]:
                            best = (auc_tr, p, q, score)
                auc_tr, p, q, score = best
                auc_te = roc_auc_score((y[ns & ~tr] == "NOD").astype(int), score[ns & ~tr])
                sc = StandardScaler().fit(X[ns & tr]); clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(X[ns & tr]), y[ns & tr])
                acc = float((clf.predict(sc.transform(X[ns & ~tr])) == y[ns & ~tr]).mean())
                chance = float(max((y[ns & ~tr] == "NOD").mean(), (y[ns & ~tr] == "HEAD_SHAKE").mean()))
                entry.update(nod_shake=dict(pitch_axis=p, yaw_axis=q, auc_dominance_train=round(float(auc_tr), 3), auc_dominance_test=round(float(auc_te), 3),
                                            lr_acc_test=round(acc, 3), chance=round(chance, 3), n_test=int((ns & ~tr).sum())))
            # 8-way
            if (~tr).sum() > 10:
                sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
                pred = clf.predict(sc.transform(X[~tr]))
                entry.update(head8_lr_acc_test=round(float((pred == y[~tr]).mean()), 3), head8_chance=round(float(collections.Counter(y[~tr]).most_common(1)[0][1] / (~tr).sum()), 3),
                             head8_recall={lab: round(float((pred[y[~tr] == lab] == lab).mean()), 3) for lab in sorted(set(y[~tr]))})
            res["per"][f"{kind}_{sig}"] = entry
            table.append(dict(kind=kind, signal=sig, **{k: v for k, v in entry.items() if not isinstance(v, dict)},
                              **{f"nod_shake_{k}": v for k, v in entry.get("nod_shake", {}).items()}))
    with open(a.out / "tables" / "separability.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in table for k in r}, key=lambda k: (k != "kind", k != "signal", k))); w.writeheader(); w.writerows(table)
    with open(a.out / "tables" / "per_label_axis.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(axis_rows[0])); w.writeheader(); w.writerows(axis_rows)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()),
              open(a.out / "run.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    keys = [k for k in res["per"] if "nod_shake" in res["per"][k]]
    ax.bar(range(len(keys)), [res["per"][k]["nod_shake"]["auc_dominance_test"] for k in keys], color=["C0" if "skeleton" in k else "C1" for k in keys])
    ax.axhline(0.5, color="gray", ls="--", lw=0.8); ax.set_xticks(range(len(keys)), [k.replace("_", "\n") for k in keys]); ax.set_ylabel("AUC, nod vs head shake (test people)"); ax.set_ylim(0.4, 1)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"nod_shake.{ext}")
    print(json.dumps({k: res["per"][k].get("nod_shake") for k in res["per"]}, indent=1))


if __name__ == "__main__":
    main()
