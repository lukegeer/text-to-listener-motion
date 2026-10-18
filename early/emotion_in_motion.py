# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scikit-learn", "matplotlib"]
# ///
"""Is emotion readable from the motion of one behavior? For each behavior token with enough units, the unit's motion features (body: the 84 hand-built
features and the 64-dim learned description; head: the 16 head features) predict the unit's face-model emotion,
valence and arousal averaged over the unit and centered on the person's own mean over all their units. Positive
against negative is the top against the bottom tercile of centered valence within the token, worked-up against calm
the same for arousal. Logistic regression (balanced, standardized), train people to test people, AUC; ridge R^2 for
the continuous targets; a floor from labels shuffled within person. Also one token-agnostic model over all units
(features plus the token one-hot). Writes results.json, tables/per_token.csv, figures/emotion_in_motion.png/pdf.

    uv run analyses/emotion_in_motion.py --out ../docs/reports/2026-10-19-emotion-in-motion/
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS  # noqa: E402


def load_units(table, units_csv, feats, movement):
    rows = list(csv.DictReader(open(table))); meta = list(csv.DictReader(open(units_csv)))
    X = np.nan_to_num(np.concatenate([np.load(f).astype(np.float32) for f in feats], 1))
    by = collections.defaultdict(list)
    for i, r in enumerate(rows):
        if r["unlabeled"] != "1":
            by[r["file_id"]].append(i)
    out = []  # (index, token, participant, split, valence, arousal)
    cache = {}
    for f, idx in by.items():
        p = movement / "emotion_valence" / f"{f}.npy"
        if not p.exists():
            continue
        v = np.load(p).ravel(); ar = np.load(movement / "emotion_arousal" / f"{f}.npy").ravel(); ok = np.load(movement / "is_valid" / f"{f}.npy").ravel() > 0.5
        for i in idx:
            r = rows[i]; fs, fe = int(round(float(r["start_s"]) * FPS)), int(round(float(r["end_s"]) * FPS)); m = ok[fs:fe]
            if m.sum() < 3 or float(meta[i].get("valid_frac", 1)) < 0.9:
                continue
            name = r["majority"].lower().replace("_", " ") if r["majority"] else f"cluster {int(r['cluster']):03d}"
            out.append((i, name, r["participant"], meta[i]["split"], float(v[fs:fe][m].mean()), float(ar[fs:fe][m].mean())))
    return X, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement"); ap.add_argument("--min-units", type=int, default=800); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    sets = {"body": load_units(D / "seamless_units_body" / "units_clusters_v6.csv", D / "seamless_units_body" / "units.csv", [D / "seamless_units_body" / "units_features.npy", D / "seamless_units_body" / "units_embed_v2_big.npy"], a.movement),
            "head": load_units(D / "seamless_units_head_trk1s" / "units_clusters_clf_knn_k32_features.csv", D / "seamless_units_head_trk1s" / "units.csv", [D / "seamless_units_head_trk1s" / "units_features.npy"], a.movement)}
    rows = []; res = dict(per_token={}, all_units={})
    rng = np.random.default_rng(0)
    for stream, (X, U) in sets.items():
        # center per person over all their units in this stream
        pm = collections.defaultdict(list)
        for u in U:
            pm[u[2]].append((u[4], u[5]))
        pmean = {p: np.mean(v, 0) for p, v in pm.items()}
        idx = np.array([u[0] for u in U]); tokn = np.array([u[1] for u in U]); split = np.array([u[3] for u in U]); people = np.array([u[2] for u in U])
        cv = np.array([u[4] - pmean[u[2]][0] for u in U]); ca = np.array([u[5] - pmean[u[2]][1] for u in U]); rv = np.array([u[4] for u in U])
        print(f"{stream}: {len(U)} units with emotion, {len(pmean)} people", flush=True)

        def run(mask, label):
            Xm = X[idx[mask]]; tr = split[mask] == "train"; te = split[mask] == "test"
            if tr.sum() < 200 or te.sum() < 60:
                return None
            sc = StandardScaler().fit(Xm[tr]); Z = sc.transform(Xm)
            e = dict(token=label, stream=stream, n_train=int(tr.sum()), n_test=int(te.sum()))
            for tname, tgt in (("valence", cv[mask]), ("arousal", ca[mask]), ("valence_raw", rv[mask])):
                lo, hi = np.percentile(tgt[tr], [100 / 3, 200 / 3]); y = np.where(tgt >= hi, 1, np.where(tgt <= lo, 0, -1))
                m_tr, m_te = tr & (y >= 0), te & (y >= 0)
                clf = LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced").fit(Z[m_tr], y[m_tr])
                auc = roc_auc_score(y[m_te], clf.decision_function(Z[m_te]))
                # floor: labels shuffled within person
                ys = y.copy()
                for p in np.unique(people[mask][m_tr]):
                    sel = np.flatnonzero(m_tr & (people[mask] == p)); ys[sel] = ys[rng.permutation(sel)]
                clf_s = LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced").fit(Z[m_tr], ys[m_tr])
                auc_s = roc_auc_score(y[m_te], clf_s.decision_function(Z[m_te]))
                r2 = Ridge(alpha=10.0).fit(Z[tr], tgt[tr]).score(Z[te], tgt[te])
                e[f"auc_{tname}"] = round(float(auc), 3); e[f"auc_{tname}_shuffled"] = round(float(auc_s), 3); e[f"r2_{tname}"] = round(float(r2), 4); e[f"n_test_{tname}"] = int(m_te.sum())
            return e
        for name in sorted(set(tokn), key=lambda s: -(tokn == s).sum()):
            m = tokn == name
            if m.sum() < a.min_units:
                continue
            e = run(m, name)
            if e:
                rows.append(e); res["per_token"][f"{stream}:{name}"] = e; print(e, flush=True)
        # all units with the token one-hot
        names = sorted(set(tokn)); oh = np.array([[t == n for n in names] for t in tokn], float)
        X_all = np.concatenate([X[idx], oh], 1)
        X_backup = X; X = np.concatenate([X, np.zeros((len(X), len(names)))], 1); X[idx] = X_all
        e = run(np.ones(len(U), bool), f"all {stream} units + token")
        X = X_backup
        if e:
            res["all_units"][stream] = e; rows.append(e); print(e, flush=True)
    with open(a.out / "tables" / "per_token.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / "run.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sty = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"
    if sty.exists():
        plt.style.use(sty)
    named = [r for r in rows if not r["token"].startswith("cluster")]
    fig, ax = plt.subplots(figsize=(7, 3)); xs = np.arange(len(named)); w = 0.38
    ax.bar(xs - w / 2, [r["auc_valence"] for r in named], w, label="positive vs negative (centered valence)"); ax.bar(xs + w / 2, [r["auc_arousal"] for r in named], w, label="worked up vs calm (centered arousal)")
    ax.plot(xs, [r["auc_valence_shuffled"] for r in named], "k_", ms=10, label="labels shuffled within person"); ax.axhline(0.5, color="gray", lw=0.8, ls="--")
    ax.set_xticks(xs, [r["token"] for r in named], rotation=30, ha="right", fontsize=7); ax.set_ylabel("AUC, held-out people"); ax.set_ylim(0.4, 0.8); ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"emotion_in_motion.{ext}")


if __name__ == "__main__":
    main()
