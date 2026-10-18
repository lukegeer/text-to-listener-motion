# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scikit-learn"]
# ///
"""Is emotion a shared modulator across behaviors? Same units, features and person-centered targets as emotion_in_motion.py.
Train the emotion reader on the units of one group of body tokens, test it on the units of another group, held-out
people, AUC for positive vs negative (centered valence terciles within the test group) and worked up vs calm. Groups:
illustrator (open palms, point outward), adaptor (face touch, hands clasped), posture (hands on hips). Also the
within-group number for reference. Writes results.json, tables/transfer.csv.

    uv run analyses/emotion_transfer.py --out ../docs/reports/2026-10-19-emotion-in-motion/transfer/
"""
import argparse, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D  # noqa: E402
from emotion_in_motion import load_units  # noqa: E402

GROUPS = {"illustrator": {"open palms", "point outward"}, "adaptor": {"face touch", "hands clasped"}, "posture": {"hands on hips"}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement"); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); t0 = time.time(); (a.out / "tables").mkdir(parents=True, exist_ok=True)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    import collections
    X, U = load_units(D / "seamless_units_body" / "units_clusters_v6.csv", D / "seamless_units_body" / "units.csv", [D / "seamless_units_body" / "units_features.npy", D / "seamless_units_body" / "units_embed_v2_big.npy"], a.movement)
    pm = collections.defaultdict(list)
    for u in U:
        pm[u[2]].append((u[4], u[5]))
    pmean = {p: np.mean(v, 0) for p, v in pm.items()}
    idx = np.array([u[0] for u in U]); tokn = np.array([u[1] for u in U]); split = np.array([u[3] for u in U])
    cv = np.array([u[4] - pmean[u[2]][0] for u in U]); ca = np.array([u[5] - pmean[u[2]][1] for u in U])
    grp = np.array([next((g for g, s in GROUPS.items() if t in s), "") for t in tokn])
    Z = StandardScaler().fit(X[idx][split == "train"]).transform(X[idx])
    rows = []
    for g_tr in GROUPS:
        for g_te in GROUPS:
            e = dict(train_group=g_tr, test_group=g_te)
            for tname, tgt in (("valence", cv), ("arousal", ca)):
                m_tr = (grp == g_tr) & (split == "train"); m_te = (grp == g_te) & (split == "test")
                lo, hi = np.percentile(tgt[m_tr], [100 / 3, 200 / 3]); y_tr = np.where(tgt >= hi, 1, np.where(tgt <= lo, 0, -1))
                lo2, hi2 = np.percentile(tgt[m_te], [100 / 3, 200 / 3]); y_te = np.where(tgt >= hi2, 1, np.where(tgt <= lo2, 0, -1))
                s_tr = m_tr & (y_tr >= 0); s_te = m_te & (y_te >= 0)
                clf = LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced").fit(Z[s_tr], y_tr[s_tr])
                e[f"auc_{tname}"] = round(float(roc_auc_score(y_te[s_te], clf.decision_function(Z[s_te]))), 3); e[f"n_train_{tname}"] = int(s_tr.sum()); e[f"n_test_{tname}"] = int(s_te.sum())
            rows.append(e); print(e, flush=True)
    with open(a.out / "tables" / "transfer.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(rows=rows, seconds=round(time.time() - t0, 1)), open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / "run.json", "w"), indent=1)


if __name__ == "__main__":
    main()
