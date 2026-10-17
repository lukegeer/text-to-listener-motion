# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "scikit-learn", "matplotlib"]
# ///
"""Vocabulary v6, trust-scoped: a body unit gets
a human category name only when a classifier reaches --min-precision for that category on validation people; every
other unit keeps its shape-cluster token from the v5 body codebook with no human name.

Per unit the features are the geometry facts of motion_fragments.py --all (anchors/units/fragments.jsonl, flattened as
in experts_gate.rule_vec), the 84 hand-built features (units_features.npy) and the 64-number learned description
(units_embed_v2_big.npy). Anchors as cluster_codebook.anchor (multi-label). Per category with at least --min-train
anchored train positives: one-vs-rest logistic regression fitted on the train people minus a 15% validation slice;
on the validation anchored units the lowest score threshold whose precision is at least --min-precision (and at
least 5 predicted) is kept, else the category is untrusted. Negatives, validation and test are anchored units only: unlabeled
time is not a 'no', so precision on it cannot be measured. Every unit then gets the trusted category with the
largest score over its threshold, or the v5 cluster token <Gnnn>. Reports test-people precision and recall per
trusted category, the share of units named, the token count. Writes <units-dir>/units_clusters_v6.csv in the
codebook columns (build_corpus.py --codebook reads it), tables/trusted.csv, results.json, figures/trusted.png/pdf.

    uv run analyses/build_vocab_v6.py --out ../docs/reports/2026-10-18-vocab-v6/
    uv run analyses/build_vocab_v6.py --smoke --out <scratch>     # 15,000 units
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D  # noqa: E402
from cluster_codebook import anchor  # noqa: E402
from experts_gate import rule_vec  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--units-dir", type=Path, default=D / "seamless_units_body")
    ap.add_argument("--fragments", type=Path, default=D / "anchors" / "units" / "fragments.jsonl")
    ap.add_argument("--embed", default="units_embed_v2_big.npy")
    ap.add_argument("--codebook", default="units_clusters_clf_lr_k64_v2_big.csv")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--min-precision", type=float, default=0.4); ap.add_argument("--min-train", type=int, default=20)
    ap.add_argument("--exclude", nargs="*", default=["HEAD_", "NOD", "GESTURE_UNSPECIFIED", "FACE_PARTNER", "STILL", "HANDS_AT_REST"], help="category prefixes never named in this stream (head labels belong to the head stream, the catch-alls are the fallback)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(a.seed)
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.units_dir / "units.csv")))
    Xf = np.nan_to_num(np.load(a.units_dir / "units_features.npy").astype(np.float64)); Xe = np.nan_to_num(np.load(a.units_dir / a.embed).astype(np.float64))
    R = np.zeros((len(rows), len(rule_vec({"hands": {h: dict(start=dict(level=0, y=0, x=0, z=0, elbow="bent", reach="near body", shape="fist", curl_index=0, curl_others=0, horiz="body center", depth="at torso", palm="inward"), end=dict(level=0, y=0, x=0, z=0, elbow="bent", reach="near body", shape="fist", curl_index=0, curl_others=0, horiz="body center", depth="at torso", palm="inward"), path=dict(kind="still", reversals=0, loops=0, length=0, net=0), peak_speed=0, dirs=[], contact=[], dist_cm={r: 0 for r in ("face", "head", "neck", "chest", "hip", "lap", "other hand")}, max_level=0) for h in ("left", "right")}, "hands_together_frac": 0, "symmetry": 0, "wrist_dist_start_end": [0, 0], "torso": dict(shrug=0, lean_forward_deg=0, lean_side_deg=0, turn_deg=0), "head": dict(source="tracker", **{ax: dict(range=0, net=0, peaks_per_s=0, n_peaks=0) for ax in ("pitch", "yaw", "roll")})}, []))))
    have = np.zeros(len(rows), bool)
    for l in open(a.fragments):
        x = json.loads(l)
        if x.get("segment", "units") == "units" and x["unit"] < len(rows):
            R[x["unit"]] = rule_vec(x["fragments"], x["rule_labels"]); have[x["unit"]] = True
    print(f"{len(rows)} units, fragments for {have.sum()}", flush=True)
    X = np.concatenate([R, Xf, Xe], 1)
    moments = [{"file_id": r["file_id"], "split": r["split"], "s": float(r["annot_start_s"]), "e": float(r["annot_end_s"]), "cats": {c for c in r["categories"].split("|") if c}}
               for r in csv.DictReader(open(a.windows)) if r["kind"] == "annotated"]
    cats, _, _ = anchor(rows, moments)
    if a.smoke:
        keep = np.sort(np.concatenate([np.flatnonzero([bool(c) for c in cats]), rng.choice(len(rows), 15000, replace=False)]))
        keep = np.unique(keep); rows = [rows[i] for i in keep]; X = X[keep]; cats = [cats[i] for i in keep]
    people = np.array([r["participant"] for r in rows]); is_tr = np.array([r["split"] == "train" for r in rows])
    ptr = sorted(set(people[is_tr])); rng.shuffle(ptr); val_p = set(ptr[: max(1, len(ptr) * 15 // 100)])
    is_val = is_tr & np.isin(people, list(val_p)); is_fit = is_tr & ~is_val
    anch = np.array([bool(c) for c in cats])
    allc = sorted({c for s in cats for c in s})
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    fit_m, val_m, te_m = is_fit & anch, is_val & anch, ~is_tr & anch  # only human-labeled units can be negatives or be scored: unlabeled time is not labeled 'no'
    sc = StandardScaler().fit(X[fit_m]); Z = sc.transform(X)
    trusted = {}; scores = {}; table = []
    for c in allc:
        if any(c.startswith(x) for x in a.exclude):
            continue
        y = np.array([c in s for s in cats], float)
        ntr = int(y[is_fit & anch].sum())
        if ntr < a.min_train:
            continue
        clf = LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced").fit(Z[fit_m], y[fit_m])
        p = clf.predict_proba(Z)[:, 1]; scores[c] = p
        pv, yv = p[val_m], y[val_m]
        order = np.argsort(-pv); cum = np.cumsum(yv[order]); k = np.arange(1, len(order) + 1); prec = cum / k
        ok = np.flatnonzero((prec >= a.min_precision) & (k >= 5))
        thr = None
        if len(ok):
            kk = ok.max(); thr = float(pv[order][kk])
            rec_v = float(cum[kk] / max(1, yv.sum())); prec_v = float(prec[kk])
        pt, yt = p[te_m], y[te_m]
        row = dict(category=c, train_pos=ntr, val_pos=int(yv.sum()), test_pos=int(yt.sum()), threshold=round(thr, 4) if thr is not None else "", trusted=int(thr is not None))
        if thr is not None:
            trusted[c] = thr; pred = pt >= thr
            row.update(val_precision=round(prec_v, 3), val_recall=round(rec_v, 3), test_predicted=int(pred.sum()), test_precision=round(float((yt[pred] == 1).mean()), 3) if pred.sum() else "", test_recall=round(float(yt[pred].sum() / max(1, yt.sum())), 3))
        table.append(row); print(row, flush=True)
    # assignment
    cb = {int(r["unit"]): (int(r["cluster"]), r["majority"]) for r in csv.DictReader(open(a.units_dir / a.codebook))}
    names = sorted(trusted); name_id = {c: i for i, c in enumerate(names)}
    assign = []; n_named = 0
    for i, r in enumerate(rows):
        best = None
        for c in names:
            s_ = scores[c][i]
            if s_ >= trusted[c] and (best is None or s_ / trusted[c] > best[1]):
                best = (c, s_ / trusted[c])
        u = int(r["unit"]) if "unit" in r else i
        if best:
            assign.append((name_id[best[0]], best[0])); n_named += 1
        else:
            cl = cb.get(u, (0, ""))[0]; assign.append((len(names) + cl, f"G{cl:03d}"))
    tok_ids = sorted({t for t, _ in assign})
    with open(a.units_dir / "units_clusters_v6.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["unit", "file_id", "participant", "split", "start_s", "end_s", "cluster", "unlabeled", "majority"])
        for i, r in enumerate(rows):
            w.writerow([r.get("unit", i), r["file_id"], r["participant"], r["split"], r["start_s"], r["end_s"], assign[i][0], 0, assign[i][1] if assign[i][0] < len(names) else ""])
    # test any-of match of named test units against their labels
    te_named = [(assign[i][1], cats[i]) for i in np.flatnonzero(~is_tr & anch) if assign[i][0] < len(names)]
    anyof = float(np.mean([n in c for n, c in te_named])) if te_named else float("nan")
    with open(a.out / "tables" / "trusted.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in table for k in r}, key=lambda k: (k != "category", k))); w.writeheader(); w.writerows(table)
    res = dict(units=len(rows), anchored=int(anch.sum()), categories_tried=len(table), trusted=names, thresholds={c: round(t, 4) for c, t in trusted.items()}, min_precision=a.min_precision,
               named_units=n_named, named_share=round(n_named / len(rows), 4), tokens=len(tok_ids), named_test_anchored=len(te_named), named_test_anyof_match=round(anyof, 4),
               features=dict(rules=int(R.shape[1]), hand=int(Xf.shape[1]), embed=int(Xe.shape[1])), seconds=round(time.time() - t0, 1))
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / "run.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    tr = [r for r in table if r["trusted"] and r.get("test_precision") != ""]; tr.sort(key=lambda r: -float(r["test_precision"]))
    fig, ax = plt.subplots(figsize=(5.5, 2.8)); xs = np.arange(len(tr))
    ax.bar(xs - 0.2, [float(r["test_precision"]) for r in tr], 0.4, label="test precision"); ax.bar(xs + 0.2, [float(r["test_recall"]) for r in tr], 0.4, label="test recall")
    ax.axhline(a.min_precision, color="gray", ls="--", lw=0.8); ax.set_xticks(xs, [r["category"].lower().replace("_", "\n") for r in tr], fontsize=6); ax.legend(fontsize=7, frameon=False); ax.set_ylim(0, 1)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"trusted.{ext}")
    print(json.dumps({k: res[k] for k in ("trusted", "named_share", "tokens", "named_test_anyof_match")}, indent=1))


if __name__ == "__main__":
    main()
