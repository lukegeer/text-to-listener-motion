# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scikit-learn", "scipy", "matplotlib"]
# ///
"""Compare clustering methods for one codebook stream on the same embedding and the same held-out scoring.

Same inputs and anchoring as cluster_codebook.py (--part head or body, names restricted to the stream's
label set as --name-cats does). Every method clusters the train units, names each entry by the majority
category of its anchored train units (classify-then-cluster names by the predicted category instead),
assigns test units and is scored on the anchored test units of the held-out people.
Methods: kmeans (robust scaling, PCA 30, k-means seed 0, the reference from cluster_codebook.fit_set),
spherical (L2 normalized PCA scores, k-means), gmm (diagonal Gaussian mixture), ward (Ward linkage on a
--ward-sample of train units, cut at k, the rest to the nearest center), hdbscan (on the same sample,
noise points and their 1-NN followers unlabeled), seeded (k-means started from the per-category means of
the anchored train units, the rest of the k from k-means++), clf_lr and clf_knn (a logistic regression or a
10-NN classifier on the anchored train units, one row per category of a multi-label moment, predicts one
category for every unit, then k-means inside each predicted category with k shared in proportion to its
unit count, min 1, entry name = predicted category). kmeans and clf_* also run on the hand features and on
embedding + features (--features embed features concat). Per method and k: majority match on anchored
test units, one-name baseline, kNN(10) ceiling of the embedding, weighted purity, entries, distinct names,
share of entries named GESTURE_UNSPECIFIED, NOD vs HEAD_SHAKE mixing (share of named entries where both hold
at least 20% of the votes, share of NOD test units in an entry named HEAD_SHAKE and the reverse),
per-category recall, test unlabeled share (95th percentile within-cluster distance cutoff, or HDBSCAN noise)
and the match among the labeled test units. The best (method, features, k) by test match (ties by lower
mixing, then fewer unspecified entries) writes <units-dir>/units_clusters_<method>_k<k>.csv in
cluster_codebook's columns for build_corpus.py --codebook.

    uv run analyses/cluster_methods.py --part head --ks 16 32 64 --out ../docs/reports/<date>-cluster-methods/head/
    uv run analyses/cluster_methods.py --part body --ks 64 96 128 --out ../docs/reports/<date>-cluster-methods/body/
    uv run analyses/cluster_methods.py --part head --smoke --out <scratch>     # 20,000 units, first k, embed only
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402
from cluster_codebook import HEAD_CATS, MIX, UNITS_DIR, anchor, fit_set  # noqa: E402

UNSPEC = "GESTURE_UNSPECIFIED"
ALL_METHODS = ["kmeans", "spherical", "gmm", "ward", "hdbscan", "seeded", "clf_lr", "clf_knn"]
EMBED_ONLY = {"spherical", "gmm", "ward", "hdbscan", "seeded"}


def robust(X, is_tr):
    X = np.nan_to_num(X.astype(np.float64))
    med = np.median(X[is_tr], 0); iqr = np.percentile(X[is_tr], 75, 0) - np.percentile(X[is_tr], 25, 0); iqr[iqr == 0] = 1
    return np.clip((X - med) / iqr, -5, 5)


def pca30(Ztr, Zte, ncomp, seed):
    from sklearn.decomposition import PCA
    p = PCA(n_components=min(ncomp, Ztr.shape[1]), random_state=seed).fit(Ztr)
    return p.transform(Ztr), p.transform(Zte)


def cutoff_unlabeled(Ptr, lab_tr, Pte, lab_te):
    """Test unit unlabeled when farther from its entry's train mean than the 95th percentile of that entry's train units."""
    unl = np.zeros(len(lab_te), bool)
    for c in np.unique(lab_te):
        tr = Ptr[lab_tr == c]
        if len(tr) < 2:
            continue
        mu = tr.mean(0); cut = np.percentile(np.linalg.norm(tr - mu, axis=1), 95)
        m = lab_te == c; unl[m] = np.linalg.norm(Pte[m] - mu, axis=1) > cut
    return unl


def nearest_center(P, lab, Q):
    ids = np.unique(lab); C = np.stack([P[lab == c].mean(0) for c in ids])
    d = ((Q[:, None, :] - C[None]) ** 2).sum(-1) if len(Q) < 20000 else np.concatenate([((q[:, None, :] - C[None]) ** 2).sum(-1) for q in np.array_split(Q, len(Q) // 10000 + 1)])
    return ids[d.argmin(1)]


def classify(Ztr, Zte, cats_tr, kind, seed):
    """One category per unit from a classifier trained on anchored train units (one row per category)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    idx, y = zip(*[(i, c) for i, cs in enumerate(cats_tr) for c in sorted(cs)])
    Xa = Ztr[list(idx)]
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed) if kind == "lr" else KNeighborsClassifier(10, metric="cosine")
    clf.fit(Xa, list(y))
    return clf.predict(Ztr), clf.predict(Zte)


def within_category(Ptr, Pte, pred_tr, pred_te, k, seed):
    """k-means inside each predicted category, k shared by unit count (min 1). Returns int labels and {label: category}."""
    from sklearn.cluster import KMeans
    n = collections.Counter(pred_tr.tolist()); cats = sorted(set(pred_tr) | set(pred_te))
    kc = {c: max(1, int(round(k * n[c] / len(pred_tr)))) for c in cats}
    lab_tr, lab_te, names, nxt = np.zeros(len(pred_tr), int), np.zeros(len(pred_te), int), {}, 0
    for c in cats:
        mtr, mte = pred_tr == c, pred_te == c
        kk = min(kc[c], int(mtr.sum()))
        if kk <= 1:
            lab_tr[mtr] = nxt; lab_te[mte] = nxt; names[nxt] = c; nxt += 1; continue
        km = KMeans(kk, n_init=3, random_state=seed).fit(Ptr[mtr])
        lab_tr[mtr] = km.labels_ + nxt
        if mte.any():
            lab_te[mte] = km.predict(Pte[mte]) + nxt
        for j in range(kk):
            names[nxt + j] = c
        nxt += kk
    return lab_tr, lab_te, names


def metrics(lab_tr, lab_te, unl_te, cats_tr, cats_te, names=None, top_cat=None):
    """Entry naming (train anchor majority unless names given) and every reported number."""
    votes = collections.defaultdict(collections.Counter); n_anch = collections.Counter()
    for l, c in zip(lab_tr, cats_tr):
        if c and l != -1:
            votes[l].update(sorted(c)); n_anch[l] += 1  # sorted: set order is per-process, tied votes would otherwise flip names between runs
    entries = sorted(set(lab_tr.tolist()) - {-1})
    if names is None:
        names = {l: votes[l].most_common(1)[0][0] for l in votes}
    purity = {l: votes[l].most_common(1)[0][1] / sum(votes[l].values()) for l in votes}
    wsum = sum(n_anch.values())
    a_te = [(l, u, c) for l, u, c in zip(lab_te, unl_te, cats_te) if c]
    hit = [names.get(l) in c for l, u, c in a_te]
    hit_lab = [names.get(l) in c for l, u, c in a_te if not u and l != -1]
    a_tr = [(l, c) for l, c in zip(lab_tr, cats_tr) if c]
    both = {l for l, v in votes.items() if v["NOD"] / sum(v.values()) >= MIX and v["HEAD_SHAKE"] / sum(v.values()) >= MIX}
    cross = {}
    for A, B in (("NOD", "HEAD_SHAKE"), ("HEAD_SHAKE", "NOD")):
        idx = [l for l, u, c in a_te if A in c]
        cross[f"{A}_as_{B}"] = round(sum(names.get(l) == B for l in idx) / len(idx), 4) if idx else None
    recall = {}
    for c in sorted({x for cs in cats_te for x in cs}):
        idx = [l for l, u, cc in a_te if c in cc]
        recall[c] = {"n_test": len(idx), "recall": round(sum(names.get(l) == c for l in idx) / len(idx), 4)}
    return {"entries": len(entries), "entries_named": len([l for l in entries if l in names]),
            "distinct_names": len(set(names[l] for l in entries if l in names)),
            "unspecified_entries": sum(names.get(l) == UNSPEC for l in entries),
            "unspecified_entry_share": round(sum(names.get(l) == UNSPEC for l in entries) / max(1, len(entries)), 4),
            "weighted_purity": round(sum(purity[l] * n_anch[l] for l in purity) / wsum, 4) if wsum else None,
            "majority_match_train": round(float(np.mean([names.get(l) in c for l, c in a_tr])), 4),
            "majority_match_test": round(float(np.mean(hit)), 4), "n_test": len(a_te),
            "majority_match_test_se": round(float(np.sqrt(np.mean(hit) * (1 - np.mean(hit)) / max(1, len(hit)))), 4),
            "majority_match_test_labeled": round(float(np.mean(hit_lab)), 4) if hit_lab else None,
            "baseline_match_test": round(float(np.mean([top_cat in c for l, u, c in a_te])), 4),
            "test_unlabeled_share": round(float(np.mean(unl_te)), 4),
            "nod_shake_mixed_entries": len(both), "nod_shake_mixed_share": round(len(both) / max(1, len(votes)), 4),
            "entries_nod": sum(names.get(l) == "NOD" for l in entries), "entries_head_shake": sum(names.get(l) == "HEAD_SHAKE" for l in entries),
            **cross, "per_category": recall}, names, votes, purity


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=["head", "body"], required=True)
    ap.add_argument("--units-dir", type=Path, default=None)
    ap.add_argument("--embed", default="units_embed.npy", help="learned description in --units-dir; a units_embed_<tag>.npy suffixes the winner's table with _<tag>")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--features", nargs="+", default=["embed", "features", "concat"], choices=["embed", "features", "concat"])
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    ap.add_argument("--ks", type=int, nargs="+", default=None, help="default head 16 32 64, body 64 96 128")
    ap.add_argument("--ward-sample", type=int, default=20000)
    ap.add_argument("--hdbscan-min-size", type=int, default=30)
    ap.add_argument("--hdbscan-min-samples", type=int, default=5)
    ap.add_argument("--hdbscan-eom", action="store_true", help="cluster_selection_method eom (few big clusters) instead of leaf")
    ap.add_argument("--components", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-write-best", action="store_true", help="skip the winner's per-unit table in the units dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="20,000 units, first k only, embed only, ward sample 5,000")
    a = ap.parse_args()
    a.units_dir = a.units_dir or D / UNITS_DIR[a.part]
    a.ks = a.ks or ([16, 32, 64] if a.part == "head" else [64, 96, 128])
    t0 = time.time(); rng = np.random.default_rng(a.seed)
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(open(a.units_dir / "units.csv")))
    E = np.load(a.units_dir / a.embed); F = np.load(a.units_dir / "units_features.npy")
    tag = "" if a.embed == "units_embed.npy" else "_" + Path(a.embed).stem.replace("units_embed_", "").replace("units_", "")
    assert len(rows) == len(E) == len(F)
    if a.smoke:
        keep = np.sort(rng.choice(len(rows), min(20000, len(rows)), replace=False))
        rows, E, F = [rows[i] for i in keep], E[keep], F[keep]
        a.ks, a.features, a.ward_sample = a.ks[:1], ["embed"], min(a.ward_sample, 5000)
    moments = [{"file_id": r["file_id"], "split": r["split"], "s": float(r["annot_start_s"]), "e": float(r["annot_end_s"]),
                "cats": {c for c in r["categories"].split("|") if c}} for r in csv.DictReader(open(a.windows)) if r["kind"] == "annotated"]
    for m in moments:
        m["cats"] = (m["cats"] & HEAD_CATS) if a.part == "head" else (m["cats"] - HEAD_CATS)
    moments = [m for m in moments if m["cats"]]
    cats, _, _ = anchor(rows, moments)
    is_tr = np.array([r["split"] == "train" for r in rows])
    cats_tr, cats_te = [c for c, t in zip(cats, is_tr) if t], [c for c, t in zip(cats, is_tr) if not t]
    top_cat = collections.Counter(x for c in cats_tr for x in c).most_common(1)[0][0]
    print(f"{len(rows)} units ({is_tr.sum()} train), anchored train {sum(map(bool, cats_tr))}, test {sum(map(bool, cats_te))}", flush=True)

    Z = {"embed": robust(E, is_tr), "features": robust(F, is_tr)}
    Z["concat"] = np.concatenate([Z["embed"], Z["features"]], 1)
    # kNN(10) ceiling of the raw embedding, cosine, as train_unit_encoder.knn_match
    atr, ate = [i for i, c in enumerate(cats_tr) if c], [i for i, c in enumerate(cats_te) if c]
    A = E[is_tr][atr].astype(np.float64); B = E[~is_tr][ate].astype(np.float64)
    A /= np.linalg.norm(A, axis=1, keepdims=True).clip(1e-6); B /= np.linalg.norm(B, axis=1, keepdims=True).clip(1e-6)
    nn = np.argsort(-(B @ A.T), axis=1)[:, :10]
    knn = float(np.mean([collections.Counter(c for j in r for c in sorted(cats_tr[atr[j]])).most_common(1)[0][0] in cats_te[ate[i]] for i, r in enumerate(nn)]))

    from sklearn.cluster import KMeans, kmeans_plusplus, HDBSCAN
    from sklearn.mixture import GaussianMixture
    from scipy.cluster.hierarchy import linkage, fcluster
    from sklearn.neighbors import NearestNeighbors
    runs, tables = [], {}
    for feat in a.features:
        Ztr, Zte = Z[feat][is_tr], Z[feat][~is_tr]
        Ptr, Pte = pca30(Ztr, Zte, a.components, a.seed)
        Ntr, Nte = Ptr / np.linalg.norm(Ptr, axis=1, keepdims=True).clip(1e-6), Pte / np.linalg.norm(Pte, axis=1, keepdims=True).clip(1e-6)
        samp = np.sort(rng.choice(len(Ptr), min(a.ward_sample, len(Ptr)), replace=False))
        tree = linkage(Ptr[samp], "ward") if "ward" in a.methods and feat == "embed" else None
        preds = {m: classify(Ztr, Zte, cats_tr, m[4:], a.seed) for m in ("clf_lr", "clf_knn") if m in a.methods}
        clf_acc = {m: round(float(np.mean([p in c for p, c in zip(preds[m][1], cats_te) if c])), 4) for m in preds}
        hdb = None
        for k in a.ks:
            for method in a.methods:
                if feat != "embed" and method in EMBED_ONLY:
                    continue
                if method == "hdbscan" and hdb is not None:
                    continue  # k independent, run once
                t1 = time.time(); names = None
                if method == "kmeans":
                    w = fit_set(Ztr, Zte, list(range(Ztr.shape[1])), k, a.components, a.seed)
                    lab_tr, lab_te, unl = w["lab_tr"], w["lab_te"], w["unlabeled_te"]
                elif method == "spherical":
                    km = KMeans(k, n_init=3, random_state=a.seed).fit(Ntr)
                    lab_tr, lab_te = km.labels_, km.predict(Nte); unl = cutoff_unlabeled(Ntr, lab_tr, Nte, lab_te)
                elif method == "gmm":
                    g = GaussianMixture(k, covariance_type="diag", random_state=a.seed, max_iter=200).fit(Ptr)
                    lab_tr, lab_te = g.predict(Ptr), g.predict(Pte); unl = cutoff_unlabeled(Ptr, lab_tr, Pte, lab_te)
                elif method == "ward":
                    ls = fcluster(tree, k, "maxclust") - 1
                    lab_tr = nearest_center(Ptr[samp], ls, Ptr); lab_tr[samp] = ls
                    lab_te = nearest_center(Ptr, lab_tr, Pte); unl = cutoff_unlabeled(Ptr, lab_tr, Pte, lab_te)
                elif method == "hdbscan":
                    h = HDBSCAN(min_cluster_size=a.hdbscan_min_size, min_samples=a.hdbscan_min_samples, cluster_selection_method="eom" if a.hdbscan_eom else "leaf", copy=True).fit(Ptr[samp])
                    nbr = NearestNeighbors(n_neighbors=1).fit(Ptr[samp])
                    lab_tr = h.labels_[nbr.kneighbors(Ptr, return_distance=False)[:, 0]]; lab_tr[samp] = h.labels_
                    lab_te = h.labels_[nbr.kneighbors(Pte, return_distance=False)[:, 0]]
                    unl = lab_te == -1; hdb = True
                elif method == "seeded":
                    seeds_c = sorted({c for cs in cats_tr for c in cs})
                    C = np.stack([Ptr[[bool(cs) and c in cs for cs in cats_tr]].mean(0) for c in seeds_c])[:k]
                    if k > len(C):
                        C = np.concatenate([C, kmeans_plusplus(Ptr, k - len(C), random_state=a.seed)[0]])
                    km = KMeans(k, init=C, n_init=1, random_state=a.seed).fit(Ptr)
                    lab_tr, lab_te = km.labels_, km.predict(Pte); unl = cutoff_unlabeled(Ptr, lab_tr, Pte, lab_te)
                else:
                    ptr, pte = preds[method]
                    lab_tr, lab_te, names = within_category(Ptr, Pte, ptr, pte, k, a.seed); unl = cutoff_unlabeled(Ptr, lab_tr, Pte, lab_te)
                m, names, votes, purity = metrics(lab_tr, lab_te, unl, cats_tr, cats_te, names, top_cat)
                m.update(method=method, features=feat, k=k if method != "hdbscan" else None, seconds=round(time.time() - t1, 1),
                         classifier_accuracy_test=clf_acc.get(method))
                runs.append(m); tables[(method, feat, m["k"])] = (lab_tr, lab_te, unl, names, votes, purity)
                print(f"{feat:8s} {method:9s} k={m['k']}: match {m['majority_match_test']} purity {m['weighted_purity']} entries {m['entries']} "
                      f"unspec {m['unspecified_entries']} mixed {m['nod_shake_mixed_entries']} unl {m['test_unlabeled_share']} ({m['seconds']} s)", flush=True)

    key = lambda r: (r["majority_match_test"], -r["nod_shake_mixed_share"], -r["unspecified_entry_share"])
    best = max(runs, key=key)
    bk = (best["method"], best["features"], best["k"])
    lab_tr, lab_te, unl, names, votes, purity = tables[bk]
    best_table = None
    if not a.no_write_best:
        lab_all = np.zeros(len(rows), int); lab_all[is_tr] = lab_tr; lab_all[~is_tr] = lab_te
        unl_all = np.zeros(len(rows), bool); unl_all[~is_tr] = unl; unl_all[lab_all == -1] = True
        best_table = a.units_dir / f"units_clusters_{best['method']}_k{best['k'] or best['entries']}{tag}.csv"
        with open(best_table, "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["unit", "file_id", "participant", "split", "start_s", "end_s", "cluster", "unlabeled", "majority"])
            for i, r in enumerate(rows):
                wr.writerow([i, r["file_id"], r["participant"], r["split"], r["start_s"], r["end_s"], int(lab_all[i]), int(unl_all[i]), names.get(int(lab_all[i]), "")])
    n_tr_c = collections.Counter(lab_tr.tolist()); n_anch_best = collections.Counter(l for l, cs in zip(lab_tr.tolist(), cats_tr) if cs)
    with open(a.out / "tables" / f"entries_{best['method']}_{best['features']}_k{best['k']}.csv", "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["entry", "name", "n_train", "n_anchored_train", "top3", "purity"])
        for c in sorted(n_tr_c):
            wr.writerow([c, names.get(c, ""), n_tr_c[c], n_anch_best[c],
                         "|".join(f"{x}:{n}" for x, n in votes[c].most_common(3)), round(purity[c], 3) if c in purity else ""])

    cols = ["method", "features", "k", "entries", "entries_named", "distinct_names", "majority_match_test", "majority_match_test_se", "majority_match_test_labeled", "baseline_match_test",
            "majority_match_train", "weighted_purity", "unspecified_entries", "unspecified_entry_share", "nod_shake_mixed_entries", "nod_shake_mixed_share",
            "entries_nod", "entries_head_shake", "NOD_as_HEAD_SHAKE", "HEAD_SHAKE_as_NOD", "test_unlabeled_share", "classifier_accuracy_test", "seconds"]
    with open(a.out / "tables" / "methods.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); wr.writeheader(); wr.writerows(runs)
    with open(a.out / "tables" / "per_category.csv", "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["method", "features", "k", "category", "n_test", "recall"])
        for r in runs:
            for c, v in r["per_category"].items():
                wr.writerow([r["method"], r["features"], r["k"], c, v["n_test"], v["recall"]])
    res = {"part": a.part, "units": len(rows), "units_train": int(is_tr.sum()), "anchored_units_train": len(atr), "anchored_units_test": len(ate),
           "label_set": sorted(HEAD_CATS) if a.part == "head" else "all but head", "one_name": top_cat, "knn10_match_test": round(knn, 4),
           "ks": a.ks, "features": a.features, "methods": a.methods, "best": {k: v for k, v in best.items() if k != "per_category"},
           "best_units_table": str(best_table) if best_table else None, "runs": runs, "seconds": round(time.time() - t0, 1)}
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "repo_commit": None, "units_dir": str(a.units_dir),
                                                 "windows": str(a.windows), "args": {k: str(v) for k, v in vars(a).items()}, "seconds": res["seconds"]}, indent=1))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    fig, axs = plt.subplots(1, 3, figsize=(10, 3))
    panels = [("majority_match_test", "majority match, anchored test units (share)"), ("weighted_purity", "weighted purity (share)"),
              ("nod_shake_mixed_share" if a.part == "head" else "unspecified_entry_share",
               "entries with NOD and HEAD_SHAKE both over 20% (share)" if a.part == "head" else "entries named GESTURE_UNSPECIFIED (share)")]
    markers = dict(embed="o", features="s", concat="^")
    for ax, (key_, ylabel) in zip(axs, panels):
        for method in a.methods:
            for feat in a.features:
                rs = sorted([r for r in runs if r["method"] == method and r["features"] == feat and r["k"]], key=lambda r: r["k"])
                if rs:
                    ax.plot([r["k"] for r in rs], [r[key_] for r in rs], markers[feat] + "-", ms=4, lw=0.9, label=f"{method} ({feat})" if feat != "embed" else method)
        h = [r for r in runs if r["method"] == "hdbscan"]
        if h and key_ != "nod_shake_mixed_share":
            ax.axhline(h[0][key_], ls="-.", c="k", lw=0.8, label=f"hdbscan ({h[0]['entries']} entries)")
        ax.set_xlabel(f"k ({a.part} stream entries)"); ax.set_ylabel(ylabel); ax.set_xticks(a.ks); ax.set_ylim(0, max(0.5, ax.get_ylim()[1]))
    axs[0].axhline(knn, ls=":", c="gray", label="kNN(10) ceiling"); axs[0].axhline(best["baseline_match_test"], ls="--", c="gray", label="one name baseline")
    axs[0].legend(fontsize=5.5, frameon=False, ncol=2)
    for ax, lbl in zip(axs, "abc"):
        ax.set_title(lbl, loc="left", fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"methods.{ext}")
    print(json.dumps({k: v for k, v in res.items() if k not in ("runs",)}, indent=1))


if __name__ == "__main__":
    main()
