# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scikit-learn", "matplotlib"]
# ///
"""Cluster the movement units into a codebook and name the clusters by the human labels
(plan 2026-10-16-codebook, step 1).

Reads units.csv and units_features.npy from segment_units.py. Features are standardized on the
train units (median and IQR, clipped to +-5), reduced by PCA to 30 components and clustered with
k-means (seed 0, n_init 3) on the train units for each k in --ks. Two feature sets: `whole`
(all 94 columns) and `perpart`, where head (head_*), hands (left_/right_/hand_/tip_/wrist_*) and
torso (lean_*) columns are clustered separately with k/3 clusters each and a unit's label is the
triple (the `composite` cluster); the parts are also scored on their own.
Anchors: an annotated moment of windows.csv (kind annotated, [annot_start_s, annot_end_s)) anchors
a unit when at least half the unit lies inside the moment or the moment lies inside the unit;
the unit inherits all the moment's categories. Cluster names (majority category) come from the
train anchored units only. Test units are assigned to the nearest train center; a test unit is
unlabeled when its distance exceeds the 95th percentile of that center's train within-cluster
distances (any part, for perpart).
Per (set, k): tables/clusters_<set>_k<k>.csv (cluster, units, anchored units, top 3 categories,
purity; perpart has a `part` column with composite, head, hands, torso rows) and in results.json
anchor coverage, anchored-unit weighted purity, majority match on train and on test units, the
opposite-pair mixing check (both members with at least 20% of a cluster's anchor votes), the
unlabeled test share. Figures: purity_vs_k, cluster_sizes_k<k-ref>, confusion_whole_k<k-ref>
(test units, 20 most frequent categories vs the majority of their cluster). Prototypes
(the train unit closest to each center) for the whole set at --k-ref in tables/.

--part head / body (two codebook streams) reads seamless_units_head/ or
seamless_units_body/ instead and skips the per-part set; names still come from every category, so the
cluster tables show whether the head stream's entries carry head names. Table names keep `whole`
(all columns of the stream's description).

    uv run analyses/cluster_codebook.py --out ../docs/reports/<date>-codebook-preview/
    uv run analyses/cluster_codebook.py --part head --features units_embed.npy --ks 16 32 64 --k-ref 32 --out ../docs/reports/<date>-codebook-streams/head/
    uv run analyses/cluster_codebook.py --smoke --units-dir <scratch>/units --out <scratch>   # 20,000 units, k 32
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402

HEAD_CATS = {"NOD", "HEAD_SHAKE", "HEAD_TILT", "HEAD_TURN", "HEAD_DOWN", "HEAD_UP", "FACE_PARTNER", "HEAD_OTHER"}
PAIRS = [("NOD", "HEAD_SHAKE"), ("ARMS_CROSSED", "OPEN_PALMS"), ("FACE_TOUCH", "GESTURE_UNSPECIFIED"),
         ("LEAN_FORWARD", "LEAN_BACK"), ("HANDS_CLASPED", "HANDS_RAISE")]
PARTS = {"head": ("head_",), "hands": ("left_", "right_", "hand_", "tip_", "wrist_"), "torso": ("lean_",)}
MIX = 0.2  # share of a cluster's anchor votes that makes a category "present" in the pair check
UNITS_DIR = {"whole": "seamless_units", "head": "seamless_units_head", "body": "seamless_units_body"}


def anchor(rows, moments):
    """Per unit: set of categories of the moments it is anchored to; per moment: list of unit indices."""
    by_file = collections.defaultdict(list)
    for mi, m in enumerate(moments):
        by_file[m["file_id"]].append(mi)
    cats, m_units, m_overlap = [set() for _ in rows], [[] for _ in moments], [False] * len(moments)
    for ui, r in enumerate(rows):
        us, ue = float(r["start_s"]), float(r["end_s"])
        for mi in by_file[r["file_id"]]:
            ms, me = moments[mi]["s"], moments[mi]["e"]
            ov = min(ue, me) - max(us, ms)
            if ov <= 0:
                continue
            m_overlap[mi] = True
            if ov >= 0.5 * (ue - us) or (ms >= us and me <= ue):
                cats[ui] |= moments[mi]["cats"]; m_units[mi].append(ui)
    return cats, m_units, m_overlap


def score(lab_tr, lab_te, cats_tr, cats_te, moments, m_units, m_overlap, is_train_unit, n_clusters):
    """Cluster naming from the train anchors, then the metrics. lab_*: int labels; cats_*: list of sets."""
    votes = collections.defaultdict(collections.Counter)
    n_anch = collections.Counter()
    for l, c in zip(lab_tr, cats_tr):
        if c:
            votes[l].update(c); n_anch[l] += 1
    majority = {l: v.most_common(1)[0][0] for l, v in votes.items()}
    purity = {l: v.most_common(1)[0][1] / sum(v.values()) for l, v in votes.items()}
    wsum = sum(n_anch.values())
    weighted_purity = sum(purity[l] * n_anch[l] for l in purity) / wsum if wsum else None

    def match(lab, cats):
        a = [(l, c) for l, c in zip(lab, cats) if c]
        if not a:
            return None, None, 0
        hit = sum(majority.get(l) in c for l, c in a)
        unnamed = sum(l not in majority for l, c in a)
        return round(hit / len(a), 4), round(unnamed / len(a), 4), len(a)

    tr_match, _, n_tr = match(lab_tr, cats_tr)
    te_match, te_unnamed, n_te = match(lab_te, cats_te)
    # baseline: name every cluster with the single most common train category
    top_cat = collections.Counter(x for c in cats_tr for x in c).most_common(1)[0][0]
    base = {s: round(float(np.mean([top_cat in c for c in cs if c])), 4) if any(cs) else None for s, cs in (("train", cats_tr), ("test", cats_te))}
    # moments: anchored by >= 1 unit, and some anchored unit's cluster majority is one of the moment's categories
    lab_all = np.empty(len(is_train_unit), dtype=object)
    lab_all[is_train_unit] = list(lab_tr); lab_all[~is_train_unit] = list(lab_te)
    cov = {}
    for split in ("train", "test"):
        idx = [i for i, m in enumerate(moments) if m["split"] == split]
        if not idx:
            cov[split] = None; continue
        cov[split] = {"moments": len(idx),
                      "overlapped": round(float(np.mean([m_overlap[i] for i in idx])), 4),
                      "anchored": round(float(np.mean([bool(m_units[i]) for i in idx])), 4),
                      "majority_matches": round(float(np.mean([any(majority.get(lab_all[u]) in moments[i]["cats"] for u in m_units[i]) for i in idx])), 4)}
    pairs = {}
    for A, B in PAIRS:
        mixed = {l for l, v in votes.items() if v[A] / sum(v.values()) >= MIX and v[B] / sum(v.values()) >= MIX}
        units_ab = [(l, c) for l, c in zip(lab_tr, cats_tr) if c & {A, B}]
        pairs[f"{A}|{B}"] = {"mixed_clusters": len(mixed), "clusters_with_either": sum(bool(v[A] or v[B]) for v in votes.values()),
                             "majority_clusters": {A: sum(m == A for m in majority.values()), B: sum(m == B for m in majority.values())},
                             "anchored_units": len(units_ab),
                             "share_in_mixed": round(sum(l in mixed for l, c in units_ab) / len(units_ab), 4) if units_ab else None}
    return {"clusters": int(n_clusters), "clusters_used_train": int(len(set(lab_tr))), "clusters_named": len(majority),
            "anchored_units_train": n_tr, "anchored_units_test": n_te,
            "weighted_purity": round(weighted_purity, 4) if weighted_purity is not None else None,
            "majority_match_train": tr_match, "majority_match_test": te_match, "test_anchored_in_unnamed_cluster": te_unnamed,
            "baseline_top_category": top_cat, "baseline_match_train": base["train"], "baseline_match_test": base["test"],
            "anchor_coverage": cov, "opposite_pairs": pairs}, votes, majority, purity, n_anch


def fit_set(Ztr, Zte, cols, k, ncomp, seed):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    pca = PCA(n_components=min(ncomp, len(cols)), random_state=seed).fit(Ztr[:, cols])
    Ptr, Pte = pca.transform(Ztr[:, cols]), pca.transform(Zte[:, cols]) if len(Zte) else np.zeros((0, pca.n_components_))
    km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(Ptr)
    dtr = np.linalg.norm(Ptr - km.cluster_centers_[km.labels_], axis=1)
    cutoff = np.array([np.percentile(dtr[km.labels_ == c], 95) if (km.labels_ == c).any() else 0.0 for c in range(k)])
    lab_te = km.predict(Pte) if len(Pte) else np.zeros(0, int)
    dte = np.linalg.norm(Pte - km.cluster_centers_[lab_te], axis=1) if len(Pte) else np.zeros(0)
    return {"lab_tr": km.labels_, "lab_te": lab_te, "unlabeled_te": dte > cutoff[lab_te] if len(Pte) else np.zeros(0, bool),
            "dtr": dtr, "explained_variance": float(pca.explained_variance_ratio_.sum())}


def top3(v):
    return "|".join(f"{c}:{n}" for c, n in v.most_common(3))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=list(UNITS_DIR), default="whole", help="whole body (default), or the head / body stream's units dir (no per-part set)")
    ap.add_argument("--units-dir", type=Path, default=None, help="default ~/Documents/research/backbone_data/<seamless_units | seamless_units_head | seamless_units_body>")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--features", default="units_features.npy", help="feature matrix in --units-dir aligned to units.csv; units_embed.npy for the learned description (no per-part set then)")
    ap.add_argument("--ks", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--k-ref", type=int, default=128, help="k for the size, confusion and prototype outputs")
    ap.add_argument("--name-cats", choices=["all", "head", "body"], default="all", help="categories clusters may be named from and scored against (head = the 8 head labels, body = the other 31)")
    ap.add_argument("--components", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="20,000 units, k 32 only")
    a = ap.parse_args()
    a.units_dir = a.units_dir or D / UNITS_DIR[a.part]
    t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    rows = list(csv.DictReader(open(a.units_dir / "units.csv")))
    X = np.load(a.units_dir / a.features)
    learned = a.features != "units_features.npy" or a.part != "whole"  # no per-part column split for a learned description or a single stream
    names = [f"e{i}" for i in range(X.shape[1])] if learned else json.loads((a.units_dir / "units_feature_names.json").read_text())
    assert len(rows) == len(X) and X.shape[1] == len(names), (len(rows), X.shape, len(names))
    if a.smoke:
        keep = np.sort(rng.choice(len(rows), min(20000, len(rows)), replace=False))
        rows, X = [rows[i] for i in keep], X[keep]
        a.ks, a.k_ref = [32], 32
    moments = [{"file_id": r["file_id"], "split": r["split"], "s": float(r["annot_start_s"]), "e": float(r["annot_end_s"]),
                "cats": {c for c in r["categories"].split("|") if c}}
               for r in csv.DictReader(open(a.windows)) if r["kind"] == "annotated"]
    if a.name_cats != "all":
        keep_cats = HEAD_CATS if a.name_cats == "head" else None
        for m in moments:
            m["cats"] = (m["cats"] & HEAD_CATS) if keep_cats else (m["cats"] - HEAD_CATS)
        moments = [m for m in moments if m["cats"]]
    cats, m_units, m_overlap = anchor(rows, moments)
    is_tr = np.array([r["split"] == "train" for r in rows])
    cats_tr, cats_te = [c for c, t in zip(cats, is_tr) if t], [c for c, t in zip(cats, is_tr) if not t]
    print(f"{len(rows)} units ({is_tr.sum()} train), {len(moments)} moments, anchored units {sum(bool(c) for c in cats)}", flush=True)

    X = np.nan_to_num(X.astype(np.float64))
    med = np.median(X[is_tr], axis=0)
    iqr = np.percentile(X[is_tr], 75, axis=0) - np.percentile(X[is_tr], 25, axis=0)
    iqr[iqr == 0] = 1.0
    Z = np.clip((X - med) / iqr, -5, 5)
    Ztr, Zte = Z[is_tr], Z[~is_tr]
    part_cols = {} if learned else {p: [i for i, n in enumerate(names) if n.startswith(pre)] for p, pre in PARTS.items()}
    assert learned or sorted(sum(part_cols.values(), [])) == list(range(len(names))), "every column belongs to exactly one part"

    res = {"part": a.part, "name_cats": a.name_cats, "units": len(rows), "units_train": int(is_tr.sum()), "units_test": int((~is_tr).sum()),
           "anchored_units_train": sum(bool(c) for c in cats_tr), "anchored_units_test": sum(bool(c) for c in cats_te),
           "moments": len(moments), "moments_train": sum(m["split"] == "train" for m in moments),
           "features": len(names), "part_columns": {p: len(c) for p, c in part_cols.items()}, "components": a.components,
           "pairs_mix_threshold": MIX, "sets": {}}
    args = (moments, m_units, m_overlap, is_tr)
    ref = {}
    for k in a.ks:
        # whole body
        w = fit_set(Ztr, Zte, list(range(len(names))), k, a.components, a.seed)
        m, votes, majority, purity, n_anch = score(w["lab_tr"], w["lab_te"], cats_tr, cats_te, *args, k)
        m["test_unlabeled_share"] = round(float(w["unlabeled_te"].mean()), 4) if len(w["lab_te"]) else None
        m["pca_explained_variance"] = round(w["explained_variance"], 4)
        res["sets"][f"whole_k{k}"] = m
        n_tr_c, n_te_c = collections.Counter(w["lab_tr"].tolist()), collections.Counter(w["lab_te"].tolist())
        with open(a.out / "tables" / f"clusters_whole_k{k}.csv", "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["cluster", "n_train", "n_test", "n_anchored_train", "top3", "purity"])
            for c in range(k):
                wr.writerow([c, n_tr_c[c], n_te_c[c], n_anch[c], top3(votes[c]) if c in votes else "", round(purity[c], 3) if c in purity else ""])
        if k == a.k_ref:
            ref["whole"] = (w, votes, majority, n_tr_c)
        if part_cols:
            # per part
            kp = max(2, k // 3)
            parts = {p: fit_set(Ztr, Zte, part_cols[p], kp, a.components, a.seed) for p in PARTS}
            comp_tr = list(zip(*(parts[p]["lab_tr"].tolist() for p in PARTS)))
            comp_te = list(zip(*(parts[p]["lab_te"].tolist() for p in PARTS)))
            ids = {t: i for i, t in enumerate(sorted(set(comp_tr) | set(comp_te)))}
            lab_tr, lab_te = np.array([ids[t] for t in comp_tr]), np.array([ids[t] for t in comp_te], dtype=int)
            m, votes, majority, purity, n_anch = score(lab_tr, lab_te, cats_tr, cats_te, *args, kp ** 3)
            unl = np.any([parts[p]["unlabeled_te"] for p in PARTS], axis=0) if len(lab_te) else np.zeros(0, bool)
            m["test_unlabeled_share"] = round(float(unl.mean()), 4) if len(lab_te) else None
            m["k_per_part"] = kp
            m["parts"] = {}
            with open(a.out / "tables" / f"clusters_perpart_k{k}.csv", "w", newline="") as fh:
                wr = csv.writer(fh); wr.writerow(["part", "cluster", "n_train", "n_test", "n_anchored_train", "top3", "purity"])
                inv = {i: t for t, i in ids.items()}
                n_tr_c, n_te_c = collections.Counter(lab_tr.tolist()), collections.Counter(lab_te.tolist())
                for c in sorted(n_tr_c, key=lambda c: -n_tr_c[c]):
                    wr.writerow(["composite", "h%d_a%d_t%d" % inv[c], n_tr_c[c], n_te_c[c], n_anch[c], top3(votes[c]) if c in votes else "", round(purity[c], 3) if c in purity else ""])
                for p in PARTS:
                    mp, vp, _, pp, ap_ = score(parts[p]["lab_tr"], parts[p]["lab_te"], cats_tr, cats_te, *args, kp)
                    mp["test_unlabeled_share"] = round(float(parts[p]["unlabeled_te"].mean()), 4) if len(lab_te) else None
                    mp["pca_explained_variance"] = round(parts[p]["explained_variance"], 4)
                    m["parts"][p] = mp
                    ctr, cte = collections.Counter(parts[p]["lab_tr"].tolist()), collections.Counter(parts[p]["lab_te"].tolist())
                    for c in range(kp):
                        wr.writerow([p, c, ctr[c], cte[c], ap_[c], top3(vp[c]) if c in vp else "", round(pp[c], 3) if c in pp else ""])
            res["sets"][f"perpart_k{k}"] = m
            if k == a.k_ref:
                ref["perpart"] = (collections.Counter(lab_tr.tolist()), {p: collections.Counter(parts[p]["lab_tr"].tolist()) for p in PARTS})
        print(f"k={k}: whole purity {res['sets'][f'whole_k{k}']['weighted_purity']} match test {res['sets'][f'whole_k{k}']['majority_match_test']}"
              + (f"; perpart purity {m['weighted_purity']} match test {m['majority_match_test']}" if part_cols else "") + f" ({time.time() - t0:.0f} s)", flush=True)

    # prototypes for the whole set at k_ref, and every unit's cluster id (the corpus v2 labels)
    if "whole" in ref:
        w, votes, majority, n_tr_c = ref["whole"]
        tr_rows = [r for r, t in zip(rows, is_tr) if t]
        lab_all = np.zeros(len(rows), int); lab_all[is_tr] = w["lab_tr"]; lab_all[~is_tr] = w["lab_te"]
        unl_all = np.zeros(len(rows), bool); unl_all[~is_tr] = w["unlabeled_te"]
        with open(a.units_dir / f"units_clusters_{Path(a.features).stem}_k{a.k_ref}.csv", "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["unit", "file_id", "participant", "split", "start_s", "end_s", "cluster", "unlabeled", "majority"])
            for i, r in enumerate(rows):
                wr.writerow([i, r["file_id"], r["participant"], r["split"], r["start_s"], r["end_s"], int(lab_all[i]), int(unl_all[i]), majority.get(int(lab_all[i]), "")])
        with open(a.out / "tables" / f"prototypes_whole_k{a.k_ref}.csv", "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["cluster", "n_train", "majority", "file_id", "start_s", "end_s", "distance"])
            for c in range(a.k_ref):
                idx = np.flatnonzero(w["lab_tr"] == c)
                if not len(idx):
                    continue
                i = idx[np.argmin(w["dtr"][idx])]
                wr.writerow([c, n_tr_c[c], majority.get(c, ""), tr_rows[i]["file_id"], tr_rows[i]["start_s"], tr_rows[i]["end_s"], round(float(w["dtr"][i]), 3)])

    stream = "whole body" if a.part == "whole" else f"{a.part} stream"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    ks = a.ks
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
    for ax, key, ylabel in ((axs[0], "weighted_purity", "purity (share of the top category among anchor votes)"),
                            (axs[1], "majority_match_test", "majority match, test units (share)")):
        ax.plot(ks, [res["sets"][f"whole_k{k}"][key] for k in ks], "o-", label=stream)
        if part_cols:
            ax.plot(ks, [res["sets"][f"perpart_k{k}"][key] for k in ks], "s-", label="per part (triple)")
            for p in PARTS:
                ax.plot(ks, [res["sets"][f"perpart_k{k}"]["parts"][p][key] for k in ks], ":", lw=0.8, label=f"{p} only")
        ax.set_xlabel(f"k (clusters, {stream})" + (" or 3 x k/3 (per part)" if part_cols else "")); ax.set_ylabel(ylabel); ax.set_xticks(ks); ax.set_ylim(0, 1)
    axs[0].legend(); axs[0].set_title("a", loc="left", fontweight="bold"); axs[1].set_title("b", loc="left", fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"purity_vs_k.{ext}")

    if "whole" in ref:
        fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
        sizes = sorted(ref["whole"][3].values(), reverse=True)
        axs[0].bar(range(len(sizes)), sizes, width=1.0)
        axs[0].set_xlabel(f"{stream} cluster (sorted)"); axs[0].set_ylabel("train units"); axs[0].set_yscale("log")
        if "perpart" in ref:
            comp, parts_c = ref["perpart"]
            sizes = sorted(comp.values(), reverse=True)
            axs[1].plot(range(len(sizes)), sizes, lw=0.8, label=f"triples ({len(sizes)} used)")
            for p in PARTS:
                s = sorted(parts_c[p].values(), reverse=True)
                axs[1].plot(range(len(s)), s, "o", ms=2, label=f"{p} clusters")
            axs[1].set_xlabel("per part cluster (sorted)"); axs[1].set_ylabel("train units"); axs[1].set_yscale("log"); axs[1].set_xscale("log"); axs[1].legend()
        axs[0].set_title("a", loc="left", fontweight="bold"); axs[1].set_title("b", loc="left", fontweight="bold")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(a.out / "figures" / f"cluster_sizes_k{a.k_ref}.{ext}")

        # confusion: test units' categories vs the majority of the cluster they land in
        w, votes, majority, _ = ref["whole"]
        pool = cats_te if len(w["lab_te"]) else cats_tr
        lab = w["lab_te"] if len(w["lab_te"]) else w["lab_tr"]
        top = [c for c, _ in collections.Counter(x for s in pool for x in s).most_common(20)]
        cols = top + ["other", "unnamed"]
        M = np.zeros((len(top), len(cols)))
        for l, s in zip(lab, pool):
            mj = majority.get(l, "unnamed")
            j = cols.index(mj) if mj in cols else cols.index("other")
            for c in s:
                if c in top:
                    M[top.index(c), j] += 1
        n_row = M.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(7, 5.5))
        im = ax.imshow(M / np.maximum(n_row, 1), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=6)
        ax.set_yticks(range(len(top))); ax.set_yticklabels([f"{c} (n={int(n)})" for c, n in zip(top, n_row[:, 0])], fontsize=6)
        ax.set_xlabel("majority category of the unit's cluster"); ax.set_ylabel("category of the anchored unit" + (" (test units)" if len(w["lab_te"]) else " (train units)"))
        fig.colorbar(im, ax=ax, fraction=0.03, label="share of the row")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(a.out / "figures" / f"confusion_whole_k{a.k_ref}.{ext}")

    res["seconds"] = round(time.time() - t0, 1)
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "repo_commit": None, "part": a.part, "features": a.features,
                                                 "units_dir": str(a.units_dir), "windows": str(a.windows), "ks": a.ks, "k_ref": a.k_ref,
                                                 "components": a.components, "seed": a.seed, "seconds": res["seconds"]}, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "sets"}, indent=1))
    for k, v in res["sets"].items():
        print(k, {x: v[x] for x in ("weighted_purity", "majority_match_train", "majority_match_test", "test_unlabeled_share")})


if __name__ == "__main__":
    main()
