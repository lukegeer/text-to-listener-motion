# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "scikit-learn", "matplotlib"]
# ///
"""Does a two-level vocabulary help: first the kind of behavior (self adaptor, illustrator, head
regulator, posture), then the category inside the kind? On the anchored body units of vocabulary v6 (same features:
geometry fragments, 84 hand-built features, the learned description; train people fit, test people score) measures
(1) the kind from motion, 4-way accuracy and per-kind precision and recall, against the kind's share; (2) the category
inside each kind given the TRUE kind (held-out accuracy and top-1 any-of) against the flat choice over all categories
restricted to the same units, and the realistic two-step (predicted kind, then category inside it); (3) k-means purity
within each kind against flat k-means with the same total number of clusters. Single-kind units only for (1) and (2)
(a unit whose moment labels span two kinds is dropped there). Writes results.json, tables/kinds.csv,
tables/within.csv, figures/hierarchy.png/pdf.

    uv run analyses/hierarchy_check.py --out ../docs/reports/2026-10-18-hierarchy/
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D  # noqa: E402
from cluster_codebook import anchor  # noqa: E402
from experts_gate import rule_vec  # noqa: E402

KIND = {"adaptor": {"FACE_TOUCH", "HEAD_HAIR_TOUCH", "NECK_TOUCH", "BODY_TOUCH", "FIDGET", "ADJUST_CLOTHING", "HANDS_RUB_TAP", "HANDS_CLASPED", "HANDS_AT_REST"},
        "illustrator": {"GESTURE_UNSPECIFIED", "BEAT", "OPEN_PALMS", "HANDS_RAISE", "POINT_OUTWARD", "POINT_SELF", "DEPICT", "EMBLEM", "SHRUG"},
        "head": {"NOD", "HEAD_SHAKE", "HEAD_TILT", "HEAD_TURN", "HEAD_DOWN", "HEAD_UP", "FACE_PARTNER", "HEAD_OTHER"},
        "posture": {"LEAN_FORWARD", "LEAN_BACK", "LEAN_SIDE", "SLUMP_HUNCH", "STRAIGHTEN", "SHIFT_SWAY", "BODY_TURN", "ARMS_CROSSED", "HANDS_ON_HIPS", "LEG_SHIFT", "LEG_BOUNCE_TAP", "LEGS_CROSSED", "STILL"}}
KIND_OF = {c: k for k, cs in KIND.items() for c in cs}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--units-dir", type=Path, default=D / "seamless_units_body")
    ap.add_argument("--fragments", type=Path, default=D / "anchors" / "units" / "fragments.jsonl")
    ap.add_argument("--embed", default="units_embed_v2_big.npy")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--clusters", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.units_dir / "units.csv")))
    moments = [{"file_id": r["file_id"], "split": r["split"], "s": float(r["annot_start_s"]), "e": float(r["annot_end_s"]), "cats": {c for c in r["categories"].split("|") if c}}
               for r in csv.DictReader(open(a.windows)) if r["kind"] == "annotated"]
    cats, _, _ = anchor(rows, moments)
    idx = [i for i, c in enumerate(cats) if c]; S = set(idx)
    Xf = np.nan_to_num(np.load(a.units_dir / "units_features.npy").astype(np.float64))[idx]; Xe = np.nan_to_num(np.load(a.units_dir / a.embed).astype(np.float64))[idx]
    R = {}
    for l in open(a.fragments):
        x = json.loads(l)
        if x["unit"] in S:
            R[x["unit"]] = rule_vec(x["fragments"], x["rule_labels"])
    Xr = np.array([R[i] for i in idx], float)
    X = np.concatenate([Xr, Xf, Xe], 1); C = [cats[i] for i in idx]
    is_tr = np.array([rows[i]["split"] == "train" for i in idx])
    kinds = [sorted({KIND_OF[c] for c in s if c in KIND_OF}) for s in C]
    single = np.array([len(k) == 1 for k in kinds]); kind1 = np.array([k[0] if k else "" for k in kinds])
    print(f"{len(idx)} anchored units, {single.sum()} single-kind, train {is_tr.sum()}", flush=True)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    sc = StandardScaler().fit(X[is_tr]); Z = sc.transform(X)
    res = dict(units=len(idx), single_kind=int(single.sum()), test_single=int((single & ~is_tr).sum()))
    # (1) kind
    m_tr, m_te = single & is_tr, single & ~is_tr
    kc = LogisticRegression(max_iter=4000, C=0.3, class_weight="balanced").fit(Z[m_tr], kind1[m_tr])
    kp = kc.predict(Z[m_te]); yt = kind1[m_te]
    share = collections.Counter(yt); n_te = len(yt)
    kind_rows = []
    for k in sorted(KIND):
        tp = int(((kp == k) & (yt == k)).sum()); pr = tp / max(1, (kp == k).sum()); rc = tp / max(1, (yt == k).sum())
        kind_rows.append(dict(kind=k, test_units=int((yt == k).sum()), share=round(share[k] / n_te, 3), precision=round(pr, 3), recall=round(rc, 3)))
    res["kind"] = dict(accuracy=round(float((kp == yt).mean()), 4), majority_floor=round(max(share.values()) / n_te, 4), per_kind=kind_rows)
    # adaptor vs illustrator only
    m2 = np.isin(kind1, ["adaptor", "illustrator"])
    c2 = LogisticRegression(max_iter=4000, C=0.3, class_weight="balanced").fit(Z[m2 & m_tr], kind1[m2 & m_tr]); p2 = c2.predict(Z[m2 & m_te])
    res["adaptor_vs_illustrator"] = dict(accuracy=round(float((p2 == kind1[m2 & m_te]).mean()), 4), n_test=int((m2 & m_te).sum()), floor=round(float(collections.Counter(kind1[m2 & m_te]).most_common(1)[0][1] / (m2 & m_te).sum()), 4))
    print(res["kind"]["accuracy"], res["adaptor_vs_illustrator"], flush=True)
    # (2) category inside the kind: multi-label one-vs-rest per category; prediction = argmax over the allowed set
    allc = sorted({c for s in C for c in s}); Y = np.array([[c in s for c in allc] for s in C], float)
    P = np.zeros((len(idx), len(allc)))
    for j, c in enumerate(allc):
        if Y[is_tr, j].sum() < 5:
            continue
        P[:, j] = LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced").fit(Z[is_tr], Y[is_tr, j]).predict_proba(Z)[:, 1]
    def top_any(mask, allowed):
        hits = []
        for n, i in enumerate(np.flatnonzero(mask)):
            al = allowed(n, i); cols = [allc.index(c) for c in al if c in allc]
            if not cols:
                hits.append(False); continue
            j = cols[int(np.argmax(P[i, cols]))]; hits.append(allc[j] in C[i])
        return float(np.mean(hits)) if hits else float("nan")
    within = []
    te_idx = np.flatnonzero(m_te); kp_full = dict(zip(te_idx, kp))
    flat_all = top_any(m_te, lambda n, i: allc)
    true_kind = top_any(m_te, lambda n, i: KIND[kind1[i]])
    pred_kind = top_any(m_te, lambda n, i: KIND[kp_full[i]])
    for k in sorted(KIND):
        mk = m_te & (kind1 == k)
        if mk.sum() < 10:
            continue
        within.append(dict(kind=k, test_units=int(mk.sum()), flat_top1_anyof=round(top_any(mk, lambda n, i: allc), 4), given_true_kind=round(top_any(mk, lambda n, i: KIND[k]), 4),
                           two_step_predicted_kind=round(top_any(mk, lambda n, i: KIND[kp_full[i]]), 4), categories_in_kind=len([c for c in KIND[k] if c in allc])))
    res["category"] = dict(flat_top1_anyof=round(flat_all, 4), given_true_kind=round(true_kind, 4), two_step=round(pred_kind, 4), per_kind=within)
    print(res["category"], flush=True)
    # (3) clustering purity within kind vs flat, same total clusters; purity = share of test units whose cluster's train-majority label is one of theirs
    def purity(labels_tr, labels_te, tr_cats, te_cats):
        votes = collections.defaultdict(collections.Counter)
        for l, s in zip(labels_tr, tr_cats):
            votes[l].update(s)
        top = {l: v.most_common(1)[0][0] for l, v in votes.items()}
        return float(np.mean([top.get(l) in s for l, s in zip(labels_te, te_cats)]))
    from sklearn.decomposition import PCA
    Pz = PCA(30, random_state=a.seed).fit(Z[is_tr]).transform(Z)
    km = KMeans(a.clusters, n_init=3, random_state=a.seed).fit(Pz[m_tr])
    flat_p = purity(km.labels_, km.predict(Pz[m_te]), [C[i] for i in np.flatnonzero(m_tr)], [C[i] for i in np.flatnonzero(m_te)])
    hier_hits = []; ks = {}
    tot = m_tr.sum()
    for k in sorted(KIND):
        mk_tr, mk_te = m_tr & (kind1 == k), m_te & (kind1 == k)
        kk = max(2, int(round(a.clusters * mk_tr.sum() / tot))); ks[k] = kk
        if mk_tr.sum() < kk or mk_te.sum() == 0:
            continue
        kmk = KMeans(kk, n_init=3, random_state=a.seed).fit(Pz[mk_tr])
        votes = collections.defaultdict(collections.Counter)
        for l, i in zip(kmk.labels_, np.flatnonzero(mk_tr)):
            votes[l].update(C[i])
        top = {l: v.most_common(1)[0][0] for l, v in votes.items()}
        for l, i in zip(kmk.predict(Pz[mk_te]), np.flatnonzero(mk_te)):
            hier_hits.append(top.get(l) in C[i])
    res["clustering"] = dict(clusters=a.clusters, flat_majority_match=round(flat_p, 4), within_kind_majority_match_true_kind=round(float(np.mean(hier_hits)), 4), clusters_per_kind=ks)
    with open(a.out / "tables" / "kinds.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(kind_rows[0])); w.writeheader(); w.writerows(kind_rows)
    with open(a.out / "tables" / "within.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(within[0])); w.writeheader(); w.writerows(within)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / "run.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    fig, ax = plt.subplots(figsize=(5, 2.8)); xs = np.arange(len(within)); w = 0.27
    ax.bar(xs - w, [r["flat_top1_anyof"] for r in within], w, label="flat, all categories"); ax.bar(xs, [r["two_step_predicted_kind"] for r in within], w, label="two step, predicted kind"); ax.bar(xs + w, [r["given_true_kind"] for r in within], w, label="given the true kind")
    ax.set_xticks(xs, [r["kind"] for r in within]); ax.set_ylabel("top-1 any-of, test units"); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"hierarchy.{ext}")
    print(json.dumps(res["clustering"], indent=1))


if __name__ == "__main__":
    main()
