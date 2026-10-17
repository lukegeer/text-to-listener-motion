# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scikit-learn", "matplotlib"]
# ///
"""Sweep the codebook settings on one units dir and pick the best vocabulary (plan 2026-10-16-codebook).

For a units dir (units.csv, the embedding named by --features, windows.csv for the human moments)
and every k in --ks: k-means on the train units (PCA --components first), then every merge rule in
--min-purity: an entry keeps its own token when its purity (share of its top category among the anchor
votes) is at least the rule's threshold and it holds at least --min-anchors anchored train units,
every other entry is folded into one generic entry per coarse family of its top category (hand,
head, torso, or "any" when it has no anchors). Scores per (k, rule) on the held-out people:
majority match (share of anchored test units whose entry name is one of their categories, generic
entries count as a miss unless the family matches with --family-credit), the number of named and
generic entries, purity, and the share of test units that land in a generic entry. Also the
kNN majority match of the embedding itself as the ceiling the clustering is measured against.
Writes tables/sweep.csv, figures/sweep.png/pdf, results.json and, for the best (k, rule) by
majority match with the generic share under --max-generic, the per-unit table
<units-dir>/units_clusters_<stem>_k<k>_p<purity>.csv (cluster id, merged entry id, entry name) that
build_corpus.py --codebook can read.

    uv run analyses/codebook_sweep.py --out ../docs/reports/2026-10-18-codebook-sweep/
    uv run analyses/codebook_sweep.py --smoke --out <scratch>      # 20,000 units, ks 32 64
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402
from cluster_codebook import anchor  # noqa: E402

HAND = {"GESTURE_UNSPECIFIED", "OPEN_PALMS", "HANDS_RAISE", "POINT_OUTWARD", "POINT_SELF", "DEPICT", "BEAT", "EMBLEM",
        "FACE_TOUCH", "HEAD_HAIR_TOUCH", "NECK_TOUCH", "BODY_TOUCH", "HANDS_CLASPED", "HANDS_RUB_TAP", "HANDS_AT_REST",
        "ARMS_CROSSED", "HANDS_ON_HIPS", "FIDGET", "ADJUST_CLOTHING", "SHRUG"}
HEAD = {"NOD", "HEAD_SHAKE", "HEAD_TILT", "HEAD_TURN", "HEAD_DOWN", "HEAD_UP", "FACE_PARTNER", "HEAD_OTHER"}
TORSO = {"LEAN_FORWARD", "LEAN_BACK", "LEAN_SIDE", "SLUMP_HUNCH", "STRAIGHTEN", "SHIFT_SWAY", "BODY_TURN", "LEG_SHIFT",
         "LEG_BOUNCE_TAP", "LEGS_CROSSED", "STILL"}


def family(cat):
    return "hand" if cat in HAND else "head" if cat in HEAD else "torso" if cat in TORSO else "any"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--units-dir", type=Path, default=D / "seamless_units")
    ap.add_argument("--features", default="units_embed.npy")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--ks", type=int, nargs="+", default=[32, 48, 64, 96, 128, 192, 256])
    ap.add_argument("--min-purity", type=float, nargs="+", default=[0.0, 0.25, 0.35, 0.5])
    ap.add_argument("--min-anchors", type=int, default=5)
    ap.add_argument("--max-generic", type=float, default=0.6, help="the best setting must keep the generic share of test units under this")
    ap.add_argument("--family-credit", action="store_true", help="a generic entry counts as a hit when its family matches")
    ap.add_argument("--components", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time(); rng = np.random.default_rng(a.seed)
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    rows = list(csv.DictReader(open(a.units_dir / "units.csv")))
    X = np.nan_to_num(np.load(a.units_dir / a.features).astype(np.float64))
    if a.smoke:
        keep = np.sort(rng.choice(len(rows), min(20000, len(rows)), replace=False)); rows, X = [rows[i] for i in keep], X[keep]
        a.ks = [32, 64]
    moments = [{"file_id": r["file_id"], "split": r["split"], "s": float(r["annot_start_s"]), "e": float(r["annot_end_s"]),
                "cats": {c for c in r["categories"].split("|") if c}} for r in csv.DictReader(open(a.windows)) if r["kind"] == "annotated"]
    cats, _, _ = anchor(rows, moments)
    is_tr = np.array([r["split"] == "train" for r in rows])
    med = np.median(X[is_tr], 0); iqr = np.percentile(X[is_tr], 75, 0) - np.percentile(X[is_tr], 25, 0); iqr[iqr == 0] = 1
    Z = np.clip((X - med) / iqr, -5, 5)
    pca = PCA(n_components=min(a.components, Z.shape[1]), random_state=a.seed).fit(Z[is_tr])
    P = pca.transform(Z)
    tr_idx, te_idx = np.flatnonzero(is_tr), np.flatnonzero(~is_tr)
    anch_tr = [i for i in tr_idx if cats[i]]; anch_te = [i for i in te_idx if cats[i]]
    print(f"{len(rows)} units, {len(anch_tr)} anchored train, {len(anch_te)} anchored test", flush=True)

    # ceiling: kNN majority on the embedding
    A = P[anch_tr] / np.linalg.norm(P[anch_tr], axis=1, keepdims=True).clip(1e-6); B = P[anch_te] / np.linalg.norm(P[anch_te], axis=1, keepdims=True).clip(1e-6)
    nn = np.argsort(-(B @ A.T), axis=1)[:, :10]
    knn = np.mean([collections.Counter(c for j in r for c in cats[anch_tr[j]]).most_common(1)[0][0] in cats[anch_te[i]] for i, r in enumerate(nn)])
    one_name = collections.Counter(c for i in anch_tr for c in cats[i]).most_common(1)[0][0]
    base = np.mean([one_name in cats[i] for i in anch_te])

    out, best, best_key = [], None, None
    for k in a.ks:
        km = KMeans(k, n_init=3, random_state=a.seed).fit(P[tr_idx])
        lab = np.empty(len(rows), int); lab[tr_idx] = km.labels_; lab[te_idx] = km.predict(P[te_idx])
        votes = collections.defaultdict(collections.Counter); n_anch = collections.Counter()
        for i in anch_tr:
            n_anch[lab[i]] += 1
            for c in cats[i]:
                votes[lab[i]][c] += 1
        top = {c: votes[c].most_common(1)[0][0] for c in votes}
        purity = {c: votes[c][top[c]] / sum(votes[c].values()) for c in votes}
        for mp in a.min_purity:
            name = {}
            for c in range(k):
                if c in top and purity[c] >= mp and n_anch[c] >= a.min_anchors:
                    name[c] = top[c]
                else:
                    name[c] = "GENERIC_" + (family(top[c]) if c in top else "any").upper()
            entries = sorted(set(name.values()) | {f"K{c}" for c in name if not name[c].startswith("GENERIC")})
            named = sum(1 for c in name if not name[c].startswith("GENERIC")); generic = sorted({v for v in name.values() if v.startswith("GENERIC")})
            hit = 0
            for i in anch_te:
                nm = name[lab[i]]
                if nm.startswith("GENERIC"):
                    hit += a.family_credit and any(family(c) == nm.split("_", 1)[1].lower() for c in cats[i])
                else:
                    hit += nm in cats[i]
            gen_share = float(np.mean([name[lab[i]].startswith("GENERIC") for i in te_idx]))
            wp = sum(purity[c] * n_anch[c] for c in purity) / max(1, sum(n_anch.values()))
            r = dict(k=k, min_purity=mp, entries=named + len(generic), named=named, generic=len(generic), majority_match_test=round(hit / max(1, len(anch_te)), 4),
                     generic_share_test=round(gen_share, 4), weighted_purity=round(wp, 4), distinct_names=len({v for v in name.values() if not v.startswith("GENERIC")}))
            out.append(r); print(r, flush=True)
            if gen_share <= a.max_generic and (best is None or r["majority_match_test"] > best["majority_match_test"]):
                best, best_key = r, (k, mp, lab.copy(), dict(name))
    with open(a.out / "tables" / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    res = dict(units=len(rows), anchored_train=len(anch_tr), anchored_test=len(anch_te), knn_match_test=round(float(knn), 4), one_name=one_name,
               one_name_match_test=round(float(base), 4), best=best, sweep=out, args={k: str(v) for k, v in vars(a).items()}, seconds=round(time.time() - t0, 1))
    if best_key:
        k, mp, lab, name = best_key
        ids = {e: i for i, e in enumerate(sorted(set(name.values())))}
        stem = Path(a.features).stem
        with open(a.units_dir / f"units_clusters_{stem}_k{k}_p{mp}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["unit", "file_id", "participant", "split", "start_s", "end_s", "cluster", "unlabeled", "majority"])
            for i, r in enumerate(rows):
                w.writerow([i, r["file_id"], r["participant"], r["split"], r["start_s"], r["end_s"], ids[name[lab[i]]], 0, name[lab[i]]])
        res["best_units_table"] = str(a.units_dir / f"units_clusters_{stem}_k{k}_p{mp}.csv"); res["best_entries"] = len(ids)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()),
              open(a.out / "run.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.8))
    for mp in a.min_purity:
        rs = [r for r in out if r["min_purity"] == mp]
        axs[0].plot([r["k"] for r in rs], [r["majority_match_test"] for r in rs], "o-", label=f"min purity {mp}")
        axs[1].plot([r["k"] for r in rs], [r["generic_share_test"] for r in rs], "o-")
    axs[0].axhline(knn, ls=":", c="gray"); axs[0].axhline(base, ls="--", c="gray")
    axs[0].set_xlabel("k"); axs[0].set_ylabel("majority match, test units"); axs[0].legend(fontsize=7, frameon=False)
    axs[1].set_xlabel("k"); axs[1].set_ylabel("share of test units in a generic entry")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"sweep.{ext}")
    print(json.dumps(dict(knn=res["knn_match_test"], one_name=res["one_name_match_test"], best=best), indent=1))


if __name__ == "__main__":
    main()
