# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "scikit-learn", "matplotlib", "sentence-transformers>=3", "torch"]
# ///
"""Bins from free captions: embed every unit's model description (captions_free.jsonl from
vlm_caption_corpus.py, the fields hands_arms, head, torso and summary joined), k-means into --ks bins on the
normalized embeddings, and score each k on the anchored units (units whose middle falls in a single-label human
moment): leave-one-out majority match (the bin's majority human label over the other anchored units equals this
unit's label), weighted purity, bins with any anchored unit, and the same majority match for our skeleton codebook's
entry_name on the same units as the comparison. Also a text-embedding kNN ceiling (k 10, leave one out). Writes
results.json, tables/scores.csv, tables/bins_k<k>.csv (bin, size, anchored, majority, purity, five most central
summaries) for the best k, tables/units_k<k>.csv (unit, bin), figures/map.png/pdf (t-SNE of the embeddings colored
by bin, anchored units marked).
    uv run analyses/vlm_cluster_captions.py --captions ~/Documents/research/backbone_data/vlm_corpus/captions_free.jsonl --out ../docs/reports/2026-10-18-vlm-bins/
    uv run analyses/vlm_cluster_captions.py --smoke --out <scratch>     # the 40 pilot captions, ks 4 8
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402


def text(p):
    return ". ".join(str(p.get(k, "")) for k in ("summary", "hands_arms", "head", "torso") if p.get(k))


def loo_majority(bins, labels, anch):
    """per anchored unit, the majority label of its bin over the other anchored units; '' when none"""
    by = collections.defaultdict(list)
    for i in anch:
        by[bins[i]].append(i)
    out = {}
    for i in anch:
        c = collections.Counter(labels[j] for j in by[bins[i]] if j != i)
        out[i] = c.most_common(1)[0][0] if c else ""
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--captions", type=Path, default=D / "vlm_corpus" / "captions_free.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 30, 40, 50, 65, 80])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.smoke:
        a.captions = D / "vlm_pilot" / "captions_v2.jsonl"; a.ks = [4, 8]
    recs = [json.loads(l) for l in open(a.captions)]
    recs = [r for r in recs if r.get("parsed")]
    T = [text(r["parsed"]) for r in recs]
    labels = [r["human_label"] for r in recs]
    anch = [i for i, r in enumerate(recs) if r["human_label"]]
    print(f"{len(recs)} captions, {len(anch)} anchored", flush=True)
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(a.model, device="mps" if __import__("torch").backends.mps.is_available() else "cpu")
    E = st.encode(T, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    print(f"embedded {E.shape} ({time.time() - t0:.0f} s)", flush=True)
    from sklearn.cluster import KMeans
    # ceilings and the codebook comparison
    S = E[anch] @ E[anch].T; np.fill_diagonal(S, -1)
    knn = np.mean([collections.Counter(labels[anch[j]] for j in np.argsort(-S[n])[:10]).most_common(1)[0][0] == labels[anch[n]] for n in range(len(anch))])
    one = collections.Counter(labels[i] for i in anch).most_common(1)[0][0]
    floor = np.mean([labels[i] == one for i in anch])
    cb = np.mean([recs[i]["entry_name"] == labels[i] for i in anch])
    rows, best = [], None
    for k in a.ks:
        km = KMeans(k, n_init=5, random_state=a.seed).fit(E); b = km.labels_
        maj = loo_majority(b, labels, anch)
        match = np.mean([maj[i] == labels[i] for i in anch])
        votes = collections.defaultdict(collections.Counter)
        for i in anch:
            votes[b[i]][labels[i]] += 1
        purity = sum(v.most_common(1)[0][1] for v in votes.values()) / len(anch)
        r = dict(k=k, majority_match_loo=round(float(match), 4), se=round(float(np.sqrt(match * (1 - match) / len(anch))), 4), weighted_purity=round(float(purity), 4),
                 bins_with_anchor=len(votes), bins_empty=int((np.bincount(b, minlength=k) == 0).sum()))
        rows.append(r); print(r, flush=True)
        if best is None or match > best[0]:
            best = (match, k, b, km)
    match, k, b, km = best
    with open(a.out / "tables" / "scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    votes = collections.defaultdict(collections.Counter)
    for i in anch:
        votes[b[i]][labels[i]] += 1
    dist = np.linalg.norm(E - km.cluster_centers_[b], axis=1)
    with open(a.out / "tables" / f"bins_k{k}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["bin", "size", "anchored", "majority", "purity", "top3", "central_summaries"])
        for c in sorted(range(k), key=lambda c: -(b == c).sum()):
            idx = np.flatnonzero(b == c); cen = idx[np.argsort(dist[idx])[:5]]
            v = votes.get(c, collections.Counter()); top = v.most_common(1)[0] if v else ("", 0)
            w.writerow([c, len(idx), sum(v.values()), top[0], round(top[1] / max(1, sum(v.values())), 2), "|".join(f"{x}:{n}" for x, n in v.most_common(3)),
                        " || ".join(str(recs[i]["parsed"].get("summary", "")) for i in cen)])
    with open(a.out / "tables" / f"units_k{k}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["unit", "file_id", "start_s", "end_s", "bin", "dist", "human_label", "entry_name", "summary"])
        for i, r in enumerate(recs):
            w.writerow([r["unit"], r.get("file_id", ""), r.get("start_s", ""), r.get("end_s", ""), int(b[i]), round(float(dist[i]), 3), r["human_label"], r["entry_name"], r["parsed"].get("summary", "")])
    res = dict(captions=len(recs), anchored=len(anch), floor_one_name=round(float(floor), 4), one_name=one, knn_text_ceiling=round(float(knn), 4), codebook_match=round(float(cb), 4),
               best_k=k, best_majority_match_loo=round(float(match), 4), sweep=rows, model=a.model, seconds=round(time.time() - t0, 1))
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / "run.json", "w"), indent=1)
    from sklearn.manifold import TSNE
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    P = TSNE(2, random_state=a.seed, perplexity=min(30, len(E) - 1)).fit_transform(E)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.scatter(P[:, 0], P[:, 1], c=b, cmap="tab20", s=6, lw=0)
    ax.scatter(P[anch, 0], P[anch, 1], facecolors="none", edgecolors="k", s=14, lw=0.4)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"free captions, {k} bins (circled: human-labeled)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"map.{ext}")
    print(json.dumps({x: res[x] for x in ("floor_one_name", "knn_text_ceiling", "codebook_match", "best_k", "best_majority_match_loo")}, indent=1))


if __name__ == "__main__":
    main()
