# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "scikit-learn", "matplotlib", "sentence-transformers>=3", "torch"]
# ///
"""How learnable are the 39 human categories from the annotators' own sentences? The ceiling a perfect motion labeler
could reach on these labels. Embeds every human sentence of windows.csv (Qwen3-Embedding-0.6B), fits one-vs-rest
logistic regression per category on the train people, scores the test people: top-1 any-of match (the highest scoring
category is one of the moment's labels), macro average precision over categories with at least --min-test test
positives, per category AP, and the same for a bag-of-words model as a check. Writes results.json, tables/ceiling.csv,
figures/ceiling.png/pdf (text AP per category against the mixture-of-experts gate AP from --experts when given).

    uv run analyses/label_ceiling.py --out ../docs/reports/2026-10-18-label-ceiling/
"""
import argparse, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--experts", type=Path, default=Path(__file__).resolve().parents[2] / "docs" / "reports" / "2026-10-18-experts-gate" / "tables" / "experts.csv")
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B"); ap.add_argument("--min-test", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    M = [r for r in csv.DictReader(open(a.windows)) if r["kind"] == "annotated"]
    cats = [set(c for c in r["categories"].split("|") if c) for r in M]; allc = sorted({c for s in cats for c in s})
    Y = np.array([[c in s for c in allc] for s in cats], float); is_tr = np.array([r["split"] == "train" for r in M])
    T = [r["annotation"] for r in M]
    from sentence_transformers import SentenceTransformer
    import torch
    E = SentenceTransformer(a.model, device="mps" if torch.backends.mps.is_available() else "cpu").encode(T, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([T[i] for i in np.flatnonzero(is_tr)])
    X = {"text_embedding": E, "bag_of_words": tf.transform(T)}
    res = dict(moments=len(M), train=int(is_tr.sum()), test=int((~is_tr).sum()), categories=len(allc), model=a.model); per = {}
    Yt = Y[~is_tr]
    for name, Xm in X.items():
        P = np.zeros((int((~is_tr).sum()), len(allc)))
        for j in range(len(allc)):
            y = Y[is_tr, j]
            if y.sum() < 3:
                continue
            clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(Xm[is_tr], y)
            P[:, j] = clf.predict_proba(Xm[~is_tr])[:, 1]
        aps = {allc[j]: (round(float(average_precision_score(Yt[:, j], P[:, j])), 4) if Yt[:, j].sum() else None) for j in range(len(allc))}
        keep = [c for j, c in enumerate(allc) if Yt[:, j].sum() >= a.min_test]
        top1 = float(np.mean([Yt[i, int(np.argmax(P[i]))] > 0 for i in range(len(Yt))]))
        per[name] = aps; res[name] = dict(top1_any_match=round(top1, 4), macro_ap=round(float(np.mean([aps[c] for c in keep])), 4), scored_categories=len(keep))
        print(name, res[name], flush=True)
    one = allc[int(np.argmax(Y[is_tr].sum(0)))]; res["one_name_floor"] = round(float(np.mean([one in s for s, t in zip(cats, is_tr) if not t])), 4)
    gate = {r["category"]: r for r in csv.DictReader(open(a.experts))} if a.experts.exists() else {}
    with open(a.out / "tables" / "ceiling.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["category", "test_pos", "ap_text_embedding", "ap_bag_of_words", "ap_motion_gate", "ap_motion_oracle"])
        for j, c in enumerate(allc):
            w.writerow([c, int(Yt[:, j].sum()), per["text_embedding"][c], per["bag_of_words"][c], gate.get(c, {}).get("ap_gate", ""), gate.get(c, {}).get("ap_oracle", "")])
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / "run.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    ks = sorted([j for j, c in enumerate(allc) if Yt[:, j].sum() >= a.min_test], key=lambda j: -(per["text_embedding"][allc[j]] or 0))
    fig, ax = plt.subplots(figsize=(7.5, 3)); w = 0.4
    ax.bar(np.arange(len(ks)) - w / 2, [per["text_embedding"][allc[j]] for j in ks], w, label="from the human sentence")
    if gate:
        ax.bar(np.arange(len(ks)) + w / 2, [float(gate[allc[j]]["ap_gate"]) if allc[j] in gate and gate[allc[j]]["ap_gate"] else 0 for j in ks], w, label="from motion (expert gate)")
    ax.set_xticks(np.arange(len(ks)), [allc[j].lower().replace("_", "\n") for j in ks], fontsize=5); ax.set_ylabel("average precision, test people"); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"ceiling.{ext}")
    print(json.dumps({k: res[k] for k in ("text_embedding", "bag_of_words", "one_name_floor")}, indent=1))


if __name__ == "__main__":
    main()
