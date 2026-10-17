# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch>=2.4", "matplotlib"]
# ///
"""Collect the encoder v2 runs (train_unit_encoder.py variants per stream) into one report folder.

For each stream (body, head) reads <units-dir>/encoder_v2_<variant>/results.json for every --variants entry that exists,
rescores the stream's hand-built features and the current embedding (units_embed.npy) with the same scorer
(train_unit_encoder.knn_match on the anchored test units, k 10, the stream's categories only), and writes
results.json (one entry per run plus the two references, with the binomial standard error of each match),
tables/runs.csv, tables/per_category.csv (top-3 recall per category per run), figures/runs.{png,pdf} and run.json.
The winner per stream is the variant with the best validation score (the score the epoch choice used); its test
score and its gains against the two references are in results.json under winner.

    uv run analyses/encoder_runs.py --out ../docs/reports/2026-10-18-encoder-v2/
    uv run analyses/encoder_runs.py --smoke --out <scratch>      # the references only, no runs needed
"""
import argparse, csv, json, math, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402
from train_unit_encoder import HEAD_CATS, UNITS_DIR, knn_match, pair_confusion  # noqa: E402

KEY_CATS = {"head": ["NOD", "HEAD_SHAKE"], "body": ["FACE_TOUCH", "OPEN_PALMS", "HANDS_CLASPED", "ARMS_CROSSED", "LEAN_FORWARD", "GESTURE_UNSPECIFIED"]}


def se(p, n):
    return round(math.sqrt(p * (1 - p) / n), 4) if n else None


def references(part, udir):
    """Scores of the hand-built features and the current embedding on the stream's anchored test units."""
    rows = list(csv.DictReader(open(udir / "units.csv")))
    anchors = json.load(open(udir / "units_anchors.json"))
    cats = [set(anchors.get(str(i), [])) for i in range(len(rows))]
    cats = [c & HEAD_CATS if part == "head" else c - HEAD_CATS for c in cats]
    is_tr = np.array([r["split"] == "train" for r in rows])
    anch_tr = [i for i in range(len(rows)) if cats[i] and is_tr[i]]; anch_te = [i for i in range(len(rows)) if cats[i] and not is_tr[i]]
    X = np.nan_to_num(np.load(udir / "units_features.npy").astype(np.float32))
    X = np.clip((X - np.median(X[is_tr], 0)) / (np.percentile(X[is_tr], 75, 0) - np.percentile(X[is_tr], 25, 0) + 1e-6), -5, 5)
    E = np.load(udir / "units_embed.npy")
    ctr, cte = [cats[i] for i in anch_tr], [cats[i] for i in anch_te]
    out = {}
    for name, M in (("features", X), ("current", E)):
        m, pc, maj = knn_match(M[anch_tr], ctr, M[anch_te], cte, per_category=True)
        out[name] = dict(knn_match_test=round(m, 4), se=se(m, len(cte)), width=int(M.shape[1]),
                         top3_recall={c: round(r, 4) for c, (_, r) in pc.items()}, n_test_per_category={c: nt for c, (nt, _) in pc.items()},
                         nod_shake_confusion=pair_confusion(maj, cte))
    return out, len(anch_tr), len(anch_te)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--streams", nargs="+", default=["body", "head"])
    ap.add_argument("--variants", nargs="+", default=["ctrl", "aug", "selfcon", "fine", "tau05", "long", "big", "best"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="references only")
    a = ap.parse_args()
    t0 = time.time()
    (a.out / "tables").mkdir(parents=True, exist_ok=True); (a.out / "figures").mkdir(exist_ok=True)
    res, runs_rows, pc_rows = {}, [], []
    for part in a.streams:
        udir = D / UNITS_DIR[part]
        refs, n_tr, n_te = references(part, udir)
        res[part] = dict(anchored_train=n_tr, anchored_test=n_te, references=refs, runs={})
        for name, r in refs.items():
            runs_rows.append(dict(stream=part, run=name, flags="", knn_match_test=r["knn_match_test"], se=r["se"], knn_match_val=None, best_epoch=None, seconds=None, params=None,
                                  nod_as_shake=r["nod_shake_confusion"]["NOD_as_HEAD_SHAKE"], shake_as_nod=r["nod_shake_confusion"]["HEAD_SHAKE_as_NOD"]))
            pc_rows += [dict(stream=part, run=name, category=c, n_test=r["n_test_per_category"][c], top3_recall=v) for c, v in r["top3_recall"].items()]
        for v in ([] if a.smoke else a.variants):
            f = udir / f"encoder_v2_{v}" / "results.json"
            if not f.exists():
                continue
            j = json.load(open(f)); t = j["train"]; argv = j["argv"]
            skip = {"--train", "--part", part, "--out", str(udir / f"encoder_v2_{v}"), "--embed-name", f"units_embed_v2_{v}.npy"}
            toks = [x for x in argv[1:] if x not in skip]; opts = {}
            for i, x in enumerate(toks):  # repeated options keep the last value (the driver passed --epochs 12 before --epochs 30)
                if x.startswith("--"):
                    opts[x] = toks[i + 1] if i + 1 < len(toks) and not toks[i + 1].startswith("--") else ""
            flags = " ".join(f"{k} {v}".strip() for k, v in opts.items())
            e = dict(flags=flags, embed=f"units_embed_v2_{v}.npy", knn_match_test=t["knn_match_embed_best"], se=se(t["knn_match_embed_best"], t["anchored_test"]),
                     knn_match_val=t["knn_match_val_best"], best_epoch=t["best_epoch"], epochs=t["epochs"], seconds=t["seconds"], params=t["params"],
                     anchored_val=t["anchored_val"], fine_pairs=t["fine_pairs"], top3_recall=t["top3_recall_embed"], nod_shake_confusion=t["nod_shake_confusion_embed"],
                     test_curve=[json.loads(l)["knn_match_test"] for l in open(f.parent / "log.jsonl") if '"knn_match_test"' in l])
            res[part]["runs"][v] = e
            runs_rows.append(dict(stream=part, run=v, flags=flags, knn_match_test=e["knn_match_test"], se=e["se"], knn_match_val=e["knn_match_val"], best_epoch=e["best_epoch"],
                                  seconds=e["seconds"], params=e["params"], nod_as_shake=e["nod_shake_confusion"]["NOD_as_HEAD_SHAKE"], shake_as_nod=e["nod_shake_confusion"]["HEAD_SHAKE_as_NOD"]))
            pc_rows += [dict(stream=part, run=v, category=c, n_test=t["n_test_per_category"][c], top3_recall=r) for c, r in t["top3_recall_embed"].items()]
        if res[part]["runs"]:
            runs = res[part]["runs"]; key = "knn_match_val" if all(e["knn_match_val"] is not None for e in runs.values()) else "knn_match_test"
            win = max(runs, key=lambda v: runs[v][key]); w = runs[win]
            res[part]["winner"] = dict(variant=win, chosen_on=key, embed=w["embed"], knn_match_test=w["knn_match_test"], knn_match_val=w["knn_match_val"],
                                       gain_vs_current=round(w["knn_match_test"] - refs["current"]["knn_match_test"], 4),
                                       gain_vs_features=round(w["knn_match_test"] - refs["features"]["knn_match_test"], 4),
                                       best_on_test=max(runs, key=lambda v: runs[v]["knn_match_test"]))
    with open(a.out / "tables" / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs_rows[0].keys())); w.writeheader(); w.writerows(runs_rows)
    with open(a.out / "tables" / "per_category.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pc_rows[0].keys())); w.writeheader(); w.writerows(pc_rows)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    fig, axes = plt.subplots(2, len(a.streams), figsize=(3.5 * len(a.streams), 5.6), squeeze=False)
    for j, part in enumerate(a.streams):
        r = res[part]; ax = axes[0, j]; fr, cu = r["references"]["features"], r["references"]["current"]
        names = list(r["runs"]); vals = [r["runs"][v]["knn_match_test"] for v in names]; errs = [r["runs"][v]["se"] for v in names]
        x = np.arange(len(names))
        ax.bar(x, vals, yerr=errs, capsize=2, color="C0", label="v2 variant, epoch picked on held-out train people")
        ax.axhline(fr["knn_match_test"], color="C1", ls="--", lw=1, label=f'{fr["width"]} hand features')
        ax.axhline(cu["knn_match_test"], color="C2", ls=":", lw=1, label="current embedding (epoch picked on test)")
        ax.set_xticks(x, names, rotation=45, ha="right", fontsize=7); ax.set_ylabel("kNN(10) majority match\non anchored test units")
        lo = min(vals + [fr["knn_match_test"]], default=fr["knn_match_test"]); hi = max(vals + [cu["knn_match_test"]], default=cu["knn_match_test"])
        ax.set_ylim(lo - 0.08, hi + 0.06)
        ax.set_title(f"({'ab'[j]}) {part} stream, {r['anchored_test']} test units", fontsize=8, loc="left"); ax.legend(frameon=False, fontsize=5)
        ax = axes[1, j]; cs = KEY_CATS[part]; x = np.arange(len(cs)); wv = r.get("winner", {}).get("variant")
        series = [("hand features", fr["top3_recall"]), ("current", cu["top3_recall"])] + ([(f"v2 {wv}", r["runs"][wv]["top3_recall"])] if wv else [])
        wd = 0.8 / len(series)
        for k, (nm, pc) in enumerate(series):
            ax.bar(x + (k - (len(series) - 1) / 2) * wd, [pc.get(c, 0) for c in cs], wd, label=nm)
        ax.set_xticks(x, [c.lower().replace("_", " ") for c in cs], rotation=45, ha="right", fontsize=7); ax.set_ylabel("share of test units with the category\namong the top 3 neighbor votes")
        ax.set_title(f"({'cd'[j]}) {part} stream, key categories", fontsize=8, loc="left"); ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"runs.{ext}")
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    sha = lambda cwd: subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=cwd).stdout.strip()
    json.dump(dict(argv=sys.argv, commit=sha(Path(__file__).resolve().parents[1]), repo_commit=None,
                   data_paths=[str(D / UNITS_DIR[p]) for p in a.streams], seconds=round(time.time() - t0, 1)), open(a.out / "run.json", "w"), indent=1)
    print(json.dumps({p: dict(references={k: v["knn_match_test"] for k, v in res[p]["references"].items()}, runs={k: v["knn_match_test"] for k, v in res[p]["runs"].items()},
                              winner=res[p].get("winner")) for p in res}, indent=1))


if __name__ == "__main__":
    main()
