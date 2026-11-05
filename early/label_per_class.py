# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Per-class precision and recall, the named-class subset and people intervals for five-class score runs (2026-11-05).

From score_tokens.py's per-position dump (tables/positions.csv) of one or more score dirs on the same test: per class
the gold count, the predicted count, precision and recall (ties broken by argmax, as the dump does); top-1 on the
positions whose gold is a named class (not <OTHER>) beside the most-common-named floor; top-1 over all choice positions
and over the listening ones, each with a 95% bootstrap interval over people (1,000 resamples). Writes per_class.csv,
per_class.json and figures/per_class.{png,pdf} under --out (bars annotated with the number of calls and of marks).

    uv run analyses/label_per_class.py --score <score dir> [<score dir> ...] --out <report dir>
"""
import argparse, collections, csv, json
from pathlib import Path

import numpy as np

CLASSES = ["<NOD>", "<HEAD_SHAKE>", "<FACE_TOUCH>", "<HAND_GESTURE>", "<OTHER>"]
STYLE = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"


def people_ci(rows, hit, n=1000, seed=0):
    by = collections.defaultdict(list)
    for r, h in zip(rows, hit):
        by[r["participant"]].append(h)
    ppl = list(by); rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        pick = rng.choice(len(ppl), len(ppl)); vals.append(np.mean([h for i in pick for h in by[ppl[i]]]))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--score", type=Path, nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", help="panel titles, one per score dir (default the dir names)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    (a.out / "tables").mkdir(parents=True, exist_ok=True); (a.out / "figures").mkdir(exist_ok=True)
    res, lines = {}, []
    for d in a.score:
        f = d / "positions.csv" if (d / "positions.csv").exists() else d / "tables" / "positions.csv"  # a score dir, or its tables copied into a report
        rows = [r for r in csv.DictReader(open(f)) if r["gold"] in CLASSES]
        hit = [r["gold"] == r["pred"] for r in rows]
        lis = [r["listening"] == "1" for r in rows]
        named = [r["gold"] != "<OTHER>" for r in rows]
        gold = collections.Counter(r["gold"] for r in rows); pred = collections.Counter(r["pred"] for r in rows); ok = collections.Counter(r["gold"] for r, h in zip(rows, hit) if h)
        pc = {c: dict(gold_n=gold[c], pred_n=pred[c], precision=round(ok[c] / pred[c], 3) if pred[c] else None, recall=round(ok[c] / gold[c], 3) if gold[c] else None) for c in CLASSES}
        nm = [i for i, x in enumerate(named) if x]; nl = [i for i, x in enumerate(lis) if x]
        gn = collections.Counter(rows[i]["gold"] for i in nm)
        res[d.name] = dict(n=len(rows), n_people=len({r["participant"] for r in rows}), top1=round(np.mean(hit), 4), top1_people_ci=people_ci(rows, hit),
                           n_listening=len(nl), top1_listening=round(np.mean([hit[i] for i in nl]), 4) if nl else None, top1_listening_people_ci=people_ci([rows[i] for i in nl], [hit[i] for i in nl]) if nl else None,
                           n_named=len(nm), top1_named=round(np.mean([hit[i] for i in nm]), 4), floor_named_most_common=round(gn.most_common(1)[0][1] / len(nm), 4),
                           top1_named_people_ci=people_ci([rows[i] for i in nm], [hit[i] for i in nm]), per_class=pc)
        for c in CLASSES:
            lines.append(dict(run=d.name, **{"class": c}, **pc[c]))
    with open(a.out / "tables" / "per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lines[0])); w.writeheader(); w.writerows(lines)
    json.dump(res, open(a.out / "tables" / "per_class.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if STYLE.exists():
        plt.style.use(STYLE)
    fig, axes = plt.subplots(1, len(a.score), figsize=(3.4 * len(a.score), 2.6), sharey=True, squeeze=False)
    x = np.arange(len(CLASSES)); lab = [c.strip("<>").replace("_", " ").lower() for c in CLASSES]
    for ax, d, title in zip(axes[0], a.score, a.labels or [d.name for d in a.score]):
        pc = res[d.name]["per_class"]
        ax.bar(x - 0.2, [pc[c]["precision"] or 0 for c in CLASSES], 0.4, label="precision"); ax.bar(x + 0.2, [pc[c]["recall"] or 0 for c in CLASSES], 0.4, label="recall")
        for k, c in enumerate(CLASSES):  # the counts the bars rest on: calls under precision, marks under recall
            ax.text(k - 0.2, (pc[c]["precision"] or 0) + 0.02, str(pc[c]["pred_n"]), ha="center", fontsize=5); ax.text(k + 0.2, (pc[c]["recall"] or 0) + 0.02, str(pc[c]["gold_n"]), ha="center", fontsize=5)
        ax.set_xticks(x); ax.set_xticklabels(lab, rotation=30, ha="right"); ax.set_title(f"{title} (n {res[d.name]['n']}, {res[d.name]['n_people']} people)", loc="left", fontsize=7); ax.set_ylim(0, 1.1)
    axes[0, 0].set_ylabel("share"); axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"per_class.{ext}")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_class"} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
