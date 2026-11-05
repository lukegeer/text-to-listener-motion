# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Moves-vs-still and per-token breakdown of a dense head score run (2026-11-05).

From score_tokens.py's per-position dump (tables/positions.csv) on a dense head corpus, for all, listening and speaking
positions: top-1 among all head tokens with a 95% bootstrap interval over people; then on the movement-token positions only
(rest tokens set aside) the still share in gold and in the greedy prediction, moves-or-still precision, recall and base rate of
the greedy prediction, and top-1 on the moving steps with the most-common-movement floor. Also precision and recall per token,
overall and while listening. Writes breakdown.csv and per_type.csv under --out.

    uv run analyses/head_breakdown.py --score <score dir> --out <report dir>/tables
"""
import argparse, collections, csv, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402


def people_ci(rows, hit, n=1000, seed=0):
    """95% bootstrap interval of the mean of hit over people (resample people, pool their positions)."""
    by = collections.defaultdict(list)
    for r, h in zip(rows, hit):
        by[r["participant"]].append(h)
    ppl = list(by); rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        pick = rng.choice(len(ppl), len(ppl)); vals.append(np.mean([h for i in pick for h in by[ppl[i]]]))
    return round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--score", type=Path, required=True)
    ap.add_argument("--tokens", type=Path, default=D / "seamless_head_tokens")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    C = json.load(open(a.tokens / "centers.json"))
    nm = {f"<C{j:03d}>": n for j, n in enumerate(C["movement"]["names"])}; nm.update({f"<H{j:03d}>": n for j, n in enumerate(C["rest"]["names"])})
    still = {t for t, n in nm.items() if n == "still"}
    rows = list(csv.DictReader(open(a.score / "tables" / "positions.csv")))
    out = []
    for lab, sel in (("all", rows), ("listening", [r for r in rows if r["listening"] == "1"]), ("speaking", [r for r in rows if r["listening"] == "0"])):
        gold = [r["gold"] for r in sel]; pred = [r["pred"] for r in sel]; n = len(sel)
        gs = [g in still for g in gold]; ps = [p in still for p in pred]
        hit = [g == p for g, p in zip(gold, pred)]; lo, hi = people_ci(sel, hit)
        # moves-or-still is read on the movement-token positions only (rest tokens <H> set aside), as head_rhythm_baseline.py does
        sel = [r for r in sel if r["gold"].startswith("<C")]; gold = [r["gold"] for r in sel]; pred = [r["pred"] for r in sel]; nC = len(sel)
        gs = [g in still for g in gold]; ps = [p in still for p in pred]
        mv = [i for i in range(nC) if not gs[i]]
        tp = sum(1 for i in range(nC) if not gs[i] and not ps[i]); fp = sum(1 for i in range(nC) if gs[i] and not ps[i]); fn = sum(1 for i in range(nC) if not gs[i] and ps[i])
        c = collections.Counter(gold[i] for i in mv)
        out.append(dict(set=lab, n=n, n_people=len({r["participant"] for r in sel}), top1=round(sum(hit) / n, 4), top1_people_lo=lo, top1_people_hi=hi,
                        n_movement_token_positions=nC, gold_still_share=round(sum(gs) / nC, 4), pred_still_share=round(sum(ps) / nC, 4),
                        n_moving=len(mv), top1_on_moving=round(sum(gold[i] == pred[i] for i in mv) / max(1, len(mv)), 4), floor_most_common_moving=round(c.most_common(1)[0][1] / len(mv), 4),
                        moves_precision=round(tp / max(1, tp + fp), 4), moves_recall=round(tp / max(1, tp + fn), 4), moves_base_rate=round(len(mv) / nC, 4)))
    with open(a.out / "breakdown.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    cg = collections.Counter(r["gold"] for r in rows); cp = collections.Counter(r["pred"] for r in rows); hit = collections.Counter(r["gold"] for r in rows if r["gold"] == r["pred"])
    sel = [r for r in rows if r["listening"] == "1"]; cgl = collections.Counter(r["gold"] for r in sel); cpl = collections.Counter(r["pred"] for r in sel); hitl = collections.Counter(r["gold"] for r in sel if r["gold"] == r["pred"])
    with open(a.out / "per_type.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["token", "name", "gold_n", "pred_n", "precision", "recall", "gold_n_listening", "pred_n_listening", "precision_listening", "recall_listening"])
        for t, k in cg.most_common():
            w.writerow([t, nm[t], k, cp[t], round(hit[t] / max(1, cp[t]), 3), round(hit[t] / k, 3), cgl[t], cpl[t], round(hitl[t] / max(1, cpl[t]), 3), round(hitl[t] / max(1, cgl[t]), 3)])
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
