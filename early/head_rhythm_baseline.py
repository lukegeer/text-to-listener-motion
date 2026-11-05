# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scikit-learn", "matplotlib"]
# ///
"""The fair read of a dense head model on listening positions, and a words-free rhythm baseline beside it (2026-11-05).

From score_tokens.py's per-position dump (positions.csv, positions_probs.npy) on a dense head corpus: at the listening
movement positions, the model's probability of any movement scored as moves-or-still by AUC and by precision at a
matched call rate (movement called exactly as often as it occurs, so precision equals recall), with 95% bootstrap intervals over people and the paired model-minus-n-gram interval. Beside it, n-gram models
over the listener's own previous head tokens in the listening span (no words, no pauses), fitted on the training corpus,
scored the same way on the same positions, plus their top-1. Optionally the nod-window AUC (inside the annotator's NOD
and HEAD_SHAKE windows against the other listening positions) for the model and the n-grams, from head_nod_check.py's
time alignment. Writes rhythm_baseline.csv and rhythm_baseline.json under --out and figures/rhythm_baseline.{png,pdf} beside it.

    uv run analyses/head_rhythm_baseline.py --score <score dir> --corpus ~/Documents/research/backbone_data/corpus_v13h --out <report dir>/tables/
"""
import argparse, collections, csv, json, re, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402

TOK = re.compile(r"<[CH]\d{3}>|<SELF>|<PARTNER>")


def listening_seqs(path):
    for line in open(path):
        ts = TOK.findall(json.loads(line)["messages"][-1]["content"])
        if "<SELF>" in ts:
            yield [t for t in ts[:ts.index("<SELF>")] if t != "<PARTNER>"]


def matched(gold, p):
    rate = gold.mean(); call = p >= np.quantile(p, 1 - rate)
    return float((call & gold).sum() / max(1, call.sum())), float(call.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--score", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, default=D / "corpus_v13h")
    ap.add_argument("--tokens", type=Path, default=D / "seamless_head_tokens")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--orders", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--event-lead", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from sklearn.metrics import roc_auc_score
    a.out.mkdir(parents=True, exist_ok=True)
    choice = json.load(open(a.score / "results.json"))["choice_set"]
    names = {f"<C{j:03d}>": n for j, n in enumerate(json.load(open(a.tokens / "centers.json"))["movement"]["names"])}
    still_cols = [i for i, t in enumerate(choice) if names.get(t) == "still"]
    rows = list(csv.DictReader(open(a.score / "tables" / "positions.csv"))); P = np.load(a.score / "tables" / "positions_probs.npy")
    by = collections.defaultdict(list)  # turn -> [(row index, gold)] listening head tokens in order
    for i, r in enumerate(rows):
        if r["listening"] == "1":
            by[r["turn"]].append(i)
    # time of each listening movement position, for the nod windows (as head_nod_check.py)
    turn_start = {f"{e['file_id']}:{e['turn']}": (e["file_id"], float(e["start_s"])) for e in map(json.loads, open(a.corpus / "test.jsonl"))}
    units = collections.defaultdict(list)
    for r in csv.DictReader(open(a.tokens / "movement.csv")):
        units[r["file_id"]].append(float(r["start_s"]))
    marks = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(open(a.windows)):
        if r["kind"] == "annotated":
            for k, cat in (("nod", "NOD"), ("head_shake", "HEAD_SHAKE")):
                if cat in r["categories"].split("|"):
                    marks[k][r["file_id"]].append((float(r["annot_start_s"]), float(r["annot_end_s"])))
    idx, gold, pid, p_model, inside = [], [], [], [], {"nod": [], "head_shake": []}
    for turn, ii in by.items():
        mv = [i for i in ii if rows[i]["gold"].startswith("<C")]
        f, s = turn_start[turn]; us = [u for u in units[f] if u < s - a.event_lead][-len(mv):]
        for i, t in zip(mv, us):
            idx.append(i); gold.append(names[rows[i]["gold"]] != "still"); pid.append(rows[i]["participant"]); p_model.append(1 - P[i][still_cols].sum())
            for k in inside:
                inside[k].append(any(s0 <= t <= s1 for s0, s1 in marks[k].get(f, [])))
    gold = np.array(gold); pid = np.array(pid); p_model = np.array(p_model); inside = {k: np.array(v) for k, v in inside.items()}
    ppl = sorted(set(pid)); rng = np.random.default_rng(0); boots = [np.concatenate([np.flatnonzero(pid == ppl[i]) for i in rng.choice(len(ppl), len(ppl))]) for _ in range(1000)]
    def people_ci(call):  # precision of the fixed calls, people resampled
        v = [(call[b] & gold[b]).sum() / max(1, call[b].sum()) for b in boots]
        return round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)
    out, calls = [], {}
    def row(name, p, top1=None):
        prec, rate = matched(gold, p); calls[name] = p >= np.quantile(p, 1 - gold.mean()); lo, hi = people_ci(calls[name])
        r = dict(method=name, n=len(gold), n_people=len(ppl), move_rate=round(float(gold.mean()), 4), auc_moves=round(float(roc_auc_score(gold, p)), 4), matched_precision=round(prec, 4), matched_precision_people_lo=lo, matched_precision_people_hi=hi, call_rate=round(rate, 4), top1=top1)
        for k, ins in inside.items():
            r[f"auc_{k}_windows"] = round(float(roc_auc_score(ins, p)), 4) if ins.sum() else None; r[f"n_inside_{k}"] = int(ins.sum())
        out.append(r)
    row("model", p_model, json.load(open(a.score / "results.json"))["methods"]["model"]["listening_choice"]["top1"])
    train = list(listening_seqs(a.corpus / "train.jsonl"))
    for n in a.orders:
        cnt = collections.defaultdict(collections.Counter)
        for s in train:
            for k in range(len(s)):
                cnt[tuple(s[max(0, k - n + 1):k])][s[k]] += 1
        p, hit, tot = [], 0, 0
        for turn, ii in by.items():
            s = [rows[i]["gold"] for i in ii]
            for k, i in enumerate(ii):
                ctx = tuple(s[max(0, k - n + 1):k])
                while ctx not in cnt and ctx:
                    ctx = ctx[1:]
                c = cnt.get(ctx) or cnt[()]
                tot += 1; hit += c.most_common(1)[0][0] == s[k]
                if s[k].startswith("<C"):
                    mvc = sum(v for t, v in c.items() if t.startswith("<C") and names[t] != "still"); allc = sum(v for t, v in c.items() if t.startswith("<C"))
                    p.append(mvc / max(1, allc))
        row(f"rhythm_{n}gram_no_words", np.array(p), round(hit / tot, 4))
    for r in out[1:]:  # paired difference of matched precision, model minus this n-gram, over the same people resamples
        v = [(calls["model"][b] & gold[b]).sum() / max(1, calls["model"][b].sum()) - (calls[r["method"]][b] & gold[b]).sum() / max(1, calls[r["method"]][b].sum()) for b in boots]
        r["model_minus_this_people_lo"], r["model_minus_this_people_hi"] = round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)
    with open(a.out / "rhythm_baseline.csv", "w", newline="") as fh:
        for r in out:
            r.setdefault("model_minus_this_people_lo", None); r.setdefault("model_minus_this_people_hi", None)
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    json.dump(out, open(a.out / "rhythm_baseline.json", "w"), indent=1)
    for r in out:
        print(r)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    style = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"
    if style.exists():
        plt.style.use(style)
    (a.out.parent / "figures").mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=False)
    lab = [r["method"].replace("rhythm_", "").replace("_no_words", ", no words").replace("gram", "-gram") for r in out]; x = np.arange(len(out))
    axes[0].bar(x, [r["matched_precision"] for r in out], yerr=[[r["matched_precision"] - r["matched_precision_people_lo"] for r in out], [r["matched_precision_people_hi"] - r["matched_precision"] for r in out]], capsize=2)
    axes[0].axhline(out[0]["move_rate"], ls="--", lw=0.8, color="gray"); axes[0].set_ylabel("precision = recall at the matched rate"); axes[0].set_ylim(0, 0.9)
    axes[1].bar(x, [r["auc_moves"] for r in out]); axes[1].axhline(0.5, ls="--", lw=0.8, color="gray"); axes[1].set_ylabel("AUC, moves or still"); axes[1].set_ylim(0, 0.9)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(lab, rotation=25, ha="right")
    fig.suptitle(f"listening movement positions, n {out[0]['n']}, {out[0]['n_people']} people; dashed = chance", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out.parent / "figures" / f"rhythm_baseline.{ext}")


if __name__ == "__main__":
    main()
