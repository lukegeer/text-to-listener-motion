# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""The emotion test (plan §5.6 on generated turns): does forcing the feeling line move the model's
behavior the way feelings move real people (docs/reports/2026-10-15-feeling-check)?

Reads generate.py's `v0_feeling_<slug>.jsonl` files from --gen (the same test turns per person under
a forced "feeling: The participant was <x>" line, plus the unforced control `none`). Per person and
condition: self-touch share (SELF_CONTACT over SELF_CONTACT + ILLUSTRATOR + HANDS_TOGETHER tokens),
hand tokens, head tokens, posture tokens and pause tokens per 100 words (the feeling line's words
excluded). Paired differences per person, every condition minus --control and minus --positive,
bootstrap CI over people (--resamples) and a sign-flip permutation p. The human reference numbers
(self-touch share anxious and sad vs positive) are copied from --reference for the figure.
Outputs under --out: results.json, run.json, tables/feeling_shift.csv, tables/per_person.csv,
figures/feeling_shift.png/pdf.

    uv run analyses/feeling_shift.py --gen ~/Documents/research/backbone_data/v0b/gen_feeling --out ../docs/reports/<date>-feeling-shift/
    uv run analyses/feeling_shift.py --smoke --gen <dir> --out <scratch>     # tolerate missing conditions, 100 resamples
"""
import argparse, collections, csv, json, re, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402

TOKEN_RE = re.compile(r"<[A-Z_][A-Z_0-9]*> ?")
HANDS = ("<SELF_CONTACT>", "<ILLUSTRATOR>", "<HANDS_TOGETHER>")
METRICS = ["self_touch_share", "hand_per_100w", "head_per_100w", "posture_per_100w", "pause_per_100w", "words_per_turn"]


def per_person(rows):
    """{participant: metrics} pooled over that person's turns."""
    acc = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        text = r["text"].split("\n", 1)[1] if r["text"].startswith("feeling:") and "\n" in r["text"] else ("" if r["text"].startswith("feeling:") else r["text"])
        c = acc[r["participant"]]
        c["words"] += len(TOKEN_RE.sub("", text).split()); c["turns"] += 1
        for t in r["tokens"]:
            c[t] += 1
    out = {}
    for p, c in acc.items():
        hands = sum(c[h] for h in HANDS); w = max(c["words"], 1)
        out[p] = dict(self_touch_share=c["<SELF_CONTACT>"] / hands if hands else float("nan"),
                      hand_per_100w=100 * hands / w, head_per_100w=100 * c["<HEAD>"] / w, posture_per_100w=100 * c["<POSTURE>"] / w,
                      pause_per_100w=100 * (c["<PAUSE_SHORT>"] + c["<PAUSE_LONG>"]) / w, words_per_turn=c["words"] / c["turns"], turns=c["turns"], hands=hands)
    return out


def paired(a, b, metric, rng, resamples):
    people = [p for p in a if p in b and np.isfinite(a[p][metric]) and np.isfinite(b[p][metric])]
    d = np.array([a[p][metric] - b[p][metric] for p in people])
    if len(d) == 0:
        return dict(n_people=0)
    boots = np.array([rng.choice(d, len(d)).mean() for _ in range(resamples)])
    flips = np.array([(d * rng.choice([-1, 1], len(d))).mean() for _ in range(resamples)])
    return dict(n_people=len(d), mean_diff=round(float(d.mean()), 4), ci_lo=round(float(np.percentile(boots, 2.5)), 4),
                ci_hi=round(float(np.percentile(boots, 97.5)), 4), perm_p=round(float((np.abs(flips) >= abs(d.mean())).mean()), 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gen", type=Path, default=D / "v0b" / "gen_feeling")
    ap.add_argument("--control", default="none")
    ap.add_argument("--positive", default="happy_and_amused")
    ap.add_argument("--reference", type=Path, default=Path(__file__).resolve().parents[2] / "docs/reports/2026-10-15-feeling-check/results.json")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.resamples = 100
    (a.out / "tables").mkdir(parents=True, exist_ok=True); (a.out / "figures").mkdir(exist_ok=True)
    t0 = time.time(); rng = np.random.default_rng(a.seed)

    conds = {}
    for f in sorted(a.gen.glob("v0_feeling_*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        conds[f.stem.split("v0_feeling_", 1)[1]] = per_person(rows)
    if not conds or (a.control not in conds and not a.smoke):
        sys.exit(f"no conditions found in {a.gen} (control {a.control!r}); have {list(conds)}")
    res = dict(conditions={c: dict(n_people=len(v), turns=sum(x["turns"] for x in v.values()),
                                   **{m: round(float(np.nanmean([x[m] for x in v.values()])), 4) for m in METRICS}) for c, v in conds.items()},
               paired={}, resamples=a.resamples)
    for base in (a.control, a.positive):
        if base not in conds:
            continue
        for c in conds:
            if c == base:
                continue
            for m in METRICS:
                res["paired"][f"{m}:{c}_vs_{base}"] = dict(metric=m, comparison=f"{c}_vs_{base}", **paired(conds[c], conds[base], m, rng, a.resamples))
    if a.reference.exists():
        ref = json.load(open(a.reference)).get("within_person", {}).get("human_3pv", {})
        res["reference_human"] = {k: v for k, v in ref.items() if k.startswith("self_touch_share")}
    res["seconds"] = round(time.time() - t0, 1)

    with open(a.out / "tables" / "feeling_shift.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["metric", "comparison", "n_people", "mean_diff", "ci_lo", "ci_hi", "perm_p"])
        for r in res["paired"].values():
            w.writerow([r["metric"], r["comparison"], r["n_people"], r.get("mean_diff"), r.get("ci_lo"), r.get("ci_hi"), r.get("perm_p")])
    with open(a.out / "tables" / "per_person.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["condition", "participant", "turns", "hands"] + METRICS)
        for c, v in conds.items():
            for p, x in sorted(v.items()):
                w.writerow([c, p, x["turns"], x["hands"]] + [round(x[m], 4) for m in METRICS])
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, args={k: str(v) for k, v in vars(a).items()}, start=t0, end=time.time(),
                   commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()),
              open(a.out / "run.json", "w"), indent=1)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, m in zip(axes, ("self_touch_share", "hand_per_100w")):
        rows = [(c, res["paired"].get(f"{m}:{c}_vs_{a.positive}", {})) for c in conds if c != a.positive]
        rows = [(c, r) for c, r in rows if r.get("n_people")]
        ys = np.arange(len(rows))
        ax.errorbar([r["mean_diff"] for _, r in rows], ys, xerr=[[r["mean_diff"] - r["ci_lo"] for _, r in rows], [r["ci_hi"] - r["mean_diff"] for _, r in rows]], fmt="o", label="model, forced feeling line")
        if m == "self_touch_share" and res.get("reference_human"):
            ref = {k.split(":")[1].split("_vs_")[0]: v["mean_diff"] for k, v in res["reference_human"].items()}
            for y, (c, _) in zip(ys, rows):
                key = next((k for k in ref if c.startswith(k)), None)
                if key:
                    ax.plot(ref[key], y, "s", color="C3", label="real people (human labels)" if y == ys[0] else None)
        ax.axvline(0, color="gray", lw=0.8); ax.set_yticks(ys, [c.replace("_", " ") for c, _ in rows])
        ax.set_xlabel(f"{m.replace('_', ' ')}, minus {a.positive.replace('_', ' ')}")
    axes[0].legend(frameon=False, fontsize=7)
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"feeling_shift.{ext}", bbox_inches="tight")
    print(json.dumps({k: v for k, v in res["paired"].items() if k.startswith("self_touch_share")}, indent=1))


if __name__ == "__main__":
    main()
