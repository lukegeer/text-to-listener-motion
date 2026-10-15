# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Do the annotated feelings move hand behavior within a person? (docs/plan.md §5.6)

1. Each 3P-IS sentence ("The participant was anxious and fearful.") is mapped to a feeling group
   by the keyword lexicon LEX below (whole-word match on the lowercased tokens). A sentence that
   hits exactly one group is assigned; hits in several groups count as "mixed", no hit as "none";
   both are dropped and their shares reported.
2. Per annotated moment, the hand-family behaviors (illustrator, self_contact, hands_together)
   from two label sources: the human 3P-V extraction (seamless_behaviors.jsonl, same moment id
   <file_id>@<start_ts>) and the labeler-v1 events overlapping the moment's span
   [start_ts, end_ts + 1) in seamless_events/<file_id>.csv.
3. Pooled per group: self-touch share = self_contact / (self_contact + illustrator) with a Wilson
   95% CI, gestures per moment = hand-family behaviors per moment with a normal 95% CI.
   Within person: for every participant with moments in both groups of a pair, the person's
   share and gestures-per-moment in each group; the paired difference (group minus positive)
   averaged over people with a bootstrap CI over people (--resamples, seed 0).
4. Permutation test for the self-touch share difference of anxious vs positive and sad vs positive:
   group labels shuffled within person among that person's moments in the two groups
   (--permutations, seed 0), two-sided p with the +1 correction.
Outputs under --out: tables/groups.csv, tables/rates_by_group.csv, tables/within_person.csv,
figures/feeling_rates.png/pdf, results.json, run.json.

    uv run analyses/feeling_check.py --out ../docs/reports/<date>-feeling-check/
    uv run analyses/feeling_check.py --smoke --out <scratch>/feeling-check   (50 recordings, 100 resamples)
"""
import argparse, collections, csv, json, re, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, participant, wilson  # noqa: E402

HAND = ("illustrator", "self_contact", "hands_together")
# group -> keywords; whole-word match on [a-z]+ tokens of the lowercased sentence
LEX = {
    "positive": "excited amused pleased happy joyful playful cheerful delighted enthusiastic eager satisfied content "
                "proud thankful grateful relieved hopeful friendly optimistic thrilled glad fun affectionate warm "
                "appreciative impressed passionate energetic animated entertained positive cheeky laughing laughed "
                "smiling smiled jovial elated gleeful giddy lighthearted jubilant ecstatic overjoyed",
    "anxious": "anxious nervous worried uncomfortable uneasy uncertain hesitant embarrassed awkward concerned shy "
               "scared fearful afraid tense insecure unsure apprehensive overwhelmed stressed panicked helpless "
               "flustered timid anxiety jittery unsettled intimidated vulnerable sheepish restless",
    "sad": "sad upset disappointed discouraged unhappy hurt dejected sorrowful regretful apologetic ashamed guilty "
           "lonely gloomy depressed tired exhausted bored withdrawn defeated resigned disheartened sorry melancholic "
           "melancholy saddened despondent mournful grieving somber weary dismayed deflated",
    "frustrated": "frustrated annoyed irritated angry impatient displeased dissatisfied indignant offended defensive "
                  "disapproving dismissive fed exasperated agitated aggravated resentful hostile mad furious "
                  "disgusted discontented judgmental disrespected critical confrontational argumentative irked "
                  "bothered outraged",  # "fed" = "fed up"
    "calm": "calm relaxed composed thoughtful reflective pensive contemplative serene neutral focused attentive "
            "serious ruminative indifferent patient casual nonchalant steady collected interested curious engaged "
            "inquisitive intrigued absorbed listening observant matter",  # "matter" = matter-of-fact
    "surprised": "surprised confused shocked bewildered perplexed baffled astonished amazed stunned startled puzzled "
                 "incredulous speechless dumbfounded taken flabbergasted disbelief mystified unexpected",
}
LEX = {g: set(ws.split()) for g, ws in LEX.items()}
GROUPS = list(LEX)
PAIRS = [(g, "positive") for g in GROUPS if g != "positive"]
PERM_PAIRS = [("anxious", "positive"), ("sad", "positive")]


def group_of(sentence):
    toks = set(re.findall(r"[a-z]+", sentence.lower()))
    hits = [g for g, ws in LEX.items() if toks & ws]
    return hits[0] if len(hits) == 1 else ("mixed" if hits else "none")


def counts(fams):
    """(n_self, n_ill, n_hand) from a list of family names."""
    return (sum(f == "self_contact" for f in fams), sum(f == "illustrator" for f in fams), sum(f in HAND for f in fams))


def share(ms):
    s, i = sum(m[0] for m in ms), sum(m[1] for m in ms)
    return s / (s + i) if s + i else np.nan


def gpm(ms):
    return float(np.mean([m[2] for m in ms]))


def per_person_diff(by_pg, pair, stat):
    """{pid: stat(group a) - stat(group b)} over people with both groups defined."""
    a, b = pair
    out = {}
    for pid, groups in by_pg.items():
        if a in groups and b in groups:
            d = stat(groups[a]) - stat(groups[b])
            if not np.isnan(d):
                out[pid] = d
    return out


def boot_ci(vals, rng, n):
    v = np.asarray(vals)
    if len(v) < 2:
        return [np.nan, np.nan]
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def perm_p(by_pg, pair, rng, n):
    """Shuffle the two group labels within person; statistic = mean within-person share difference."""
    a, b = pair
    people = [(groups[a], groups[b]) for groups in by_pg.values() if a in groups and b in groups]

    def stat(ps):
        ds = [share(x) - share(y) for x, y in ps]
        ds = [d for d in ds if not np.isnan(d)]
        return float(np.mean(ds)) if ds else np.nan

    obs = stat(people)
    if np.isnan(obs):
        return np.nan, np.nan
    hits = 0
    for _ in range(n):
        sh = []
        for x, y in people:
            pool = x + y
            idx = rng.permutation(len(pool))
            sh.append(([pool[i] for i in idx[:len(x)]], [pool[i] for i in idx[len(x):]]))
        s = stat(sh)
        hits += (not np.isnan(s)) and abs(s) >= abs(obs)
    return obs, (hits + 1) / (n + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--feelings", type=Path, default=D / "seamless_annotations" / "3P-IS")
    ap.add_argument("--behaviors", type=Path, default=D / "seamless_behaviors.jsonl")
    ap.add_argument("--events-dir", type=Path, default=D / "seamless_events")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--permutations", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="50 recordings, 100 resamples and permutations")
    a = ap.parse_args()
    t0 = time.time()
    if a.smoke:
        a.resamples = a.permutations = 100
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    human = {}
    for l in open(a.behaviors):
        x = json.loads(l)
        human.setdefault(x["id"], [b["family"] for b in x["behaviors"]])

    recs = sorted(f.stem for f in a.feelings.glob("*.json"))
    if a.smoke:
        recs = recs[:50]
    tally = collections.Counter()
    moments = []  # (pid, group, human_counts, auto_counts)
    for f in recs:
        ev = list(csv.DictReader(open(a.events_dir / f"{f}.csv"))) if (a.events_dir / f"{f}.csv").exists() else []
        ev = [(float(e["start_s"]), float(e["end_s"]), e["family"]) for e in ev]
        seen = set()
        for l in open(a.feelings / f"{f}.json"):
            x = json.loads(l)
            tally["sentences"] += 1
            g = group_of(x["annotation"])
            tally[f"group_{g}"] += 1
            if g in ("mixed", "none"):
                continue
            s, e = x["start_ts"], x["end_ts"] + 1
            mid = f"{f}@{x['start_ts']}"
            if e <= s or mid in seen or mid not in human:
                tally["dropped_bad_span_or_dup_or_no_3pv"] += 1
                continue
            seen.add(mid)
            auto = [fam for es, ee, fam in ev if es < e and ee > s]
            moments.append((participant(f), g, counts(human[mid]), counts(auto)))
    tally["moments_used"] = len(moments)

    # groups.csv
    g_rows = []
    for g in GROUPS:
        ms = [m for m in moments if m[1] == g]
        g_rows.append({"group": g, "n_moments": len(ms), "n_people": len({m[0] for m in ms}),
                       "keywords": " ".join(sorted(LEX[g]))})
    with open(a.out / "tables" / "groups.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(g_rows[0])); w.writeheader(); w.writerows(g_rows)

    res = {"sentences": tally["sentences"], "moments_used": len(moments), "people": len({m[0] for m in moments}),
           "share_none": round(tally["group_none"] / tally["sentences"], 4),
           "share_mixed": round(tally["group_mixed"] / tally["sentences"], 4),
           "dropped_bad_span_or_dup_or_no_3pv": tally["dropped_bad_span_or_dup_or_no_3pv"],
           "groups": {r["group"]: {"n_moments": r["n_moments"], "n_people": r["n_people"]} for r in g_rows},
           "rates": {}, "within_person": {}, "resamples": a.resamples, "permutations": a.permutations}
    rate_rows, wp_rows = [], []
    for src, k in (("human_3pv", 2), ("labeler_v1", 3)):
        by_pg = collections.defaultdict(lambda: collections.defaultdict(list))
        for pid, g, *c in moments:
            by_pg[pid][g].append(c[k - 2])
        res["rates"][src] = {}
        for g in GROUPS:
            ms = [m[k] for m in moments if m[1] == g]
            n_self, n_ill = sum(m[0] for m in ms), sum(m[1] for m in ms)
            gp = [m[2] for m in ms]
            se = 1.96 * np.std(gp, ddof=1) / np.sqrt(len(gp)) if len(gp) > 1 else np.nan
            r = {"source": src, "group": g, "n_moments": len(ms), "n_self": n_self, "n_ill": n_ill,
                 "self_touch_share": round(n_self / (n_self + n_ill), 4) if n_self + n_ill else np.nan,
                 "share_lo": wilson(n_self, n_self + n_ill)[0], "share_hi": wilson(n_self, n_self + n_ill)[1],
                 "gestures_per_moment": round(float(np.mean(gp)), 4) if gp else np.nan,
                 "gpm_lo": round(float(np.mean(gp) - se), 4) if gp else np.nan,
                 "gpm_hi": round(float(np.mean(gp) + se), 4) if gp else np.nan}
            rate_rows.append(r); res["rates"][src][g] = r
        res["within_person"][src] = {}
        for pair in PAIRS:
            name = f"{pair[0]}_vs_{pair[1]}"
            for metric, stat in (("self_touch_share", share), ("gestures_per_moment", gpm)):
                d = per_person_diff(by_pg, pair, stat)
                vals = list(d.values())
                row = {"source": src, "metric": metric, "comparison": name, "n_people": len(vals),
                       "mean_diff": round(float(np.mean(vals)), 4) if vals else np.nan,
                       "ci_lo": boot_ci(vals, rng, a.resamples)[0], "ci_hi": boot_ci(vals, rng, a.resamples)[1],
                       "perm_p": np.nan}
                if metric == "self_touch_share" and pair in PERM_PAIRS:
                    row["perm_p"] = round(perm_p(by_pg, pair, rng, a.permutations)[1], 4)
                wp_rows.append(row); res["within_person"][src][f"{metric}:{name}"] = row
    for name, rs in (("rates_by_group.csv", rate_rows), ("within_person.csv", wp_rows)):
        with open(a.out / "tables" / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
    res["seconds"] = round(time.time() - t0, 1)
    (a.out / "results.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.4), sharex=True)
    x = np.arange(len(GROUPS))
    for j, (src, title) in enumerate((("human_3pv", "human 3P-V labels"), ("labeler_v1", "labeler v1 events"))):
        rs = [res["rates"][src][g] for g in GROUPS]
        for i, (key, lo, hi, ylab) in enumerate((("self_touch_share", "share_lo", "share_hi", "self-touch share (0-1)"),
                                                 ("gestures_per_moment", "gpm_lo", "gpm_hi", "hand behaviors per moment"))):
            ax = axes[i, j]
            y = np.array([r[key] for r in rs], float)
            ax.errorbar(x, y, yerr=[y - [r[lo] for r in rs], [r[hi] for r in rs] - y], fmt="o", capsize=2)
            ax.set_title(f"({'abcd'[2 * i + j]}) {title}", loc="left")
            ax.set_ylabel(ylab); ax.set_ylim(bottom=0)
            ax.set_xticks(x); ax.set_xticklabels([f"{g}\nn={r['n_moments']}" for g, r in zip(GROUPS, rs)])
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"feeling_rates.{ext}")

    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "repo_commit": None,
                                                 "feelings": str(a.feelings), "behaviors": str(a.behaviors),
                                                 "events_dir": str(a.events_dir), "recordings": len(recs),
                                                 "seconds": res["seconds"]}, indent=1))
    print(json.dumps({k: res[k] for k in ("sentences", "moments_used", "people", "share_none", "share_mixed", "groups")}, indent=1))
    for r in wp_rows:
        print(r)


if __name__ == "__main__":
    main()
