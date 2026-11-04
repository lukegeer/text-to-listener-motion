# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Score a motion model on the person's real words: generate.py --mode insert-real hands the adapter
the real turn with the tokens stripped and lets it place its own tokens; this compares that stream with the real one,
word gap by word gap. A gap is the slot before word k (k = 0 .. n words, the last is the end of the turn). Per turn the
real and generated tokens are bucketed by gap. Metrics over all turns: gap precision and recall (a token placed in a
gap that really had one, within --slack gaps), token-exact precision and recall (same gap, same token), the same with
kinds (body C, head H, pause, latency, end), tokens per 100 words, distinct tokens, Jensen-Shannon distance of the
token mix, and a floor from random placement at the real rate (--floor-seeds). Several --gen files are scored side
by side (one per model). --span listen scores the listener on the dyadic corpus v7: only the partner span <PARTNER> ... <SELF>
of each turn, with the given pause tokens removed from both streams, so a hit is an own body or head token placed in the
partner's words where the real one was; turns without the span are dropped. Writes results.json, tables/insertion.csv, figures/insertion.png/pdf.

    uv run analyses/score_insertion.py --gen runs/eval/ins_real/ins_v6c/insert-real.jsonl runs/eval/ins_real/cb_v6/insert-real.jsonl --real runs/eval/ins_real/ins_v6c/real.jsonl --tokens corpus_v6/tokens.json --out <dir>
"""
import argparse, collections, csv, json, re, subprocess, sys, time
from pathlib import Path

import numpy as np

PARTNER_RE = re.compile(r"<PARTNER>(.*?)<SELF>", re.S)
KIND = lambda t: "body" if re.match(r"<C\d", t) else "head" if re.match(r"<H\d", t) else "pause" if t.startswith("<PAUSE") else "latency" if t.startswith("<LAT") else "end" if t == "<END_B>" else t  # codebook streams, or the named class itself


def gaps(text, rx, tokset):
    """{gap index: [tokens]} and the number of words, from a turn's text."""
    out = collections.defaultdict(list); k = 0
    for m in re.finditer(rx.pattern + r"|[^\s<]+", text):
        if m.group() in tokset:
            out[k].append(m.group())
        else:
            k += 1
    return out, k


def score(pairs, slack, counts_only=False):
    tp_gap = fp_gap = fn_gap = 0; tp_tok = 0; tp_kind = 0; n_gen = n_real = 0
    for G, R in pairs:
        rg, gg = set(R), set(G)
        tp_gap += sum(1 for g in gg if any(abs(g - r) <= slack for r in rg)); fp_gap += sum(1 for g in gg if not any(abs(g - r) <= slack for r in rg)); fn_gap += sum(1 for r in rg if not any(abs(g - r) <= slack for g in gg))
        for g, toks in G.items():
            near = [t for r, ts in R.items() if abs(g - r) <= slack for t in ts]
            tp_tok += sum(1 for t in toks if t in near); tp_kind += sum(1 for t in toks if KIND(t) in {KIND(x) for x in near}); n_gen += len(toks)
        n_real += sum(len(ts) for ts in R.values())
    return dict(gap_precision=tp_gap / max(1, tp_gap + fp_gap), gap_recall=tp_gap / max(1, tp_gap + fn_gap), token_precision=tp_tok / max(1, n_gen), token_recall=tp_tok / max(1, n_real),
                kind_precision=tp_kind / max(1, n_gen), tokens_generated=n_gen, tokens_real=n_real)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gen", type=Path, nargs="+", required=True); ap.add_argument("--real", type=Path, required=True); ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--names", nargs="*"); ap.add_argument("--span", choices=["all", "listen"], default="all", help="listen: the partner span of corpus v7 turns only"); ap.add_argument("--slack", type=int, default=1); ap.add_argument("--floor-seeds", type=int, default=5); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    tokens = json.load(open(a.tokens)); rx = re.compile("|".join(re.escape(t) for t in tokens)); tokset = set(tokens)
    def cut(text):
        if a.span == "all":
            return text
        m = PARTNER_RE.search(text)
        return re.sub(r"<PAUSE_[A-Z]+>|<P_[A-Z]+>|<T>", "", m.group(1)) if m else None
    real = {r["id"]: r for r in map(json.loads, open(a.real)) if cut(r["text"]) is not None}
    R = {i: gaps(cut(r["text"]), rx, tokset) for i, r in real.items()}
    names = a.names or [g.parent.name for g in a.gen]
    res = dict(turns=len(real), slack=a.slack, span=a.span, models={}); rows = []
    real_counts = collections.Counter(t for g, _ in R.values() for ts in g.values() for t in ts)
    def js(c):
        keys = sorted(set(real_counts) | set(c)); p = np.array([real_counts[k] for k in keys], float); q = np.array([c[k] for k in keys], float); p /= p.sum(); q /= max(1, q.sum()); m = (p + q) / 2
        kl = lambda x, y: float(np.sum(np.where(x > 0, x * np.log2(np.where(x > 0, x, 1) / np.where(y > 0, y, 1)), 0)))
        return float(np.sqrt((kl(p, m) + kl(q, m)) / 2))
    def summarize(name, G):
        pairs = [(G[i][0], R[i][0]) for i in G if i in R]; words = sum(R[i][1] for i in G if i in R)
        c = collections.Counter(t for g, _ in G.values() for ts in g.values() for t in ts)
        e = dict(model=name, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in score(pairs, a.slack).items()},
                 exact_gap_precision=round(score(pairs, 0)["gap_precision"], 4), exact_gap_recall=round(score(pairs, 0)["gap_recall"], 4),
                 tokens_per_100_words=round(100 * sum(c.values()) / max(1, words), 2), distinct_tokens=len(c), js_from_real=round(js(c), 4))
        res["models"][name] = e; rows.append(e); print(e, flush=True)
    for g, name in zip(a.gen, names):
        G = {r["id"]: gaps(cut(r["text"]), rx, tokset) for r in map(json.loads, open(g)) if cut(r["text"]) is not None}
        summarize(name, G)
    # floor: the real tokens of each turn shuffled into random gaps (same count, same mix, random places), averaged over seeds
    fl = []
    for seed in range(a.floor_seeds):
        rng = np.random.default_rng(seed); G = {}
        for i, (g, n) in enumerate(R.values()):
            toks = [t for ts in g.values() for t in ts]; d = collections.defaultdict(list)
            for t in toks:
                d[int(rng.integers(0, n + 1))].append(t)
            G[list(R)[i]] = (d, n)
        pairs = [(G[i][0], R[i][0]) for i in R]; fl.append(score(pairs, a.slack)); fl[-1].update({f"exact_gap_{k}": score(pairs, 0)[f"gap_{k}"] for k in ("precision", "recall")})
    e = dict(model="floor: real tokens in random gaps", **{k: round(float(np.mean([f[k] for f in fl])), 4) for k in fl[0]},
             tokens_per_100_words=round(100 * sum(real_counts.values()) / sum(n for _, n in R.values()), 2), distinct_tokens=len(real_counts), js_from_real=0.0)
    res["models"]["floor"] = e; rows.append(e); print(e)
    # second floor, count blind: the same real tokens spread over random gaps of random turns (the floor above knows which turns move and how often)
    fl = []; keys = list(R); gaps_per = [n + 1 for _, n in R.values()]; cum = np.cumsum(gaps_per)
    for seed in range(a.floor_seeds):
        rng = np.random.default_rng(100 + seed); G = {k: (collections.defaultdict(list), n) for k, (_, n) in R.items()}
        for t in [t for g, _ in R.values() for ts in g.values() for t in ts]:
            j = int(rng.integers(0, cum[-1])); ti = int(np.searchsorted(cum, j, side="right")); G[keys[ti]][0][j - (cum[ti - 1] if ti else 0)].append(t)
        pairs = [(G[i][0], R[i][0]) for i in R]; fl.append(score(pairs, a.slack)); fl[-1].update({f"exact_gap_{k}": score(pairs, 0)[f"gap_{k}"] for k in ("precision", "recall")})
    e = dict(model="floor, count blind: real tokens in random gaps of random turns", **{k: round(float(np.mean([f[k] for f in fl])), 4) for k in fl[0]},
             tokens_per_100_words=e["tokens_per_100_words"], distinct_tokens=len(real_counts), js_from_real=0.0)
    res["models"]["floor_count_blind"] = e; rows.append(e); print(e)
    with open(a.out / "tables" / "insertion.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / "run.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sty = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"
    if sty.exists():
        plt.style.use(sty)
    fig, ax = plt.subplots(figsize=(max(5.5, 1.1 * len(rows)), 3.4)); xs = np.arange(len(rows)); w = 0.2
    for k, (key, lab) in enumerate((("gap_precision", "gap precision"), ("gap_recall", "gap recall"), ("token_precision", "token precision"), ("token_recall", "token recall"))):
        ax.bar(xs + (k - 1.5) * w, [r[key] for r in rows], w, label=lab)
    ax.set_xticks(xs, [r["model"].replace("floor: ", "floor\n").replace(", ", ",\n") for r in rows], fontsize=6, rotation=30, ha="right"); ax.set_ylabel(f"within {a.slack} word gap"); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"insertion.{ext}")


if __name__ == "__main__":
    main()
