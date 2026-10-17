# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib", "torch>=2.4", "transformers>=5.0"]
# ///
"""Joint against separated: does putting behavior tokens in the language model's stream hurt the words, and does
taking them out hurt the behavior? Compares generate.py modes on the same held-out turns:
real (the person), v0 (joint: one fine-tuned model writes words and tokens), two-stage (separated: the base model
with the adapter off writes the words, then the adapter inserts tokens into that fixed text, seeing the past text,
the past tokens and the generated words), two-stage-9b (same with Qwen3.5-9B writing the words).

Per mode: words per turn, share of turns under 4 words, share ending mid-sentence (no closing punctuation),
distinct words per 1,000, behavior tokens per turn and per 100 words, body and head token shares, Jensen-Shannon
distance of the token distribution from the real one, and a text judge: --judge <model> rates every reply 1 to 5
("a natural, coherent reply to the partner's last turn, in this person's voice") blind to the mode, cached as
judge_<mode>.jsonl under --gen. Writes results.json, tables/designs.csv, figures/designs.png/pdf.

    uv run analyses/compare_designs.py --gen ~/backbone/runs/eval/gen_v6 --judge Qwen/Qwen3.5-9B --out ~/backbone/runs/eval/designs   # GPU machine
    uv run analyses/compare_designs.py --gen <dir> --out <dir>                                                                        # stats only
"""
import argparse, collections, csv, json, re, subprocess, sys, time
from pathlib import Path

import numpy as np

JUDGE = ("You rate replies in a face-to-face conversation. Partner's last turn:\n\"{partner}\"\n\nReply:\n\"{reply}\"\n\n"
         "Rate the reply from 1 to 5 for being a natural, coherent spoken reply to the partner, the kind a real person says in casual conversation "
         "(5 natural and on topic, 3 plausible but generic or slightly off, 1 nonsense, cut off or unrelated). A short reply can be a 5 if it fits. Answer with the digit only.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gen", type=Path, required=True); ap.add_argument("--corpus", type=Path, help="corpus dir with test.jsonl (default: --gen's corpus from run.json's argv)")
    ap.add_argument("--modes", nargs="+", default=["real", "v0", "two-stage", "two-stage-9b"])
    ap.add_argument("--judge", help="judge model name; without it the cached judge files are used when present")
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    tokens = json.load(open(a.gen / "tokens.json")); rx = re.compile("|".join(re.escape(t) for t in tokens))
    if a.corpus is None:
        argv = json.load(open(a.gen / "run.json")).get("argv", []); a.corpus = Path(argv[argv.index("--corpus") + 1]) if "--corpus" in argv else None
    test = {f"{e['file_id']}:{e['turn']}": e for e in map(json.loads, open(a.corpus / "test.jsonl"))}
    rows = {m: {r["id"]: r for r in map(json.loads, open(a.gen / f"{m}.jsonl"))} for m in a.modes if (a.gen / f"{m}.jsonl").exists()}
    ids = sorted(set.intersection(*[set(r) for r in rows.values()]))
    print(f"{len(ids)} turns in all of {list(rows)}", flush=True)
    plain = lambda t: rx.sub("", t).replace("feeling:", "").strip()
    plain_words = lambda t: re.sub(r"^The (participant|speaker) (was|is) [^\n]*\n", "", plain(t)).strip()

    def judge(mode):
        cache = a.gen / f"judge_{mode}.jsonl"
        have = {r["id"]: r for r in map(json.loads, open(cache))} if cache.exists() else {}
        todo = [i for i in ids if i not in have]
        if todo and a.judge:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            if not hasattr(judge, "m"):
                judge.tok = AutoTokenizer.from_pretrained(a.judge); judge.tok.padding_side = "left"
                judge.m = AutoModelForCausalLM.from_pretrained(a.judge, dtype=torch.bfloat16).to("cuda").eval()
            digits = [judge.tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 6)]
            with open(cache, "a") as fh:
                for s in range(0, len(todo), a.batch):
                    b = todo[s:s + a.batch]
                    prompts = [judge.tok.apply_chat_template([{"role": "user", "content": JUDGE.format(partner=test[i]["messages"][-2]["content"][:600] or "(silence)", reply=plain_words(rows[mode][i]["text"])[:600] or "(silence)")}],
                                                             tokenize=False, add_generation_prompt=True, enable_thinking=False) for i in b]
                    enc = judge.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                    with torch.no_grad():
                        lg = judge.m(**enc).logits[:, -1, digits].float().softmax(-1).cpu().numpy()
                    for i, p in zip(b, lg):
                        r = dict(id=i, mode=mode, score=float((p * np.arange(1, 6)).sum()), p=p.round(4).tolist()); have[i] = r; fh.write(json.dumps(r) + "\n")
        return {i: have[i]["score"] for i in ids if i in have}

    real_counts = collections.Counter(t for i in ids for t in rows["real"][i]["tokens"])
    def js(c):
        keys = sorted(set(real_counts) | set(c)); p = np.array([real_counts[k] for k in keys], float); q = np.array([c[k] for k in keys], float)
        p /= p.sum() or 1; q /= q.sum() or 1; m = (p + q) / 2
        kl = lambda x, y: float(np.sum(np.where(x > 0, x * np.log2(np.where(x > 0, x, 1) / np.where(y > 0, y, 1)), 0)))
        return round(float(np.sqrt((kl(p, m) + kl(q, m)) / 2)), 4)
    res = dict(turns=len(ids), modes={}); table = []
    for m in rows:
        R = [rows[m][i] for i in ids]
        texts = [plain_words(r["text"]) for r in R]; nw = np.array([len(t.split()) for t in texts])
        toks = [r["tokens"] for r in R]; c = collections.Counter(t for ts in toks for t in ts); nt = np.array([len(ts) for ts in toks])
        body = sum(v for k, v in c.items() if k.startswith("<C")); head = sum(v for k, v in c.items() if k.startswith("<H")); tot = sum(c.values()) or 1
        allw = " ".join(texts).lower().split()
        sc = judge(m)
        e = dict(mode=m, words_per_turn=round(float(nw.mean()), 2), share_under_4_words=round(float((nw < 4).mean()), 3),
                 share_mid_sentence=round(float(np.mean([not t.rstrip().endswith((".", "?", "!")) for t in texts])), 3),
                 distinct_words_per_1000=round(1000 * len(set(allw)) / max(1, len(allw)), 1),
                 tokens_per_turn=round(float(nt.mean()), 2), tokens_per_100_words=round(100 * float(nt.sum()) / max(1, float(nw.sum())), 2),
                 body_share=round(body / tot, 3), head_share=round(head / tot, 3), distinct_tokens=len(c), js_from_real=js(c),
                 judge_mean=round(float(np.mean(list(sc.values()))), 3) if sc else None, judge_n=len(sc))
        res["modes"][m] = e; table.append(e); print(e, flush=True)
    # paired judge deltas against real
    if all(res["modes"][m]["judge_n"] for m in rows):
        J = {m: judge(m) for m in rows}
        res["judge_paired_vs_real"] = {m: dict(mean_delta=round(float(np.mean([J[m][i] - J["real"][i] for i in ids])), 3),
                                               win=round(float(np.mean([J[m][i] > J["real"][i] for i in ids])), 3)) for m in rows if m != "real"}
    with open(a.out / "tables" / "designs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / "run.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sty = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"
    if sty.exists():
        plt.style.use(sty)
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.6)); ms = [e["mode"] for e in table]; xs = np.arange(len(ms))
    for ax, key, lab in zip(axes, ("words_per_turn", "tokens_per_100_words", "judge_mean"), ("words per turn", "behavior tokens per 100 words", "text judge, 1 to 5")):
        ax.bar(xs, [e[key] or 0 for e in table]); ax.set_xticks(xs, ms, rotation=20, fontsize=7); ax.set_ylabel(lab)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"designs.{ext}")


if __name__ == "__main__":
    main()
