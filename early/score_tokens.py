# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.4", "transformers>=5.0", "peft>=0.21", "matplotlib", "numpy"]
# ///
"""Score a trained adapter the way a language model is scored, on behavior tokens only
(plan 2026-10-16-codebook step 6; works on corpus_v1's 20 tokens and on a codebook corpus alike).

Teacher forcing over the held-out turns (the real words and tokens are fed in, nothing is
generated). At every position whose true next token is one of the corpus's special tokens
(<corpus>/tokens.json) we take the model's distribution for that position and record
  ce_full    cross entropy over the whole vocabulary (did a token belong here, and which)
  ce_entry   cross entropy with the softmax restricted to the special tokens (which token)
  top1/top5  rank of the true token among the special tokens
and the same restricted to --choice-set (default the five family tokens): the "which movement"
choice, which becomes "which codebook entry" on a codebook corpus. Perplexity = exp(ce).
On the dyadic corpus v7 (<PARTNER> partner words <SELF> own turn) the partner's words, their pause tokens and the markers
are given, so the positions are the speaker's own tokens only, and every method is also reported on the listening
positions (inside the partner span) and the speaking positions (after <SELF>) separately.
Baselines on the same positions from train.jsonl: unigram (token frequency) and bigram
(token given the previous special token in the turn, <s> at the start), add-0.5 smoothing.
--no-persona scores the same turns with the dials sentence cut from the system prompt.
Outputs under --out: results.json, run.json, tables/per_token.csv, tables/positions.csv (one row per choice position: turn, gold, top-1 among the choice set, both probabilities) with positions_probs.npy (the probability over the choice set per row, choice order), figures/perplexity.png/pdf.

    uv run analyses/score_tokens.py --adapter ~/backbone/runs/v0b/adapter --out <dir>      # GPU machine
    uv run analyses/score_tokens.py --smoke --adapter <smoke adapter> --out <scratch>       # 0.8B, 40 turns
"""
import argparse, collections, csv, json, math, random, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402
from train.train import PERSONA_SPLIT, batches, collate, encode  # noqa: E402

FAMILY = ["<ILLUSTRATOR>", "<SELF_CONTACT>", "<HANDS_TOGETHER>", "<POSTURE>", "<HEAD>"]
TOKEN_RE = __import__("re").compile(r"<[A-Z_][A-Z_0-9]*>")  # family tokens and codebook entries like <C048>
PARTNER_RE = __import__("re").compile(r"<PARTNER>(.*?)<SELF>", __import__("re").S)
MARKERS = {"<PARTNER>", "<SELF>", "<T>"}


def own_tokens(text):
    """[(token, listening)]: the speaker's own special tokens in order. Inside a corpus v7 partner span the partner's
    pause tokens and the markers are given, not predicted, so they are left out; the rest is the own turn."""
    m = PARTNER_RE.search(text)
    if not m:
        return [(t, False) for t in TOKEN_RE.findall(text)]
    return [(t, True) for t in TOKEN_RE.findall(m.group(1)) if not t.startswith(("<PAUSE_", "<P_", "<T>"))] + [(t, False) for t in TOKEN_RE.findall(text[m.end():])]


def token_runs(examples):
    """Per assistant message: the list of the speaker's own special tokens in order."""
    for ex in examples:
        for m in ex["messages"]:
            if m["role"] == "assistant":
                yield [t for t, _ in own_tokens(m["content"])]


def ngram_tables(train, vocab, alpha=0.5):
    uni, bi = collections.Counter(), collections.defaultdict(collections.Counter)
    for run in token_runs(train):
        prev = "<s>"
        for t in run:
            if t in vocab:
                uni[t] += 1; bi[prev][t] += 1; prev = t
    def unigram(_prev, t, subset):
        return (uni[t] + alpha) / (sum(uni[s] for s in subset) + alpha * len(subset))
    def bigram(prev, t, subset):
        c = bi.get(prev, collections.Counter())
        return (c[t] + alpha) / (sum(c[s] for s in subset) + alpha * len(subset))
    return unigram, bigram, uni


class Tally:
    def __init__(self):
        self.ce_full, self.ce, self.hit1, self.hit5, self.n = 0.0, 0.0, 0, 0, 0
    def add(self, ce_full, ce, rank):
        self.ce_full += ce_full; self.ce += ce; self.hit1 += rank == 0; self.hit5 += rank < 5; self.n += 1
    def out(self):
        n = max(1, self.n)
        return dict(n=self.n, ce_full=round(self.ce_full / n, 4), ce_entry=round(self.ce / n, 4),
                    ppl_entry=round(math.exp(self.ce / n), 3), top1=round(self.hit1 / n, 4), top5=round(self.hit5 / n, 4))


def rank_of(probs, true_idx):
    return int((probs > probs[true_idx]).sum())


@torch.no_grad()
def score_model(model, tok, enc, ids_all, ids_choice, batch, device, self_id=None, dump=None, names=None):
    """enc: [(ids, labels, pos->prev token)]. Returns tallies for the full set, the choice set, and the listening
    (before <SELF>) and speaking positions of the full set and of the choice set."""
    all_t, choice_t, listen_t, speak_t, lc_t, sc_t = Tally(), Tally(), Tally(), Tally(), Tally(), Tally()
    all_idx = {i: k for k, i in enumerate(ids_all)}; choice_idx = {i: k for k, i in enumerate(ids_choice)}
    all_ids = torch.tensor(ids_all, device=device); choice_ids = torch.tensor(ids_choice, device=device)
    for b in batches(enc, batch):
        ids, lab, att = collate([(x, y) for x, y, _ in b], tok.pad_token_id, device)
        lab = lab[:, 1:]
        rows, cols = torch.nonzero(torch.isin(lab, all_ids), as_tuple=True)  # positions whose next token is special
        if len(rows) == 0:
            continue
        first_self = torch.full((lab.shape[0],), -1, device=device)  # no <SELF> in the turn: every position is speaking
        if self_id is not None:
            has = (lab == self_id).any(1); first_self[has] = (lab == self_id).int().argmax(1)[has]
        logits = model(input_ids=ids, attention_mask=att).logits[rows, cols].float()  # (n_pos, vocab) only
        lp = torch.log_softmax(logits, -1)
        for k in range(len(rows)):
            t = int(lab[rows[k], cols[k]]); ce_full = -float(lp[k, t])
            sub = torch.log_softmax(logits[k, all_ids], -1)
            all_t.add(ce_full, -float(sub[all_idx[t]]), rank_of(sub, all_idx[t]))
            (listen_t if cols[k] < first_self[rows[k]] else speak_t).add(ce_full, -float(sub[all_idx[t]]), rank_of(sub, all_idx[t]))
            if t in choice_idx:
                sub = torch.log_softmax(logits[k, choice_ids], -1)
                choice_t.add(ce_full, -float(sub[choice_idx[t]]), rank_of(sub, choice_idx[t]))
                if dump is not None:  # one row per choice position: the turn, the gold token, the top-1 among the choice set and both probabilities
                    j = int(sub.argmax())
                    dump.append((b[int(rows[k])][2], int(cols[k]), int(cols[k] < first_self[rows[k]]), names[choice_idx[t]], names[j], round(math.exp(float(sub[choice_idx[t]])), 4), round(math.exp(float(sub[j])), 4), sub.exp().cpu().numpy()))
                (lc_t if cols[k] < first_self[rows[k]] else sc_t).add(ce_full, -float(sub[choice_idx[t]]), rank_of(sub, choice_idx[t]))
    return dict(all=all_t.out(), choice=choice_t.out(), listening=listen_t.out(), speaking=speak_t.out(), listening_choice=lc_t.out(), speaking_choice=sc_t.out())


def score_ngram(fn, positions, subset, choice):
    all_t, choice_t, listen_t, speak_t, lc_t, sc_t = Tally(), Tally(), Tally(), Tally(), Tally(), Tally()
    for prev, t, listening in positions:
        p = {s: fn(prev, s, subset) for s in subset}
        ce = -math.log(p[t]); ranks = sorted(p.values(), reverse=True)
        all_t.add(float("nan"), ce, ranks.index(p[t])); (listen_t if listening else speak_t).add(float("nan"), ce, ranks.index(p[t]))
        if t in choice:
            q = {s: fn(prev, s, choice) for s in choice}; ranks = sorted(q.values(), reverse=True)
            choice_t.add(float("nan"), -math.log(q[t]), ranks.index(q[t])); (lc_t if listening else sc_t).add(float("nan"), -math.log(q[t]), ranks.index(q[t]))
    return dict(all=all_t.out(), choice=choice_t.out(), listening=listen_t.out(), speaking=speak_t.out(), listening_choice=lc_t.out(), speaking_choice=sc_t.out())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=None, help="base model; default the adapter's base_model_name_or_path (loading a 0.8B adapter onto the 9B fails with a KeyError on lm_head)")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, default=D / "corpus_v1")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--min-words", type=int, default=0)
    ap.add_argument("--n-per-person", type=int, default=0, help="0 = every turn")
    ap.add_argument("--choice-set", nargs="+", default=FAMILY, help="tokens of the 'which movement' choice")
    ap.add_argument("--no-persona", action="store_true", help="also score with the dials sentence removed")
    ap.add_argument("--baselines-only", action="store_true", help="skip the model, recompute the unigram and bigram rows and merge them into an existing results.json under --out")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="Qwen3.5-0.8B, 40 turns")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    if a.model is None and a.adapter is not None:
        a.model = json.load(open(Path(a.adapter) / "adapter_config.json")).get("base_model_name_or_path", "Qwen/Qwen3.5-9B")
    if a.smoke and a.model == "Qwen/Qwen3.5-9B":
        a.model = "Qwen/Qwen3.5-0.8B"
    (a.out / "tables").mkdir(parents=True, exist_ok=True); (a.out / "figures").mkdir(exist_ok=True)
    t0 = time.time(); rng = random.Random(a.seed)

    tokens = json.load(open(a.corpus / "tokens.json")); vocab = set(tokens) - MARKERS
    choice = [t for t in a.choice_set if t in vocab] or sorted(t for t in vocab if t.startswith(("<C", "<H")))  # codebook corpus: every cluster token of both streams
    test = [e for e in map(json.loads, open(a.corpus / f"{a.split}.jsonl")) if e["n_words"] >= a.min_words and (e["n_behavior_tokens"] > 0 or e.get("n_listen_tokens", 0) > 0)]  # a turn counts with a token in its own speech or in its listening span
    if a.n_per_person:
        by = collections.defaultdict(list)
        for e in test:
            by[e["participant"]].append(e)
        test = [e for es in by.values() for e in rng.sample(es, min(a.n_per_person, len(es)))]
    if a.smoke:
        test = test[:40]
    train = list(map(json.loads, open(a.corpus / "train.jsonl")))
    unigram, bigram, counts = ngram_tables(train, vocab)
    print(f"{len(test)} {a.split} turns with tokens, {len({e['participant'] for e in test})} people; {len(vocab)} tokens, choice set {choice}", flush=True)

    if a.baselines_only:
        positions = []
        for e in test:
            prev = "<s>"
            for t, listening in own_tokens(e["messages"][-1]["content"]):
                if t in vocab:
                    positions.append((prev, t, listening)); prev = t
        results = json.load(open(a.out / "results.json"))
        subset = sorted(vocab)
        for name, fn in (("unigram", unigram), ("bigram", bigram)):
            results["methods"][name] = score_ngram(fn, positions, subset, choice)
        most = counts.most_common(1)[0][0] if counts else None
        results.update(n_positions_ngram=len(positions), n_choice_positions=sum(t in choice for _, t, _ in positions), most_common_token=most,
                       most_common_share_test=round(sum(t == most for _, t, _ in positions) / max(1, len(positions)), 4), baselines_recomputed=True)
        json.dump(results, open(a.out / "results.json", "w"), indent=1)
        print(json.dumps({k: results["methods"][k] for k in ("unigram", "bigram")}, indent=1)); return

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(a.adapter)
    rj = Path(a.adapter).parent / "run.json"  # an inserter (train.py --insert-only) was trained on glued text, score it the same way
    glue_tokens = rj.exists() and json.load(open(rj)).get("args", {}).get("insert_only") == "True"
    dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(a.device)
    model.resize_token_embeddings(len(tok))
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    ids_all = tok.convert_tokens_to_ids(list(vocab)); ids_choice = tok.convert_tokens_to_ids(choice)
    self_id = tok.convert_tokens_to_ids("<SELF>") if "<SELF>" in tok.get_vocab() else None

    kept = set()  # turns whose full prompt fits --max-len; the no-persona pass scores exactly these

    def encoded(strip_persona):
        out, positions = [], []
        for n, e in enumerate(test):
            if strip_persona and n not in kept:
                continue
            ex = e
            if strip_persona:
                ex = dict(e, messages=[dict(e["messages"][0], content=e["messages"][0]["content"].split(PERSONA_SPLIT)[0])] + e["messages"][1:])
            r = encode(tok, ex, random.Random(0), 0.0, a.max_len, glue_tokens)
            if r is None:
                continue
            if not strip_persona:
                kept.add(n)
            out.append((r[0], r[1], n))
            if not strip_persona:
                prev = "<s>"
                for t, listening in own_tokens(e["messages"][-1]["content"]):
                    if t in vocab:
                        positions.append((prev, t, listening)); prev = t
        return out, positions

    enc, positions = encoded(False)
    results = dict(n_turns=len(enc), n_people=len({e["participant"] for e in test}), n_positions=len(positions),
                   n_choice_positions=sum(t in choice for _, t, _ in positions), n_listening_positions=sum(l for _, _, l in positions),
                   tokens=len(vocab), choice_set=choice, dropped_over_max_len=len(test) - len(enc), methods={})
    dump = []
    results["methods"]["model"] = score_model(model, tok, enc, ids_all, ids_choice, a.batch, a.device, self_id, dump, choice)
    results["seconds_model"] = round(time.time() - t0, 1)
    with open(a.out / "tables" / "positions.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["turn", "participant", "pos", "listening", "gold", "pred", "p_gold", "p_pred"])
        for n, pos, listening, gold, pred, pg, pp, _ in dump:
            w.writerow([f"{test[n]['file_id']}:{test[n]['turn']}", test[n]["participant"], pos, listening, gold, pred, pg, pp])
    if dump:  # the full probability over the choice set per row of positions.csv, columns in choice order
        np.save(a.out / "tables" / "positions_probs.npy", np.stack([d[-1] for d in dump]).astype(np.float32))
    if a.no_persona:
        enc_np, _ = encoded(True)
        results["methods"]["no_persona"] = score_model(model, tok, enc_np, ids_all, ids_choice, a.batch, a.device, self_id)
    subset = sorted(vocab)
    for name, fn in (("unigram", unigram), ("bigram", bigram)):
        results["methods"][name] = score_ngram(fn, positions, subset, choice)
    most = counts.most_common(1)[0][0] if counts else None
    results["most_common_token"] = most
    results["most_common_share_test"] = round(sum(t == most for _, t, _ in positions) / max(1, len(positions)), 4)
    results["seconds"] = round(time.time() - t0, 1)

    with open(a.out / "tables" / "per_token.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["token", "name", "train_count", "test_count"])
        tc = collections.Counter(t for _, t, _ in positions)
        for t in subset:
            w.writerow([t, tokens[t], counts[t], tc[t]])
    with open(a.out / "tables" / "methods.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["method", "set", "n", "ce_full", "ce_entry", "ppl_entry", "top1", "top5"])
        for m, d in results["methods"].items():
            for s in ("all", "choice", "listening", "speaking", "listening_choice", "speaking_choice"):
                w.writerow([m, s] + [d[s][k] for k in ("n", "ce_full", "ce_entry", "ppl_entry", "top1", "top5")])
    json.dump(results, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, args={k: str(v) for k, v in vars(a).items()}, start=t0, end=time.time(),
                   commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()),
              open(a.out / "run.json", "w"), indent=1)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    ms = list(results["methods"]); x = np.arange(len(ms))
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(x - 0.2, [results["methods"][m]["all"]["ppl_entry"] for m in ms], 0.4, label=f"all {len(vocab)} tokens")
    ax.bar(x + 0.2, [results["methods"][m]["choice"]["ppl_entry"] for m in ms], 0.4, label=f"choice of {len(choice)}")
    ax.set_xticks(x, ms); ax.set_ylabel("perplexity on behavior tokens"); ax.legend(frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"perplexity.{ext}", bbox_inches="tight")
    print(json.dumps(results["methods"], indent=1))


if __name__ == "__main__":
    main()
