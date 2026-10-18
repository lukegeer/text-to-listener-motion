# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch>=2.4", "transformers>=5.0", "peft>=0.21"]
# ///
"""How often would an inserter put a behavior token into given words? Teacher-forced calibration of the two-stage
insertion pass: for every assistant position the model's probability of "some behavior token here" against "the
next word piece" (the restricted choice the inserter decodes with), summed into expected tokens per 100 words,
on (a) the real test turns (the inserter's own training distribution, tokens stripped) and (b) a generated text
file (the 9B writer's words). Also the share of positions where any token wins outright. Writes results.json.

    uv run analyses/insert_rate.py --adapter runs/ins_v6/adapter --corpus corpus_v6 --gen runs/eval/gen_v6_ins2/two-stage-9b.jsonl --out <dir>
"""
import argparse, json, re, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train.train import TOKEN_RE  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B"); ap.add_argument("--adapter", type=Path, required=True); ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--gen", type=Path, nargs="*", default=[], help="generate.py jsonl files whose text (tokens stripped) is scored too")
    ap.add_argument("--n", type=int, default=243); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(a.adapter); tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda"); model.resize_token_embeddings(len(tok))
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    tokens = json.load(open(a.corpus / "tokens.json")); new_ids = torch.tensor(tok.convert_tokens_to_ids(list(tokens)), device="cuda")
    test = [json.loads(l) for l in open(a.corpus / "test.jsonl")]
    rng = np.random.default_rng(0); test = [test[i] for i in sorted(rng.choice(len(test), min(a.n, len(test)), replace=False))]
    sets = {"real_words": [(e["messages"][:-1], TOKEN_RE.sub("", e["messages"][-1]["content"]).strip()) for e in test]}
    byid = {f"{e['file_id']}:{e['turn']}": e for e in json.loads("[" + ",".join(open(a.corpus / "test.jsonl").read().split("\n")[:-1]) + "]")} if a.gen else {}
    for g in a.gen:
        rows = [json.loads(l) for l in open(g)]
        sets[g.stem] = [(byid[r["id"]]["messages"][:-1], TOKEN_RE.sub("", r["text"]).strip()) for r in rows if r["id"] in byid][:a.n]
    res = {}
    for name, items in sets.items():
        exp_tok, n_words, n_pos, wins = 0.0, 0, 0, 0
        for s in range(0, len(items), a.batch):
            b = items[s:s + a.batch]
            prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m, _ in b]
            full = [p + " " + t for p, (_, t) in zip(prompts, b)]
            enc = tok(full, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            plen = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
            with torch.no_grad():
                lg = model(**enc).logits.float()
            for i, (m, t) in enumerate(b):
                L = int(enc.attention_mask[i].sum())
                for pos in range(plen[i] - 1, L - 1):  # predicting position pos+1
                    nxt = int(enc.input_ids[i, pos + 1]); row = lg[i, pos]
                    lt = row[nxt]; ltok = torch.logsumexp(row[new_ids], 0)
                    p_tok = float(torch.sigmoid(ltok - lt)); exp_tok += p_tok; n_pos += 1; wins += p_tok > 0.5
                n_words += len(t.split())
        res[name] = dict(turns=len(items), words=n_words, positions=n_pos, expected_tokens_per_100_words=round(100 * exp_tok / max(1, n_words), 2),
                         share_positions_token_wins=round(wins / max(1, n_pos), 4), expected_tokens_per_turn=round(exp_tok / max(1, len(items)), 2))
        print(name, res[name], flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
