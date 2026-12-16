# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.4", "transformers>=5.0", "peft>=0.21"]
# ///
"""v0 LoRA on corpus_v1 (docs/plan.md §3; survey 2026-10-13 items 2 and 3).

Qwen3.5 (text part, AutoModelForCausalLM) + LoRA r16 on all linear layers + the ~20 new token rows
of <corpus>/tokens.json. Each new input row and output row is set to the mean of the base rows of its
plain name's sub-words (input rows scaled to the mean norm of the existing rows), then
  stage 1  --warmup-steps steps with only the new rows trainable (lr --lr-tokens);
  stage 2  LoRA + new rows, --epochs passes over train.jsonl (or --max-steps), lr --lr / --lr-tokens.
Loss on the final assistant message only (--behavior-weight w > 1 counts the new-token targets w times in the cross entropy;
--insert-only trains the separate motion model: at each position the softmax runs over the behavior tokens plus the next word piece (at a token
position, the word piece that follows the token run, so inserting a token competes with going on with the words), the assistant text glued by
train.glue; the model learns where tokens go in text it did not write and never learns the words; the eval loss stays the plain one, a monitor only). Conditioning dropout --cond-dropout blanks the dials in
the system prompt (keeps the sentence before "This person"); examples flagged text_only have every
<TOKEN> stripped from their assistant messages. Eval loss on --eval-n val examples every
--eval-every steps. Saves adapter + new rows + tokenizer to <out>/adapter, log.jsonl, run.json.

    uv run train/train.py --smoke --out <scratch>/smoke          # Qwen3.5-0.8B, 20 steps, this Mac
    uv run train/train.py --out ~/backbone/runs/v0                # GPU machine, Qwen3.5-9B, bf16
"""
import argparse, json, math, random, re, subprocess, sys, time
from pathlib import Path

import torch

TOKEN_RE = re.compile(r"<[A-Z_][A-Z_0-9]*> ?")  # family tokens and codebook entries like <C048>
PERSONA_SPLIT = " This person "


def load(path, min_words):
    return [e for e in map(json.loads, open(path)) if e["n_words"] >= min_words]


def glue(text):
    """Assistant text in the pieces the inserter sees at decode: no space before a token (the corpus writes "boss? <END_B>",
    which tokenizes to "?", " ", "<END_B>", a lone space piece that never occurs in token-free text, so a model trained
    on it learns that tokens follow lone spaces and never inserts into plain words), a leading space before a first word."""
    return re.sub(r" ?(<[A-Z_][A-Z_0-9]*>)", r"\1", " " + text.strip())


PARTNER_RE = re.compile(r"<PARTNER>(.*?)<SELF>", re.S)


def span_flags(text, ids, offsets):
    """1 for every id inside the partner span (after <PARTNER>, up to and including <SELF>): the span loss applies there."""
    m = PARTNER_RE.search(text)
    if not m:
        return [0] * len(ids)
    return [1 if (s < m.end(0) and e > m.start(1)) else 0 for s, e in offsets]


GIVEN = ("<PAUSE_", "<P_", "<T>")  # specials in the partner span that are input, not predicted: pauses, prosody, ticks


def listen_labels(text, ids, offsets):
    """Labels for the assistant text: the partner's words, their pause tokens and the <PARTNER> marker are given, not
    predicted (-100); the speaker's own behavior tokens inside the partner span, the <SELF> marker and the own turn are predicted."""
    m = PARTNER_RE.search(text)
    if not m:
        return list(ids)
    lo, hi = m.start(), m.end(1)
    keep = [(x.start() + m.start(1), x.start() + m.start(1) + len(x.group().rstrip())) for x in TOKEN_RE.finditer(m.group(1)) if not x.group().startswith(GIVEN)]
    lab = []
    for i, (s, e) in zip(ids, offsets):
        inside = s < hi and e > lo
        own = any(s < ke and e > ks for ks, ke in keep)
        lab.append(-100 if inside and not own else i)
    return lab


def encode(tok, ex, rng, cond_dropout, max_len, glue_tokens=False, mask_partner=True):
    msgs = [dict(m) for m in ex["messages"]]
    if rng.random() < cond_dropout:
        msgs[0]["content"] = msgs[0]["content"].split(PERSONA_SPLIT)[0]
    if ex.get("text_only"):
        for m in msgs:
            if m["role"] == "assistant":
                m["content"] = TOKEN_RE.sub("", m["content"]).strip()
    prefix = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p = tok(prefix, add_special_tokens=False).input_ids
    text = (glue(msgs[-1]["content"]) if glue_tokens else msgs[-1]["content"]) + tok.eos_token + "\n"
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    t = enc.input_ids
    if len(p) + len(t) > max_len:
        return None
    return p + t, [-100] * len(p) + (listen_labels(text, t, enc.offset_mapping) if mask_partner else list(t)), [0] * len(p) + span_flags(text, t, enc.offset_mapping)


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def collate(enc, pad, device, with_span=False):
    n = max(len(x[0]) for x in enc)
    ids = torch.full((len(enc), n), pad); lab = torch.full((len(enc), n), -100); att = torch.zeros((len(enc), n), dtype=torch.long); sp = torch.zeros((len(enc), n), dtype=torch.bool)
    for i, e in enumerate(enc):
        x, y = e[0], e[1]
        ids[i, :len(x)] = torch.tensor(x); lab[i, :len(y)] = torch.tensor(y); att[i, :len(x)] = 1
        if with_span and len(e) > 2 and e[2] is not None:
            sp[i, :len(e[2])] = torch.tensor(e[2], dtype=torch.bool)
    if with_span:
        return ids.to(device), lab.to(device), att.to(device), sp.to(device)
    return ids.to(device), lab.to(device), att.to(device)


def span_loss(logits, tgt, prev, sp, cls_of, spec_ids, space_id):
    """The listener's objective inside the partner span. After a word or a special the classes are every word piece
    together (log-sum-exp over the non-special vocabulary), the lone space (a given pause or <SELF> follows) and each
    own token; after a space only the specials. Returns the summed cross entropy and the count."""
    m = (tgt != -100) & sp
    if not m.any():
        return logits.new_zeros(()), 0
    lg = logits[m]; t = tgt[m]; pv = prev[m]; tc = cls_of[t]
    ok = ~((pv == space_id) & (tc == 0))  # a word piece right after a lone space (odd spacing in the transcript) has no class after a space: skipped
    if not ok.any():
        return logits.new_zeros(()), 0
    lg, pv, tc = lg[ok], pv[ok], tc[ok]
    words = lg.clone(); words[:, spec_ids] = -1e4; lw = torch.logsumexp(words, -1)  # finite masks, so a stray target never makes the loss infinite
    cls = torch.cat([lw[:, None], lg[:, spec_ids]], 1)
    cls[pv == space_id, 0] = -1e4
    loss = torch.nn.functional.cross_entropy(cls, tc, reduction="sum")
    return loss, int(ok.sum())


@torch.no_grad()
def evaluate(model, tok, val, batch, device):
    model.eval(); tot, n = 0.0, 0
    for b in batches(val, batch):
        ids, lab, att = collate(b, tok.pad_token_id, device)
        k = int((lab != -100).sum())
        tot += float(model(input_ids=ids, attention_mask=att, labels=lab).loss) * k; n += k
    model.train()
    return tot / max(1, n)


def init_new_rows(model, tok, tokens, old_rows):
    """Input and output row of each new token = mean of its plain name's sub-word rows."""
    emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    tied = head.data_ptr() == emb.data_ptr()
    mean_norm = emb[:old_rows].norm(dim=1).mean()
    with torch.no_grad():
        for t, name in tokens.items():
            ids = tok(name, add_special_tokens=False).input_ids
            i = tok.convert_tokens_to_ids(t)
            row = emb[ids].float().mean(0)
            emb[i] = (row * mean_norm / row.norm()).to(emb.dtype)
            if not tied:
                head[i] = head[ids].float().mean(0).to(head.dtype)
    return tied


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--corpus", type=Path, default=Path("~/Documents/research/backbone_data/corpus_v1").expanduser())
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="Qwen3.5-0.8B, 20 steps, tiny eval, on this Mac")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4, help="LoRA")
    ap.add_argument("--lr-tokens", type=float, default=1e-3, help="new token rows")
    ap.add_argument("--warmup-steps", type=int, default=200, help="stage 1: new rows only")
    ap.add_argument("--max-steps", type=int, default=0, help="0 = --epochs full passes")
    ap.add_argument("--epochs", type=int, default=1, help="passes over train.jsonl (reshuffled each pass)")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--min-words", type=int, default=0, help="drop turns shorter than this")
    ap.add_argument("--cond-dropout", type=float, default=0.15)
    ap.add_argument("--behavior-weight", type=float, default=1.0, help="loss weight on the new-token positions (1 = plain cross entropy)")
    ap.add_argument("--insert-only", action="store_true", help="the separate motion model: at every assistant position the choice is only between the given next word piece and the behavior tokens, so the words are never learned, only where the tokens go")
    ap.add_argument("--span-loss", action="store_true", help="corpus v7/v8: inside the partner span train the act-or-not choice directly (all word pieces as one class against the space and each own token; after a space the specials only), plain cross entropy on the own turn")
    ap.add_argument("--mask-partner-words", action="store_true", help="corpus v7: leave the partner's words, pauses and the markers out of the loss (cb_v7); default the whole dyadic stream is predicted, so the model also learns whether a token comes next (the lone space before it) against the partner's next word")
    ap.add_argument("--insert-mix", type=float, default=0.0, help="with --insert-only: add this weight times the plain cross entropy over all assistant positions, so the inserter also learns the words (round 2 of the 2026-10-19 loop)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        if a.model == "Qwen/Qwen3.5-9B":
            a.model = "Qwen/Qwen3.5-0.8B"
        a.warmup_steps, a.max_steps, a.eval_every, a.eval_n, a.batch, a.grad_accum, a.max_len = 5, 20, 10, 8, 2, 1, 256
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); rng = random.Random(a.seed)
    t0 = time.time()
    log = open(a.out / "log.jsonl", "w")
    say = lambda **kw: (log.write(json.dumps(kw) + "\n"), log.flush(), print(json.dumps(kw), flush=True))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tokens = json.load(open(a.corpus / "tokens.json"))
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.add_special_tokens({"additional_special_tokens": list(tokens)})
    dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(a.device)
    old_rows = model.get_input_embeddings().weight.shape[0]
    if len(tok) > old_rows:
        model.resize_token_embeddings(len(tok))
    tied = init_new_rows(model, tok, tokens, min(old_rows, tok.convert_tokens_to_ids(next(iter(tokens)))))
    new_ids = tok.convert_tokens_to_ids(list(tokens))
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules="all-linear",
                                             trainable_token_indices={"embed_tokens": new_ids, "lm_head": new_ids}))
    if not a.no_grad_ckpt:
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and "trainable_tokens" not in n]
    tok_p = [p for n, p in model.named_parameters() if p.requires_grad and "trainable_tokens" in n]
    say(event="model", model=a.model, device=a.device, tied_embeddings=tied, new_tokens=len(new_ids),
        lora_params=sum(p.numel() for p in lora_p), token_params=sum(p.numel() for p in tok_p),
        total_params=sum(p.numel() for p in model.parameters()))

    train = load(a.corpus / "train.jsonl", a.min_words); rng.shuffle(train)
    val = load(a.corpus / "val.jsonl", a.min_words); rng.shuffle(val)
    val_enc = [e for e in (encode(tok, x, random.Random(1), 0.0, a.max_len, a.insert_only, a.mask_partner_words) for x in val[:a.eval_n]) if e]
    enc = [e for e in (encode(tok, x, rng, a.cond_dropout, a.max_len, a.insert_only, a.mask_partner_words) for x in train) if e]
    say(event="data", train=len(train), train_encoded=len(enc), dropped_too_long=len(train) - len(enc), val_eval=len(val_enc),
        mean_tokens=round(sum(len(e[0]) for e in enc) / len(enc), 1))
    steps_total = a.max_steps or a.epochs * math.ceil(len(enc) / (a.batch * a.grad_accum))
    opt = torch.optim.AdamW([{"params": lora_p, "lr": a.lr}, {"params": tok_p, "lr": a.lr_tokens}], weight_decay=0.0)

    new_ids_t = torch.tensor(new_ids, device=a.device)
    space_id = tok(" <SELF>", add_special_tokens=False).input_ids[0] if "<SELF>" in tok.get_vocab() else -1
    spec_ids = sorted(set(new_ids) | {space_id}) if space_id >= 0 else sorted(new_ids)
    spec_ids_t = torch.tensor(spec_ids, device=a.device)
    cls_of = torch.zeros(len(tok), dtype=torch.long, device=a.device); cls_of[spec_ids_t] = torch.arange(1, len(spec_ids) + 1, device=a.device)
    model.train(); step, micro, run_loss = 0, 0, []
    for p in lora_p:
        p.requires_grad_(False)  # stage 1
    say(event="eval", step=0, eval_loss=round(evaluate(model, tok, val_enc, a.batch, a.device), 4))
    for b in batches([x for ep in range(a.epochs) for x in (enc if ep == 0 else random.Random(a.seed + ep).sample(enc, len(enc)))], a.batch):
        if step >= steps_total:
            break
        ids, lab, att, sp = collate(b, tok.pad_token_id, a.device, with_span=True)
        if a.span_loss:
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float(); tgt = lab[:, 1:]; spn = sp[:, 1:]; prev = ids[:, :-1]
            plain = (tgt != -100) & ~spn
            l_plain = torch.nn.functional.cross_entropy(logits[plain], tgt[plain], reduction="sum") if plain.any() else logits.new_zeros(())
            l_span, n_span = span_loss(logits, tgt, prev, spn, cls_of, spec_ids_t, space_id)
            loss = (l_plain + l_span) / max(1, int(plain.sum()) + n_span)
        elif a.insert_only:  # softmax restricted to {next word piece} + behavior tokens, the decode-time choice of the inserter
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float(); tgt = lab[:, 1:]
            valid = tgt != -100; t = tgt.clamp(min=0); L = t.shape[1]
            is_word = valid & ~torch.isin(t, new_ids_t)  # word pieces and EOS
            pos = torch.arange(L, device=t.device).expand_as(t)
            nxt = torch.flip(torch.cummin(torch.flip(torch.where(is_word, pos, L - 1), [1]), 1).values, [1])  # index of the next word piece at or after each position
            comp = t.gather(1, nxt)  # the word piece a token would have to beat (at a word position it is the target itself)
            lt = logits.gather(-1, t[..., None])[..., 0]; lc = logits.gather(-1, comp[..., None])[..., 0]
            denom = torch.logsumexp(torch.cat([logits[..., new_ids_t], lc[..., None]], -1), -1)
            loss = ((denom - lt) * valid).sum() / valid.sum().clamp(min=1)
            if a.insert_mix > 0:
                loss = loss + a.insert_mix * torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)
        elif a.behavior_weight == 1.0:
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        else:  # weighted cross entropy, behavior-token targets count --behavior-weight times
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float(); tgt = lab[:, 1:]
            ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100, reduction="none")
            w = torch.where(torch.isin(tgt.reshape(-1), new_ids_t), a.behavior_weight, 1.0) * (tgt.reshape(-1) != -100)
            loss = (ce * w).sum() / w.sum().clamp(min=1)
        if not torch.isfinite(loss):
            skipped = globals().get("_skipped", 0) + 1; globals()["_skipped"] = skipped; say(event="skipped_batch", step=step, n=skipped); continue
        (loss / a.grad_accum).backward(); run_loss.append(float(loss.detach())); micro += 1
        if micro % a.grad_accum:
            continue
        torch.nn.utils.clip_grad_norm_([p for p in lora_p + tok_p if p.grad is not None], 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); step += 1
        if step == a.warmup_steps:
            for p in lora_p:
                p.requires_grad_(True)
            say(event="stage2", step=step)
        if step % 10 == 0 or step <= a.warmup_steps or a.smoke:
            say(event="train", step=step, stage=1 if step <= a.warmup_steps else 2, loss=round(sum(run_loss) / len(run_loss), 4),
                elapsed_s=round(time.time() - t0, 1)); run_loss = []
        if step % a.eval_every == 0 or step == steps_total:
            say(event="eval", step=step, eval_loss=round(evaluate(model, tok, val_enc, a.batch, a.device), 4))
            model.save_pretrained(a.out / "adapter"); tok.save_pretrained(a.out / "adapter")
    model.save_pretrained(a.out / "adapter"); tok.save_pretrained(a.out / "adapter")
    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "args": {k: str(v) for k, v in vars(a).items()},
                                                 "commit": git("rev-parse", "HEAD"), "steps": step, "seconds": round(time.time() - t0, 1)}, indent=1))
    say(event="done", steps=step, seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
