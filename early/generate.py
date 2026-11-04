# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch>=2.4", "transformers>=5.0", "peft>=0.21"]
# ///
"""Generate the held-out test turns under the v0 model and its baselines (docs/plan.md §3 baselines, §5.1, §5.2).

For every test participant (41), --n-per-person turns sampled with seed 0 (turns whose partner turn has
3+ words first, the rest only to fill), the reply is generated under each --mode:
  v0          base model + adapter (train.py), the corpus's own system prompt with the person's dials.
  no-persona  same adapter, the dials sentence removed from the system prompt (what conditioning
              dropout trained); the floor of persona_match.py.
  prompted    base model without the adapter, base tokenizer (the 20 tokens are plain text to it):
              dials sentence + the token list with plain descriptions + an instruction to interleave
              them + two few-shot examples from the train split.
  two-stage   the prompted base model writes plain text (same persona prompt, told to use words only),
              then the adapter model inserts tokens into that fixed text: a constrained second pass
              whose logits are masked at every step to the next piece of the fixed text or one of the
              20 tokens (EOS once the text is spent).
  insert-real the motion model alone: the person's real words with the tokens stripped, the adapter places its own
              tokens through the turn (scored against the real stream by score_insertion.py).
  listen-real the listener alone (corpus v7): <PARTNER> is prefilled, the partner's real words and pause tokens are forced
              up to <SELF> in the training grammar (ListenText: a lone space announces an own token), the adapter places
              its own body and head tokens among them; nothing after <SELF> is generated (score_insertion.py --span
              listen). Turns without a partner span get a one-word dummy and are dropped there.
  real        the corpus's own assistant turns for the same sampled ids (no model; the ceiling).
--dial-sweep <dial> instead generates the same turns under the first --mode with that dial at its
5th / 25th / 50th / 75th / 95th percentile over participants (dials_per_participant.csv), the other
dials at their median, system prompt from build_corpus.persona (calibration, plan §5.2).
--token-bias <float> adds that constant to the logits of the five family tokens (<ILLUSTRATOR> <SELF_CONTACT>
<HANDS_TOGETHER> <POSTURE> <HEAD>) at every step of the adapter modes v0 and no-persona (plan.md "Control",
the logit-bias backstop); on a codebook corpus (no family tokens) it biases every behavior token but the latency ones,
and it also applies in the insertion pass of two-stage and insert-real (the inserter's rate calibration); --split val generates the val people instead of the test people (for choosing it).
Sampling: temperature 0.7, top-p 0.9, max 120 new tokens, batched with left padding. Thinking off.
Outputs under --out: <mode>.jsonl (participant, example id, mode, dial_setting, text, tokens, n_words),
<mode>_sweep_<dial>.jsonl, run.json (model, adapter, commit, timings per mode).

    uv run analyses/generate.py --adapter ~/backbone/runs/v0/adapter --out <dir>                  # GPU machine
    uv run analyses/generate.py --smoke --adapter <scratch>/smoke/adapter --out <scratch>/gen       # this Mac
"""
import argparse, collections, csv, json, random, re, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyses.build_corpus import PERSONA_HEAD, persona  # noqa: E402
from lib.seamless import D  # noqa: E402

PERSONA_SPLIT = " This person "
DIALS = ["gesture_rate", "adaptor_share", "amplitude", "pre_answer_latency_s", "intra_turn_pauses_per_100w"]
LEVELS = [5, 25, 50, 75, 95]
GIVEN_PREFIX = ("<PAUSE_", "<SELF>", "<T>", "<P_")  # specials in the partner span that are given, never generated
MODES = ["v0", "no-persona", "prompted", "two-stage", "insert-real", "listen-real", "listen-scan", "real"]
PARTNER_RE = re.compile(r"<PARTNER>(.*?)<SELF>", re.S)
FAMILY = ["<ILLUSTRATOR>", "<SELF_CONTACT>", "<HANDS_TOGETHER>", "<POSTURE>", "<HEAD>"]
CHAT_SPECIAL = re.compile(r"<\|[^|]*\|>")


def token_re(tokens):
    return re.compile("|".join(re.escape(t) for t in tokens))


def sample_turns(test, n_per_person, rng):
    by_p = collections.defaultdict(list)
    for e in test:
        by_p[e["participant"]].append(e)
    out = []
    for p in sorted(by_p):
        ex = by_p[p]
        good = [e for e in ex if len(e["messages"][-2]["content"].split()) >= 3]
        rest = [e for e in ex if e not in good]
        rng.shuffle(good); rng.shuffle(rest)
        out += (good + rest)[:n_per_person]
    return out


def prompted_system(dials_sentence, tokens, shots):
    lines = [dials_sentence, "",
             "Write the reply as this person would say it, with these markers interleaved with the words, in the"
             " same style as the examples. The markers:"]
    lines += [f"  {t}: {name}" for t, name in tokens.items()]
    lines += ["Put <LAT_SHORT> or <LAT_LONG> first, pause markers between words, a movement marker before the word"
              " it starts on with its side / size / target markers right after it, and <END_B> after the word it ends"
              " on. Reply with the marked-up words only, nothing else.", "", "Examples:"]
    for s in shots:
        lines += [f"Partner said: {s['messages'][-2]['content']}", f"Reply: {s['messages'][-1]['content']}", ""]
    return "\n".join(lines)


class FixedText:
    """Logits mask for the two-stage insertion pass: next fixed-text piece or any behavior token; EOS when spent.
    At most max_run tokens between two words, never the same token twice in a run, latency tokens only at the start."""

    def __init__(self, texts, token_ids, eos, prompt_len, max_run=2, lat_ids=()):
        self.texts, self.token_ids, self.eos, self.prompt_len, self.max_run = texts, torch.tensor(token_ids), eos, prompt_len, max_run
        self.tok_set = set(token_ids); self.lat_ids = set(lat_ids)

    def allowed(self, gen, run):
        """Behavior tokens still allowed at this step: none already in the current run, latency tokens only first."""
        used = set(gen[len(gen) - run:]) if run else set()
        return [t for t in self.token_ids.tolist() if t not in used and (not gen or t not in self.lat_ids)]

    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        for i in range(scores.shape[0]):
            gen = input_ids[i, self.prompt_len:].tolist()
            k = sum(g not in self.tok_set for g in gen)
            run = 0
            while run < len(gen) and gen[-1 - run] in self.tok_set:
                run += 1
            if gen and gen[-1] == self.eos:
                mask[i, self.eos] = 0
            elif k < len(self.texts[i]):
                mask[i, self.texts[i][k]] = 0
                if run < self.max_run:
                    mask[i, self.allowed(gen, run)] = 0
            else:
                mask[i, self.eos] = 0
                if run < self.max_run:
                    mask[i, self.allowed(gen, run)] = 0
        return scores + mask


class ListenText:
    """Logits mask for the listener pass on corpus v7, in the grammar the model was trained on: the partner's pieces
    (texts, without the lone-space pieces) are forced in order; a token is announced by the lone space piece, so after a
    word the choice is the next word piece or a space, after a space only an own token or the next given special
    (pause, <SELF>) is allowed; EOS once <SELF> is spent. At most max_run own tokens per gap, never the same one twice.
    The act-or-not choice after a word compares the space against every word piece together (log-sum-exp over the
    non-special vocabulary), not against the one word the partner really said next, whose probability is always small;
    the space's probability is scaled by act_share, the training share of spaces in partner spans that precede an own
    token rather than a given pause, since no pause is coming where the forced next piece is a word. At a space forced by a
    given special (pause, <SELF>) the choice is all own tokens together (scaled the same way) against all given specials
    together, so the one knob act_share governs every insertion path and is chosen on the validation people."""

    def __init__(self, texts, token_ids, given_ids, space, eos, prompt_len, max_run=2, act_share=1.0, attached=False, boundary_ids=None, act_threshold=None, min_gap=0):
        self.act_threshold = act_threshold; self.min_gap = min_gap  # attached: at least this many partner pieces between one act and the next  # attached: act exactly where the model's act probability (sum over own tokens, full distribution) reaches this level
        self.texts, self.token_ids, self.given, self.space, self.eos, self.prompt_len, self.max_run = texts, list(token_ids), set(given_ids), space, eos, prompt_len, max_run
        self.attached = attached  # corpus v8: own tokens attach to the piece before them, so they are chosen after a word or a special, never after a space
        self.boundary = set(boundary_ids or ()) | self.given | {space}  # attached: acting only where the next piece starts a word (or a given special comes), as in training
        self.tok_set = set(token_ids); self.log_act = float(np.log(act_share))
        self.special = torch.tensor(sorted(self.tok_set | self.given | {space, eos}))

    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        words = scores.clone(); words[:, self.special.to(scores.device)] = float("-inf"); log_words = torch.logsumexp(words, -1)
        log_given = torch.logsumexp(scores[:, sorted(self.given)], -1)
        rest = scores.clone(); rest[:, self.token_ids] = float("-inf"); log_rest = torch.logsumexp(rest, -1)  # everything but acting
        for i in range(scores.shape[0]):
            gen = input_ids[i, self.prompt_len:].tolist()
            k = sum(g not in self.tok_set and g != self.space for g in gen)  # forced pieces consumed
            j = len(gen) - 1; run = 0
            while j >= 0 and (gen[j] in self.tok_set or gen[j] == self.space):
                run += gen[j] in self.tok_set; j -= 1
            used = {g for g in gen[j + 1:] if g in self.tok_set}
            nxt = self.texts[i][k] if k < len(self.texts[i]) else None
            if gen and gen[-1] == self.eos:
                mask[i, self.eos] = 0
            elif self.attached:
                since = 0
                for g in reversed(gen):
                    if g in self.tok_set: break
                    since += g != self.space
                else:
                    since = self.min_gap
                allowed = [t for t in self.token_ids if t not in used] if run < self.max_run and nxt in self.boundary and (run > 0 or since >= self.min_gap) else []
                if gen and gen[-1] == self.space:
                    mask[i, nxt] = 0  # only the given special follows a space
                elif nxt is None:
                    mask[i, self.eos] = 0
                else:
                    # act or not against everything else the model could say here; the forced piece (the next word, or the
                    # space when a given special comes) stands for "not acting"
                    forced = self.space if nxt in self.given else nxt
                    if self.act_threshold is not None:
                        p_act = float(torch.softmax(scores[i], -1)[self.token_ids].sum()) if allowed else 0.0
                        if p_act >= self.act_threshold:
                            mask[i, allowed] = 0
                        else:
                            mask[i, forced] = 0
                    else:
                        mask[i, allowed] = self.log_act
                        mask[i, forced] = log_rest[i] - scores[i, forced]
            elif gen and gen[-1] == self.space:
                allowed = [t for t in self.token_ids if t not in used] if run < self.max_run else []
                if nxt in self.given:  # a token before the given special, or the special: all tokens against all specials
                    mask[i, allowed] = self.log_act
                    mask[i, nxt] = log_given[i] - scores[i, nxt]
                else:
                    mask[i, allowed] = 0
            elif nxt is None:
                mask[i, self.eos] = 0
            elif nxt in self.given:
                mask[i, self.space] = 0
            else:
                mask[i, nxt] = log_words[i] - scores[i, nxt]  # the word option carries the whole non-special mass
                if run < self.max_run:
                    mask[i, self.space] = self.log_act
        return scores + mask


class TokenBias:
    """Adds a constant to the logits of the given token ids at every step."""

    def __init__(self, ids, value):
        self.ids, self.value = torch.tensor(ids), value

    def __call__(self, input_ids, scores):
        scores[:, self.ids] += self.value
        return scores


@torch.no_grad()
def listen_scan(model, tok, msg_lists, a, fixed, token_ids, threshold):
    """The listener as a scan (attached corpus): one forward pass over the partner's real words, and at every piece that
    ends a word or is a special the model's probability of acting (sum over own tokens, full distribution) is read off.
    It acts wherever that probability reaches the threshold, with the most likely own token, each decision made on the
    partner's words alone (its own earlier acts are not fed back, so one act cannot trigger the next)."""
    tok.padding_side = "left"
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) + "<PARTNER>" for m in msg_lists]
    space = tok(" <SELF>", add_special_tokens=False).input_ids[0]
    boundary = {i for i in range(len(tok)) if tok.convert_ids_to_tokens(i).startswith("Ġ")} | {space}
    pieces = [tok(" " + f, add_special_tokens=False).input_ids for f in fixed]
    own = torch.tensor(token_ids, device=model.device)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]) + len(pieces[i])); out = [None] * len(prompts)
    for s in range(0, len(order), a.batch):
        idx = order[s:s + a.batch]
        ids = [tok(prompts[i], add_special_tokens=False).input_ids + pieces[i] for i in idx]
        L = max(len(x) for x in ids)
        inp = torch.full((len(ids), L), tok.pad_token_id, device=model.device); att = torch.zeros((len(ids), L), dtype=torch.long, device=model.device)
        for r, x in enumerate(ids):
            inp[r, L - len(x):] = torch.tensor(x, device=model.device); att[r, L - len(x):] = 1
        with torch.no_grad():
            logits = model(input_ids=inp, attention_mask=att).logits
        for r, i in enumerate(idx):
            lr = logits[r].float(); lse = torch.logsumexp(lr, -1); ol = lr[:, own]  # one row at a time, the full vocabulary in float is large
            p_act = torch.exp(torch.logsumexp(ol, -1) - lse); best = own[ol.argmax(-1)]; del lr
            pc = pieces[i]; n = len(pc); seq = []
            for j, piece in enumerate(pc):
                seq.append(piece)
                if j + 1 < n and piece != space and pc[j + 1] in boundary:
                    t = L - n + j
                    if float(p_act[t]) >= threshold:
                        seq.append(int(best[t]))
            out[i] = ("<PARTNER>" + CHAT_SPECIAL.sub("", tok.decode(seq, skip_special_tokens=False))).strip()
    return out


def generate(model, tok, msg_lists, a, fixed=None, token_ids=None, suppress=None, bias=None, prefill="", given_ids=None, act_share=1.0, attached=False, act_threshold=None):
    boundary_ids = [i for i in range(len(tok)) if tok.convert_ids_to_tokens(i).startswith("Ġ")] if attached else None
    """Batched generation; returns one decoded string per message list, in order. prefill is text the
    assistant turn starts with (the forced feeling line); it is part of the returned string."""
    tok.padding_side = "left"
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) + prefill for m in msg_lists]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    for s in range(0, len(order), a.batch):
        idx = order[s:s + a.batch]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        kw = dict(do_sample=True, temperature=0.7, top_p=0.9, max_new_tokens=a.max_new_tokens, pad_token_id=tok.pad_token_id)
        if fixed is not None:
            kw.update(temperature=a.insert_temp, top_p=a.insert_top_p)  # the insertion pass: nucleus sampling at 0.9 drops every token once the word piece alone passes 0.9
            if given_ids is not None:  # the listener pass (ListenText): forced pieces without the lone spaces, which the grammar supplies
                space = tok(" <SELF>", add_special_tokens=False).input_ids[0]
                texts = [[t for t in tok(" " + fixed[i], add_special_tokens=False).input_ids if t != space] for i in idx]
                kw["logits_processor"] = [ListenText(texts, token_ids, given_ids, space, tok.eos_token_id, enc.input_ids.shape[1], act_share=act_share, attached=attached, boundary_ids=boundary_ids, act_threshold=act_threshold, min_gap=a.min_gap)]
            else:
                texts = [tok(" " + fixed[i], add_special_tokens=False).input_ids for i in idx]
                kw["logits_processor"] = [FixedText(texts, token_ids, tok.eos_token_id, enc.input_ids.shape[1], lat_ids=[t for t in token_ids if tok.convert_ids_to_tokens(t).startswith("<LAT_")])]
            kw["max_new_tokens"] = 2 * max(len(t) for t in texts) + a.max_new_tokens
        if suppress:
            kw["suppress_tokens"] = suppress
        if bias:
            kw.setdefault("logits_processor", []).append(TokenBias(*bias))
        gen = model.generate(**enc, **kw)[:, enc.input_ids.shape[1]:]
        for i, g in zip(idx, gen):
            g = g.tolist()
            if tok.eos_token_id in g:
                g = g[:g.index(tok.eos_token_id)]
            out[i] = (prefill + CHAT_SPECIAL.sub("", tok.decode(g, skip_special_tokens=False))).strip()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--adapter", type=Path, required=True, help="train.py's <out>/adapter")
    ap.add_argument("--corpus", type=Path, default=D / "corpus_v1")
    ap.add_argument("--dials", type=Path, default=Path(__file__).resolve().parents[2] / "docs/reports/2026-10-13-dials/tables/dials_per_participant.csv")
    ap.add_argument("--cuts", type=Path, default=Path(__file__).resolve().parents[2] / "docs/reports/2026-10-15-corpus-v1/results.json",
                    help="results.json holding dial_tercile_cuts (the persona wording)")
    ap.add_argument("--mode", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--dial-sweep", choices=DIALS, help="calibration: this dial at 5 levels under the first --mode")
    ap.add_argument("--n-per-person", type=int, default=60)
    ap.add_argument("--split", default="test", choices=["test", "val"], help="which corpus people to generate")
    ap.add_argument("--token-bias", type=float, default=0.0, help="logit bias on the five family tokens in the v0 and no-persona modes")
    ap.add_argument("--bias-prefixes", default="", help="comma-separated token prefixes the bias applies to on codebook corpora, e.g. '<C,<H' for body and head only; default every behavior token but latency")
    ap.add_argument("--feeling", help="force the assistant turn to start with 'feeling: The participant was <this>' in the v0 and no-persona modes (the emotion test); 'none' is the unforced control under the same file naming")
    ap.add_argument("--text-model", help="two-stage: a separate base model writes the words (stage 1) instead of the adapter's base with the adapter off; its output file is two-stage-<short name>.jsonl")
    ap.add_argument("--text-style", default="plain", choices=["plain", "casual", "examples"], help="two-stage stage 1 prompt: plain (spoken words, one to three short sentences) or casual (transcript-like, fillers, fragments, short turns allowed), round 3 of the 2026-10-19 loop")
    ap.add_argument("--scan-tokens", nargs="*", default=[], help="listen-scan: the movement-start tokens to place (default: every <C..> and <H..> codebook token)")
    ap.add_argument("--act-share", type=float, default=0.0, help="listen-real: override the training act share (the scale on the space probability at word positions); 0 = the share computed from train.jsonl. The output file is listen-real-a<value>.jsonl")
    ap.add_argument("--act-threshold", type=float, default=None, help="listen-real on an attached corpus: act exactly where the act probability reaches this level (tuned on validation people), instead of sampling with --act-share; output listen-real-t<value>.jsonl")
    ap.add_argument("--min-gap", type=int, default=0, help="listen-real on an attached corpus: at least this many partner pieces between one act and the next (a movement has a duration); output suffix -g<value>")
    ap.add_argument("--insert-temp", type=float, default=1.0, help="two-stage insertion pass temperature (the words were sampled at 0.7)")
    ap.add_argument("--insert-top-p", type=float, default=1.0, help="two-stage insertion pass top-p")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="Qwen3.5-0.8B, 2 people x 3 turns")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    if a.smoke:
        if a.model == "Qwen/Qwen3.5-9B":
            a.model = "Qwen/Qwen3.5-0.8B"
        a.n_per_person, a.batch = 3, 3
    a.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed); torch.manual_seed(a.seed)
    t0 = time.time()
    timings = json.load(open(a.out / "run.json"))["timings"] if (a.out / "run.json").exists() else {}  # earlier invocations into the same --out

    tokens = json.load(open(a.corpus / "tokens.json"))
    test = [json.loads(l) for l in open(a.corpus / f"{a.split}.jsonl")]
    turns = sample_turns(test, a.n_per_person, rng)
    if a.smoke:
        people = sorted({e["participant"] for e in turns})[:2]
        turns = [e for e in turns if e["participant"] in people]
    dials = {r["participant"]: r for r in csv.DictReader(open(a.dials))}
    cuts = json.load(open(a.cuts))["dial_tercile_cuts"]
    print(f"{len(turns)} turns from {len({e['participant'] for e in turns})} people", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok_base = AutoTokenizer.from_pretrained(a.model)
    tok_ad = AutoTokenizer.from_pretrained(a.adapter)
    dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(a.device)
    model.resize_token_embeddings(len(tok_ad))
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    new_ids = tok_ad.convert_tokens_to_ids(list(tokens))
    fam = [t for t in FAMILY if t in tok_ad.get_vocab()]
    pref = tuple(x for x in a.bias_prefixes.split(",") if x)
    bias_ids = tok_ad.convert_tokens_to_ids(fam) if fam else [i for i in new_ids if (tok_ad.convert_ids_to_tokens(i).startswith(pref) if pref else not tok_ad.convert_ids_to_tokens(i).startswith("<LAT_"))]
    bias = (bias_ids, a.token_bias) if a.token_bias else None  # codebook corpora: every behavior token but latency, or only the --bias-prefixes kinds
    prefill = "" if not a.feeling else "" if a.feeling == "none" else f"feeling: The participant was {a.feeling}\n"
    timings["load_s"] = round(time.time() - t0, 1)

    def settings():
        """[(dial_setting, system prompt per turn)]: one entry, or five for a sweep."""
        if not a.dial_sweep:
            return [(None, {e["participant"]: e["messages"][0]["content"] for e in turns})]
        cols = {k: np.array([float(r[k]) for r in dials.values() if r[k] not in ("", "nan")]) for k in DIALS}
        med = {k: float(np.median(v)) for k, v in cols.items()}
        out = []
        for pct in LEVELS:
            d = dict(med); d[a.dial_sweep] = float(np.percentile(cols[a.dial_sweep], pct))
            sysmsg = persona({k: str(v) for k, v in d.items()}, cuts)
            out.append(({"dial": a.dial_sweep, "percentile": pct, "value": round(d[a.dial_sweep], 4), "others": {k: round(v, 4) for k, v in med.items() if k != a.dial_sweep}},
                        collections.defaultdict(lambda s=sysmsg: s)))
        return out

    train = None; text_model = text_tok = None
    modes = [a.mode[0]] if a.dial_sweep else a.mode
    for mode in modes:
        t1 = time.time(); rows = []
        for setting, sysmsgs in settings():
            msg_lists, fixed = [], None
            for e in turns:
                m = [dict(x) for x in e["messages"][:-1]]
                m[0]["content"] = sysmsgs[e["participant"]]
                msg_lists.append(m)
            if mode == "real":
                texts = [e["messages"][-1]["content"] for e in turns]
            elif mode == "no-persona":
                for m in msg_lists:
                    m[0]["content"] = m[0]["content"].split(PERSONA_SPLIT)[0]
                texts = generate(model, tok_ad, msg_lists, a, bias=bias, prefill=prefill)
            elif mode == "v0":
                texts = generate(model, tok_ad, msg_lists, a, bias=bias, prefill=prefill)
            elif mode == "prompted":
                if train is None:
                    train = [json.loads(l) for l in open(a.corpus / "train.jsonl")]
                    shots = random.Random(a.seed).sample([e for e in train if e["n_words"] >= 5 and e["n_behavior_tokens"] >= 3 and len(e["messages"][-2]["content"].split()) >= 3], 2)
                for m in msg_lists:
                    m[0]["content"] = prompted_system(m[0]["content"], tokens, shots)
                with model.disable_adapter():
                    texts = generate(model, tok_base, msg_lists, a, suppress=new_ids)
            elif mode == "insert-real":  # the motion model alone: the person's real words, tokens stripped, the adapter places its own tokens
                fixed = [token_re(tokens).sub("", e["messages"][-1]["content"]).replace("feeling:", "").strip() or "mm-hm" for e in turns]
                fixed = [re.sub(r"^The (participant|speaker) (was|is) [^\n]*\n", "", f).strip() or "mm-hm" for f in fixed]
                texts = generate(model, tok_ad, msg_lists, a, fixed=fixed, token_ids=new_ids, bias=bias)
            elif mode in ("listen-real", "listen-scan"):  # the listener alone: the partner's real words and pauses given, the adapter's own body and head tokens placed among them
                own_re = token_re([t for t in tokens if not t.startswith(GIVEN_PREFIX) and t != "<PARTNER>"])
                spans = [PARTNER_RE.search(e["messages"][-1]["content"]) for e in turns]
                fixed = [re.sub(r"\s+", " ", own_re.sub("", m.group(1))).strip() + " <SELF>" if m else "mm-hm <SELF>" for m in spans]
                listen_ids = [i for i in new_ids if not tok_ad.convert_ids_to_tokens(i).startswith(GIVEN_PREFIX + ("<PARTNER>", "<LAT_"))]
                given_ids = [i for i in new_ids if tok_ad.convert_ids_to_tokens(i).startswith(GIVEN_PREFIX)]
                n_own = n_pause = 0  # training share of announced specials in partner spans that are own tokens, not pauses
                for l in open(a.corpus / "train.jsonl"):
                    m = PARTNER_RE.search(json.loads(l)["messages"][-1]["content"])
                    if m:
                        ts = re.findall(r"<[A-Z_][A-Z_0-9]*>", m.group(1)); n_pause += sum(t.startswith("<PAUSE_") for t in ts); n_own += sum(not t.startswith(GIVEN_PREFIX) for t in ts)
                attached = any(re.search(r"\S(" + "|".join(re.escape(tok_ad.convert_ids_to_tokens(i)) for i in listen_ids) + ")", e["messages"][-1]["content"]) for e in test)  # corpus v8 grammar
                act_share = a.act_share or (1.0 if attached else n_own / max(1, n_own + n_pause)); print(f"listen-real: act share {act_share:.3f} ({n_own} own tokens, {n_pause} pauses in train spans), attached {attached}", flush=True)
                if mode == "listen-scan":  # movement starts only: the end marker is not a decision to act
                    scan_ids = [i for i in listen_ids if tok_ad.convert_ids_to_tokens(i) in a.scan_tokens] if a.scan_tokens else [i for i in listen_ids if tok_ad.convert_ids_to_tokens(i).startswith(("<C", "<H"))]
                    texts = listen_scan(model, tok_ad, msg_lists, a, fixed, scan_ids, a.act_threshold if a.act_threshold is not None else 0.1)
                else:
                    texts = generate(model, tok_ad, msg_lists, a, fixed=fixed, token_ids=listen_ids, bias=bias, prefill="<PARTNER>", given_ids=given_ids, act_share=act_share, attached=attached, act_threshold=a.act_threshold)
            elif mode == "two-stage":
                style = (" Reply with the spoken words only, one to three short sentences as in casual conversation. No stage directions, no asterisks, no descriptions of actions or tone." if a.text_style == "plain" else
                         " Reply the way this exact person talks in a real recorded conversation, as a transcript: casual, with fillers like 'I mean', 'you know', 'like', 'yeah', fragments and restarts are fine, often very short (a single 'Yeah.' or 'Mm-hmm.' is a normal reply, and most replies are under fifteen words). Spoken words only. No stage directions, no asterisks, no descriptions of actions or tone.")
                if a.text_style == "examples":  # casual instruction plus real replies from training people as length and style examples
                    train = [json.loads(l) for l in open(a.corpus / "train.jsonl")]
                    ex = random.Random(a.seed).sample([token_re(tokens).sub("", e["messages"][-1]["content"]).replace("feeling:", "").strip() for e in train], 400)
                    ex = [re.sub(r"^The (participant|speaker) (was|is) [^\n]*\n", "", x).strip() for x in ex]
                    ex = [x for x in ex if x][:12]
                    style += " Real replies from this corpus, to match in length and style:\n" + "\n".join(f"- {x}" for x in ex)
                plain = [[dict(m[0], content=m[0]["content"] + style)] + m[1:] for m in msg_lists]
                if a.text_model:
                    if text_model is None:
                        text_tok = AutoTokenizer.from_pretrained(a.text_model); text_model = AutoModelForCausalLM.from_pretrained(a.text_model, dtype=dtype).to(a.device).eval()
                    stage1 = generate(text_model, text_tok, plain, a)
                else:
                    with model.disable_adapter():
                        stage1 = generate(model, tok_base, plain, a, suppress=new_ids)
                # the writer sometimes ignores the instruction and writes "<PAUSE>", "*pauses*" or "[laughs]"; those are not words and the
                # adapter would insert tokens inside them, so stage directions and anything in angle brackets are stripped before stage 2
                fixed = [re.sub(r"\s+", " ", re.sub(r"<[^<>]*>|\*[^*\n]*\*|\[[^\]\n]*\]|\([^)\n]*\)", " ", token_re(tokens).sub("", s))).strip() or "mm-hm" for s in stage1]
                texts = generate(model, tok_ad, msg_lists, a, fixed=fixed, token_ids=new_ids, bias=bias)
            for j, (e, t) in enumerate(zip(turns, texts)):
                toks = token_re(tokens).findall(t)
                rows.append({"participant": e["participant"], "id": f"{e['file_id']}:{e['turn']}", "mode": mode, "dial_setting": setting, "token_bias": a.token_bias, "feeling": a.feeling,
                             "text": t, "tokens": toks, "n_words": len(token_re(tokens).sub("", t).split()),
                             **({"stage1_text": fixed[j]} if mode in ("two-stage", "insert-real", "listen-real", "listen-scan") else {})})
        name = f"{mode}_sweep_{a.dial_sweep}" if a.dial_sweep else mode
        if mode == "two-stage" and a.text_model:
            name += "-" + a.text_model.split("/")[-1].lower().replace("qwen3.5-", "")
        if mode == "listen-real" and a.act_share:
            name += f"-a{a.act_share:g}"
        if mode in ("listen-real", "listen-scan") and a.act_threshold is not None:
            name += f"-t{a.act_threshold:g}"
        if mode == "listen-real" and a.min_gap:
            name += f"-g{a.min_gap}"
        if mode == "two-stage" and a.text_style != "plain":
            name += "-" + a.text_style
        if a.feeling:
            name += "_feeling_" + re.sub(r"[^a-z]+", "_", a.feeling.lower()).strip("_")
        with open(a.out / f"{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        timings[name] = {"seconds": round(time.time() - t1, 1), "turns": len(rows), "s_per_turn": round((time.time() - t1) / max(1, len(rows)), 2)}
        print(json.dumps({name: timings[name]}), flush=True)

    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "args": {k: str(v) for k, v in vars(a).items()}, "model": a.model,
                                                 "adapter": str(a.adapter), "corpus": str(a.corpus), "commit": git("rev-parse", "HEAD"),
                                                 "n_turns": len(turns), "n_people": len({e["participant"] for e in turns}),
                                                 "timings": timings, "seconds": round(time.time() - t0, 1)}, indent=1))


if __name__ == "__main__":
    main()
