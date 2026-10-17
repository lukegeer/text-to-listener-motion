"""Second half of the Semantic Motion Anchors recipe: a language model composes the geometry fragments of each unit
(fragments.jsonl from motion_fragments.py) plus the words spoken into one annotator-style sentence, with handedness,
behavior kind, communicative intent and one of the 39 human categories (JSON). Then, with --judge, scores every
anchored unit's sentence against the human sentence on PoseScore 1 to 5 (physical similarity, the paper's scale), and
the same for calibration pairs: the raw fragment text, the free video caption when captions_free.jsonl has the unit,
and a random other human sentence. Qwen3.5-9B text only, batched. Run on the GPU machine:
    uv run --with flash-linear-attention --with accelerate python compose_anchors.py <dir>            # writes anchors.jsonl
    uv run --with flash-linear-attention --with accelerate python compose_anchors.py <dir> --judge    # writes judge.jsonl
"""
import json, random, re, sys, time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

CATS = "GESTURE_UNSPECIFIED BEAT OPEN_PALMS HANDS_RAISE POINT_OUTWARD POINT_SELF DEPICT EMBLEM SHRUG FACE_TOUCH HEAD_HAIR_TOUCH NECK_TOUCH BODY_TOUCH FIDGET ADJUST_CLOTHING HANDS_CLASPED HANDS_RUB_TAP HANDS_AT_REST ARMS_CROSSED HANDS_ON_HIPS NOD HEAD_SHAKE HEAD_TILT HEAD_TURN HEAD_DOWN HEAD_UP FACE_PARTNER HEAD_OTHER LEAN_FORWARD LEAN_BACK LEAN_SIDE SLUMP_HUNCH STRAIGHTEN SHIFT_SWAY BODY_TURN LEG_SHIFT LEG_BOUNCE_TAP LEGS_CROSSED STILL".split()
INTENTS = "emphasis, listing or enumeration, contrast, uncertainty, self reference, reference to the partner or elsewhere, discourse marking, time, size or quantity, depiction, emotion, negation, agreement, listening or backchannel, self soothing or comfort, posture adjustment, none"

COMPOSE = """You turn measurements of one person's body movement during a conversation into the kind of sentence a human annotator writes. The measurements come from a 3D skeleton (hands, arms, torso, head), with no face. Hand shape and palm facing are noisy, trust them less than wrist position, path and contact. The person is standing, talking to a partner who is off to the side of the camera.

Measured movement in a {DUR} second clip:
{FRAG}

Words the person says during the clip: "{WORDS}"
Words around the clip (3 s before and after): "{CTX}"

Human annotators describe clips like this (examples with their categories):
{SHOTS}

Reason in this order inside the JSON. (0) handedness: which hand or hands actually move, from the measurements, with the words as a hint (counting or a single thing suggests one hand, size or spread suggests both). (1) kind: one of illustrator (a gesture that goes with the speech), self adaptor (touching or fixing oneself, fidgeting), regulator (a head or hand signal for the partner, like a nod), posture (lean, turn, shift, stillness). (2) intent: the communicative function, one of {INTENTS}. (3) category: ONE of {CATS}, the main hands or body movement. (4) sentence: 15 to 35 words, present tense, starting with "The person", concrete verbs (raises, points, sweeps, taps, clasps), the body part first, then where it goes, then repetitions, then the head, and the intent only if the words support it. Do not invent facial expressions. If nothing moves, say the person holds still and how the hands rest.

Answer with JSON only:
{{"handedness": "<left|right|both|none>", "kind": "<illustrator|self adaptor|regulator|posture>", "intent": "<one of the intents>", "category": "<one category>", "secondary": ["<up to two more categories>"], "sentence": "<the sentence>"}}"""

JUDGE = """Rate how physically similar these two descriptions of a person's movement in a conversation are, on PoseScore 1 to 5:
5 = identical movement (same body parts, same place and motion)
4 = very similar, minor wording differences
3 = partially similar, same body parts but a different motion or place
2 = related but different, a different hand or a different kind of motion
1 = completely different
Ignore facial expressions, emotions and any mention of what was said. Compare only the body movement.

Description A: "{A}"
Description B: "{B}"

Answer with JSON only: {{"pose_score": <1-5>, "reason": "<one short clause>"}}"""


def gen(tok, model, prompts, max_new, bs=12):
    outs = []
    for i in range(0, len(prompts), bs):
        chunk = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False, enable_thinking=False) for p in prompts[i:i + bs]]
        enc = tok(chunk, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for row in g[:, enc["input_ids"].shape[1]:]:
            t = tok.decode(row, skip_special_tokens=True)
            outs.append(re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip())
    return outs


def parse(t):
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def main():
    d = Path(sys.argv[1]); judge = "--judge" in sys.argv; t0 = time.time()
    recs = [json.loads(l) for l in open(d / "fragments.jsonl")]
    shots = json.load(open(d / "anchor_shots.json"))
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B", padding_side="left")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-9B", dtype=torch.bfloat16, device_map="cuda").eval()
    print(f"loaded {time.time() - t0:.0f}s, {len(recs)} units", flush=True)
    if not judge:
        prompts = []
        for r in recs:
            hum = {h["text"].strip() for h in r["human"]}
            sh = "\n".join(f'- "{s["text"]}" -> {", ".join(s["cats"])}' for s in shots if s["text"] not in hum)
            prompts.append(COMPOSE.format(DUR=f"{r['end_s'] - r['start_s']:.1f}", FRAG=r["text"], WORDS=r["words"] or "(silent)", CTX=r["context"] or "(silent)", SHOTS=sh, INTENTS=INTENTS, CATS=" ".join(CATS)))
        out = open(d / "anchors.jsonl", "w"); n = 0
        for i in range(0, len(prompts), 120):
            texts = gen(tok, model, prompts[i:i + 120], 220)
            for r, t in zip(recs[i:i + 120], texts):
                p = parse(t); n += 1
                out.write(json.dumps(dict(unit=r["unit"], file_id=r["file_id"], start_s=r["start_s"], end_s=r["end_s"], human=r["human"], human_cats=r["human_cats"], rule_labels=r["rule_labels"], words=r["words"], parsed=p, raw=t)) + "\n")
            out.flush(); print(f"{n}/{len(recs)} ({time.time() - t0:.0f}s) e.g. {(p or {}).get('sentence', t[:80])}", flush=True)
        print(f"done {time.time() - t0:.0f}s")
        return
    anchors = {a["unit"]: a for a in (json.loads(l) for l in open(d / "anchors.jsonl"))}
    free = {}
    if (d / "captions_free.jsonl").exists():
        for l in open(d / "captions_free.jsonl"):
            c = json.loads(l)
            if c.get("parsed"):
                free[int(c["unit"])] = c["parsed"].get("summary", "")
    rng = random.Random(0); allh = [h["text"] for r in recs for h in r["human"]]
    pairs = []  # (unit, kind, A human, B)
    for r in recs:
        if not r["human"] or r["unit"] not in anchors:
            continue
        hum = r["human"][0]["text"]; a = anchors[r["unit"]]["parsed"] or {}
        if a.get("sentence"):
            pairs.append((r["unit"], "composed", hum, a["sentence"]))
        pairs.append((r["unit"], "fragments", hum, r["text"][:900]))
        if r["unit"] in free:
            pairs.append((r["unit"], "video_caption", hum, free[r["unit"]]))
        pairs.append((r["unit"], "random_human", hum, rng.choice(allh)))
    print(f"{len(pairs)} pairs", flush=True)
    out = open(d / "judge.jsonl", "w")
    for i in range(0, len(pairs), 240):
        texts = gen(tok, model, [JUDGE.format(A=a, B=b) for _, _, a, b in pairs[i:i + 240]], 60, bs=24)
        for (u, k, a, b), t in zip(pairs[i:i + 240], texts):
            p = parse(t)
            out.write(json.dumps(dict(unit=u, kind=k, human=a, other=b, score=(p or {}).get("pose_score"), reason=(p or {}).get("reason"), raw=t)) + "\n")
        out.flush(); print(f"{min(i + 240, len(pairs))}/{len(pairs)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
