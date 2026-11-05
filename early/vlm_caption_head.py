# /// script
# requires-python = ">=3.11"
# dependencies = ["av", "numpy", "torch", "transformers", "accelerate", "torchvision"]
# ///
"""Video pilot v2 (2026-11-05): yes/no questions about the head on the head crop and about the hands on the body crop of
every clip in clips.csv, with a Qwen3.5 vision model. Run on the GPU machine:
    uv run --with flash-linear-attention analyses/vlm_caption_head.py --dir ~/backbone/vlm_pilot2 --model Qwen/Qwen3.5-9B
Writes <dir>/answers_<model tag>.jsonl, one line per clip: clip, label, head and body answers, raw text, seconds.
--score answers.jsonl: precision and recall of each yes against the human label, to <dir>/results_<tag>.json."""
import argparse, csv, json, re, time
from pathlib import Path

HEAD_Q = """This is a {DUR:.1f} second clip of a person's head while they are in a conversation, {NF} frames at {FPS:.0f} frames per second.
Watch the head's movement across the frames, not the expression. Answer only with JSON of the form
{"nod": "yes"|"no", "shake": "yes"|"no", "tilt": "yes"|"no", "turn": "yes"|"no", "still": "yes"|"no", "what": "<one short sentence>"}
where nod = the head moves up and down one or more times, shake = the head moves side to side one or more times,
tilt = the head leans toward one shoulder, turn = the head rotates to look left or right, still = the head does not move."""
BODY_Q = """This is a {DUR:.1f} second clip of a person's upper body while they are in a conversation, {NF} frames at {FPS:.0f} frames per second.
Watch the hands and arms across the frames. Answer only with JSON of the form
{"face_touch": "yes"|"no", "hands_clasped": "yes"|"no", "open_palms": "yes"|"no", "other_gesture": "yes"|"no", "hands_still": "yes"|"no", "what": "<one short sentence>"}
where face_touch = a hand touches the face, head, hair or neck, hands_clasped = the hands hold each other, open_palms = a palm turns up or out,
other_gesture = any other hand or arm movement, hands_still = the hands do not move."""
HEAD_Q2 = """This is a {DUR:.1f} second clip of a person's head while they are in a conversation, {NF} frames at {FPS:.0f} frames per second.
First describe in one or two sentences how the head moves from frame to frame (up, down, left, right, leaning, rotating, or not at all), ignoring the face and mouth.
Then answer with JSON on its own line:
{"nod": "yes"|"no", "shake": "yes"|"no", "tilt": "yes"|"no", "turn": "yes"|"no", "still": "yes"|"no"}
where nod = the head goes down and comes back up, even slightly, once or more; shake = the head goes to one side and back, even slightly, once or more;
tilt = the head leans toward a shoulder; turn = the head rotates to look left or right; still = none of these."""
PROMPTS = {"v1": HEAD_Q, "v2": HEAD_Q2}
KEYS = {"head": ["nod", "shake", "tilt", "turn", "still"], "body": ["face_touch", "hands_clasped", "open_palms", "other_gesture", "hands_still"]}
TRUTH = {"nod": "nod", "shake": "head_shake", "face_touch": "face_touch"}  # answer key -> clips.csv label; hand = open_palms or hands_clasped


def frames(path, fps):
    import av, numpy as np
    c = av.open(str(path)); allf = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]; c.close()
    dur = len(allf) / 15.0
    n = int(min(48, max(8, round(dur * fps))))
    idx = np.linspace(0, len(allf) - 1, n).round().astype(int)
    return np.stack([allf[i] for i in idx]), dur, n / dur


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def run(a):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    tag = a.model.split("/")[-1] + ("" if a.prompt == "v1" else f"_{a.prompt}")
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    rows = list(csv.DictReader(open(a.dir / "clips.csv")))
    if a.smoke:
        rows = rows[:4]
    out = open(a.dir / f"answers_{tag}.jsonl", "w")
    for r in rows:
        rec = {"clip": r["clip"], "label": r["label"], "categories": r["categories"]}
        t0 = time.time()
        for mode, q in (("head", PROMPTS[a.prompt]), ("body", BODY_Q)):
            arr, dur, eff = frames(a.dir / "clips" / f"{r['clip']}_{mode}.mp4", a.fps)
            msgs = [{"role": "user", "content": [{"type": "video", "video": arr, "video_metadata": {"fps": eff, "total_num_frames": len(arr), "duration": dur}},
                                                 {"type": "text", "text": q.replace("{DUR:.1f}", f"{dur:.1f}").replace("{NF}", str(len(arr))).replace("{FPS:.0f}", f"{eff:.0f}")}]}]
            inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=200, do_sample=False)
            text = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            rec[mode] = parse(text); rec[f"{mode}_raw"] = text
        rec["seconds"] = round(time.time() - t0, 1)
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(r["clip"], r["label"], rec["head"].get("nod"), rec["head"].get("shake"), rec["body"].get("face_touch"), rec["seconds"], flush=True)


def score(a):
    recs = [json.loads(l) for l in open(a.score)]
    res = {"n": len(recs)}
    said = lambda r, words: any(w in (r.get("head_raw", "").split("{")[0] + " " + r.get("head", {}).get("what", "")).lower() for w in words)  # noqa: E731  the free text only, not the JSON keys
    for key, lab, words in (("nod", "nod", ("up and down", "down and up", "nod")), ("shake", "head_shake", ("side to side", "left and right", "right and left", "shake", "shakes"))):
        tp = sum(1 for r in recs if said(r, words) and r["label"] == lab); fp = sum(1 for r in recs if said(r, words) and r["label"] != lab); fn = sum(1 for r in recs if not said(r, words) and r["label"] == lab)
        res[f"{lab}_from_text"] = {"precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, tp + fn), 3), "yes": tp + fp}
    for key, lab in list(TRUTH.items()) + [("open_palms|hands_clasped", "hand")]:
        yes = lambda r: any(r.get("body", {}).get(k) == "yes" or r.get("head", {}).get(k) == "yes" for k in key.split("|"))  # noqa: E731
        tp = sum(1 for r in recs if yes(r) and r["label"] == lab); fp = sum(1 for r in recs if yes(r) and r["label"] != lab); fn = sum(1 for r in recs if not yes(r) and r["label"] == lab)
        # also against any clip whose human categories carry the behavior, not only the clip's primary label
        cats = {"nod": {"NOD"}, "head_shake": {"HEAD_SHAKE"}, "face_touch": {"FACE_TOUCH"}, "hand": {"OPEN_PALMS", "HANDS_CLASPED"}}[lab]
        has = lambda r: bool(set(r["categories"].split("|")) & cats)  # noqa: E731
        tp2 = sum(1 for r in recs if yes(r) and has(r)); fp2 = sum(1 for r in recs if yes(r) and not has(r)); fn2 = sum(1 for r in recs if not yes(r) and has(r))
        res[lab] = {"precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, tp + fn), 3), "yes": tp + fp, "n_pos": tp + fn,
                    "precision_any_category": round(tp2 / max(1, tp2 + fp2), 3), "recall_any_category": round(tp2 / max(1, tp2 + fn2), 3), "n_pos_any": tp2 + fn2}
    ctrl = [r for r in recs if r["label"] == "control"]
    res["control_all_no"] = sum(1 for r in ctrl if all(r.get("head", {}).get(k) != "yes" for k in KEYS["head"][:4]) and all(r.get("body", {}).get(k) != "yes" for k in KEYS["body"][:4])) / max(1, len(ctrl))
    tag = a.score.stem.replace("answers_", "")
    (a.dir / f"results_{tag}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--prompt", default="v1", choices=["v1", "v2"], help="head prompt: v1 JSON only, v2 describe the movement first, then JSON")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score", type=Path)
    a = ap.parse_args()
    score(a) if a.score else run(a)


if __name__ == "__main__":
    main()
