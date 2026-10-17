"""Caption every clip in clips.csv with Qwen3.5-9B (vision), structured JSON per clip. Run on the GPU machine:
    uv run --with flash-linear-attention --with av --with torchvision --with accelerate python vlm_caption.py <pilot dir> [--prompt v1]
Writes <pilot dir>/captions.jsonl (one line per clip: unit, kind, caption fields, raw text, seconds)."""
import csv, json, sys, time, re
from pathlib import Path
import av, numpy as np, torch
from transformers import AutoProcessor, AutoModelForImageTextToText

CATS = """Hands and arms:
- GESTURE_UNSPECIFIED: a hand or arm gesture while talking that fits no category below
- BEAT: short rhythmic hand flicks or chops in time with speech
- OPEN_PALMS: one or both palms turned up or out toward the partner
- HANDS_RAISE: one or both hands lifted up, above the shoulders or head
- POINT_OUTWARD: pointing with a finger or hand at something away from the body
- POINT_SELF: pointing at or touching their own chest, head or body to indicate themselves
- DEPICT: hands draw a shape, size, path or act something out
- EMBLEM: a conventional sign such as thumbs up, wave, OK sign, finger count, air quotes
- SHRUG: shoulders raised, often with palms up
Self touch and fidgeting:
- FACE_TOUCH: a hand touches, rubs or scratches the face, chin, nose, eyes or mouth
- HEAD_HAIR_TOUCH: a hand touches the hair, top or back of the head
- NECK_TOUCH: a hand touches the neck
- BODY_TOUCH: a hand touches the chest, stomach, arm, shoulder, thigh or knee
- FIDGET: small restless movements of the fingers or hands, playing with something
- ADJUST_CLOTHING: pulling, tugging or fixing clothing, sleeves, glasses or jewelry
- HANDS_CLASPED: hands held together, fingers interlaced or one hand holding the other
- HANDS_RUB_TAP: hands rubbing each other, wringing, or fingers tapping
- HANDS_AT_REST: hands resting still in the lap, on the legs or on a surface
- ARMS_CROSSED: arms folded across the chest
- HANDS_ON_HIPS: one or both hands on the hips
Posture and body:
- LEAN_FORWARD: upper body moves toward the camera or partner
- LEAN_BACK: upper body moves away, sits back
- LEAN_SIDE: upper body tilts to one side
- SLUMP_HUNCH: shoulders drop, back rounds, body sinks
- STRAIGHTEN: sits or stands up straighter, shoulders back
- SHIFT_SWAY: weight shifts, rocking or swaying of the body
- BODY_TURN: the torso turns to one side
- LEG_SHIFT, LEG_BOUNCE_TAP, LEGS_CROSSED: leg repositioning, bouncing or tapping, crossing the legs
- STILL: no distinct movement of hands, arms or body
Head (list only as secondary, the hands and body category comes first):
- NOD, HEAD_SHAKE, HEAD_TILT, HEAD_TURN, HEAD_DOWN, HEAD_UP, FACE_PARTNER (looks at the partner)"""

PROMPTS = {
"v2": f"""You are annotating body movement in a {{DUR}} second clip of one person in a conversation, given as {{NF}} evenly spaced frames in order. Compare the frames to see what moves from the first to the last. Describe only what you can see the body do. Do not guess what the person feels or says, and do not describe the room, the stool or clothing.

Here is how human annotators described clips from the same recordings, each with its category, to show the style and level of detail wanted:
- "The participant scratched and head, coughed, eyebrows raised" -> category HEAD_HAIR_TOUCH
- "Participant had their head tilted, raised eyebrows while moving their hands up and down with palms open and slightly shaking their head" -> category BEAT, secondary HEAD_SHAKE, HEAD_TILT
- "The participant flexed the muscles and grimaced." -> category SHIFT_SWAY
- "The participant folded their arms, lifted their eyebrows slightly, and offered a slightly fake smile." -> category ARMS_CROSSED
- "His  whole demeanour says so. He also moves his leg to a more imposing posture" -> category LEG_SHIFT
- "Participant looked around and used their hands to cover their mouth and smiled" -> category FACE_TOUCH, secondary HEAD_TURN
- "The participant smiled lightly, extended one hand out to point at the partner" -> category POINT_OUTWARD
- "The participant slightly gestures with their right hand." -> category GESTURE_UNSPECIFIED
- "Participant tilted their head upward, widened the eyes, raised the eyebrows, and wrinkled the forehead, pointed the hand to the chest" -> category POINT_SELF, secondary HEAD_UP
- "Participant tilted the head and used the left hand to touch the nape" -> category NECK_TOUCH, secondary HEAD_TILT
- "The participant straightened up, frowning." -> category STRAIGHTEN
- "The participant displayed a Duchenne smile, and bounced" -> category LEG_BOUNCE_TAP
- "He stops to drink after holding the bottle for some time" -> category FIDGET
- "The participant tilted their head to the right, with narrowed eyes and a grimace, their hands clenched tightly." -> category HANDS_RAISE, secondary HEAD_TILT
- "The participant spread the fingers, showed the partner the palms, closed the eyes and just slightly turned the head to the right" -> category OPEN_PALMS, secondary HEAD_TURN
- "The participant had a closed smile, hands on hip" -> category HANDS_ON_HIPS
- "The participant closed the eyes, placed the hands at the shoulder height, with the palms facing the partner" -> category BODY_TOUCH
- "The participant tilted to the left and opened the eyes widely" -> category LEAN_SIDE
- "The participant turned away, rolled their eyes and pouted their lips" -> category BODY_TURN, secondary HEAD_TURN
- "They widened their eyes and opened their mouth, waved their hand with palm facing forward, and laughed" -> category EMBLEM
- "The participant shakes the head while hands held together" -> category HANDS_CLASPED, secondary HEAD_SHAKE
- "The participant looked to the left, and slightly shrugged the shoulders" -> category SHRUG, secondary HEAD_TURN
- "They were holding their fingers in a counting position, hummed, sighed, and shook their head while gazing away" -> category DEPICT, secondary HEAD_SHAKE, HEAD_TURN
- "The participant nodded their head, raised eyebrows, fixed their glasses with one hand" -> category ADJUST_CLOTHING, secondary NOD

Answer with JSON only, in this exact shape:
{{"hands_arms": "<what each hand and arm does, in order, or 'still'>",
 "head": "<what the head does, or 'still'>",
 "torso": "<what the upper body and posture do, or 'still'>",
 "summary": "<one sentence in the annotators' style, present tense, starting with 'The person'>",
 "category": "<ONE label from the list, the main hands or body movement>",
 "secondary": ["<up to two more labels that also apply, may include a head label>"],
 "visibility": <1 to 5, how clearly the main movement can be seen in these frames, 1 barely, 5 unmistakable>}}

Rules for the description: name the hand (left, right, both) and where it goes (to the chin, over the head, toward the camera). If a hand touches the body, say which part. If the movement repeats, say so and how many times. If nothing distinct happens, say 'still'.

Labels and what they mean:
{CATS}""",
"head": """Look only at the person's head and face across these {NF} frames of a {DUR} second clip. Does the head nod (up-down), shake (left-right), tilt to a side, turn to a side, drop down, lift up, or stay still? Does the gaze go toward the camera, down, or away? Does the facial expression change (smile, frown, eyebrows up, lips pressed)? Answer with JSON only: {{"head_movement": "<one of nod, shake, tilt, turn, down, up, still, or a short combination>", "head_detail": "<one sentence>", "gaze": "<toward camera | down | away | mixed>", "face": "<one sentence or 'no change'>", "visibility": <1 to 5>}}""",
"v1": f"""You are annotating body movement in a {{DUR}} second clip of one person in a conversation, given as {{NF}} evenly spaced frames in order. Compare the frames to see what moves from the first to the last. Describe only what you can see the body do. Do not guess what the person feels or says, and do not describe the room or clothing.

Answer with JSON only, in this exact shape:
{{"hands_arms": "<what each hand and arm does, in order, or 'still'>",
 "head": "<what the head does, or 'still'>",
 "torso": "<what the upper body and posture do, or 'still'>",
 "summary": "<one sentence, present tense, the main visible movement, starting with 'The person'>",
 "category": "<ONE label from the list, the main hands or body movement>",
 "secondary": ["<up to two more labels that also apply, may include a head label>"],
 "confidence": "<high|medium|low>"}}

Rules for the description: name the hand (left, right, both) and where it goes (to the chin, over the head, toward the camera). If a hand touches the body, say which part. If the movement repeats, say so and how many times. If nothing distinct happens, say 'still'.

Labels and what they mean:
{CATS}""",
}

def frames(path, fps, clip_fps=15.0, max_frames=24, min_frames=8):
    """decode every frame (the clips are written at clip_fps, their metadata is not trustworthy) and keep evenly spaced
    frames at about fps, between min_frames and max_frames (repeat when the clip is shorter)"""
    c = av.open(str(path)); st = c.streams.video[0]
    allf = [f.to_ndarray(format="rgb24") for f in c.decode(st)]; c.close()
    dur = len(allf) / clip_fps
    n = int(min(max_frames, max(min_frames, round(dur * fps))))
    idx = np.linspace(0, len(allf) - 1, n).round().astype(int)
    return np.stack([allf[i] for i in idx]), dur


def main():
    pilot = Path(sys.argv[1]); pv = sys.argv[sys.argv.index("--prompt") + 1] if "--prompt" in sys.argv else "v1"
    fps = float(sys.argv[sys.argv.index("--fps") + 1]) if "--fps" in sys.argv else 4.0
    csvname = sys.argv[sys.argv.index("--clips") + 1] if "--clips" in sys.argv else "clips.csv"
    clipdir = sys.argv[sys.argv.index("--clipdir") + 1] if "--clipdir" in sys.argv else "clips"
    rows = list(csv.DictReader(open(pilot / csvname)))
    t0 = time.time()
    proc = AutoProcessor.from_pretrained("Qwen/Qwen3.5-9B")
    model = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-9B", dtype=torch.bfloat16, device_map="cuda").eval()
    print(f"loaded {time.time() - t0:.0f}s", flush=True)
    out = open(pilot / f"captions_{pv}.jsonl", "w")
    for i, r in enumerate(rows):
        clip = pilot / clipdir / f"{r['kind']}_{r['unit']}.mp4"
        arr, dur = frames(clip, fps)
        eff = len(arr) / dur
        msgs = [{"role": "user", "content": [{"type": "video", "video": arr, "video_metadata": {"fps": eff, "total_num_frames": len(arr), "duration": dur}}, {"type": "text", "text": PROMPTS[pv].replace("{DUR}", f"{dur:.1f}").replace("{NF}", str(len(arr)))}]}]
        t1 = time.time()
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=400, do_sample=False)
        text = re.sub(r"<think>.*?</think>", "", proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0], flags=re.S).strip()
        head = None
        if "--head" in sys.argv:
            hm = [{"role": "user", "content": [{"type": "video", "video": arr, "video_metadata": {"fps": eff, "total_num_frames": len(arr), "duration": dur}}, {"type": "text", "text": PROMPTS["head"].replace("{DUR}", f"{dur:.1f}").replace("{NF}", str(len(arr)))}]}]
            hi = proc.apply_chat_template(hm, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda")
            with torch.no_grad():
                hg = model.generate(**hi, max_new_tokens=200, do_sample=False)
            ht = re.sub(r"<think>.*?</think>", "", proc.batch_decode(hg[:, hi["input_ids"].shape[1]:], skip_special_tokens=True)[0], flags=re.S).strip()
            hmm = re.search(r"\{.*\}", ht, re.S)
            try: head = json.loads(hmm.group(0)) if hmm else None
            except Exception: head = {"raw": ht}
        m = re.search(r"\{.*\}", text, re.S)
        parsed = None
        if m:
            try: parsed = json.loads(m.group(0))
            except Exception: parsed = None
        rec = dict(unit=r["unit"], kind=r["kind"], n_frames=int(len(arr)), clip_s=round(dur, 2), human_label=r["human_label"], human_annotation=r["human_annotation"], entry_name=r["entry_name"],
                   prompt=pv, head=head, fps=fps, n_input_tokens=int(inp["input_ids"].shape[1]), seconds=round(time.time() - t1, 1), raw=text, parsed=parsed)
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(i, r["kind"], r["human_label"], "->", (parsed or {}).get("category"), "|", (parsed or {}).get("summary", text[:80]), f"{rec['seconds']}s", flush=True)
    print(f"done {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
