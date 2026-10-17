"""Free captions for corpus_units.csv straight from the Seamless videos, one recording at a time: download the mp4,
decode each unit's frames with PyAV (upper body crop, 768 px tall, up to 24 frames at about --fps), ask Qwen3.5-9B for
a free description (no category list), append to captions_free.jsonl, delete the video. Resumable. Run on the GPU machine:
    uv run --with flash-linear-attention --with av --with torchvision --with accelerate python vlm_caption_corpus.py <dir> [--fps 4]
"""
import csv, json, os, re, sys, time, urllib.request
from pathlib import Path
import av, numpy as np, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

PROMPT = """You are annotating body movement in a {DUR} second clip of one person in a conversation, given as {NF} evenly spaced frames in order. Compare the frames to see what moves from the first to the last. Describe exactly what the person does with their hands, arms, head and upper body in this clip, as a careful human annotator would. Name the hand (left, right, both) and where it goes (to the chin, over the head, toward the camera, to the hip). If a hand touches the body, say which part. If the movement repeats, say so and how many times. If something is held still, say still. Do not guess at meaning or emotion, describe the visible movement only. Answer with JSON only, in this exact shape:
{"hands_arms": "<what each hand and arm does, in order, or 'still'>",
 "head": "<what the head does, or 'still'>",
 "torso": "<what the upper body and posture do, or 'still'>",
 "face": "<the visible change of expression, or 'no change'>",
 "summary": "<one sentence, present tense, the main visible movement, starting with 'The person'>",
 "visibility": <1 to 5, how clearly the main movement can be seen in these frames, 1 barely, 5 unmistakable>}"""
BASE = "https://dl.fbaipublicfiles.com/seamless_interaction"


def clip_frames(cont, st, s, e, fps, max_frames=24, min_frames=8):
    dur = e - s; n = int(min(max_frames, max(min_frames, round(dur * fps))))
    want = np.linspace(s, e, n + 2)[1:-1]  # target times inside the clip
    cont.seek(int(s / st.time_base), stream=st, backward=True, any_frame=False)
    out, k = [], 0
    for f in cont.decode(st):
        t = float(f.pts * st.time_base)
        while k < n and t >= want[k]:
            a = f.to_ndarray(format="rgb24"); H, W = a.shape[:2]; ch = int(H * 0.62)
            img = Image.fromarray(a[:ch]).resize((int(round(W * 768 / ch / 2) * 2), 768), Image.BILINEAR)
            out.append(np.asarray(img)); k += 1
        if k >= n:
            break
    while len(out) < min_frames and out:
        out.append(out[-1])
    return np.stack(out), dur


def main():
    d = Path(sys.argv[1]); fps = float(sys.argv[sys.argv.index("--fps") + 1]) if "--fps" in sys.argv else 4.0
    rows = list(csv.DictReader(open(d / "corpus_units.csv")))
    outp = d / "captions_free.jsonl"; done = set()
    if outp.exists():
        done = {json.loads(l)["unit"] for l in open(outp)}
    rows = [r for r in rows if r["unit"] not in done]
    t0 = time.time()
    proc = AutoProcessor.from_pretrained("Qwen/Qwen3.5-9B")
    model = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-9B", dtype=torch.bfloat16, device_map="cuda").eval()
    print(f"loaded {time.time() - t0:.0f}s, {len(rows)} units to do, {len(done)} done", flush=True)
    out = open(outp, "a"); (d / "video").mkdir(exist_ok=True)
    recs = sorted({(r["file_id"], r["place"]) for r in rows}); n_done = 0; t_dl = t_dec = t_gen = 0.0
    for fid, place in recs:
        vp = d / "video" / f"{fid}.mp4"; t1 = time.time()
        if not vp.exists():
            for attempt in range(6):  # the GPU machine's name lookup drops out now and then
                try:
                    urllib.request.urlretrieve(f"{BASE}/{place}/video/{fid}.mp4", vp); break
                except Exception as e:  # noqa: BLE001
                    vp.unlink(missing_ok=True); print(f"download retry {attempt + 1}: {e}", flush=True); time.sleep(20 * (attempt + 1))
            else:
                raise RuntimeError(f"could not download {fid}")
        t_dl += time.time() - t1
        cont = av.open(str(vp)); st = cont.streams.video[0]
        for r in [x for x in rows if x["file_id"] == fid]:
            t2 = time.time()
            arr, dur = clip_frames(cont, st, float(r["clip_start_s"]), float(r["clip_end_s"]), fps)
            t_dec += time.time() - t2; t3 = time.time()
            msgs = [{"role": "user", "content": [{"type": "video", "video": arr, "video_metadata": {"fps": len(arr) / dur, "total_num_frames": len(arr), "duration": dur}},
                                                 {"type": "text", "text": PROMPT.replace("{DUR}", f"{dur:.1f}").replace("{NF}", str(len(arr)))}]}]
            inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=350, do_sample=False)
            text = re.sub(r"<think>.*?</think>", "", proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0], flags=re.S).strip()
            m = re.search(r"\{.*\}", text, re.S); parsed = None
            if m:
                try: parsed = json.loads(m.group(0))
                except Exception: parsed = None
            t_gen += time.time() - t3
            rec = dict(unit=r["unit"], kind=r["kind"], file_id=fid, start_s=r["start_s"], end_s=r["end_s"], clip_s=round(dur, 2), n_frames=int(len(arr)), human_label=r["human_label"],
                       human_annotation=r["human_annotation"], entry_name=r["entry_name"], n_input_tokens=int(inp["input_ids"].shape[1]), seconds=round(time.time() - t3, 2), raw=text, parsed=parsed)
            out.write(json.dumps(rec) + "\n"); out.flush(); n_done += 1
            print(n_done, r["kind"], r["human_label"], "|", (parsed or {}).get("summary", text[:80]), f"{rec['seconds']}s", flush=True)
        cont.close(); vp.unlink()
        print(f"-- {fid} done, {n_done} units, {time.time() - t0:.0f}s total, download {t_dl:.0f}s decode {t_dec:.0f}s model {t_gen:.0f}s", flush=True)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
