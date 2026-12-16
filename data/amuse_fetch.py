"""More Seamless recordings for the listener models, fetched straight to the GPU machine: skeleton, voice activity, the face
tracker's emotion files and the audio at 16 kHz.

Pick, on the Mac where the file list and the people split live: improvised interactions with both recordings listed,
neither on disk, no held-out person, at most --cap new recordings per person, shuffled with seed 0. Writes <out>/list.csv.

    uv run --no-project python train/amuse_fetch.py --pick --cap 8 --out ~/Documents/research/backbone_data/amuse_more

Fetch, on the GPU machine: every file of every listed recording into the layout amuse_chunks.py and amuse_finetune.py read
(pose/<file_id>/, movement/<feature>/, audio16k/), skipping what is there, so a rerun picks up what failed. ffmpeg
converts the wav from its URL, the 48 kHz original never lands on disk. One line per recording in fetch_log.csv.

    python amuse_fetch.py --out ~/backbone/amuse_more
"""
import argparse, collections, csv, os, random, subprocess, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--pick", action="store_true"); ap.add_argument("--cap", type=int, default=8); ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()
out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
BASE = "https://dl.fbaipublicfiles.com/seamless_interaction"
POSE = ["global_orient", "body_pose", "left_hand_pose", "right_hand_pose", "is_valid", "translation"]; MOVE = ["is_valid", "emotion_valence", "emotion_arousal"]
person = lambda f: f.split("_")[-1].rstrip("ABCDEFGH")

if a.pick:
    D = Path("~/Documents/research/backbone_data").expanduser()
    have = set(os.listdir(D / "seamless_pose")); held = {r["participant"] for r in csv.DictReader(open(D / "seamless_windows/windows.csv")) if r["split"] != "train"}
    by = collections.defaultdict(list)
    for r in csv.DictReader(open(D / "seamless_annotations/filelist.csv")): by["_".join(r["file_id"].split("_")[:3])].append(r)
    cand = [v for v in by.values() if len(v) == 2 and all(r["label"] == "improvised" and r["file_id"] not in have and person(r["file_id"]) not in held for r in v)]
    random.seed(0); random.shuffle(cand); n = collections.Counter(); pick = []
    for v in cand:
        p = [person(r["file_id"]) for r in v]
        if all(n[x] < a.cap for x in p): pick.append(v); n.update(p)
    with open(out / "list.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file_id", "label", "split"]); w.writerows([r["file_id"], r["label"], r["split"]] for v in pick for r in v)
    print(len(cand), "candidate interactions,", len(pick), "picked,", len(n), "people,", len(held), "held-out people left out")
    raise SystemExit

def get(url, dst):  # bytes on disk, 0 when the server does not have the file
    if dst.exists() and dst.stat().st_size: return dst.stat().st_size
    for k in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as r: data = r.read()
            tmp = dst.with_name(dst.name + ".part"); tmp.write_bytes(data); tmp.replace(dst); return len(data)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return 0
        except Exception: pass
        time.sleep(5 * (k + 1))
    raise RuntimeError("gave up on " + url)

def one(r):
    fid, u, t0, pd = r["file_id"], f"{BASE}/{r['label']}/{r['split']}", time.time(), out / "pose" / r["file_id"]
    try:
        if not pd.exists():  # the folder appears only when the skeleton is complete, amuse_chunks.py lists it
            td = out / "tmp" / fid; td.mkdir(parents=True, exist_ok=True)
            if not all([get(f"{u}/smplh/{k}/{fid}.npy", td / f"{k}.npy") for k in POSE] + [get(f"{u}/metadata/vad/{fid}.jsonl", td / "vad.jsonl")]): return fid, "no skeleton", 0
            td.rename(pd)
        for k in MOVE: get(f"{u}/movement/{k}/{fid}.npy", out / "movement" / k / f"{fid}.npy")
        w = out / "audio16k" / f"{fid}.wav"
        if not w.exists():
            p = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{u}/audio/{fid}.wav", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav", f"{w}.part"], capture_output=True, text=True)
            if p.returncode: return fid, "no audio", 0
            os.replace(f"{w}.part", w)
        return fid, "ok", round(time.time() - t0, 1)
    except Exception as e: return fid, "error " + str(e)[:60].replace(",", " "), 0

rows = list(csv.DictReader(open(out / "list.csv")))
for d in ["pose", "tmp", "audio16k"] + ["movement/" + k for k in MOVE]: (out / d).mkdir(parents=True, exist_ok=True)
t0, c = time.time(), collections.Counter()
with ThreadPoolExecutor(a.workers) as ex, open(out / "fetch_log.csv", "a") as log:
    for i, (fid, s, sec) in enumerate(ex.map(one, rows), 1):
        c[s.split(" gave")[0][:30]] += 1; log.write(f"{fid},{s},{sec}\n")
        if i % 100 == 0 or i == len(rows): log.flush(); print(i, "of", len(rows), dict(c), "%.0f min" % ((time.time() - t0) / 60), flush=True)
print("FETCH_DONE", dict(c), flush=True)
