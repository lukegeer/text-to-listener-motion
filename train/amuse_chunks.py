# /// script
# dependencies = ["numpy", "scipy"]
# ///
"""Cut Seamless recordings into 10 s chunks for the AMUSE fine-tune.

For every interaction where both participants' skeletons are on disk, slide a window over each participant and keep it
when the frames are all tracked and the voice activity says who talks: `listen` = I barely talk and the partner talks
most of the window, `speak` = the reverse. Poses go out in AMUSE's SMPL-X 55-joint axis-angle layout (global orient
turned upright out of the camera frame, jaw and eyes zero), one row per chunk in chunks.csv with the people split from
the labeling dataset so held-out people stay held out.

    uv run amuse_chunks.py --pose ~/Documents/research/backbone_data/seamless_pose \
        --windows ~/Documents/research/backbone_data/seamless_windows/windows.csv --out ~/Documents/research/backbone_data/amuse_ft
"""
import argparse, collections, csv, json, os
import numpy as np
from scipy.spatial.transform import Rotation as R

ap = argparse.ArgumentParser()
ap.add_argument("--pose", required=True); ap.add_argument("--windows", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--kinds", default="listen,speak", help="the kinds of chunk to keep"); ap.add_argument("--win", type=float, default=10.0); ap.add_argument("--hop", type=float, default=5.0); ap.add_argument("--fps", type=int, default=30)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
W, H = int(a.win * a.fps), int(a.hop * a.fps)

split = {}
with open(a.windows) as f:
    for r in csv.DictReader(f): split[r["participant"]] = r["split"]
def person(fid): return fid.split("_")[-1].rstrip("ABCDEFGH")

ids = sorted(os.listdir(a.pose))
by_sess = collections.defaultdict(list)
for i in ids: by_sess["_".join(i.split("_")[:3])].append(i)
pairs = [v for v in by_sess.values() if len(v) == 2]

def speech_mask(fid, T):
    m = np.zeros(T, bool)
    for line in open(os.path.join(a.pose, fid, "vad.jsonl")):
        d = json.loads(line); m[int(d["start"] * a.fps):int(np.ceil(d["end"] * a.fps))] = True
    return m

FLIP = R.from_euler("x", 180, degrees=True)
rows, n_valid_only = [], 0
for me, other in [p for pair in pairs for p in (pair, pair[::-1])]:
    valid = np.load(os.path.join(a.pose, me, "is_valid.npy"))
    T = len(valid)
    sm, so = speech_mask(me, T), speech_mask(other, T)
    for s in range(0, T - W + 1, H):
        if not valid[s:s + W].all(): continue
        n_valid_only += 1
        a_me, a_o = sm[s:s + W].mean(), so[s:s + W].mean()
        kind = "listen" if a_me < 0.1 and a_o > 0.5 else "speak" if a_me > 0.6 and a_o < 0.1 else None
        if kind not in a.kinds.split(","): continue
        rows.append(dict(idx=len(rows), file_id=me, participant=person(me), partner_id=other, split=split.get(person(me), "train"),
                         kind=kind, start_s=s / a.fps, me_speech=round(float(a_me), 3), partner_speech=round(float(a_o), 3)))
print(f"{len(pairs)} pairs, {n_valid_only} fully tracked windows, kept {len(rows)}", flush=True)

poses = np.lib.format.open_memmap(os.path.join(a.out, "chunks_poses.npy"), mode="w+", dtype=np.float16, shape=(len(rows), W, 55, 3))
cache = {}
for r in rows:
    fid = r["file_id"]
    if fid not in cache:
        cache.clear()
        d = {k: np.load(os.path.join(a.pose, fid, k + ".npy")) for k in ("global_orient", "body_pose", "left_hand_pose", "right_hand_pose")}
        go = (FLIP * R.from_rotvec(d["global_orient"])).as_rotvec().astype(np.float32)[:, None, :]
        z3 = np.zeros((len(go), 3, 3), np.float32)  # jaw, left eye, right eye
        cache[fid] = np.concatenate([go, d["body_pose"], z3, d["left_hand_pose"], d["right_hand_pose"]], 1)
    s = int(r["start_s"] * a.fps)
    poses[r["idx"]] = cache[fid][s:s + W]
poses.flush()
with open(os.path.join(a.out, "chunks.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
c = collections.Counter((r["split"], r["kind"]) for r in rows)
print({f"{k[0]}_{k[1]}": v for k, v in sorted(c.items())}, "hours", round(len(rows) * a.win / 3600, 1), flush=True)
