# /// script
# dependencies = ["numpy", "scipy"]
# ///
"""Cut a fixed window around every human-annotated behavior moment for the text-conditioned diffuser.

Takes the annotated and still rows of the labeling dataset's windows.csv (one Seamless 3P-V sentence each), centers a
4 s window on the annotated moment, keeps it when every frame is tracked, and writes the poses in the same SMPL-X layout
as amuse_chunks.py so amuse_finetune.py reads the folder unchanged (chunks.csv, chunks_poses.npy) plus the sentences.

    uv run amuse_text_windows.py --pose ~/Documents/research/backbone_data/seamless_pose \
        --windows ~/Documents/research/backbone_data/seamless_windows/windows.csv --out ~/Documents/research/backbone_data/amuse_text
"""
import argparse, collections, csv, os
import numpy as np
from scipy.spatial.transform import Rotation as R

ap = argparse.ArgumentParser()
ap.add_argument("--pose", required=True); ap.add_argument("--windows", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--win", type=float, default=4.0); ap.add_argument("--fps", type=int, default=30)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
W = int(a.win * a.fps)

rows, skipped = [], collections.Counter()
valid_cache = {}
for r in sorted(csv.DictReader(open(a.windows)), key=lambda r: r["file_id"]):
    if r["kind"] not in ("annotated", "still") or not r["annotation"].strip(): skipped["no sentence"] += 1; continue
    fid = r["file_id"]
    if fid not in valid_cache: valid_cache[fid] = np.load(os.path.join(a.pose, fid, "is_valid.npy"))
    valid = valid_cache[fid]
    t0, t1 = (float(r["annot_start_s"]), float(r["annot_end_s"])) if r["annot_start_s"] else (float(r["start_s"]), float(r["end_s"]))
    s = int(np.clip(round((t0 + t1) / 2 * a.fps) - W // 2, 0, len(valid) - W))
    if not valid[s:s + W].all(): skipped["untracked"] += 1; continue
    rows.append(dict(idx=len(rows), file_id=fid, participant=r["participant"], split=r["split"], kind=r["kind"], start_s=s / a.fps,
                     categories=r["categories"], annotation=r["annotation"].strip()))
print(f"kept {len(rows)}, skipped {dict(skipped)}", flush=True)

FLIP = R.from_euler("x", 180, degrees=True)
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
    s = int(round(r["start_s"] * a.fps))
    poses[r["idx"]] = cache[fid][s:s + W]
poses.flush()
with open(os.path.join(a.out, "chunks.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(os.path.join(a.out, "sentences.txt"), "w") as f:
    f.write("\n".join(r["annotation"].replace("\n", " ") for r in rows) + "\n")
c = collections.Counter((r["split"], r["kind"]) for r in rows)
print({f"{k[0]}_{k[1]}": v for k, v in sorted(c.items())}, "people", len({r["participant"] for r in rows}), flush=True)
