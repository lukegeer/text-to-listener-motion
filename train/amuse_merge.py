"""Join two chunk folders into one training folder: chunks.csv (the second folder's rows renumbered after the first's),
chunks_poses.npy, audio_feats.npz and frame_audio.npy end to end, movement/ as links to both folders' files, dials.csv from the
first. The first folder's rows keep their indices, so the trainer's normalization (from its first 2,000 training chunks) and, with
--stats-rows <rows of the first folder>, its dial statistics stay exactly what the models trained on the first folder saw.
Runs on the GPU machine in the amuse env:
    python amuse_merge.py ~/backbone/amuse_ft ~/backbone/amuse_more ~/backbone/amuse_all"""
import csv, os, shutil, sys, numpy as np
from pathlib import Path
A, B, O = (Path(p).expanduser().resolve() for p in sys.argv[1:4]); O.mkdir(parents=True, exist_ok=True)
ra, rb = (list(csv.DictReader(open(d / "chunks.csv"))) for d in (A, B))
for r in rb: r["idx"] = int(r["idx"]) + len(ra)
with open(O / "chunks.csv", "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(ra[0])); w.writeheader(); w.writerows(ra + rb)
for name in ("chunks_poses.npy", "frame_audio.npy"):
    a, b = (np.load(d / name, mmap_mode="r") for d in (A, B)); assert len(a) == len(ra) and len(b) == len(rb) and a.dtype == b.dtype, name
    out = np.lib.format.open_memmap(O / name, mode="w+", dtype=a.dtype, shape=(len(a) + len(b),) + a.shape[1:])
    for src, o in ((a, 0), (b, len(a))):
        for i in range(0, len(src), 2000): blk = src[i:i + 2000]; out[o + i:o + i + len(blk)] = blk
    out.flush(); del out
fa, fb = (np.load(d / "audio_feats.npz") for d in (A, B)); np.savez(O / "audio_feats.npz", **{k: np.concatenate([fa[k], fb[k]]) for k in fa.files})
for k in ("is_valid", "emotion_valence", "emotion_arousal"):
    (O / "movement" / k).mkdir(parents=True, exist_ok=True)
    for d in (A, B):
        for p in (d / "movement" / k).glob("*.npy"):
            if not (O / "movement" / k / p.name).exists(): os.symlink(p, O / "movement" / k / p.name)
shutil.copy(A / "dials.csv", O / "dials.csv")
print("MERGE_DONE", len(ra), "+", len(rb), "rows in", O, "- pass --stats-rows", len(ra), flush=True)
