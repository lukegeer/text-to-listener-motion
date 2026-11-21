"""Demo clips on held-out chunks where the real listener nods: scan the held-out chunks with listen_score's nod detector,
take the --n chunks with the most real nod events (one per recording), and write gt plus gen npz (amuse_finetune.py --demo
layout) for each checkpoint into <out>/<name>/. Runs on the GPU machine from hf/amuse-lpdm in the amuse env.
    AMUSE_CKPTS="ep190=<ckpt> ep200=<ckpt>" AMUSE_OUT=<dir> AMUSE_EXTRA="<flags>" python demo_nods.py"""
import os, sys, numpy as np, torch
from pathlib import Path
H = Path.home(); ckpts = [c.split("=", 1) for c in os.environ["AMUSE_CKPTS"].split()]; OUT = Path(os.environ["AMUSE_OUT"]); N = int(os.environ.get("AMUSE_N", 8))
os.environ["AMUSE_CKPT"] = ckpts[0][1]
src = open(Path(__file__).resolve().parent / "listen_score.py").read().split("idx_all = ")[0]
exec(compile(src, "listen_score_head", "exec"))
ev = []
for i in range(0, len(te_idx), 64):
    idx = te_idx[i:i + 64]
    for j, x in zip(idx, to_aa(feats_of(idx))): ev.append((nod_events(head_pitch(x))[0], j))
ev.sort(key=lambda t: -t[0]); pick, seen = [], set()
for e, j in ev:
    if rows[j]["file_id"] in seen: continue
    seen.add(rows[j]["file_id"]); pick.append(j)
    if len(pick) == N: break
pick = np.array(pick); print("picked", [(rows[j]["file_id"], rows[j]["start_s"], e) for e, j in ev if j in set(pick)], flush=True)
def dump(d, name, arr, idx):
    for k, i in enumerate(np.sort(idx)):
        r = rows[i]
        np.savez(d / f"{r['file_id']}_{int(float(r['start_s'])):04d}_{name}.npz", betas=np.zeros(300, np.float32), poses=arr[k].reshape(T, 165).astype(np.float32),
                 expressions=np.zeros((T, 100), np.float32), trans=np.tile([0, 1.28, 0], (T, 1)).astype(np.float32), model="smplx2020", gender="neutral", mocap_frame_rate=30)
f = feats_of(pick)
for name, path in ckpts:
    d = OUT / name; d.mkdir(parents=True, exist_ok=True)
    den.load_state_dict(torch.load(path)["denoiser"]); den.eval(); torch.manual_seed(0)
    g = sample(conds_of(pick, 0.0), len(pick), a.guidance)
    full = poses[np.sort(pick)].astype(np.float32); dump(d, "gt", full, pick); dump(d, "gen", to_aa(g, full), pick)
    print(name, "nods real/gen per clip", [(nod_events(head_pitch(x))[0], nod_events(head_pitch(y))[0]) for x, y in zip(to_aa(f), to_aa(g))], flush=True)
print("DEMO_NODS_DONE", flush=True)
