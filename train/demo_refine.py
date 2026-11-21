"""Two-stage demo: the backbone's own generated clips (demo_nods.py output, <in>/<id>_gen.npz, with <id>_gt.npz beside them)
are low-passed into coarse motion, and the refine model (amuse_finetune.py --coarse) adds the detail under commanded dials:
the clip's own person dials, then one dial set to -2 and +2 std. Writes <out>/<tag>/<id>_{gt,gen}.npz per setting.
Runs on the GPU machine from hf/amuse-lpdm in the amuse env.
    AMUSE_CKPT=<refine.pt> AMUSE_EXTRA="--parts head --persona --persona-mode dials --no-audio --coarse 1" AMUSE_IN=<dir> AMUSE_OUT=<dir> AMUSE_DIAL=nod_rate python demo_refine.py"""
import os, numpy as np, torch
from pathlib import Path
IN, OUT, DIAL = Path(os.environ["AMUSE_IN"]), Path(os.environ["AMUSE_OUT"]), os.environ.get("AMUSE_DIAL", "nod_rate")
src = open(Path(__file__).resolve().parent / "listen_score.py").read().split("idx_all = ")[0]
exec(compile(src, "listen_score_head", "exec"))
NAMES = ["head_speed", "nod_rate", "body_speed", "arm_speed", "stillness", "spine_speed"]; K = NAMES.index(DIAL)
by_id = {f"{r['file_id']}_{int(float(r['start_s'])):04d}": i for i, r in enumerate(rows)}
ids = sorted(p.name[:-8] for p in IN.glob("*_gen.npz")); idx = np.array([by_id[i] for i in ids]); order = np.argsort(idx)
ids = [ids[k] for k in order]; idx = idx[order]
def feats_of_poses(aa):  # (B,T,55,3) axis-angle numpy -> normalized (B,T,NF) like feats_of
    r6 = p3d.matrix_to_rotation_6d(p3d.axis_angle_to_matrix(torch.from_numpy(aa[:, :, JOINTS]).to(dev).float())).reshape(len(aa), T, 6 * len(JOINTS))
    return (r6 - MU) / SD
back = np.stack([np.load(IN / f"{i}_gen.npz", allow_pickle=True)["poses"].reshape(T, 55, 3) for i in ids]).astype(np.float32)
full = np.stack([np.load(IN / f"{i}_gt.npz", allow_pickle=True)["poses"].reshape(T, 55, 3) for i in ids]).astype(np.float32)
c = conds_of(idx, 0.0); c[8] = coarse_of(feats_of_poses(back))  # coarse from the backbone, not from the real clip
def dump(d, name, arr):
    d.mkdir(parents=True, exist_ok=True)
    for k, i in enumerate(ids):
        np.savez(d / f"{i}_{name}.npz", betas=np.zeros(300, np.float32), poses=arr[k].reshape(T, 165).astype(np.float32), expressions=np.zeros((T, 100), np.float32),
                 trans=np.tile([0, 1.28, 0], (T, 1)).astype(np.float32), model="smplx2020", gender="neutral", mocap_frame_rate=30)
for tag, lv in (("own", None), (f"{DIAL}_minus2", -2.0), (f"{DIAL}_plus2", 2.0)):
    cc = list(c)
    if lv is not None: cc[4] = c[4].clone(); cc[4][:, K] = lv
    torch.manual_seed(0); g = to_aa(sample(cc, len(idx), a.guidance), full)
    dump(OUT / tag, "gt", full); dump(OUT / tag, "gen", g)
    print(tag, "nods real/backbone/refined per clip", [(nod_events(head_pitch(x))[0], nod_events(head_pitch(y))[0], nod_events(head_pitch(z))[0]) for x, y, z in zip(full, back, g)], flush=True)
print("DEMO_REFINE_DONE", flush=True)
