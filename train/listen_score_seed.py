"""listen_score with the sampling seed from AMUSE_SEED (default 0, then identical to listen_score.py), to measure the metric's own noise.
Score a listener diffuser checkpoint for the research program: nod rate on 96 spread held-out chunks plus the motion
guards, real beside generated. Runs on the GPU machine from hf/amuse-lpdm in the amuse env, next to amuse_finetune.py.
    AMUSE_CKPT=<ckpt.pt> AMUSE_EXTRA="<extra trainer flags>" AMUSE_GUIDANCE=2.5 python listen_score.py
Prints one json line and SCORE_DONE."""
import json, os, sys, numpy as np, torch
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from scipy.signal import butter, sosfiltfilt, find_peaks, welch
H = Path.home()
sys.argv = [sys.argv[0], "--audio-root", str(H / "backbone/demo_models/amuse/hf/amuse-audio"), "--ft", str(H / "backbone/amuse_ft"), "--out", str(H / "backbone/amuse_ft/score_tmp"),
            "--arch", "wide", "--pred", "x0", "--demo", os.environ["AMUSE_CKPT"], "--demo-n", "0", "--batch", "16", "--guidance", os.environ.get("AMUSE_GUIDANCE", "2.5")]
sys.argv += os.environ.get("AMUSE_EXTRA", "").split()
src = open(Path(__file__).resolve().parent / "amuse_finetune.py").read().split("# ---- demo ----")[0]
exec(compile(src, "amuse_finetune_head", "exec"))
torch.set_grad_enabled(False); torch.manual_seed(int(os.environ.get("AMUSE_SEED", 0)))
ck = torch.load(a.demo); den.load_state_dict(ck["denoiser"]); den.eval()
SOS = butter(2, [1.0, 4.0], btype="band", fs=30, output="sos")
def head_pitch(aa): return (R.from_rotvec(aa[:, 12]) * R.from_rotvec(aa[:, 15])).as_euler("xyz", degrees=True)[:, 0]
def nod_events(p):
    bp = sosfiltfilt(SOS, p); pk, _ = find_peaks(np.abs(bp), height=1.5, distance=4); ev = 0; k = 0
    while k < len(pk):
        j = k
        while j + 1 < len(pk) and pk[j + 1] - pk[k] <= 30: j += 1
        if j - k >= 2: ev += 1
        k = j + 1
    return ev, float(np.abs(bp).max())
def speed(aa, j): return np.degrees((R.from_rotvec(aa[1:, j].reshape(-1, 3)) * R.from_rotvec(aa[:-1, j].reshape(-1, 3)).inv()).magnitude()).reshape(len(aa) - 1, -1)
def hf_frac(p):
    f, P = welch(np.diff(p), fs=30, nperseg=min(128, len(p) - 1)); return float(P[f > 4].sum() / max(P.sum(), 1e-9))
def measures(aa):
    p = head_pitch(aa); ev, amp = nod_events(p); body = speed(aa, slice(1, 22)); head = speed(aa, 15) + speed(aa, 12)
    return dict(nod=ev, amp=amp, head_speed=head.mean(), body_speed=body.mean(), still=(body.mean(1) < 0.1).mean(), hf=hf_frac(p))
idx_all = te_idx[::max(1, len(te_idx) // 96)][:96]
real, gen, jerr = [], [], []
for i in range(0, len(idx_all), a.batch):
    idx = idx_all[i:i + a.batch]; f = feats_of(idx); g = sample(conds_of(idx, 0.0), len(idx), a.guidance)
    for x, y in zip(to_aa(f), to_aa(g)):
        real.append(measures(x)); gen.append(measures(y)); jerr.append(head_metrics(x, y)[0])
m = lambda L, k: float(np.mean([d[k] for d in L]))
r = dict(score=m(gen, "nod"), real_nod=m(real, "nod"), head_speed_ratio=m(gen, "head_speed") / m(real, "head_speed"), body_speed_ratio=m(gen, "body_speed") / m(real, "body_speed"),
         still_gen=m(gen, "still"), still_real=m(real, "still"), amp_p99_gen=float(np.percentile([d["amp"] for d in gen], 99)), amp_p99_real=float(np.percentile([d["amp"] for d in real], 99)),
         hf_gen=m(gen, "hf"), hf_real=m(real, "hf"), joint_err=float(np.mean(jerr)), chunks_with_nod_gen=int(sum(d["nod"] > 0 for d in gen)), chunks_with_nod_real=int(sum(d["nod"] > 0 for d in real)))
if a.parts == "all":
    r["guards_ok"] = bool(0.7 <= r["head_speed_ratio"] <= 1.5 and 0.7 <= r["body_speed_ratio"] <= 1.5 and abs(r["still_gen"] - r["still_real"]) <= 0.15
                          and r["amp_p99_gen"] <= 2 * r["amp_p99_real"] and r["hf_gen"] <= 1.5 * r["hf_real"] and r["joint_err"] <= 20)
else:  # a parts model: the uncovered joints sit at identity, so only the head measures mean anything
    for k in ("body_speed_ratio", "still_gen", "still_real", "joint_err"): r[k] = None
    r["parts"] = a.parts; r["guards_ok"] = bool(0.7 <= r["head_speed_ratio"] <= 1.5 and r["amp_p99_gen"] <= 2 * r["amp_p99_real"] and r["hf_gen"] <= 1.5 * r["hf_real"])
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True); print("SCORE_DONE", flush=True)
