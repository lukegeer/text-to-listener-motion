"""Does the text-conditioned behavior diffuser follow the sentence? Three checks on the held-out windows.
1. Denoising loss with the real sentence, no sentence, a shuffled sentence, no dials, at three noise levels.
2. Generate one clip per held-out sentence and measure head and body behaviors; compare windows whose sentence has a
   category against windows without it, for real and generated clips side by side.
Usage: AMUSE_CKPT=<ckpt> python text_eval.py"""
import os, sys, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from scipy.signal import butter, sosfiltfilt, find_peaks
H = Path.home()
sys.argv = [sys.argv[0], "--audio-root", str(H / "backbone/demo_models/amuse/hf/amuse-audio"), "--ft", str(H / "backbone/amuse_text"), "--out", str(H / "backbone/amuse_ft/persona_eval"),
            "--arch", "wide", "--pred", "x0", "--demo", os.environ["AMUSE_CKPT"], "--demo-n", "0", "--batch", "32", "--persona", "--persona-mode", "dials", "--text", "--frames", "120", "--kinds", "annotated,still"] + os.environ.get("AMUSE_EXTRA", "").split()
src = open(Path(__file__).resolve().parent / "amuse_finetune.py").read().split("# ---- demo ----")[0]
exec(compile(src, "amuse_finetune_head", "exec"))
torch.set_grad_enabled(False); torch.manual_seed(0)
ck = torch.load(a.demo); den.load_state_dict(ck["denoiser"]); den.eval()
idx_all = np.sort(te_idx)

def loss(variant, tt):
    tot = 0.0
    for i in range(0, len(idx_all), 32):
        idx = idx_all[i:i + 32]; f = feats_of(idx); B = len(idx); c = conds_of(idx, 0.0)
        g = torch.Generator(device=dev).manual_seed(i); noise = torch.randn(f.shape, device=dev, generator=g); t = torch.full((B,), tt, device=dev, dtype=torch.long)
        if variant == "no text": c[6] = torch.zeros_like(c[6])
        if variant == "shuffled text": c[6] = c[6].roll(1, 0)
        if variant == "no dials": c[4] = torch.zeros_like(c[4])
        pred = den(sample=train_sched.add_noise(f, noise, t), timestep=t, con_hidden=c[0], emo_hidden=c[1], sty_hidden=c[2], lengths=[T] * B, **kw(c))[0]
        tot += F.mse_loss(pred, f).item() * B
    return tot / len(idx_all)
for tt in (100, 400, 800):
    print("t=%d  " % tt + "  ".join("%s %.4f" % (v, loss(v, tt)) for v in ("full", "no text", "shuffled text", "no dials")), flush=True)

SOS = butter(2, [1, 4], btype="band", fs=30, output="sos")
def events(sig):  # oscillation events: >=3 half-cycle peaks above 1.5 deg within 1 s
    bp = sosfiltfilt(SOS, sig); pk, _ = find_peaks(np.abs(bp), height=1.5, distance=4)
    n, i = 0, 0
    while i + 2 < len(pk):
        if pk[i + 2] - pk[i] <= 30: n += 1; i += 3
        else: i += 1
    return n
def measures(x):  # (120,55,3) axis-angle -> dict
    head = (R.from_rotvec(x[:, 12]) * R.from_rotvec(x[:, 15])).as_euler("xyz", degrees=True)
    sp = lambda j: np.degrees((R.from_rotvec(x[1:, j].reshape(-1, 3)) * R.from_rotvec(x[:-1, j].reshape(-1, 3)).inv()).magnitude()).reshape(len(x) - 1, -1)
    body, arm = sp(slice(1, 22)), sp(slice(16, 22))
    return dict(nod=events(head[:, 0]), shake=events(head[:, 1]), tilt=np.ptp(head[:, 2]), down=np.ptp(head[:, 0]),
                arm_speed=arm.mean(), body_speed=body.mean(), still=(body.mean(1) < 0.1).mean())
real, gen = [], []
for i in range(0, len(idx_all), 32):
    idx = idx_all[i:i + 32]; f = feats_of(idx); B = len(idx)
    real += [measures(x) for x in to_aa(f)]; gen += [measures(x) for x in to_aa(sample(conds_of(idx, 0.0), B, a.guidance))]
cats = [set(rows[i]["categories"].split("|")) if rows[i]["categories"] else set() for i in idx_all]
print("%-12s %-10s %6s | %8s %8s | %8s %8s" % ("category", "measure", "n", "real+", "real-", "gen+", "gen-"))
for cat, m in (("NOD", "nod"), ("HEAD_SHAKE", "shake"), ("HEAD_TILT", "tilt"), ("HEAD_DOWN", "down"), ("HANDS_RAISE", "arm_speed"), ("GESTURE_UNSPECIFIED", "arm_speed"), ("STILL", "still"), ("STILL", "body_speed")):
    has = np.array([cat in c for c in cats])
    if cat == "STILL": has = has | np.array([rows[i]["kind"] == "still" for i in idx_all])
    r, g = np.array([d[m] for d in real]), np.array([d[m] for d in gen])
    print("%-12s %-10s %6d | %8.3f %8.3f | %8.3f %8.3f" % (cat, m, has.sum(), r[has].mean(), r[~has].mean(), g[has].mean(), g[~has].mean()), flush=True)
print("overall nod/clip real %.3f gen %.3f, body_speed real %.3f gen %.3f" % (np.mean([d["nod"] for d in real]), np.mean([d["nod"] for d in gen]), np.mean([d["body_speed"] for d in real]), np.mean([d["body_speed"] for d in gen])))
print("TEXT_EVAL_DONE", flush=True)
