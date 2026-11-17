"""Dial sweep with guidance on the dials alone: the unconditional pass keeps the audio and person token and only zeroes the
dials, so the guidance scale amplifies what the dials token does. 16 held-out chunks, dial at -2 / +2 std, scales 2.5 and 6.
    python dial_guide.py <checkpoint>      # from hf/amuse-lpdm in the amuse env"""
import os, sys, numpy as np, torch
from scipy.spatial.transform import Rotation as R
from scipy.signal import butter, sosfiltfilt, find_peaks
from pathlib import Path
H = Path.home(); ckpt = sys.argv[1]; pmode = sys.argv[2] if len(sys.argv) > 2 else "both"
sys.argv = [sys.argv[0], "--audio-root", str(H / "backbone/demo_models/amuse/hf/amuse-audio"), "--ft", str(H / "backbone/amuse_ft"),
            "--out", str(H / "backbone/amuse_ft/persona_eval"), "--arch", "wide", "--pred", "x0", "--demo", ckpt, "--demo-n", "0", "--batch", "16", "--persona", "--persona-mode", pmode]
sys.argv += os.environ.get("AMUSE_EXTRA", "").split()  # extra trainer flags, e.g. --frame-audio
src = open(Path(__file__).resolve().parent / "amuse_finetune.py").read().split("# ---- demo ----")[0]
exec(compile(src, "amuse_finetune_head", "exec"))
ev = open(Path(__file__).resolve().parent / "persona_eval.py").read()
exec(compile(ev[ev.index("sos = butter"):ev.index("import csv")], "dials_fns", "exec"))
torch.set_grad_enabled(False); torch.manual_seed(0)
ck = torch.load(a.demo); den.load_state_dict(ck["denoiser"]); den.eval()
def sample_dials(c, B, g):
    ddim.set_timesteps(model.num_inference_timesteps); z = torch.randn(B, T, 333, device=dev); u = list(c); u[4] = torch.zeros_like(c[4])
    for t in ddim.timesteps.to(dev):
        e_c = den(sample=z, timestep=t, con_hidden=c[0], emo_hidden=c[1], sty_hidden=c[2], lengths=[T] * B, **kw(c))[0]
        e_u = den(sample=z, timestep=t, con_hidden=u[0], emo_hidden=u[1], sty_hidden=u[2], lengths=[T] * B, **kw(u))[0]
        o = ddim.step(e_u + g * (e_c - e_u), t, z, eta=0.0); z = o.prev_sample
    return to_aa(o.pred_original_sample)
idx = te_idx[::max(1, len(te_idx) // 16)][:16]; base = conds_of(idx, 0.0)
for g in (2.5, 6.0):
    for k, n in enumerate(NAMES):
        vals = []
        for lv in (-2.0, 2.0):
            c = list(base); d = c[4].clone(); d[:, k] = lv; c[4] = d
            vals.append(float(np.mean([dials_of(x)[k] for x in sample_dials(c, len(idx), g)])))
        print("guide %.1f %-12s commanded -2 -> +2 std: realized %.3f -> %.3f" % (g, n, *vals), flush=True)
print("GUIDE_DONE", flush=True)
