"""What did the style code learn? For every held-out clip the code from the clip's own motion, then per code dimension its spread,
the dials it lines up with (top three correlations) and how much of it a linear fit from all the dials explains (R^2); the leftover
is style the dials do not carry.
    AMUSE_CKPT=<ckpt> AMUSE_EXTRA="<trainer flags with --style-code K>" python code_names.py      # on the GPU machine from hf/amuse-lpdm in the amuse env"""
import os, numpy as np, torch
from pathlib import Path
src = open(Path(__file__).resolve().parent / "listen_score.py").read().split("idx_all = ")[0]
exec(compile(src, "listen_score_head", "exec"))
assert a.style_code and a.dial_source == "clip"
te = np.sort(te_idx)  # feats_of sorts its indices, so the code rows line up with the sorted order
with torch.no_grad():
    C = np.concatenate([den.encode(feats_of(te[i:i + 128])).cpu().numpy() for i in range(0, len(te), 128)])
Z = CLIPZ[te].cpu().numpy()
Z = np.nan_to_num(Z); X = np.concatenate([Z, np.ones((len(Z), 1))], 1)
print(f"style code: {C.shape[1]} dims on {len(C)} held-out clips, overall sd {C.std():.3f}")
for k in range(C.shape[1]):
    c = C[:, k]; r = np.array([np.corrcoef(c, Z[:, j])[0, 1] if Z[:, j].std() > 0 else 0 for j in range(Z.shape[1])]); top = np.argsort(-np.abs(r))[:3]
    w = np.linalg.lstsq(X, c, rcond=None)[0]; r2 = 1 - ((X @ w - c) ** 2).mean() / (c.var() + 1e-9)
    print(f"dim {k}: sd {c.std():.3f}  from all dials R^2 {r2:.2f}  lines up with " + ", ".join(f"{DIAL_NAMES[j]} {r[j]:+.2f}" for j in top), flush=True)
print("CODE_NAMES_DONE")
