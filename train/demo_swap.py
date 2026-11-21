"""Does the head model read the partner's audio? The same held-out nod clips as demo_nods.py, generated once with the
clip's own partner audio and once with the audio of the next clip in the batch (same noise seed), then the second of every
real and generated nod event per clip, the gap from each real nod to the nearest generated one, and how far the two
generations are apart (0 means the audio changed nothing). Runs on the GPU machine from hf/amuse-lpdm in the amuse env.
    AMUSE_CKPT=<ckpt> AMUSE_EXTRA="--parts head" python demo_swap.py"""
import os, numpy as np, torch
from pathlib import Path
from scipy.signal import sosfiltfilt, find_peaks
N = int(os.environ.get("AMUSE_N", 8))
src = open(Path(__file__).resolve().parent / "listen_score.py").read().split("idx_all = ")[0]
exec(compile(src, "listen_score_head", "exec"))
def nod_times(p):  # start second of every nod event, same rule as nod_events
    bp = sosfiltfilt(SOS, p); pk, _ = find_peaks(np.abs(bp), height=1.5, distance=4); out = []; k = 0
    while k < len(pk):
        j = k
        while j + 1 < len(pk) and pk[j + 1] - pk[k] <= 30: j += 1
        if j - k >= 2: out.append(round(pk[k] / 30, 1))
        k = j + 1
    return out
ev = []
for i in range(0, len(te_idx), 64):
    idx = te_idx[i:i + 64]
    for j, x in zip(idx, to_aa(feats_of(idx))): ev.append((nod_events(head_pitch(x))[0], j))
ev.sort(key=lambda t: -t[0]); pick, seen = [], set()
for e, j in ev:
    if rows[j]["file_id"] in seen: continue
    seen.add(rows[j]["file_id"]); pick.append(j)
    if len(pick) == N: break
pick = np.sort(np.array(pick))
den.load_state_dict(torch.load(os.environ["AMUSE_CKPT"])["denoiser"]); den.eval()
c = conds_of(pick, 0.0)
sw = [x.roll(1, 0) for x in c[:3]] + c[3:5] + [c[5].roll(1, 0)] + c[6:]  # partner audio (con, emo, sty, per-frame) from the next clip
torch.manual_seed(0); g_right = sample(c, len(pick), a.guidance)
torch.manual_seed(0); g_wrong = sample(sw, len(pick), a.guidance)
real = to_aa(feats_of(pick)); right = to_aa(g_right); wrong = to_aa(g_wrong)
gap = lambda r, g: [min(abs(t - s) for s in g) if g else None for t in r]
allg = dict(right=[], wrong=[])
for k, i in enumerate(pick):
    pr, pR, pW = head_pitch(real[k]), head_pitch(right[k]), head_pitch(wrong[k])
    tr, tR, tW = nod_times(pr), nod_times(pR), nod_times(pW)
    allg["right"] += [x for x in gap(tr, tR) if x is not None]; allg["wrong"] += [x for x in gap(tr, tW) if x is not None]
    print(f"{rows[i]['file_id']}_{int(float(rows[i]['start_s'])):04d}  real {tr}  right audio {tR}  wrong audio {tW}  "
          f"right-vs-wrong pitch diff {np.abs(pR - pW).mean():.2f} deg  real-vs-right {np.abs(pr - pR).mean():.2f} deg", flush=True)
np.savez(os.environ.get("AMUSE_PITCH_OUT", "swap_pitch.npz"), ids=np.array([f"{rows[i]['file_id']}_{int(float(rows[i]['start_s'])):04d}" for i in pick]), real=np.stack([head_pitch(x) for x in real]), right=np.stack([head_pitch(x) for x in right]), wrong=np.stack([head_pitch(x) for x in wrong]))
for k, v in allg.items(): print(f"{k} audio: nearest generated nod to each real nod, median gap {np.median(v):.1f} s over {len(v)} real nods, within 0.5 s {np.mean(np.array(v) <= 0.5):.2f}")
print("DEMO_SWAP_DONE", flush=True)
