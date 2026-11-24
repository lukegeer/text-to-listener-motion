"""Commanded vs realized dials on held-out people. For every test person: generate 8 listen chunks with their audio and
their dials (no person token, they were never seen), measure the six dials on the generated motion, and correlate across
people with the dials measured on their real motion. Then a sweep: 16 held-out chunks, one dial at -2, 0, +2 std, the
others at the person's values; does the realized dial move with the commanded one? Writes a json.
    python persona_eval.py <checkpoint> <persona|text|plain> <out.json>      # from hf/amuse-lpdm in the amuse env; text = --dial-text models (flags in AMUSE_EXTRA), the sweep rewrites the sentence"""
import os, sys, json, numpy as np, torch
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from scipy.signal import butter, sosfiltfilt, find_peaks
H = Path.home(); ckpt, mode, out_json = sys.argv[1], sys.argv[2], sys.argv[3]; pmode = sys.argv[4] if len(sys.argv) > 4 else "both"
sys.argv = [sys.argv[0], "--audio-root", str(H / "backbone/demo_models/amuse/hf/amuse-audio"), "--ft", str(H / "backbone/amuse_ft"),
            "--out", str(H / "backbone/amuse_ft/persona_eval"), "--arch", "wide", "--pred", "x0", "--demo", ckpt, "--demo-n", "0", "--batch", "16"] + (["--persona", "--persona-mode", pmode] if mode == "persona" else [])
sys.argv += os.environ.get("AMUSE_EXTRA", "").split()  # extra trainer flags, e.g. --frame-audio
src = open(Path(__file__).resolve().parent / "amuse_finetune.py").read().split("# ---- demo ----")[0]
exec(compile(src, "amuse_finetune_head", "exec"))
torch.set_grad_enabled(False); torch.manual_seed(0)
ck = torch.load(a.demo); den.load_state_dict(ck["denoiser"]); den.eval()
sos = butter(2, [1.0, 4.0], btype="band", fs=30, output="sos")
def speed(aa): r = R.from_rotvec(aa); return np.degrees((r[1:] * r[:-1].inv()).magnitude())
def nods(aa):
    p = (R.from_rotvec(aa[:, 12]) * R.from_rotvec(aa[:, 15])).as_euler("xyz", degrees=True)[:, 0]; bp = sosfiltfilt(sos, p)
    pk, _ = find_peaks(np.abs(bp), height=1.5, distance=4); ev = k = 0
    while k < len(pk):
        j = k
        while j + 1 < len(pk) and pk[j + 1] - pk[k] <= 30: j += 1
        if j - k >= 2: ev += 1
        k = j + 1
    return ev
NAMES = ["head_speed", "nod_rate", "body_speed", "arm_speed", "stillness", "spine_speed"]
def dials_of(aa):
    body = np.mean([speed(aa[:, j]) for j in range(1, 22)], 0)
    return np.array([(speed(aa[:, 12]) + speed(aa[:, 15])).mean(), nods(aa), body.mean(), np.mean([speed(aa[:, j]).mean() for j in range(16, 22)]), (body < 0.1).mean(), np.mean([speed(aa[:, j]).mean() for j in (3, 6, 9)])])
import csv
dr = {r["participant"]: r for r in csv.DictReader(open(Path(a.ft) / "dials.csv"))}
MEAN = np.array([np.mean([float(r[n]) for r in dr.values()]) for n in NAMES]); STD = np.array([np.std([float(r[n]) for r in dr.values()]) for n in NAMES])
LASTZ = []  # the last generated feature tensor, for the per-clip statistics
def gen(idx, dial_override=None):
    c = conds_of(idx, 0.0)
    if dial_override is not None:
        d = torch.as_tensor(dial_override, dtype=torch.float32, device=dev).expand(len(idx), -1).clone()
        if a.dial_text: c[6] = embed([sentence_of(z) for z in d.cpu().numpy()])
        else: c[4] = d
    z = sample(c, len(idx), a.guidance); LASTZ[:] = [z]
    return to_aa(z)
def zstats(z): return ((stats_of(z) - torch.from_numpy(TMU).to(dev).float()) / torch.from_numpy(TSD).to(dev).float()).cpu().numpy()  # (B, NS) z-scored motion statistics
# 1. commanded vs realized across held-out people
by_p = {}
for i in te_idx: by_p.setdefault(rows[i]["participant"], []).append(i)
people = sorted(p for p in by_p if len(by_p[p]) >= 8); real, made = [], []
for p in people:
    idx = np.array(by_p[p][:8]); g = gen(idx)
    real.append([float(dr[p][n]) for n in NAMES]); made.append(np.mean([dials_of(x) for x in g], 0))
real, made = np.array(real), np.array(made)
corr = {n: float(np.corrcoef(real[:, k], made[:, k])[0, 1]) for k, n in enumerate(NAMES)}
print(mode, "held-out people", len(people)); print("commanded vs realized correlation across people:", {k: round(v, 2) for k, v in corr.items()})
print("realized mean / real mean:", {n: "%.2f/%.2f" % (made[:, k].mean(), real[:, k].mean()) for k, n in enumerate(NAMES)}, flush=True)
res = dict(mode=mode, ckpt=ckpt, people=people, corr=corr, real=real.tolist(), made=made.tolist())
if a.dial_source == "clip":  # the same across people for every clip dial: the person's mean commanded z against the mean realized z of their generated clips
    cz, rz = [], []
    for p in people:
        idx = np.array(by_p[p][:8]); gen(idx); cz.append(CLIPZ[idx].cpu().numpy()[:, :NS].mean(0)); rz.append(zstats(LASTZ[0]).mean(0))
    cz, rz = np.array(cz), np.array(rz); ccorr = {n: round(float(np.corrcoef(cz[:, k], rz[:, k])[0, 1]), 2) for k, n in enumerate(STAT_NAMES)}
    print("clip dials, commanded vs realized z across people:", ccorr, flush=True); res["clip_corr"] = ccorr
    # trait and residual: the person's mean dials over all their held-out chunks is the trait; generate their 8 clips at the trait alone (residual 0)
    # and at the trait plus a residual borrowed from a random real clip of another person; does the realized mean still track the trait?
    rng = np.random.default_rng(0); allz = CLIPZ[te_idx].cpu().numpy(); traits = {p: CLIPZ[np.array(by_p[p])].cpu().numpy().mean(0) for p in people}
    pool = allz - np.array([traits.get(rows[i]["participant"], allz.mean(0)) for i in te_idx])  # real residuals
    for tag, resid in (("trait_only", False), ("trait_plus_residual", True)):
        tz, rz = [], []
        for p in people:
            idx = np.array(by_p[p][:8]); d = np.tile(traits[p], (len(idx), 1)) + (pool[rng.integers(0, len(pool), len(idx))] if resid else 0)
            gen(idx, torch.from_numpy(d.astype(np.float32))); tz.append(traits[p][:NS]); rz.append(zstats(LASTZ[0]).mean(0))
        tz, rz = np.array(tz), np.array(rz); tc = {n: round(float(np.corrcoef(tz[:, k], rz[:, k])[0, 1]), 2) for k, n in enumerate(STAT_NAMES)}
        near = (np.linalg.norm(rz[:, None] - tz[None], axis=-1).argmin(1) == np.arange(len(people))).mean()  # nearest trait among the held-out people
        print(tag, "commanded trait vs realized z across people:", tc, "nearest-trait identification %.2f (chance %.2f)" % (near, 1 / len(people)), flush=True); res[tag] = dict(corr=tc, ident=float(near))
# 2. dial sweep on 16 held-out chunks
if mode != "plain":
    idx = te_idx[::max(1, len(te_idx) // 16)][:16]; base = conds_of(idx, 0.0)[4].cpu().numpy(); sweep = {}
    if a.dial_source == "clip":  # every clip dial: the same statistic realized (raw units), plus head speed and detector nods for the dials that are not motion statistics
        for k, n in enumerate(DIAL_NAMES):
            vals, hs, nd = [], [], []
            for lv in (-2.0, 0.0, 2.0):
                d = base.copy(); d[:, k] = lv
                g = gen(idx, torch.from_numpy(d)); st = stats_of(LASTZ[0]).cpu().numpy()
                vals.append(float(st[:, k].mean()) if k < NS else float("nan")); hs.append(float(st[:, 0].mean())); nd.append(float(np.mean([nods(x) for x in g])))
            sweep[n] = dict(own=vals, head_speed=hs, nods=nd)
            own = "realized %s %s (clips mean %.3f, std %.3f)" % (n, ["%.3f" % v for v in vals], TMU[k], TSD[k]) if k < NS else "(not a motion statistic)"
            print("sweep", n, "commanded -2/0/+2 std ->", own, "| head_speed", ["%.3f" % v for v in hs], "nods", ["%.3f" % v for v in nd], flush=True)
    else:
        for k, n in enumerate(NAMES[:base.shape[1]]):
            vals = []
            for lv in (-2.0, 0.0, 2.0):
                d = base.copy(); d[:, k] = lv
                g = gen(idx, torch.from_numpy(d)); vals.append(float(np.mean([dials_of(x)[k] for x in g])))
            sweep[n] = vals; print("sweep", n, "commanded -2/0/+2 std -> realized", ["%.3f" % v for v in vals], "(people mean %.3f, std %.3f)" % (MEAN[k], STD[k]), flush=True)
    res["sweep"] = sweep
json.dump(res, open(out_json, "w"), indent=1); print("EVAL_DONE", flush=True)
