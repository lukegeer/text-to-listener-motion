"""Can the current vocabularies say motion they never saw? Each part's moves (normalized as in the trainer, the clip's own mean
removed) go through the part's vocabulary and back, for the held-out listening clips of the data the vocabulary was trained on and
for the listening clips of a second folder (new people). Per part and set: the error, how much of the size and the speed of the moves
is kept, fast moves per 10 s before and after (one threshold, the 85th percentile of the held-out real speed), and the share of clips
with an error above 95% of the held-out ones (0.05 when the new clips are no harder). The same on the busy clips, those moving more
than 90% of the held-out ones, and on the held-out clips weighted to be as busy as the new ones (20 bins of a clip's mean speed), which
separates "the new clips move more" from "the new clips move in ways the vocabulary cannot say". The first line per part repeats the training log's "vocabulary, held-out" numbers as a check.
Runs on the GPU machine from hf/amuse-lpdm in the amuse env, next to head_tokens.py.
    python vocab_check.py --ft ~/backbone/amuse_ft --new ~/backbone/amuse_more --tokens ~/backbone/amuse_ft/best_2026-12-02"""
import argparse, csv, math, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pytorch3d.transforms as p3d
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--ft", required=True); ap.add_argument("--new", required=True); ap.add_argument("--tokens", required=True)
a = ap.parse_args(); T, ND, dev = 300, 45, "cuda"; torch.set_grad_enabled(False)
exec(open(Path(__file__).resolve().parent / "head_tokens.py").read().split("# ---- models ----")[1].split("# ---- data ----")[0])  # VQ, PC, K, HOP
def load(d, split):  # the trainer's listening clips of one split
    d = Path(d).expanduser(); rows = list(csv.DictReader(open(d / "chunks.csv")))
    ok = np.load(d / "audio_feats.npz")["has_audio"] if (d / "audio_feats.npz").exists() else np.ones(len(rows), bool)
    return np.load(d / "chunks_poses.npy", mmap_mode="r"), np.array([int(r["idx"]) for r in rows if r["kind"] == "listen" and r["split"] == split and ok[int(r["idx"])]])
def r6(P, idx): return p3d.matrix_to_rotation_6d(p3d.axis_angle_to_matrix(torch.from_numpy(np.ascontiguousarray(P[idx])).to(dev).float())).reshape(len(idx), T, 330)  # raw_feats_of in amuse_finetune.py without the constant root
(P0, tr), (_, te), (P1, nw) = load(a.ft, "train"), load(a.ft, "test"), load(a.new, "train")
fs = torch.cat([r6(P0, tr[i:i + 200]) for i in range(0, 2000, 200)]).reshape(-1, 330); MU, SD = fs.mean(0), fs.std(0); SD = torch.where(SD < 1e-4, torch.ones_like(SD), SD.clamp(min=0.01)); del fs  # the trainer's normalization
sp = lambda s: F.avg_pool1d((s.diff(dim=1).pow(2).mean(-1).sqrt() * 30)[:, None], 5, 1, 2)[:, 0]
for part in ("head", "torso", "legs"):
    ck = torch.load(Path(a.tokens).expanduser() / (part + "_tokens.pt"), map_location=dev); C = PC[part]; vq = VQ(len(C), g=ck["G"]).to(dev); vq.load_state_dict(ck["vq"]); vq.eval()
    def sig(x, m):  # what the speed and the error are read from: head pitch in degrees (neck plus head, pitch_of in head_tokens.py), the moves themselves otherwise
        if part != "head": return x
        aa = p3d.matrix_to_axis_angle(p3d.rotation_6d_to_matrix(((x + m) * SD[C] + MU[C]).reshape(*x.shape[:2], 2, 6))); return torch.rad2deg(aa[..., 0, 0] + aa[..., 1, 0])[..., None]
    def run(P, idx):
        o = dict(e=[], dx=[], dr=[], sx=[], sr=[], vx=[], vr=[])
        for i in range(0, len(idx), 512):
            x = (r6(P, idx[i:i + 512])[..., C] - MU[C]) / SD[C]; m = x.mean(1, keepdim=True); x = x - m; r = vq.decode(vq.ids_of(x)); sx, sr = sig(x, m), sig(r, m)
            for k, v in zip(o, ((sx - sr).abs().mean((1, 2)), x.diff(dim=1).abs().mean((1, 2)), r.diff(dim=1).abs().mean((1, 2)), x.std(1).mean(-1), r.std(1).mean(-1), sp(sx), sp(sr))): o[k].append(v.cpu().numpy())
        return {k: np.concatenate(v) for k, v in o.items()}
    H, N = run(P0, te), run(P1, nw); th, e95, busy = np.percentile(H["vx"], 85), np.percentile(H["e"], 95), np.percentile(H["vx"].mean(1), 90)
    print("%s, first 512 held-out as in the training log: error %.2f, speed ratio %.2f, move size kept %.2f" % (part, H["e"][:512].mean(), H["dr"][:512].mean() / H["dx"][:512].mean(), H["sr"][:512].mean() / H["sx"][:512].mean()), flush=True)
    def q99(v, w): f = v.ravel(); o = np.argsort(f); c = np.cumsum(np.repeat(w, v.shape[1])[o]); return f[o][np.searchsorted(c, 0.99 * c[-1])]
    def row(name, d, w):  # w: a weight per clip
        A = lambda v: np.average(v, weights=w); fast = lambda v: A(((v[:, 1:] > th) & (v[:, :-1] <= th)).sum(1))
        print("%-5s %-28s %6d clips (%.3f) | error %.3f | size kept %.2f | speed kept %.2f | fast moves per 10 s %.1f real, %.1f after | speed mean %.2f, p99 %.2f real, %.2f after | error above 95%% of held-out %.3f" % (part, name, (w > 0).sum(), (w > 0).mean(), A(d["e"]),
              A(d["sr"]) / A(d["sx"]), A(d["dr"]) / A(d["dx"]), fast(d["vx"]), fast(d["vr"]), A(d["vx"].mean(1)), q99(d["vx"], w), q99(d["vr"], w), A(d["e"] > e95)), flush=True)
    edges = np.percentile(H["vx"].mean(1), np.arange(5, 100, 5)); bh, bn = np.digitize(H["vx"].mean(1), edges), np.digitize(N["vx"].mean(1), edges)  # 20 activity bins of the held-out clips
    row("held-out", H, np.ones(len(te))); row("held-out busy", H, (H["vx"].mean(1) > busy) * 1.0); row("held-out as busy as new", H, (np.bincount(bn, minlength=20) / len(bn) * 20)[bh])  # the last: held-out clips weighted to the new clips' activity
    row("new", N, np.ones(len(nw))); row("new busy", N, (N["vx"].mean(1) > busy) * 1.0)
print("VOCAB_CHECK_DONE")
