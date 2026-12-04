"""Can the vocabularies say motion they never saw? Each part's moves (normalized as in the trainer, the clip's own mean removed) go
through the part's vocabulary and back, for the held-out listening clips of the data the vocabulary was trained on and for the
listening clips of a second folder, only its people who are not in the first folder's training clips. Per part and set: the error, how
much of the size and the speed of the moves is kept, fast moves per 10 s before and after (one threshold, the 85th percentile of the
held-out real speed), and the share of clips with an error above 95% of the held-out ones (0.05 when the new clips are no harder). The
same on the busy clips, those moving more than 90% of the held-out ones, and on the held-out clips weighted to be as busy as the new
ones (20 bins of a clip's mean speed), which separates "the new clips move more" from "the new clips move in ways the vocabulary cannot
say". The first line per part repeats the training log's "vocabulary, held-out" numbers as a check.
--train old|both first trains the three vocabularies with stage 1 of head_tokens.py (--steps) on the trainer's training clips, with
both also on the second folder's, and saves them to --tokens as <part>_tokens.pt (vocabulary only, no generator). --holdout N keeps
every Nth new person out of that training and makes those people the new set of the check. --parts head,legs trains only those
parts and reads the others from --tokens; --g head=2,legs=4 sets the codes per slot (saved: head 1, torso 8, legs 1) and --k the entries
per vocabulary (saved: 512). --dump <dir> writes six of the new set's
clips, from busy to quiet heads, as npz for render_npz_hq.py: the real clip under real/ and the clip said in the three vocabularies
under the name of the --tokens folder.
Runs on the GPU machine from hf/amuse-lpdm in the amuse env, next to head_tokens.py.
    python vocab_check.py --ft ~/backbone/amuse_ft --new ~/backbone/amuse_more --tokens ~/backbone/amuse_ft/best_2026-12-02
    python vocab_check.py --ft ~/backbone/amuse_ft --new ~/backbone/amuse_more --tokens ~/backbone/amuse_more/vocab_both --train both --holdout 10"""
import argparse, csv, math, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pytorch3d.transforms as p3d
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--ft", required=True); ap.add_argument("--new", required=True); ap.add_argument("--tokens", required=True)
ap.add_argument("--train", default="", choices=["", "old", "both"]); ap.add_argument("--holdout", type=int, default=0); ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--dump", default="")
ap.add_argument("--parts", default="head,torso,legs"); ap.add_argument("--g", default=""); ap.add_argument("--k", type=int, default=512)
a = ap.parse_args(); T, ND, dev = 300, 45, "cuda"; torch.set_grad_enabled(False); TOK = Path(a.tokens).expanduser(); TOK.mkdir(parents=True, exist_ok=True)
GS = dict(head=1, torso=8, legs=1); GS.update((k, int(v)) for k, v in (kv.split("=") for kv in a.g.split(",") if kv))
exec(open(Path(__file__).resolve().parent / "head_tokens.py").read().split("# ---- models ----")[1].split("# ---- data ----")[0])  # VQ, PC, K, HOP
def load(d):  # a folder's poses and its listening rows, as the trainer picks them
    d = Path(d).expanduser(); rows = list(csv.DictReader(open(d / "chunks.csv")))
    ok = np.load(d / "audio_feats.npz")["has_audio"] if (d / "audio_feats.npz").exists() else np.ones(len(rows), bool)
    return np.load(d / "chunks_poses.npy", mmap_mode="r"), [r for r in rows if r["kind"] == "listen" and ok[int(r["idx"])]]
ix = lambda rows: np.array([int(r["idx"]) for r in rows])
(P0, R0), (P1, R1) = load(a.ft), load(a.new); tr, te = ix([r for r in R0 if r["split"] == "train"]), ix([r for r in R0 if r["split"] == "test"])
fresh = sorted({r["participant"] for r in R1} - {r["participant"] for r in R0})  # new people: in none of the first folder's clips
held = set(fresh[::a.holdout]) if a.holdout else set(fresh); RN = [r for r in R1 if r["participant"] in held]; nw = ix(RN)  # the new set of the check
ntr = ix([r for r in R1 if not a.holdout or r["participant"] not in held])  # the second folder's clips a new vocabulary trains on
print("new folder: %d listening clips, %d people, %d of them new people; the check's new set %d clips of %d people; --train both adds %d clips" % (len(R1), len({r["participant"] for r in R1}), len(fresh), len(nw), len(held), len(ntr)), flush=True)
def r6(P, idx): return p3d.matrix_to_rotation_6d(p3d.axis_angle_to_matrix(torch.from_numpy(np.ascontiguousarray(P[idx])).to(dev).float())).reshape(len(idx), T, 330)  # raw_feats_of in amuse_finetune.py without the constant root
fs = torch.cat([r6(P0, tr[i:i + 200]) for i in range(0, 2000, 200)]).reshape(-1, 330); MU, SD = fs.mean(0), fs.std(0); SD = torch.where(SD < 1e-4, torch.ones_like(SD), SD.clamp(min=0.01)); del fs  # the trainer's normalization
sp = lambda s: F.avg_pool1d((s.diff(dim=1).pow(2).mean(-1).sqrt() * 30)[:, None], 5, 1, 2)[:, 0]
for part in ("head", "torso", "legs"):
    C = PC[part]
    def mov(P, idx): x = (r6(P, idx)[..., C] - MU[C]) / SD[C]; m = x.mean(1, keepdim=True); return x - m, m  # the part's moves and the clip's mean pose
    if a.train and part in a.parts.split(","):  # stage 1 of head_tokens.py
        X = torch.cat([mov(P, idx[i:i + 512])[0].cpu() for P, idx in ((P0, tr), (P1, ntr))[:1 + (a.train == "both")] for i in range(0, len(idx), 512)])
        torch.manual_seed(0); K, G = a.k, GS[part]; vq = VQ(len(C), g=G).to(dev); opt = torch.optim.AdamW(vq.parameters(), lr=3e-4)
        with torch.enable_grad():
            for step in range(a.steps):
                x = X[torch.randint(0, len(X), (256,))].to(dev); rec, ids, com = vq(x); loss = F.l1_loss(rec, x) + 10 * F.l1_loss(rec.diff(dim=1), x.diff(dim=1)) + 0.25 * com; opt.zero_grad(); loss.backward(); opt.step()
                if step % 1000 == 0: print(part, "vq step", step, "loss %.4f" % loss.item(), "on", len(X), "clips", flush=True)
        torch.save(dict(vq=vq.state_dict(), K=K, HOP=HOP, G=G, part=part), TOK / (part + "_tokens.pt")); del X
    ck = torch.load(TOK / (part + "_tokens.pt"), map_location=dev); K = ck["K"]; vq = VQ(len(C), g=ck["G"]).to(dev); vq.load_state_dict(ck["vq"]); vq.eval()
    def sig(x, m):  # what the speed and the error are read from: head pitch in degrees (neck plus head, pitch_of in head_tokens.py), the moves themselves otherwise
        if part != "head": return x
        aa = p3d.matrix_to_axis_angle(p3d.rotation_6d_to_matrix(((x + m) * SD[C] + MU[C]).reshape(*x.shape[:2], 2, 6))); return torch.rad2deg(aa[..., 0, 0] + aa[..., 1, 0])[..., None]
    def run(P, idx):
        o = dict(e=[], dx=[], dr=[], sx=[], sr=[], vx=[], vr=[])
        for i in range(0, len(idx), 512):
            x, m = mov(P, idx[i:i + 512]); r = vq.decode(vq.ids_of(x)); sx, sr = sig(x, m), sig(r, m)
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
    if a.dump:  # the same six clips for any vocabulary: picked by the real head speed
        if part == "head": o = np.argsort(-N["vx"].mean(1)); pick = np.sort(nw[o[[int(q * len(o)) for q in (0.02, 0.05, 0.1, 0.2, 0.4, 0.7)]]]); AA = np.array(P1[pick]).astype(np.float32); REC = AA.copy()
        x, m = mov(P1, pick); f = (vq.decode(vq.ids_of(x)) + m) * SD[C] + MU[C]; REC[:, :, [c // 6 for c in C[::6]]] = p3d.matrix_to_axis_angle(p3d.rotation_6d_to_matrix(f.reshape(len(pick), T, -1, 6))).cpu().numpy()
if a.dump:
    by = {int(r["idx"]): r for r in RN}
    for name, arr in (("real", AA), (TOK.name, REC)):
        d = Path(a.dump).expanduser() / name; d.mkdir(parents=True, exist_ok=True)
        for k, i in enumerate(pick): np.savez(d / ("%s_%04d.npz" % (by[int(i)]["file_id"], int(float(by[int(i)]["start_s"])))), betas=np.zeros(300, np.float32), poses=arr[k].reshape(T, 165), expressions=np.zeros((T, 100), np.float32), trans=np.tile([0, 1.28, 0], (T, 1)).astype(np.float32), model="smplx2020", gender="neutral", mocap_frame_rate=30)
print("VOCAB_CHECK_DONE")
