"""Do the real listening clips vary in posture and contact? Joint positions by forward kinematics from the SMPL-X rest joints,
then per-clip posture and contact statistics, their spread over clips and over people. Run on the GPU machine in the amuse env."""
import csv, collections, numpy as np, torch
ft = "/home/user/backbone/amuse_ft"
rows = list(csv.DictReader(open(f"{ft}/chunks.csv"))); poses = np.load(f"{ft}/chunks_poses.npy", mmap_mode="r")
m = np.load("/home/user/smplx/SMPLX_NEUTRAL.npz", allow_pickle=True)
J = (m["J_regressor"] @ m["v_template"])[:22]; par = m["kintree_table"][0, :22].astype(int)
dev = "cuda"; J = torch.tensor(J, device=dev); off = J.clone(); off[1:] -= J[par[1:]]

def rodrigues(aa):  # (..., 3) -> (..., 3, 3)
    th = aa.norm(dim=-1, keepdim=True).clamp_min(1e-8); k = aa / th; K = torch.zeros(*aa.shape[:-1], 3, 3, device=aa.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 2], k[..., 1], k[..., 2], -k[..., 0], -k[..., 1], k[..., 0]
    c, s = th.cos()[..., None], th.sin()[..., None]; return torch.eye(3, device=aa.device) + s * K + (1 - c) * (K @ K)

def fk(aa):  # (B, T, 22, 3) axis-angle -> (B, T, 22, 3) positions, root at the origin
    R = rodrigues(aa); G = [R[:, :, 0]]; P = [torch.zeros_like(aa[:, :, 0])]
    for j in range(1, 22):
        G.append(G[par[j]] @ R[:, :, j]); P.append(P[par[j]] + (G[par[j]] @ off[j]))
    return torch.stack(P, 2)

def stats(P, aa):  # P (B, T, 22, 3)
    wl, wr, el, er, sl, sr, hd, ch, pv, nk = (P[:, :, j] for j in (20, 21, 18, 19, 16, 17, 15, 9, 0, 12))
    d = lambda a, b: (a - b).norm(dim=-1)
    sw = d(sl, sr).mean(1, keepdim=True)
    ww = d(wl, wr); together = (ww < 0.15).float()
    relv = (ww[:, 1:] - ww[:, :-1]).abs(); rub = (together[:, 1:] * (relv > 0.008).float()).mean(1)
    crossed = ((d(wl, er) < 0.18) & (d(wr, el) < 0.18)).float().mean(1)
    face = torch.minimum(d(wl, hd), d(wr, hd)).lt(0.25).float().mean(1)
    openness = (d(el, er) / sw).mean(1)
    hands_out = ((d(wl, ch) + d(wr, ch)) / 2).mean(1)
    hand_h = ((wl[..., 1] + wr[..., 1]) / 2 - ch[..., 1]).mean(1)
    v = nk - pv; lean = torch.rad2deg(torch.atan2(v[..., 2], v[..., 1])).mean(1)
    head_pitch = torch.rad2deg(aa[:, :, 12, 0] + aa[:, :, 15, 0]).mean(1)
    reach = ((wl - wl.median(1, keepdim=True).values).norm(dim=-1).mean(1) + (wr - wr.median(1, keepdim=True).values).norm(dim=-1).mean(1)) / 2
    return dict(ww=ww.mean(1), together=together.mean(1), rub=rub, crossed=crossed, face=face, openness=openness, hands_out=hands_out, hand_h=hand_h, lean=lean, head_pitch=head_pitch, reach=reach, shoulder=sw[:, 0])

for kind in ("listen", "speak"):
    idx = [i for i, r in enumerate(rows) if r["kind"] == kind]; out = collections.defaultdict(list)
    with torch.no_grad():
        for i in range(0, len(idx), 256):
            b = idx[i:i + 256]; aa = torch.tensor(np.asarray(poses[b][:, :, :22]), device=dev).float(); aa[:, :, 0] = 0  # root orientation off: body in its own frame
            for k, v in stats(fk(aa), aa).items(): out[k].append(v.cpu().numpy())
    S = {k: np.concatenate(v) for k, v in out.items()}; people = np.array([rows[i]["participant"] for i in idx])
    print(f"== {kind}: {len(idx)} clips, {len(set(people))} people")
    for k, v in S.items():
        pm = np.array([v[people == p].mean() for p in sorted(set(people)) if (people == p).sum() >= 4]); wi = np.mean([v[people == p].std() for p in sorted(set(people)) if (people == p).sum() >= 4])
        print(f"{k:10s} p5 {np.percentile(v, 5):7.3f} p25 {np.percentile(v, 25):7.3f} p50 {np.percentile(v, 50):7.3f} p75 {np.percentile(v, 75):7.3f} p95 {np.percentile(v, 95):7.3f} | between-people sd {pm.std():.3f} within-person sd {wi:.3f}")
    for k, t in (("crossed", 0.5), ("together", 0.5), ("face", 0.1), ("rub", 0.05)):
        print(f"share of clips with {k} > {t}: {(S[k] > t).mean():.3f};  people whose mean {k} > {t}: {np.mean([S[k][people == p].mean() > t for p in set(people)]):.3f}")
    print("shoulder width m", S["shoulder"].mean().round(3))
