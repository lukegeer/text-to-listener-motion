"""Complete movements or jitter? Per clip, from the wrist paths by forward kinematics (pose_check.py), root orientation off:
touches (wrist-wrist distance drops under 15 cm after being over 20), face approaches (a wrist comes within 25 cm of the head after
being over 30), excursions (a wrist leaves its resting spot by over 8 cm and stays out at least 0.3 s, out-and-back movements),
the reversal share (frames where the wrist velocity turns around, among frames moving over 1 mm) and the mean wrist speed.
    python event_check.py <label>=<glob of npz> ...    # on the GPU machine in the amuse env; label=listen runs every real listening chunk
    and also reports the quarter of clips with the highest reversal share (the jittery real clips) on its own."""
import csv, glob, sys, numpy as np, torch
src = open("/home/user/backbone/amuse_ft/pose_check.py").read().split("for kind in")[0]; exec(src)
def crossings(d, lo, hi):  # events: d falls under lo after having been over hi
    n, armed = 0, bool(d[0] > hi)
    for v in d[1:]:
        if armed and v < lo: n += 1; armed = False
        elif v > hi: armed = True
    return n
def events(aa):  # (B, T, 22, 3) -> (B, 5): touches, face, excursions, reversal share, wrist speed cm/frame
    P = fk(aa); out = []
    for b in range(P.shape[0]):
        wl, wr, hd = P[b, :, 20], P[b, :, 21], P[b, :, 15]
        touch = crossings((wl - wr).norm(dim=-1).cpu().numpy(), 0.15, 0.20)
        face = crossings(torch.minimum((wl - hd).norm(dim=-1), (wr - hd).norm(dim=-1)).cpu().numpy(), 0.25, 0.30)
        exc, rev, spd = 0, [], []
        for w in (wl, wr):
            far = ((w - w.median(0, keepdim=True).values).norm(dim=-1) > 0.08).cpu().numpy().astype(int)
            runs = np.diff(np.concatenate([[0], far, [0]])); starts, ends = np.where(runs == 1)[0], np.where(runs == -1)[0]
            exc += int(((ends - starts) >= 9).sum())
            v = w[1:] - w[:-1]; moving = v.norm(dim=-1) > 0.001
            turn = ((v[1:] * v[:-1]).sum(-1) < 0) & moving[1:] & moving[:-1]
            rev.append(turn.float().sum().item() / max(1, (moving[1:] & moving[:-1]).float().sum().item())); spd.append(100 * v.norm(dim=-1).mean().item())
        out.append([touch, face, exc, np.mean(rev), np.mean(spd)])
    return np.array(out)
def report(name, v):
    print(f"{name:18s} n={len(v):5d}  touches {v[:, 0].mean():.2f}  face {v[:, 1].mean():.2f}  excursions {v[:, 2].mean():.2f}  reversal share {v[:, 3].mean():.2f}  wrist speed {v[:, 4].mean():.2f} cm/frame", flush=True)
with torch.no_grad():
    for arg in sys.argv[1:]:
        name, pat = arg.split("=", 1)
        if pat == "listen":
            rows = list(csv.DictReader(open(f"{ft}/chunks.csv"))); poses = np.load(f"{ft}/chunks_poses.npy", mmap_mode="r")
            idx = [i for i, r in enumerate(rows) if r["kind"] == "listen"]; v = []
            for i in range(0, len(idx), 64):
                aa = torch.tensor(np.asarray(poses[idx[i:i + 64]][:, :, :22]), device=dev).float(); aa[:, :, 0] = 0; v.append(events(aa))
            v = np.concatenate(v); report(name, v)
            q = v[:, 3] >= np.percentile(v[:, 3], 75); report(name + " jittery q", v[q]); report(name + " calm q", v[v[:, 3] <= np.percentile(v[:, 3], 25)])
            print("  percentiles p50/p75/p95: touches %s face %s excursions %s" % tuple(np.percentile(v[:, k], [50, 75, 95]).round(2).tolist() for k in range(3)))
        else:
            fs = sorted(glob.glob(pat)); aa = torch.tensor(np.stack([np.load(f)["poses"][:, :66].reshape(-1, 22, 3) for f in fs]), device=dev).float(); aa[:, :, 0] = 0
            report(name, events(aa))
print("EVENT_DONE")
