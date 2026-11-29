"""How fast and how far do the arms go? Per clip from the wrist paths by forward kinematics (pose_check.py), root orientation off:
the fastest wrist speed in the clip (cm/s, after a 3-frame mean), the 99th percentile of wrist acceleration (m/s^2), the furthest a
wrist gets from its resting spot (cm) and the furthest it gets from the chest joint (cm). Reported as the mean over clips and the
clip at the 90th percentile.  python arm_shape.py <label>=<glob of npz> ...   label=listen runs every real listening chunk and also
the tenth of real clips with the highest mean wrist speed (lively real listeners)."""
import csv, glob, sys, numpy as np, torch
src = open("/home/user/backbone/amuse_ft/pose_check.py").read().split("for kind in")[0]; exec(src)
def shape(aa):  # (B, T, 22, 3) -> (B, 5): peak speed, acceleration p99, furthest from rest, furthest from chest, mean speed
    P = fk(aa); out = []
    for w in (P[:, :, 20], P[:, :, 21]):
        v = (w[:, 1:] - w[:, :-1]) * 30; sp = v.norm(dim=-1); sp3 = (sp[:, 2:] + sp[:, 1:-1] + sp[:, :-2]) / 3
        acc = ((v[:, 1:] - v[:, :-1]) * 30).norm(dim=-1)
        out.append(torch.stack([100 * sp3.max(1).values, torch.quantile(acc, 0.99, dim=1), 100 * (w - w.median(1, keepdim=True).values).norm(dim=-1).max(1).values,
                                100 * (w - P[:, :, 9]).norm(dim=-1).max(1).values, 100 * sp.mean(1)], 1))
    return torch.maximum(out[0], out[1]).cpu().numpy()
def report(name, v):
    f = lambda k: "%5.1f (p90 %5.1f)" % (v[:, k].mean(), np.percentile(v[:, k], 90))
    print(f"{name:22s} n={len(v):5d}  peak speed {f(0)} cm/s  accel p99 {f(1)} m/s2  from rest {f(2)} cm  from chest {f(3)} cm", flush=True)
with torch.no_grad():
    for arg in sys.argv[1:]:
        name, pat = arg.split("=", 1)
        if pat == "listen":
            rows = list(csv.DictReader(open(f"{ft}/chunks.csv"))); poses = np.load(f"{ft}/chunks_poses.npy", mmap_mode="r")
            idx = [i for i, r in enumerate(rows) if r["kind"] == "listen"]; v = []
            for i in range(0, len(idx), 64):
                aa = torch.tensor(np.asarray(poses[idx[i:i + 64]][:, :, :22]), device=dev).float(); aa[:, :, 0] = 0; v.append(shape(aa))
            v = np.concatenate(v); report(name, v); report(name + " lively tenth", v[v[:, 4] >= np.percentile(v[:, 4], 90)])
        else:
            fs = sorted(glob.glob(pat)); aa = torch.tensor(np.stack([np.load(f)["poses"][:, :66].reshape(-1, 22, 3) for f in fs]), device=dev).float(); aa[:, :, 0] = 0
            report(name, shape(aa))
