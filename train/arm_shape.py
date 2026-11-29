"""How fast and how far do the arms go? Per clip from the wrist paths by forward kinematics (pose_check.py), root orientation off:
the fastest wrist speed in the clip (cm/s, after a 3-frame mean), the 99th percentile of wrist acceleration (m/s^2), the furthest a
wrist gets from its resting spot (cm) and the furthest it gets from the chest joint (cm). Reported as the mean over clips and the
clip at the 90th percentile.  python arm_shape.py <label>=<glob of npz> ...   label=listen runs every real listening chunk and also
the tenth of real clips with the highest mean wrist speed (lively real listeners). A second line per label gives the head: peak turning speed,
acceleration and pitch range from the neck and head joints, with its own liveliest tenth by mean head speed."""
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
def head(aa):  # (B, T, 22, 3) numpy -> (B, 4): peak head turning speed (deg/s, 3-frame mean), 99th percentile of its acceleration (deg/s^2), pitch range (deg, 5th to 95th percentile), mean speed
    from scipy.spatial.transform import Rotation as R
    B, Tn = aa.shape[:2]; h = R.from_rotvec(aa[:, :, 12].reshape(-1, 3)) * R.from_rotvec(aa[:, :, 15].reshape(-1, 3)); m = h.as_matrix().reshape(B, Tn, 3, 3)
    w = np.degrees(R.from_matrix(np.einsum("btij,btkj->btik", m[:, 1:], m[:, :-1]).reshape(-1, 3, 3)).as_rotvec()).reshape(B, Tn - 1, 3) * 30; sp = np.linalg.norm(w, axis=-1)
    pit = np.degrees(h.as_euler("YXZ")[:, 1]).reshape(B, Tn); acc = np.linalg.norm(np.diff(w, axis=1), axis=-1) * 30
    return np.stack([((sp[:, 2:] + sp[:, 1:-1] + sp[:, :-2]) / 3).max(1), np.percentile(acc, 99, axis=1), np.percentile(pit, 95, axis=1) - np.percentile(pit, 5, axis=1), sp.mean(1)], 1)
def report_head(name, v):
    f = lambda k: "%5.1f (p90 %5.1f)" % (v[:, k].mean(), np.percentile(v[:, k], 90))
    print(f"{name:22s} head   peak speed {f(0)} deg/s  accel p99 {f(1)} deg/s2  pitch range {f(2)} deg", flush=True)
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
            hv = np.concatenate([head(np.asarray(poses[idx[i:i + 512]][:, :, :22], dtype=np.float64)) for i in range(0, len(idx), 512)]); report_head(name, hv); report_head(name + " lively tenth", hv[hv[:, 3] >= np.percentile(hv[:, 3], 90)])
        else:
            fs = sorted(glob.glob(pat)); aa = torch.tensor(np.stack([np.load(f)["poses"][:, :66].reshape(-1, 22, 3) for f in fs]), device=dev).float(); aa[:, :, 0] = 0
            report(name, shape(aa))
            report_head(name, head(aa.cpu().numpy().astype(np.float64)))
