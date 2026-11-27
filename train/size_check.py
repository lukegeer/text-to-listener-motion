"""How big is the movement, real against generated? Per clip, three ways that do not depend on how a rotation is written down:
the range each wrist, elbow and the head cover in space (cm, std of the position around the clip's mean, forward kinematics, root off),
the geodesic spread of each joint's rotation around its mean rotation (deg), and how the wrist spread splits by speed band
(slow drift under 0.3 Hz, movements 0.3 to 3 Hz, faster). The axis-angle number std is printed last for comparison.
    python size_check.py <label>=<glob of npz> ...    # on the GPU machine in the amuse env; label=listen samples 2000 real listening chunks"""
import csv, glob, sys, numpy as np, torch
src = open("/home/user/backbone/amuse_ft/pose_check.py").read().split("for kind in")[0]; exec(src)
import pytorch3d.transforms as p3d
NAMES = {12: "neck", 15: "head", 16: "l shoulder", 17: "r shoulder", 18: "l elbow", 19: "r elbow", 20: "l wrist", 21: "r wrist"}
def bands(x):  # (B,T,3) positions -> std (cm) in three bands, per clip, combined over xyz
    X = torch.fft.rfft(x - x.mean(1, keepdim=True), dim=1); f = torch.fft.rfftfreq(x.shape[1], 1 / 30); out = []
    for lo, hi in ((0, 0.3), (0.3, 3), (3, 99)):
        Y = X.clone(); Y[:, ~((f > lo) & (f <= hi))] = 0; out.append(100 * torch.fft.irfft(Y, n=x.shape[1], dim=1).pow(2).sum(-1).mean(1).sqrt())
    return torch.stack(out, 1)
for arg in sys.argv[1:]:
    label, g = arg.split("=", 1)
    if g == "listen":
        rows = list(csv.DictReader(open("/home/user/backbone/amuse_ft/chunks.csv"))); P_ = np.load("/home/user/backbone/amuse_ft/chunks_poses.npy", mmap_mode="r")
        ix = np.sort(np.random.default_rng(0).choice([int(r["idx"]) for r in rows if r["kind"] == "listen"], 2000, replace=False)); aa = torch.from_numpy(np.asarray(P_[ix]).astype(np.float32))[:, :, :22]
    else: aa = torch.from_numpy(np.stack([np.load(f)["poses"].reshape(-1, 55, 3)[:, :22] for f in sorted(glob.glob(g))]).astype(np.float32))
    P = fk(aa.to(dev) if "dev" in globals() else aa.cuda()).cpu(); pos = lambda j: 100 * (P[:, :, j] - P[:, :, j].mean(1, keepdim=True)).pow(2).sum(-1).mean(1).sqrt()  # cm, per clip
    R = p3d.axis_angle_to_matrix(aa); M = R.mean(1); U, _, Vt = torch.linalg.svd(M); Rm = U @ Vt  # the clip's mean rotation per joint
    rel = Rm[:, None].transpose(-1, -2) @ R; ang = torch.rad2deg(torch.acos(((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1))).pow(2).mean(1).sqrt()  # (B,22) deg
    b = (bands(P[:, :, 20]) + bands(P[:, :, 21])) / 2; aastd = (aa[:, :, 12:22] - aa[:, :, 12:22].mean(1, keepdim=True)).std().item()
    med = lambda t: "%.1f/%.1f" % (t.median().item(), t.mean().item())
    print(f"{label:22s} n={len(aa):4d}  position spread cm, median/mean per clip: wrists {med((pos(20) + pos(21)) / 2)}  elbows {med((pos(18) + pos(19)) / 2)}  head {med(pos(15))}")
    print(f"{'':22s} wrist spread by band cm (median/mean): slow drift {med(b[:, 0])}  movements {med(b[:, 1])}  fast {med(b[:, 2])}")
    print(f"{'':22s} rotation spread deg (median/mean): " + "  ".join(f"{n} {med(ang[:, j])}" for j, n in NAMES.items()) + f"  | axis-angle std {aastd:.3f} rad")
