"""Do the arms go through the body? Share of frames where a wrist sits inside the trunk, and the mean wrist depth in front of the spine
line, real against generated. Body frame by forward kinematics (pose_check.py), root orientation off. Inside: height from mid thigh to
the neck, sideways within the shoulder half-width plus 3 cm, depth between 12 cm behind and 9 cm in front of the spine line.
    python pierce_check.py <label>=<glob of npz> ...      # on the GPU machine in the amuse env, e.g. real=demo_textpose/real/*_gt.npz own=demo_x/own/*_gen.npz"""
import glob, sys, numpy as np, torch
src = open("/home/user/backbone/amuse_ft/pose_check.py").read().split("for kind in")[0]; exec(src)
def pierce(f):
    aa = torch.tensor(np.load(f)["poses"][:, :66].reshape(1, -1, 22, 3), device="cuda").float(); aa[:, :, 0] = 0
    P = fk(aa)[0]; neck, pelv = P[:, 12], P[:, 0]; hw = (P[:, 16] - P[:, 17]).norm(dim=-1) / 2 + 0.03; out = []
    for j in (20, 21):
        q = P[:, j]; t = (q[:, 1] - pelv[:, 1]) / (neck[:, 1] - pelv[:, 1]).clamp_min(1e-3); dz = q[:, 2] - (pelv + t[:, None] * (neck - pelv))[:, 2]
        inside = (t > -0.35) & (t < 1.0) & (q[:, 0].abs() < hw) & (dz > -0.12) & (dz < 0.09)
        out += [inside.float().mean().item(), dz.mean().item()]
    return np.array(out)
for arg in sys.argv[1:]:
    name, pat = arg.split("=", 1); fs = sorted(glob.glob(pat)); v = np.array([pierce(f) for f in fs])
    print(f"{name:22s} n={len(fs):2d}  wrist inside trunk {v[:, [0, 2]].mean():.2f}  mean wrist depth in front of the spine line {100 * v[:, [1, 3]].mean():+5.1f} cm", flush=True)
print("PIERCE_DONE")
