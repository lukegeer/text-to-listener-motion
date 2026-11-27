"""Where do the hands rest? Per folder, the mean position of the wrist midpoint in the body's own frame (cm from the pelvis: x to the person's
left, y up, z forward), the spread of that resting spot across the clips, and the mean wrist gap. Real listening clips rest near x -1, y -1, z +12
with a spread of 5 to 10 cm across clips.
    python rest_check.py "<label>=<glob of npz>" ...    # on the GPU machine in the amuse env"""
import glob, sys, numpy as np, torch
src = open("/home/user/backbone/amuse_ft/pose_check.py").read().split("for kind in")[0]; exec(src)
for arg in sys.argv[1:]:
    label, g = arg.split("=", 1); aa = torch.from_numpy(np.stack([np.load(f)["poses"].reshape(-1, 55, 3)[:, :22] for f in sorted(glob.glob(g))]).astype(np.float32)).cuda()
    P = fk(aa).cpu(); mid = 100 * ((P[:, :, 20] + P[:, :, 21]) / 2 - P[:, :, 0]).mean(1); gap = 100 * (P[:, :, 20] - P[:, :, 21]).norm(dim=-1).mean(1)
    print("%-26s n=%2d  wrist midpoint x %+5.1f y %+5.1f z %+5.1f cm (spread across clips x %.1f y %.1f z %.1f)  wrist gap %.1f cm (spread %.1f)" % (label, len(aa), *mid.mean(0).tolist(), *mid.std(0).tolist(), gap.mean(), gap.std()))
