"""Are the clips in a folder the same motion? Size-free: the mean correlation between two clips' movement (neck to wrists, each joint
angle's own mean removed), 1 = the same motion at the same times, 0 = unrelated, as between real clips. The pairwise RMS (rad) is printed
too but is on raw axis-angle numbers, which real wrists inflate, so compare it only between generated folders.
An argument "a|b" gives the RMS between the same clip in two folders (same noise and dials, another clip's audio).
    python same_check.py "<glob of npz>" ... "<dir a>|<dir b>"    # on the GPU machine in the amuse env"""
import sys, glob, numpy as np
UP = list(range(12, 22))  # neck, collars, head, shoulders, elbows, wrists
def load(g): return np.stack([np.load(f)["poses"].reshape(-1, 55, 3)[:, UP].reshape(-1, len(UP) * 3) for f in sorted(glob.glob(g if "*" in g else g + "/*.npz"))])
for d in sys.argv[1:]:
    if "|" in d:
        A, B = map(load, d.split("|")); print(f"{d}  same clip, other audio: RMS {np.sqrt(((A - B) ** 2).mean()):.4f} rad"); continue
    P = load(d); n = len(P); X = P - P.mean(1, keepdims=True); pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    print("%-50s n=%d  pairwise correlation %.2f  pairwise RMS %.3f rad" % (d, n, np.mean([np.corrcoef(X[i].ravel(), X[j].ravel())[0, 1] for i, j in pairs]), np.mean([np.sqrt(((P[i] - P[j]) ** 2).mean()) for i, j in pairs])))
