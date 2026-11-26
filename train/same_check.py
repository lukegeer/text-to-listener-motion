# how alike are the 16 clips of one persona, vs the 16 real clips? mean pairwise RMS pose distance (radians, upper body joints); identical clips give 0.
# an argument "a|b" instead prints the RMS between the same clip in two dirs (same noise and dials, different audio).
import sys, glob, numpy as np
UP = list(range(12, 22))  # neck, collars, head, shoulders, elbows, wrists
def load(d): return np.stack([np.load(f)["poses"].reshape(-1, 55, 3)[:, UP].reshape(-1, len(UP) * 3) for f in sorted(glob.glob(d + "/*.npz"))])
for d in sys.argv[1:]:
    if "|" in d:
        A, B = map(load, d.split("|")); print(f"{d}  same clip, other audio: RMS {np.sqrt(((A - B) ** 2).mean()):.4f} rad"); continue
    P = load(d); n = len(P)
    pair = np.mean([np.sqrt(((P[i] - P[j]) ** 2).mean()) for i in range(n) for j in range(i + 1, n)])
    print(f"{d:50s} n={n} pairwise RMS {pair:.3f} rad")
