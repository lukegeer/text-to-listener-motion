# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Persona dials per person from their own listen chunks, for the persona-conditioned listener diffuser.

Six numbers per person, averaged over all their listen chunks (train and test alike, each person only sees their own
data): head speed (neck+head, deg/frame), nod rate (1-4 Hz head pitch wobbles per 10 s), body speed (joints 1-21),
arm speed (joints 16-21), stillness (fraction of frames with body speed under 0.1 deg/frame) and spine speed
(joints 3, 6, 9). Written raw and standardized across people to dials.csv.

    uv run train/amuse_dials.py --ft ~/Documents/research/backbone_data/amuse_ft
"""
import argparse, csv, collections, numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.signal import butter, sosfiltfilt, find_peaks
ap = argparse.ArgumentParser(); ap.add_argument("--ft", required=True); a = ap.parse_args()
rows = list(csv.DictReader(open(f"{a.ft}/chunks.csv"))); P = np.load(f"{a.ft}/chunks_poses.npy", mmap_mode="r")
sos = butter(2, [1.0, 4.0], btype="band", fs=30, output="sos")
def speed(aa): r = R.from_rotvec(aa); return np.degrees((r[1:] * r[:-1].inv()).magnitude())
def nods(aa):
    p = (R.from_rotvec(aa[:, 12]) * R.from_rotvec(aa[:, 15])).as_euler("xyz", degrees=True)[:, 0]; bp = sosfiltfilt(sos, p)
    pk, _ = find_peaks(np.abs(bp), height=1.5, distance=4); ev = k = 0
    while k < len(pk):
        j = k
        while j + 1 < len(pk) and pk[j + 1] - pk[k] <= 30: j += 1
        if j - k >= 2: ev += 1
        k = j + 1
    return ev
NAMES = ["head_speed", "nod_rate", "body_speed", "arm_speed", "stillness", "spine_speed"]
per = collections.defaultdict(list)
for r in rows:
    if r["kind"] != "listen": continue
    aa = np.asarray(P[int(r["idx"])], np.float32)
    body = np.mean([speed(aa[:, j]) for j in range(1, 22)], 0)
    per[r["participant"]].append([(speed(aa[:, 12]) + speed(aa[:, 15])).mean(), nods(aa), body.mean(),
                                  np.mean([speed(aa[:, j]).mean() for j in range(16, 22)]), (body < 0.1).mean(), np.mean([speed(aa[:, j]).mean() for j in (3, 6, 9)])])
people = sorted(per); raw = np.array([np.mean(per[p], 0) for p in people]); z = (raw - raw.mean(0)) / raw.std(0)
with open(f"{a.ft}/dials.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["participant", "n_chunks"] + NAMES + ["z_" + n for n in NAMES])
    for p, r_, z_ in zip(people, raw, z): w.writerow([p, len(per[p])] + [f"{x:.4f}" for x in r_] + [f"{x:.3f}" for x in z_])
print(len(people), "people;", "mean per dial", dict(zip(NAMES, np.round(raw.mean(0), 3))), "spread", dict(zip(NAMES, np.round(raw.std(0), 3))))
