# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scikit-learn", "matplotlib"]
# ///
"""Dense head tokens from the face tracker, two layers (2026-11-05, the dense head-state plan).

The tracker's head rotation (seamless_movement/alignment_head_rotation, pitch x, yaw y, roll z, 30 Hz) is split into a
resting layer, the trailing 5 s mean (where the head has been sitting; trailing so no token carries future pose), and a movement layer, the rest subtracted (how it moves).
Movement: non-overlapping 0.5 s pieces (15 frames) relative to their own first frame, k-means into --k-move types on the
training people, one token per piece. Rest: the resting layer sampled on the 0.5 s grid, k-means into --k-rest states
(absolute degrees); a rest token at every 5 s grid point and wherever the state changes and holds for 2 s. Pieces with
fewer than 90% valid tracker frames are skipped (no token). Writes movement.csv and rest.csv in cluster_codebook.py's
units_clusters layout (unit, file_id, participant, split, start_s, end_s, cluster, unlabeled, majority), the majority
column holding a plain name read off the center, centers.json, figures/centers.png, results.json.

    uv run analyses/head_tokens.py --out ~/Documents/research/backbone_data/seamless_head_tokens/
"""
import argparse, csv, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS, participant  # noqa: E402

STEP, REST_WIN, REST_EVERY, REST_HOLD = 15, 150, 10, 4  # frames per piece; rest average frames; rest token every N pieces; pieces a new state must hold
AXIS = ("pitch", "yaw", "roll")
DIRS = {"pitch": ("down", "up"), "yaw": ("right", "left"), "roll": ("tilt right", "tilt left")}


def load(movement, f):
    R = np.degrees(np.load(movement / "alignment_head_rotation" / f"{f}.npy").astype(np.float64)).reshape(-1, 3)
    v = np.load(movement / "is_valid" / f"{f}.npy").reshape(-1) > 0.5
    if v.mean() < 0.5 or len(R) < REST_WIN:
        return None, None, None
    Ri = R.copy(); t = np.arange(len(R))
    for k in range(3):  # fill invalid frames by interpolation so the moving average has no holes
        Ri[~v, k] = np.interp(t[~v], t[v], R[v, k])
    # trailing (causal) mean over the last REST_WIN frames: a rest token never carries where the head goes next
    cs = np.cumsum(np.vstack([np.zeros((1, 3)), Ri]), 0); n = np.arange(1, len(Ri) + 1); lo = np.maximum(0, n - REST_WIN)
    rest = (cs[n] - cs[lo]) / (n - lo)[:, None]
    return Ri - rest, rest, v


def pieces(mov, rest, v):
    n = len(mov) // STEP
    X, Rs, ok = np.zeros((n, STEP * 3), np.float32), np.zeros((n, 3), np.float32), np.zeros(n, bool)
    for i in range(n):
        s = i * STEP; c = mov[s:s + STEP]
        X[i] = (c - c[0]).ravel(); Rs[i] = rest[s:s + STEP].mean(0); ok[i] = v[s:s + STEP].mean() >= 0.9
    return X, Rs, ok


def name_move(c):
    """A plain name for a movement center (STEP x 3 relative to the first frame)."""
    c = c.reshape(STEP, 3); rng = c.max(0) - c.min(0); k = int(np.argmax(rng)); amp = rng[k]
    if amp < 1.5:
        return "still"
    a = AXIS[k]; tr = c[:, k]; ext = tr[np.argmax(np.abs(tr))]; back = abs(tr[-1]) < 0.5 * abs(ext)
    d = DIRS[a][0] if ext < 0 else DIRS[a][1]
    size = "small" if amp < 4 else "medium" if amp < 9 else "large"
    return f"{size} {d}{' and back' if back else ''}"


def name_rest(c, med):
    """A plain name for a rest center, relative to the median resting pose over the training pieces (the tracker's zero is not straight ahead)."""
    parts = []
    for k, a in enumerate(AXIS):
        if abs(c[k] - med[k]) >= 4:
            parts.append(DIRS[a][0] if c[k] - med[k] < 0 else DIRS[a][1])
    return "head " + (", ".join(parts) if parts else "straight")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--k-move", type=int, default=32); ap.add_argument("--k-rest", type=int, default=8)
    ap.add_argument("--fit-max", type=int, default=400000, help="training pieces used to fit k-means")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="30 recordings")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from sklearn.cluster import MiniBatchKMeans
    t0 = time.time(); rng = np.random.default_rng(a.seed)
    (a.out / "figures").mkdir(parents=True, exist_ok=True)
    split = {r["participant"]: r["split"] for r in csv.DictReader(open(a.windows))}
    fids = sorted(p.stem for p in (a.movement / "alignment_head_rotation").glob("*.npy"))
    if a.smoke:
        fids = fids[:30]
    per, skipped = {}, 0
    for i, f in enumerate(fids):
        mov, rest, v = load(a.movement, f)
        if mov is None:
            skipped += 1; continue
        per[f] = pieces(mov, rest, v)
        if (i + 1) % 200 == 0:
            print(f"[{time.time() - t0:6.1f}s] {i + 1}/{len(fids)}", flush=True)
    sp = {f: split.get(participant(f), "train") for f in per}
    Xtr = np.concatenate([per[f][0][per[f][2]] for f in per if sp[f] == "train"])
    Rtr = np.concatenate([per[f][1][per[f][2]] for f in per if sp[f] == "train"])
    if len(Xtr) > a.fit_max:
        idx = rng.choice(len(Xtr), a.fit_max, replace=False); Xtr, Rtr = Xtr[idx], Rtr[idx]
    km = MiniBatchKMeans(a.k_move, random_state=a.seed, n_init=3, batch_size=4096).fit(Xtr)
    kr = MiniBatchKMeans(a.k_rest, random_state=a.seed, n_init=3, batch_size=4096).fit(Rtr)
    names_m = [name_move(c) for c in km.cluster_centers_]; med = np.median(Rtr, 0); names_r = [name_rest(c, med) for c in kr.cluster_centers_]
    rows_m, rows_r = [], []
    cnt_m, cnt_r = np.zeros(a.k_move, int), np.zeros(a.k_rest, int)
    for f, (X, Rs, ok) in per.items():
        p = participant(f); s = sp[f]
        lm = km.predict(X); lr = kr.predict(Rs)
        for i in np.flatnonzero(ok):
            t = i * STEP / FPS
            rows_m.append([f"{f}@{i}", f, p, s, round(t, 2), round(t + STEP / FPS, 2), int(lm[i]), 0, names_m[lm[i]]]); cnt_m[lm[i]] += 1
        # rest: every REST_EVERY pieces, and at a change that holds REST_HOLD pieces
        cur = None
        for i in range(len(ok)):
            if not ok[i]:
                continue
            hold = i + REST_HOLD <= len(ok) and ok[i:i + REST_HOLD].all() and (lr[i:i + REST_HOLD] == lr[i]).all()
            if i % REST_EVERY == 0 or (hold and lr[i] != cur):
                if hold or cur is None:
                    cur = int(lr[i])
                t = i * STEP / FPS
                rows_r.append([f"{f}@{i}", f, p, s, round(t, 2), round(t, 2), cur, 0, names_r[cur]]); cnt_r[cur] += 1
    for fn, rows in (("movement.csv", rows_m), ("rest.csv", rows_r)):
        with open(a.out / fn, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["unit", "file_id", "participant", "split", "start_s", "end_s", "cluster", "unlabeled", "majority"]); w.writerows(rows)
    json.dump({"movement": {"k": a.k_move, "step_frames": STEP, "centers": km.cluster_centers_.tolist(), "names": names_m, "counts": cnt_m.tolist()},
               "rest": {"k": a.k_rest, "centers": kr.cluster_centers_.tolist(), "median_train": med.tolist(), "names": names_r, "counts": cnt_r.tolist()}}, open(a.out / "centers.json", "w"), indent=1)
    res = dict(n_recordings=len(per), n_skipped_no_tracker=skipped, n_pieces=int(sum(len(x[0]) for x in per.values())), n_movement_tokens=len(rows_m), n_rest_tokens=len(rows_r),
               fit_pieces=int(len(Xtr)), movement_names=dict(zip(map(str, range(a.k_move)), names_m)), rest_names=dict(zip(map(str, range(a.k_rest)), names_r)),
               movement_share=(cnt_m / cnt_m.sum()).round(4).tolist(), rest_share=(cnt_r / cnt_r.sum()).round(4).tolist(), seconds=round(time.time() - t0, 1))
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    nc = 8; nr = int(np.ceil(a.k_move / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(2.2 * nc, 1.8 * nr), sharex=True, sharey=True)
    t = np.arange(STEP) / FPS
    for j, ax in enumerate(axes.ravel()):
        if j < a.k_move:
            c = km.cluster_centers_[j].reshape(STEP, 3)
            for k in range(3):
                ax.plot(t, c[:, k], lw=1, label=AXIS[k])
            ax.set_title(f"C{j:03d} {names_m[j]} ({100 * cnt_m[j] / cnt_m.sum():.0f}%)", fontsize=7, loc="left")
        ax.tick_params(labelsize=6)
    axes[0, 0].legend(fontsize=6); fig.supxlabel("s"); fig.supylabel("deg from the piece's first frame")
    fig.tight_layout(); fig.savefig(a.out / "figures" / "centers.png", dpi=150); plt.close(fig)
    print(json.dumps({k: res[k] for k in ("n_recordings", "n_skipped_no_tracker", "n_movement_tokens", "n_rest_tokens", "seconds")}))
    print("movement:", ", ".join(f"C{j:03d} {n} {100 * s:.0f}%" for j, (n, s) in enumerate(zip(names_m, res["movement_share"]))))
    print("rest:", ", ".join(f"H{j:03d} {n} {100 * s:.0f}%" for j, (n, s) in enumerate(zip(names_r, res["rest_share"]))))


if __name__ == "__main__":
    main()
