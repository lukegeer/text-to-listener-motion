# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch", "smplx", "matplotlib"]
# ///
"""Build the pose-window dataset from the annotated Seamless recordings (plan 2026-10-04, step 1).

Per recording: SMPL-H angles are posed through SMPL-X neutral (skeleton_check.joints) and the
70 joints (22 body, 3 jaw/eyes, 30 hand, nose, eyes, ears, 10 fingertips) are cached as float16 under --joints-cache.
Windows:
  annotated  every 3P-V moment with behavior labels: [start - 1, end + 2) s; multi-label over
             the 39 categories; side from the variant text, else geometric for contact
             categories; self-touch target region (face, head, neck, body, lap) geometric, set
             only when a fingertip comes within --contact cm.
  still      annotated STILL / HANDS_AT_REST moments (also labelled as annotated windows).
  masked     3 s windows at least 5 s from any annotated moment that pass the nothing-notable
             mask: mean wrist speed below --speed, every fingertip farther than --contact from
             face, neck and torso, torso lean change under --lean degrees. At most --per-rec
             per recording.
Per frame record (366 float16): 156 joint angles (global_orient 3, body 63, left hand 45,
right hand 45) then 70 joints x 3 positions (metres, SMPL-X root frame).
Split by participant (the P#### in the file id without its A/B suffix), --test-frac held out,
seed --seed. Outputs under --out: frames.npy (N x 366 float16), windows.csv (one row per window
with frame_offset and n_frames into frames.npy), results.json, run.json.

    uv run analyses/build_windows.py --out ~/Documents/research/backbone_data/seamless_windows/
    uv run analyses/build_windows.py --smoke --out <scratch>     # 3 recordings
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS, PAD  # noqa: E402
from skeleton_check import joints  # noqa: E402

MODEL = Path("~/smplx/SMPLX_NEUTRAL.npz").expanduser()
KEEP = list(range(60)) + list(range(66, 76))  # 0-21 body, 22-24 jaw/eyes, 25-54 hand joints, 55 nose, 56-57 eyes, 58-59 ears, 66-75 fingertips
NJ = len(KEEP)
TIPS = {"left": [60, 61, 62, 63, 64], "right": [65, 66, 67, 68, 69]}  # indices into the kept joints
WRIST = {"left": 20, "right": 21}
REGION = {"face": [55, 56, 57], "head": [15, 58, 59], "neck": [12], "body": [3, 6, 9, 13, 14, 16, 17],
          "lap": [1, 2, 4, 5]}
CONTACT_REGIONS = ("face", "head", "neck", "body")  # lap contact is resting, not self-touch
CONTACT_CATS = {"FACE_TOUCH", "HEAD_HAIR_TOUCH", "NECK_TOUCH", "BODY_TOUCH", "HANDS_CLASPED", "HANDS_RUB_TAP",
                "ADJUST_CLOTHING", "FIDGET"}
NEG_CATS = {"STILL", "HANDS_AT_REST"}
MASK_LEN, MASK_HOP = 3, 1.5  # s


def participant(file_id):
    return file_id.split("_")[-1].rstrip("AB")


def cached_joints(file_id, pose_dir, cache):
    f = cache / f"{file_id}.npy"
    if f.exists():
        return np.load(f)
    J, _, _ = joints(pose_dir, MODEL)
    J = J[:, KEEP].astype(np.float16)
    cache.mkdir(parents=True, exist_ok=True)
    np.save(f, J)
    return J


def angles(pose_dir):
    p = {n: np.load(pose_dir / f"{n}.npy") for n in ["global_orient", "body_pose", "left_hand_pose", "right_hand_pose"]}
    n = len(p["body_pose"])
    return np.concatenate([p["global_orient"].reshape(n, -1), p["body_pose"].reshape(n, -1),
                           p["left_hand_pose"].reshape(n, -1), p["right_hand_pose"].reshape(n, -1)], axis=1)


def feats(J, valid, sl):
    """Window features for the mask and the geometric labels. J float32 (n, 60, 3)."""
    j = J[sl].astype(np.float32); v = valid[sl]
    if v.sum() < 2:
        return None
    j = j[v]
    speed = {h: float(np.linalg.norm(np.diff(j[:, w], axis=0), axis=1).mean() * FPS) for h, w in WRIST.items()}
    dist = {(h, r): float(np.linalg.norm(j[:, TIPS[h], None] - j[:, None, REGION[r]], axis=-1).min() * 100)
            for h in TIPS for r in REGION}
    lean = j[:, 9] - j[:, 0]  # spine3 minus pelvis
    lean = lean / np.linalg.norm(lean, axis=1, keepdims=True)
    lean_change = float(np.degrees(np.arccos(np.clip((lean * lean[0]).sum(1), -1, 1))).max())
    return {"speed": speed, "dist": dist, "lean_change": lean_change}


def side_of(variants):
    sides = {s for v in variants for s in ("right", "left", "both") if s in v.split(" · ")}
    return sides.pop() if len(sides) == 1 else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--moments", type=Path, default=D / "seamless_behaviors.jsonl")
    ap.add_argument("--annotations", type=Path, default=D / "seamless_annotations")
    ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--joints-cache", type=Path, default=D / "seamless_joints")
    ap.add_argument("--speed", type=float, default=0.05, help="mask: max mean wrist speed, m/s")
    ap.add_argument("--contact", type=float, default=12, help="mask: min fingertip-to-body distance, cm")
    ap.add_argument("--lean", type=float, default=5, help="mask: max torso lean change, degrees")
    ap.add_argument("--per-rec", type=int, default=4, help="mask: windows kept per recording")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="3 recordings only")
    a = ap.parse_args()
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    by_rec = collections.defaultdict(dict)  # file_id -> start_s -> [behaviors]
    for l in open(a.moments):
        r = json.loads(l)
        f, s = r["id"].split("@")
        by_rec[f][int(s)] = r["behaviors"]
    recs = sorted(by_rec)
    if a.smoke:
        recs = recs[:3]
    people = sorted({participant(f) for f in recs})
    test_people = set(rng.choice(people, int(round(len(people) * a.test_frac)), replace=False).tolist())

    frames, rows, cat_count = [], [], collections.Counter()
    offset = 0
    for ri, f in enumerate(recs):
        pd = a.poses / f
        J = cached_joints(f, pd, a.joints_cache)
        A = angles(pd)
        valid = np.load(pd / "is_valid.npy")
        n = len(valid)
        notes = {}
        for l in open(a.annotations / "3P-V" / f"{f}.json"):
            x = json.loads(l)
            notes.setdefault(x["start_ts"], x)
        split = "test" if participant(f) in test_people else "train"
        busy = np.zeros(n, bool)
        wins = []
        for s, behs in sorted(by_rec[f].items()):
            e = notes[s]["end_ts"] + 1
            busy[max(0, (s - PAD) * FPS):(e + PAD) * FPS] = True
            cats = sorted({b["category"] for b in behs})
            kind = "still" if set(cats) <= NEG_CATS else "annotated"
            wins.append((kind, max(0, s - 1), min(n // FPS, e + 1), s, e, cats, [b["variant"] for b in behs], notes[s]["annotation"]))
        # masked negatives: 3 s windows clear of every annotated moment, passing the mask
        cands = []
        for st in np.arange(0, n / FPS - MASK_LEN, MASK_HOP):
            sl = slice(int(st * FPS), int((st + MASK_LEN) * FPS))
            if busy[sl].any():
                continue
            ft = feats(J, valid, sl)
            if ft is None:
                continue
            ok = (max(ft["speed"].values()) < a.speed and ft["lean_change"] < a.lean
                  and min(d for (h, r), d in ft["dist"].items() if r in CONTACT_REGIONS) > a.contact)
            if ok:
                cands.append(float(st))
        for st in (rng.choice(cands, min(a.per_rec, len(cands)), replace=False) if cands else []):
            wins.append(("masked", st, st + MASK_LEN, st, st + MASK_LEN, [], [], ""))
        for kind, ws, we, s, e, cats, variants, text in wins:
            sl = slice(int(ws * FPS), int(we * FPS))
            ft = feats(J, valid, sl)
            if ft is None:
                continue
            side, target = side_of(variants), ""
            if set(cats) & CONTACT_CATS:
                best = min(ft["dist"].items(), key=lambda kv: kv[1])
                if best[1] < a.contact:  # a fingertip really got close; else leave the target blank
                    target = best[0][1]
                    if not side:
                        near = {h for (h, r), d in ft["dist"].items() if d <= best[1] + 3}
                        side = "both" if len(near) == 2 else next(iter(near))
            rec = np.concatenate([A[sl], J[sl].reshape(sl.stop - sl.start, -1)], axis=1).astype(np.float16)
            frames.append(rec)
            rows.append({"window_id": f"{f}@{s}:{kind}", "file_id": f, "participant": participant(f), "split": split,
                         "kind": kind, "start_s": round(float(ws), 2), "end_s": round(float(we), 2),
                         "annot_start_s": s, "annot_end_s": e, "frame_offset": offset, "n_frames": len(rec),
                         "valid_frac": round(float(valid[sl].mean()), 3),
                         "categories": "|".join(cats), "side": side, "target": target,
                         "variants": " | ".join(variants), "annotation": text,
                         "wrist_speed_max": round(max(ft["speed"].values()), 3),
                         "contact_min_cm": round(min(d for (h, r), d in ft["dist"].items() if r in CONTACT_REGIONS), 1),
                         "lean_change_deg": round(ft["lean_change"], 1)})
            offset += len(rec)
            for c in cats:
                cat_count[(split, c)] += 1
        print(f"{ri + 1}/{len(recs)} {f}: {len(wins)} windows, {len(cands)} mask candidates", flush=True)

    frames = np.concatenate(frames)
    np.save(a.out / "frames.npy", frames)
    with open(a.out / "windows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    kinds = collections.Counter((r["split"], r["kind"]) for r in rows)
    res = {"recordings": len(recs), "participants": len(people), "test_participants": len(test_people),
           "windows": {f"{s}_{k}": v for (s, k), v in sorted(kinds.items())},
           "frames": int(len(frames)), "frames_gb_float16": round(frames.nbytes / 1e9, 2),
           "categories": {f"{s}_{c}": v for (s, c), v in sorted(cat_count.items())},
           "mask": {"speed_m_s": a.speed, "contact_cm": a.contact, "lean_deg": a.lean, "per_rec": a.per_rec},
           "annotated_window_stats": {k: [float(np.percentile([r[k] for r in rows if r["kind"] == "annotated"], q)) for q in (10, 50, 90)]
                                      for k in ("wrist_speed_max", "contact_min_cm", "lean_change_deg")},
           "still_window_stats": {k: [float(np.percentile([r[k] for r in rows if r["kind"] == "still"], q)) for q in (10, 50, 90)]
                                  for k in ("wrist_speed_max", "contact_min_cm", "lean_change_deg")} if any(r["kind"] == "still" for r in rows) else None}
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"),
                                                 "moments": str(a.moments), "poses": str(a.poses), "joints_cache": str(a.joints_cache),
                                                 "model": str(MODEL), "seed": a.seed, "seconds": round(time.time() - t0, 1)}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
