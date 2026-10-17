# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Fetch the Seamless Interaction "movement" features (face tracker head rotation, gaze, per-frame emotion,
facial action units) for every recording we hold skeletons for.

The skeletons under seamless_pose/ were fetched one file at a time from
https://dl.fbaipublicfiles.com/seamless_interaction/<label>/<split>/smplh/<feature>/<file_id>.npy (data/README.md).
The same server holds movement/<feature>/<file_id>.npy at 30 Hz, one row per frame:
alignment_head_rotation (3, radians, the face tracker's head rotation), head_encodings (3), gaze_encodings (2),
emotion_valence (1, -1 to 1), emotion_arousal (1), emotion_scores (8 categories), FAUValue (24 facial action
units), is_valid (1), expression (128, 8 MB per recording, off by default). The dataset label (improvised or
naturalistic) and split (train, dev, test) of a recording are not stored locally, so they are found once by
probing smplh/is_valid with HEAD requests and cached in <out>/where.csv.

Writes <out>/<feature>/<file_id>.npy and <out>/fetch_log.csv (file_id, feature, status, bytes).

    uv run analyses/fetch_movement.py --out ~/Documents/research/backbone_data/seamless_movement/
    uv run analyses/fetch_movement.py --smoke --out <scratch>      # 5 recordings
"""
import argparse, csv, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402

BASE = "https://dl.fbaipublicfiles.com/seamless_interaction"
FEATURES = ["alignment_head_rotation", "head_encodings", "gaze_encodings", "emotion_valence", "emotion_arousal",
            "emotion_scores", "FAUValue", "is_valid"]
PLACES = [f"{lab}/{sp}" for lab in ("improvised", "naturalistic") for sp in ("train", "dev", "test")]


def head_ok(url):
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status == 200
    except urllib.error.HTTPError:
        return False


def where(fid):
    for p in PLACES:
        if head_ok(f"{BASE}/{p}/smplh/is_valid/{fid}.npy"):
            return p
    return ""


def fetch(args):
    place, fid, feat, out = args
    dst = out / feat / f"{fid}.npy"
    if dst.exists() and dst.stat().st_size > 0:
        return fid, feat, "cached", dst.stat().st_size
    err = ""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"{BASE}/{place}/movement/{feat}/{fid}.npy", timeout=60) as r:
                data = r.read()
            dst.write_bytes(data)
            return fid, feat, "ok", len(data)
        except urllib.error.HTTPError as e:
            return fid, feat, f"http {e.code}", 0
        except Exception as e:  # noqa: BLE001
            err = str(e)[:60]; time.sleep(2 * (attempt + 1))
    return fid, feat, f"error {err}", 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--poses", type=Path, default=D / "seamless_pose", help="one subdir per recording, gives the file ids")
    ap.add_argument("--features", nargs="+", default=FEATURES)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="5 recordings")
    a = ap.parse_args()
    t0 = time.time()
    fids = sorted(p.name for p in a.poses.iterdir() if p.is_dir())
    if a.smoke:
        fids = fids[:5]
    a.out.mkdir(parents=True, exist_ok=True)
    for f in a.features:
        (a.out / f).mkdir(exist_ok=True)
    where_csv = a.out / "where.csv"
    places = {r["file_id"]: r["place"] for r in csv.DictReader(open(where_csv))} if where_csv.exists() else {}
    todo = [f for f in fids if f not in places]
    if todo:
        with ThreadPoolExecutor(a.workers) as ex:
            for fid, p in zip(todo, ex.map(where, todo)):
                places[fid] = p
        with open(where_csv, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["file_id", "place"])
            for fid in sorted(places):
                w.writerow([fid, places[fid]])
    print(f"{len(fids)} recordings, {sum(1 for f in fids if places.get(f))} located ({time.time() - t0:.0f} s)", flush=True)
    jobs = [(places[f], f, feat, a.out) for f in fids if places.get(f) for feat in a.features]
    n_ok = 0
    with open(a.out / "fetch_log.csv", "a", newline="") as fh:
        w = csv.writer(fh)
        with ThreadPoolExecutor(a.workers) as ex:
            for i, (fid, feat, status, nbytes) in enumerate(ex.map(fetch, jobs)):
                w.writerow([fid, feat, status, nbytes]); n_ok += status in ("ok", "cached")
                if i % 500 == 0:
                    print(f"{i}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"done, {n_ok}/{len(jobs)} files ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
