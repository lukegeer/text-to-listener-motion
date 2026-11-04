# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "praat-parselmouth"]
# ///
"""Per-word pitch and loudness of every recording's own audio, for prosody tokens in the partner stream.

Streams each participant's wav from the Seamless server (audio/<file_id>.wav, 48 kHz float, ~50 MB), runs
Praat's pitch and intensity trackers through parselmouth, keeps one row per timed transcript word (the order of
lib.seamless.words) and deletes the wav. f0_st is the word's mean pitch in semitones relative to the speaker's
median voiced pitch (nan when no frame of the word is voiced), db the word's mean intensity.

Writes <out>/<file_id>.csv (start, end, f0_st, db), <out>/where.csv (file_id, place) and <out>/log.csv.

    uv run analyses/extract_prosody.py --out ~/Documents/research/backbone_data/seamless_prosody/
    uv run analyses/extract_prosody.py --smoke --out <scratch>
"""
import argparse, csv, sys, tempfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import parselmouth

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, words  # noqa: E402
from fetch_movement import BASE, where  # noqa: E402


def word_rows(wav, ws):
    snd = parselmouth.Sound(str(wav)).resample(16000)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=500)
    inten = snd.to_intensity(time_step=0.01)
    f0, tf = pitch.selected_array["frequency"], pitch.xs()
    st = np.full(len(f0), np.nan); st[f0 > 0] = 12 * np.log2(f0[f0 > 0] / 100)
    st -= np.nanmedian(st)
    db, tdb = inten.values[0], inten.xs()
    rows = []
    for w in ws:
        m = (tf >= w["start"]) & (tf <= w["end"]); md = (tdb >= w["start"]) & (tdb <= w["end"])
        rows.append({"start": round(w["start"], 3), "end": round(w["end"], 3),
                     "f0_st": round(float(np.nanmean(st[m])), 2) if m.any() and not np.isnan(st[m]).all() else "",
                     "db": round(float(db[md].mean()), 1) if md.any() else ""})
    return rows


def one(args):
    fid, place, out, tmp, poses = args
    dst = out / f"{fid}.csv"
    if dst.exists():
        return fid, "cached"
    wav = tmp / f"{fid}.wav"
    try:
        urllib.request.urlretrieve(f"{BASE}/{place}/audio/{fid}.wav", wav)
        rows = word_rows(wav, words(poses / fid))
        with open(dst, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["start", "end", "f0_st", "db"]); w.writeheader(); w.writerows(rows)
        return fid, f"ok {len(rows)}"
    except Exception as e:  # noqa: BLE001
        return fid, f"error {type(e).__name__}: {e}"
    finally:
        wav.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true", help="5 recordings")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fids = sorted(d.name for d in a.poses.iterdir() if (d / "transcript.jsonl").exists())
    if a.smoke:
        fids = fids[:5]
    places = {}
    for p in (D / "seamless_movement" / "where.csv", a.out / "where.csv"):
        if p.exists():
            places.update({r["file_id"]: r["place"] for r in csv.DictReader(open(p)) if r["place"]})
    missing = [f for f in fids if f not in places]
    with ThreadPoolExecutor(a.workers) as ex:
        places.update(dict(zip(missing, ex.map(where, missing))))
    with open(a.out / "where.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["file_id", "place"]); w.writerows((f, places[f]) for f in fids)
    tmp = Path(tempfile.mkdtemp())
    jobs = [(f, places[f], a.out, tmp, a.poses) for f in fids if places[f]]
    with ThreadPoolExecutor(a.workers) as ex, open(a.out / "log.csv", "a", newline="") as fh:
        log = csv.writer(fh)
        for i, (fid, status) in enumerate(ex.map(one, jobs), 1):
            log.writerow([fid, status]); fh.flush()
            if i % 50 == 0 or a.smoke:
                print(i, fid, status, flush=True)
    print(f"{len(fids)} recordings, {sum(1 for f in fids if not places[f])} without a place")


if __name__ == "__main__":
    main()
