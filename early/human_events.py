# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""The human annotator's moments as five-class events, in the layout of seamless_events_v2 (2026-11-05).

One row per annotated moment and class it carries (nod, head_shake, face_touch, hand_gesture, other), start and end
from the annotation itself, probability 1, no side, size or target. Only recordings with at least one annotation get a
file, so a corpus built on this folder has those 1,616 recordings and the classifier's guesses nowhere.

    uv run analyses/human_events.py --out ~/Documents/research/backbone_data/seamless_events_h/
"""
import argparse, csv, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402

CLASS = {"NOD": "nod", "HEAD_SHAKE": "head_shake", "FACE_TOUCH": "face_touch", "OPEN_PALMS": "hand_gesture", "HANDS_CLASPED": "hand_gesture"}
COLS = ["file_id", "participant", "start_s", "end_s", "family", "probability", "side", "size", "size_bin", "target", "n_windows"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    per, n = defaultdict(list), defaultdict(int)
    for r in csv.DictReader(open(a.windows)):
        if r["kind"] != "annotated":
            continue
        fams = sorted({CLASS.get(c, "other") for c in r["categories"].split("|")})
        for f in fams:
            per[r["file_id"]].append(dict(file_id=r["file_id"], participant=r["participant"], start_s=r["annot_start_s"], end_s=r["annot_end_s"],
                                          family=f, probability=1, side="", size="", size_bin="", target="", n_windows=1))
            n[f] += 1
    allrows = []
    for f, rows in per.items():
        rows.sort(key=lambda x: float(x["start_s"]))
        with open(a.out / f"{f}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader(); w.writerows(rows)
        allrows += rows
    with open(a.out / "events_all.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader(); w.writerows(allrows)
    print(f"{len(per)} recordings, {len(allrows)} events, {dict(n)}")


if __name__ == "__main__":
    main()
