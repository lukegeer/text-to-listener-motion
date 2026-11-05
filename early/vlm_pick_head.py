# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Pick the clips for the video pilot v2 (2026-11-05): 20 annotated moments each of nod, head shake, face touch and hand
(open palms or hands clasped), plus 20 masked windows as controls, from as few recordings as possible among those with a
working tracker. Writes <out>/clips.csv (clip, file_id, place, start_s, end_s, label, categories, annotation).

    uv run analyses/vlm_pick_head.py --out ~/Documents/research/backbone_data/vlm_pilot2/
"""
import argparse, collections, csv, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, partner_id, words  # noqa: E402

LABELS = {"nod": {"NOD"}, "head_shake": {"HEAD_SHAKE"}, "face_touch": {"FACE_TOUCH"}, "hand": {"OPEN_PALMS", "HANDS_CLASPED"}}
HEAD = {"NOD", "HEAD_SHAKE"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-recordings", type=int, default=25)
    ap.add_argument("--listening", action="store_true", help="only moments where the partner speaks and the person does not (controls too)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    place = {r["file_id"]: r["place"] for r in csv.DictReader(open(D / "seamless_movement" / "where.csv")) if r["place"]}
    rows = [r for r in csv.DictReader(open(D / "seamless_windows" / "windows.csv")) if r["file_id"] in place]
    if a.listening:
        W = {}
        def ws(fid):
            if fid not in W:
                W[fid] = words(D / "seamless_pose" / fid)
            return W[fid]
        def listening(r):
            s, e = (float(r["annot_start_s"]), float(r["annot_end_s"])) if r["kind"] == "annotated" else (float(r["start_s"]), float(r["end_s"]))
            pid = partner_id(r["file_id"])
            own = any(w["start"] < e and w["end"] > s for w in ws(r["file_id"]))
            return bool(pid) and not own and any(w["start"] < e and w["end"] > s for w in ws(pid))
        rows = [r for r in rows if r["kind"] in ("annotated", "masked") and listening(r)]
    cand = collections.defaultdict(list)
    for r in rows:
        cats = set(r["categories"].split("|"))
        if r["kind"] == "masked":
            cand["control"].append(r)
        elif r["kind"] == "annotated":
            for lab, want in LABELS.items():
                other_head = (HEAD - want) if want & HEAD else set()
                if cats & want and not cats & other_head:
                    cand[lab].append(r)
    # recordings carrying the most labeled candidates across the four classes
    per_rec = collections.defaultdict(lambda: collections.Counter())
    for lab in LABELS:
        for r in cand[lab]:
            per_rec[r["file_id"]][lab] += 1
    recs = sorted(per_rec, key=lambda f: -sum(min(2, v) for v in per_rec[f].values()))[:a.max_recordings]
    picked = []
    for lab in list(LABELS) + ["control"]:
        pool = [r for r in cand[lab] if r["file_id"] in recs]; rng.shuffle(pool)
        per = collections.Counter()
        for r in sorted(pool, key=lambda r: per[r["file_id"]]):
            if per[r["file_id"]] >= 3 or sum(1 for p in picked if p["label"] == lab) >= a.n:
                continue
            per[r["file_id"]] += 1
            s, e = (float(r["annot_start_s"]), float(r["annot_end_s"])) if lab != "control" else (float(r["start_s"]), float(r["end_s"]))
            picked.append({"clip": "", "file_id": r["file_id"], "place": place[r["file_id"]], "start_s": round(s, 2), "end_s": round(e, 2),
                           "label": lab, "categories": r["categories"], "annotation": r["annotation"], "window_id": r["window_id"]})
    rng.shuffle(picked)
    for i, p in enumerate(picked):
        p["clip"] = f"c{i + 1:03d}"
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "clips.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(picked[0])); w.writeheader(); w.writerows(picked)
    print(len(picked), "clips from", len({p["file_id"] for p in picked}), "recordings", dict(collections.Counter(p["label"] for p in picked)))


if __name__ == "__main__":
    main()
