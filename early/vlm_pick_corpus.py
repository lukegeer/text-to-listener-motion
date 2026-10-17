"""Pick the units for the free-caption pilot: the --recs recordings with the most human-labeled moments, per recording every body unit that
overlaps a single-label human moment (at most --anchored) plus random other units up to --per-rec, so the sample has
a few hundred units a human also described. Writes <out>/corpus_units.csv (kind anchored|free, unit, file_id, place,
start_s, end_s, clip_start_s, clip_end_s (unit widened to at least --min-clip seconds), human_label, human_annotation,
entry_name).
    uv run --with numpy python analyses/vlm_pick_corpus.py --out ~/Documents/research/backbone_data/vlm_corpus
"""
import argparse, collections, csv, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--units-dir", type=Path, default=D / "seamless_units_body")
ap.add_argument("--codebook", default="units_clusters_clf_lr_k64_v2_big.csv")
ap.add_argument("--recs", type=int, default=100); ap.add_argument("--per-rec", type=int, default=10); ap.add_argument("--anchored", type=int, default=6)
ap.add_argument("--min-clip", type=float, default=2.5); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); rng = random.Random(a.seed)
units = list(csv.DictReader(open(a.units_dir / "units.csv")))
names = {r["unit"]: r["majority"] for r in csv.DictReader(open(a.units_dir / a.codebook))}
place = {r["file_id"]: r["place"] for r in csv.DictReader(open(D / "seamless_movement" / "where.csv"))}
mom = collections.defaultdict(list)
for r in csv.DictReader(open(D / "seamless_windows" / "windows.csv")):
    cats = [c for c in r["categories"].split("|") if c]
    if r["kind"] == "annotated" and len(cats) == 1:
        mom[r["file_id"]].append((float(r["annot_start_s"]), float(r["annot_end_s"]), cats[0], r["annotation"]))
by = collections.defaultdict(list)
for i, r in enumerate(units):
    by[r["file_id"]].append(i)
recs = sorted((f for f in mom if place.get(f) and by[f]), key=lambda f: -len(mom[f]))[: a.recs]
rows = []
for f in recs:
    anch, free = [], []
    for i in by[f]:
        s, e = float(units[i]["start_s"]), float(units[i]["end_s"]); mid = (s + e) / 2
        hit = [m for m in mom[f] if m[0] <= mid <= m[1]]
        (anch if hit else free).append((i, hit[0] if hit else None))
    rng.shuffle(anch); rng.shuffle(free)
    pick = anch[: a.anchored]; pick += free[: a.per_rec - len(pick)]
    for i, m in pick:
        r = units[i]; s, e = float(r["start_s"]), float(r["end_s"]); pad = max(0.0, a.min_clip - (e - s)) / 2
        rows.append(dict(kind="anchored" if m else "free", unit=i, file_id=f, place=place[f], start_s=s, end_s=e, clip_start_s=round(max(0.0, s - pad), 3), clip_end_s=round(e + pad, 3),
                         human_label=m[2] if m else "", human_annotation=m[3] if m else "", entry_name=names.get(str(i), "")))
with open(a.out / "corpus_units.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "units,", sum(r["kind"] == "anchored" for r in rows), "anchored,", len(recs), "recordings,", round(sum(len(mom[f]) for f in recs) / len(recs), 1), "moments per recording")
