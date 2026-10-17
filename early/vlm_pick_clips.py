import csv, sys, random, collections
sys.path.insert(0, "."); sys.path.insert(0, "analyses")
from lib.seamless import D
from cluster_codebook import HEAD_CATS, anchor
rng = random.Random(0)
place = {r["file_id"]: r["place"] for r in csv.DictReader(open(D / "seamless_movement" / "where.csv")) if r["place"]}
rows = list(csv.DictReader(open(D / "seamless_units_body" / "units.csv")))
cl = list(csv.DictReader(open(D / "seamless_units_body" / "units_clusters_clf_lr_k64_v2_big.csv")))
moments = [{"file_id": r["file_id"], "split": r["split"], "s": float(r["annot_start_s"]), "e": float(r["annot_end_s"]),
            "cats": {c for c in r["categories"].split("|") if c} - HEAD_CATS, "annotation": r["annotation"]}
           for r in csv.DictReader(open(D / "seamless_windows" / "windows.csv")) if r["kind"] == "annotated"]
moments = [m for m in moments if m["cats"]]
cats, m_units, _ = anchor(rows, moments)
# labeled candidates: unit anchored to exactly one single-label moment, recording has a place
lab = []
for mi, m in enumerate(moments):
    if len(m["cats"]) != 1 or m["file_id"] not in place: continue
    for ui in m_units[mi]:
        if len(cats[ui]) == 1:
            lab.append((ui, next(iter(m["cats"])), m["annotation"]))
# recordings with the most distinct labeled categories
by_rec = collections.defaultdict(list)
for ui, c, a in lab: by_rec[rows[ui]["file_id"]].append((ui, c, a))
recs = sorted(by_rec, key=lambda f: -len({c for _, c, _ in by_rec[f]}))[:8]
picked, used_cat = [], collections.Counter()
pool = [(ui, c, a) for f in recs for ui, c, a in by_rec[f]]; rng.shuffle(pool)
for ui, c, a in sorted(pool, key=lambda x: used_cat[x[1]]):
    if used_cat[c] >= 2 or len(picked) >= 20: continue
    picked.append(dict(kind="labeled", unit=ui, file_id=rows[ui]["file_id"], place=place[rows[ui]["file_id"]], start_s=rows[ui]["start_s"], end_s=rows[ui]["end_s"],
                       human_label=c, human_annotation=a, entry=cl[ui]["cluster"], entry_name=cl[ui]["majority"])); used_cat[c] += 1
# unlabeled: in those recordings, units with no anchor whose entry is named GESTURE_UNSPECIFIED (or any unanchored unit if short)
unl = [i for i, r in enumerate(rows) if r["file_id"] in recs and not cats[i] and cl[i]["majority"] == "GESTURE_UNSPECIFIED" and float(r["end_s"]) - float(r["start_s"]) >= 0.8]
rng.shuffle(unl)
for i in unl[:20]:
    picked.append(dict(kind="unlabeled", unit=i, file_id=rows[i]["file_id"], place=place[rows[i]["file_id"]], start_s=rows[i]["start_s"], end_s=rows[i]["end_s"],
                       human_label="", human_annotation="", entry=cl[i]["cluster"], entry_name=cl[i]["majority"]))
with open(D / "vlm_pilot" / "clips.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(picked[0])); w.writeheader(); w.writerows(picked)
print(len(picked), "clips from", len({p["file_id"] for p in picked}), "recordings;", dict(used_cat))
for p in picked: print(p["kind"], p["file_id"][-6:], p["start_s"], p["end_s"], p["human_label"], "|", p["human_annotation"][:60], "| entry", p["entry_name"])
