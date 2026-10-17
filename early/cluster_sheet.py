# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib", "pillow"]
# ///
"""The codebook names sheet (plan 2026-10-16-codebook step 3, task t-20261016-cbk2): stick-figure GIFs
of sample units from every cluster, one HTML page grouped by cluster, so one can see whether each
cluster is one movement and whether its name fits.

Per cluster: the prototype unit (closest to the center, from --prototypes) first, then --per-cluster
minus one random train units (seed 0), each cut from the joints cache with --pad s either side and
rendered with render_strips.gif (front and side view, 10 fps). The page shows the cluster id, its
name (majority human label), purity, unit count and the top 3 labels, the GIFs in a row, and two
checkboxes per cluster, "mixed" (more than one kind of movement) and "wrong name"; Export writes
marks.csv. GIFs are rendered in parallel (--workers).

    uv run analyses/cluster_sheet.py --out ~/Documents/research/backbone_data/codebook_sheet/
    uv run analyses/cluster_sheet.py --smoke --out <scratch>     # 4 clusters, 2 units each
"""
import argparse, collections, csv, json, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS  # noqa: E402

REPORT = Path(__file__).resolve().parents[2] / "docs" / "reports" / "2026-10-17-codebook-learned"

PAGE = """<!doctype html><meta charset="utf-8"><title>Codebook clusters</title>
<style>body{font-family:system-ui;margin:16px;max-width:1400px}h2{margin:28px 0 4px;font-size:16px}.meta{color:#555;font-size:13px;margin-bottom:6px}
.row{display:flex;flex-wrap:wrap;gap:6px}.row img{width:300px;border:1px solid #ddd}label{margin-right:16px;font-size:13px}
#bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd}</style>
<div id="bar"><b>%d clusters</b>, %d GIFs. Each row is one cluster, the first clip is the one closest to the cluster center, the rest are random. Tick "mixed" when the clips are clearly more than one kind of movement, "wrong name" when the name does not describe most clips. <button onclick="exp()">Export marks.csv</button></div>
%s
<script>function exp(){let r=["cluster,mixed,wrong_name"];document.querySelectorAll("section").forEach(s=>{let c=s.dataset.c;r.push(c+","+(s.querySelector(".m").checked?1:0)+","+(s.querySelector(".w").checked?1:0))});
let a=document.createElement("a");a.href=URL.createObjectURL(new Blob([r.join("\\n")],{type:"text/csv"}));a.download="marks.csv";a.click()}</script>
"""


def render_one(args):
    fid, s, e, title, path = args
    import matplotlib
    matplotlib.use("Agg")
    from render_strips import gif
    J = np.load(D / "seamless_joints" / f"{fid}.npy").astype(np.float32)
    a, b = max(0, int(round(s * FPS))), min(len(J), int(round(e * FPS)))
    J = J[a:b]
    J = J - J[:, [0]].mean(0, keepdims=True)
    gif(np.nan_to_num(J), title, path)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clusters", type=Path, default=D / "seamless_units" / "units_clusters_units_embed_k128.csv")
    ap.add_argument("--table", type=Path, default=REPORT / "tables" / "clusters_whole_k128.csv")
    ap.add_argument("--prototypes", type=Path, default=REPORT / "tables" / "prototypes_whole_k128.csv")
    ap.add_argument("--per-cluster", type=int, default=5)
    ap.add_argument("--pad", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    (a.out / "gifs").mkdir(parents=True, exist_ok=True)
    t0 = time.time(); rng = random.Random(a.seed)
    by = collections.defaultdict(list)
    for r in csv.DictReader(open(a.clusters)):
        if r["split"] == "train":
            by[int(r["cluster"])].append(r)
    meta = {int(r["cluster"]): r for r in csv.DictReader(open(a.table))}
    proto = {int(r["cluster"]): r for r in csv.DictReader(open(a.prototypes))}
    clusters = sorted(by, key=lambda c: -len(by[c]))
    if a.smoke:
        clusters, a.per_cluster = clusters[:4], 2
    jobs, sections = [], []
    for c in clusters:
        picks = []
        if c in proto:
            picks.append(proto[c])
        pool = [r for r in by[c] if not (c in proto and r["file_id"] == proto[c]["file_id"] and r["start_s"] == proto[c]["start_s"])]
        picks += rng.sample(pool, min(a.per_cluster - len(picks), len(pool)))
        names = []
        for k, r in enumerate(picks):
            name = f"c{c:03d}_{k}"
            jobs.append((r["file_id"], float(r["start_s"]) - a.pad, float(r["end_s"]) + a.pad, f"cluster {c} clip {k} ({float(r['end_s']) - float(r['start_s']):.1f} s)", str(a.out / "gifs" / f"{name}.gif")))
            names.append(name)
        m = meta.get(c, {})
        label = (m.get("top3", "").split("|")[0].split(":")[0] or "unnamed").lower().replace("_", " ")
        sections.append(f'<section data-c="{c}"><h2>cluster {c}, {label}</h2><div class="meta">{len(by[c])} train units, purity {m.get("purity", "")}, '
                        f'{m.get("n_anchored_train", "")} human-labeled clips, top labels {m.get("top3", "")}</div><div class="row">'
                        + "".join(f'<img src="gifs/{n}.gif" loading="lazy">' for n in names)
                        + f'</div><label><input type="checkbox" class="m"> mixed</label><label><input type="checkbox" class="w"> wrong name</label></section>')
    print(f"{len(clusters)} clusters, {len(jobs)} gifs", flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    with ProcessPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(render_one, jobs, chunksize=4)):
            if i % 50 == 0:
                print(f"{i}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    (a.out / "sheet.html").write_text(PAGE % (len(clusters), len(jobs), "\n".join(sections)))
    json.dump({"clusters": len(clusters), "gifs": len(jobs), "per_cluster": a.per_cluster, "seconds": round(time.time() - t0, 1)}, open(a.out / "results.json", "w"), indent=1)
    print(f"open {a.out / 'sheet.html'}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
