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
name (majority human label), purity, unit count and the top 3 labels, the fine phrases of its anchored
train units (top 5 actor+action pairs and top 3 phrases from the 3P-V extraction, matched to the
anchoring moment by <file_id>@<int(annot_start_s)>, anchoring as in cluster_codebook.anchor), the fine
purity (share of anchored units whose moments contain the cluster's top pair), the GIFs in a row, a
text box prefilled with a proposed name (the top actor+action pair in plain words) and two checkboxes,
"mixed" (more than one kind of movement) and "wrong name"; Export writes marks.csv (cluster, name,
mixed, wrong_name). The same names and tallies go to cluster_names_proposed.csv next to the sheet.
GIFs are rendered in parallel (--workers); --no-render skips clips whose GIF already exists.

    uv run analyses/cluster_sheet.py --no-render --out ~/Documents/research/backbone_data/codebook_sheet/
    uv run analyses/cluster_sheet.py --smoke --out <scratch>     # 4 clusters, 2 units each
"""
import argparse, collections, csv, html, json, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D, FPS  # noqa: E402
from cluster_codebook import anchor  # noqa: E402

REPORT = Path(__file__).resolve().parents[2] / "docs" / "reports" / "2026-10-17-codebook-learned"

PAGE = """<!doctype html><meta charset="utf-8"><title>Codebook clusters</title>
<style>body{font-family:system-ui;margin:16px;max-width:1400px}h2{margin:28px 0 4px;font-size:16px}.meta{color:#555;font-size:13px;margin-bottom:6px}
.row{display:flex;flex-wrap:wrap;gap:6px}.row img{width:300px;border:1px solid #ddd}label{margin-right:16px;font-size:13px}.fine{font-size:13px;margin-bottom:6px}.n{width:260px;font-size:13px}
#bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd}</style>
<div id="bar"><b>%d clusters</b>, %d GIFs. Each row is one cluster, the first clip is the one closest to the cluster center, the rest are random. Edit the name box so it describes most clips. Tick "mixed" when the clips are clearly more than one kind of movement, "wrong name" when the coarse name does not describe most clips. <button onclick="exp()">Export marks.csv</button></div>
%s
<script>function exp(){let r=["cluster,name,mixed,wrong_name"];document.querySelectorAll("section").forEach(s=>{let c=s.dataset.c,n='"'+s.querySelector(".n").value.replace(/"/g,'""')+'"';r.push(c+","+n+","+(s.querySelector(".m").checked?1:0)+","+(s.querySelector(".w").checked?1:0))});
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


def fine_phrases(by, windows, extracted):
    """Per cluster: Counter of actor+action pairs, Counter of phrases, number of anchored train units, fine purity."""
    moments = [{"file_id": r["file_id"], "s": float(r["annot_start_s"]), "e": float(r["annot_end_s"]), "cats": set(),
                "key": f'{r["file_id"]}@{int(float(r["annot_start_s"]))}'}
               for r in csv.DictReader(open(windows)) if r["kind"] == "annotated"]
    beh = {}
    for f in sorted(Path(extracted).glob("*.jsonl")):
        for line in open(f):
            d = json.loads(line)
            beh.setdefault(d["id"], d["behaviors"])  # two moment ids occur twice in the extraction, first wins
    rows = [(c, r) for c in by for r in by[c]]
    _, m_units, _ = anchor([r for _, r in rows], moments)
    unit_pairs, unit_phr = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for mi, units in enumerate(m_units):
        for ui in units:
            for b in beh.get(moments[mi]["key"], []):
                unit_pairs[ui][f'{b["actor"]} {b["action"]}'] += 1; unit_phr[ui][b["phrase"]] += 1
    out = {}
    for c in by:
        idx = [ui for ui, (cc, _) in enumerate(rows) if cc == c and unit_pairs[ui]]
        pairs, phr = collections.Counter(), collections.Counter()
        for ui in idx:
            pairs.update(unit_pairs[ui]); phr.update(unit_phr[ui])
        top = pairs.most_common(1)[0][0] if pairs else None
        fine = round(sum(top in unit_pairs[ui] for ui in idx) / len(idx), 3) if idx else None
        out[c] = (pairs, phr, len(idx), fine)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clusters", type=Path, default=D / "seamless_units" / "units_clusters_units_embed_k128.csv")
    ap.add_argument("--table", type=Path, default=REPORT / "tables" / "clusters_whole_k128.csv")
    ap.add_argument("--prototypes", type=Path, default=REPORT / "tables" / "prototypes_whole_k128.csv")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--extracted", type=Path, default=D / "seamless_3pv_extracted")
    ap.add_argument("--no-render", action="store_true", help="skip clips whose GIF already exists")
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
    fine = fine_phrases({c: by[c] for c in clusters}, a.windows, a.extracted)
    jobs, sections, names_csv = [], [], []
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
        pairs, phr, n_anch, fpur = fine[c]
        top_pairs = ", ".join(f"{p} {n}" for p, n in pairs.most_common(5))
        top_phr = ", ".join(f"'{p}' {n}" for p, n in phr.most_common(3))
        proposed = pairs.most_common(1)[0][0].replace("_", " ") if pairs else label
        names_csv.append({"cluster": c, "n_train": len(by[c]), "coarse_name": label, "purity": m.get("purity", ""), "proposed_name": proposed,
                          "top_pairs": top_pairs, "top_phrases": top_phr, "fine_purity": fpur})
        sections.append(f'<section data-c="{c}"><h2>cluster {c}, {label}</h2><div class="meta">{len(by[c])} train units, purity {m.get("purity", "")}, '
                        f'{m.get("n_anchored_train", "")} human-labeled clips, top labels {m.get("top3", "")}</div>'
                        f'<div class="fine">fine phrases ({n_anch} anchored units, fine purity {fpur}): {html.escape(top_pairs)} | {html.escape(top_phr)}</div><div class="row">'
                        + "".join(f'<img src="gifs/{n}.gif" loading="lazy">' for n in names)
                        + f'</div><label>name <input type="text" class="n" value="{html.escape(proposed, quote=True)}"></label>'
                        f'<label><input type="checkbox" class="m"> mixed</label><label><input type="checkbox" class="w"> wrong name</label></section>')
    n_gifs = len(jobs)
    if a.no_render:
        jobs = [j for j in jobs if not Path(j[-1]).exists()]
    print(f"{len(clusters)} clusters, {len(jobs)} gifs to render", flush=True)
    with open(a.out / "cluster_names_proposed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(names_csv[0])); w.writeheader(); w.writerows(names_csv)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(render_one, jobs, chunksize=4)):
            if i % 50 == 0:
                print(f"{i}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    (a.out / "sheet.html").write_text(PAGE % (len(clusters), n_gifs, "\n".join(sections)))
    json.dump({"clusters": len(clusters), "gifs": n_gifs, "rendered": len(jobs), "per_cluster": a.per_cluster,
               "fine_name_differs": sum(r["proposed_name"] != r["coarse_name"] for r in names_csv),
               "seconds": round(time.time() - t0, 1)}, open(a.out / "results.json", "w"), indent=1)
    print(f"open {a.out / 'sheet.html'}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
