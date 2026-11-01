# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib", "pillow"]
# ///
"""Blind check of the classifier's nod picks that the annotator did not call a nod (classifier v2, 2026-11-01).

--make: the windows in --list (window_id, categories, nod_score; the disagreements) plus --n-control windows the
annotator did call NOD and the classifier scored at least --thr, shuffled under neutral names (n001...). Each gets the
stick-figure GIF and a plot of the face tracker's three head-rotation axes over the window, the signal the classifier
read. key.csv (name, window_id, group, categories, nod_score) to --out, sheet.html next to the media. the reviewer ticks
"nods" where the head trace shows a nod (two or more dips of a few degrees within a second or so), exports marks.csv.
--score marks.csv: share ticked in each group with Wilson intervals, to results.json in --out.

    uv run analyses/nod_check.py --make --list ../docs/reports/2026-10-29-classifier-v2/tracker2/tables/nod_disagreements.csv \
        --preds ../docs/reports/2026-10-29-classifier-v2/tracker2/tables/test_predictions.csv --out ../docs/reports/2026-10-29-classifier-v2/nod_check/
    uv run analyses/nod_check.py --score ../docs/reports/2026-10-29-classifier-v2/nod_check/marks.csv --out ../docs/reports/2026-10-29-classifier-v2/nod_check/
"""
import argparse, csv, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS, wilson  # noqa: E402
from render_strips import gif, load, window_joints  # noqa: E402
from train_labeler import tracker_window  # noqa: E402

SHEET = """<!doctype html><html><head><meta charset="utf-8"><title>Nod check</title>
<style>body{font-family:sans-serif;margin:16px}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:12px}
.c{border:1px solid #ccc;padding:6px}.c img{width:100%%}label{display:block;margin-top:4px}
#bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ccc}</style></head><body>
<div id="bar"><b>Nod check.</b> Top: the stick figure. Bottom: the face tracker's head rotation over the same seconds, the signal the classifier read.
Tick when the head nods (two or more dips of a few degrees within about a second). Ticks save in this browser. <span id="n"></span>
<button onclick="exportCsv()">Export marks.csv</button></div><div class="g">%s</div>
<script>
const key='nodcheck';let m=JSON.parse(localStorage.getItem(key)||'{}');
document.querySelectorAll('input').forEach(i=>{i.checked=!!m[i.name];i.onchange=()=>{m[i.name]=i.checked;localStorage.setItem(key,JSON.stringify(m));count()}});
function count(){document.getElementById('n').textContent=Object.values(m).filter(v=>v).length+' ticked of %d'}
function exportCsv(){let s='name,nods\\n';document.querySelectorAll('input').forEach(i=>{s+=i.name+','+(i.checked?1:0)+'\\n'})
const a=document.createElement('a');a.href='data:text/csv,'+encodeURIComponent(s);a.download='marks.csv';a.click();}
count();
</script></body></html>"""


def trace_png(r, movement, path):
    fp = movement / "alignment_head_rotation" / f"{r['file_id']}.npy"
    s0, n = int(round(float(r["start_s"]) * FPS)), int(r["n_frames"])
    R = np.degrees(np.load(fp, mmap_mode="r")[s0:s0 + n])
    t = np.arange(len(R)) / FPS
    fig, ax = plt.subplots(figsize=(6, 1.8), dpi=100)
    for i, k in enumerate("xyz"):
        ax.plot(t, R[:, i] - R[:, i].mean(), label=k, lw=1)
    ax.set_xlabel("s"); ax.set_ylabel("deg (centered)"); ax.legend(loc="upper right", fontsize=7, ncol=3); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def make(a):
    F, rows = load(a.windows)
    has = lambda wid: tracker_window(rows[wid], a.movement) is not None  # noqa: E731
    dis = [(r["window_id"], "disagreement", r["nod_score"]) for r in csv.DictReader(open(a.list)) if has(r["window_id"])]
    preds = list(csv.DictReader(open(a.preds)))
    ctrl = sorted([r for r in preds if "NOD" in r["categories"].split("|") and float(r["nod"]) >= a.thr and has(r["window_id"])], key=lambda r: -float(r["nod"]))
    rng = np.random.default_rng(a.seed)
    ctrl = [(r["window_id"], "control", r["nod"]) for r in (ctrl if len(ctrl) <= a.n_control else [ctrl[i] for i in rng.choice(len(ctrl), a.n_control, replace=False)])]
    pick = dis + ctrl
    a.out.mkdir(parents=True, exist_ok=True)
    key = []
    for k, i in enumerate(rng.permutation(len(pick))):
        wid, group, score = pick[i]
        name = f"n{k + 1:03d}"
        r = rows[wid]
        gif(window_joints(F, r), name, a.out / f"{name}.gif")
        trace_png(r, a.movement, a.out / f"{name}.png")
        key.append({"name": name, "window_id": wid, "group": group, "categories": r["categories"], "nod_score": score})
        print(name, flush=True)
    with open(a.out / "key.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
    cells = "".join(f'<div class="c"><img src="{k["name"]}.gif" loading="lazy"><img src="{k["name"]}.png" loading="lazy">'
                    f'<label><input type="checkbox" name="{k["name"]}"> {k["name"]}: nods</label></div>' for k in key)
    (a.out / "sheet.html").write_text(SHEET % (cells, len(key)))
    print(f"open {a.out / 'sheet.html'}")


def score(a):
    key = {k["name"]: k for k in csv.DictReader(open(a.out / "key.csv"))}
    marks = {m["name"]: m["nods"] == "1" for m in csv.DictReader(open(a.score))}
    res = {}
    for group in ("disagreement", "control"):
        names = [n for n, k in key.items() if k["group"] == group and n in marks]
        k_ = sum(marks[n] for n in names)
        res[group] = {"nod_rate": round(k_ / max(1, len(names)), 3), "ci95": wilson(k_, len(names)), "ticked": k_, "n": len(names)}
    res["disagreements_ticked"] = [key[n]["window_id"] for n in key if key[n]["group"] == "disagreement" and marks.get(n)]
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows")
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement")
    ap.add_argument("--list", type=Path, help="nod_disagreements.csv")
    ap.add_argument("--preds", type=Path, help="test_predictions.csv")
    ap.add_argument("--thr", type=float, default=0.431, help="the nod threshold on held-out people")
    ap.add_argument("--n-control", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--score", type=Path, help="marks.csv exported from the sheet")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.make:
        make(a)
    elif a.score:
        score(a)


if __name__ == "__main__":
    main()
