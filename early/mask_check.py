# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib", "pillow"]
# ///
"""Blind check of the nothing-notable mask (plan 2026-10-04, step 2).

--make: sample --n masked and --n annotated windows from the dataset, render each as a GIF
under a neutral name (c001...), write key.csv (name, window_id, kind, categories, annotation)
to --out and sheet.html next to the GIFs in --media. the reviewer opens the sheet and ticks, per clip, whether the person
does something (an event: gesture, touch, posture change, nod) and whether they hold a notable
posture (a state: arms crossed, hands clasped, on hips, leaning, slumped), then exports marks.csv
(name, has_behavior, has_posture). --sheet rebuilds the page from key.csv without re-rendering.
--score marks.csv: event miss rate of the mask (masked windows ticked "does"), hit rate on
annotated windows (how visible behaviors are in the stick figure at all), and the posture rate of
each kind, all with Wilson intervals, to results.json in --out.

    uv run analyses/mask_check.py --make --out ../docs/reports/2026-10-04-mask-check/
    uv run analyses/mask_check.py --score ../docs/reports/2026-10-04-mask-check/marks.csv \
        --out ../docs/reports/2026-10-04-mask-check/
"""
import argparse, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, wilson  # noqa: E402
from render_strips import gif, load, window_joints  # noqa: E402

SHEET = """<!doctype html><html><head><meta charset="utf-8"><title>Mask check</title>
<style>body{font-family:sans-serif;margin:16px}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:12px}
.c{border:1px solid #ccc;padding:6px}.c img{width:100%%}label{display:block;margin-top:4px}
#bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ccc}</style></head><body>
<div id="bar"><b>Mask check.</b> First box: the person <i>does</i> something (a gesture, a touch, a posture change, a nod, a shift).
Second box: the person <i>holds</i> a notable posture (arms crossed, hands clasped, hands on hips, leaning, slumped). Both can be ticked. Ticks save in this browser. <span id="n"></span>
<button onclick="exportCsv()">Export marks.csv</button></div><div class="g">%s</div>
<script>
const key='maskcheck';let m=JSON.parse(localStorage.getItem(key)||'{}');
for(const k of Object.keys(m)){if(/^c\\d+$/.test(k)){m[k+'_e']=m[k];delete m[k];}}localStorage.setItem(key,JSON.stringify(m));
document.querySelectorAll('input').forEach(i=>{i.checked=!!m[i.name];i.onchange=()=>{m[i.name]=i.checked;localStorage.setItem(key,JSON.stringify(m));count()}});
function count(){const t=Object.entries(m).filter(([k,v])=>v);document.getElementById('n').textContent=t.filter(([k])=>!k.endsWith('_s')).length+' does / '+t.filter(([k])=>k.endsWith('_s')).length+' holds, of %d clips';}
function exportCsv(){let s='name,has_behavior,has_posture\\n';document.querySelectorAll('input[name$="_e"]').forEach(i=>{const n=i.name.slice(0,-2);s+=n+','+(i.checked?1:0)+','+(m[n+'_s']?1:0)+'\\n'});
const a=document.createElement('a');a.href='data:text/csv,'+encodeURIComponent(s);a.download='marks.csv';a.click();}
count();
</script></body></html>"""


def make(a):
    F, rows = load(a.windows)
    rng = np.random.default_rng(a.seed)
    pick = []
    for kind in ("masked", "annotated"):
        ids = sorted(w for w, r in rows.items() if r["kind"] == kind and float(r["valid_frac"]) >= 0.9)
        pick += [(w, kind) for w in rng.choice(ids, a.n, replace=False)]
    order = rng.permutation(len(pick))
    a.media.mkdir(parents=True, exist_ok=True)
    key = []
    for k, i in enumerate(order):
        wid, kind = pick[i]
        name = f"c{k + 1:03d}"
        r = rows[wid]
        gif(window_joints(F, r), name, a.media / f"{name}.gif")
        key.append({"name": name, "window_id": wid, "kind": kind, "categories": r["categories"], "annotation": r["annotation"]})
        print(name, flush=True)
    with open(a.out / "key.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
    write_sheet(key, a.media)
    print(f"open {a.media / 'sheet.html'}")


def write_sheet(key, media):
    cells = "".join(f'<div class="c"><img src="{k["name"]}.gif" loading="lazy">'
                    f'<label><input type="checkbox" name="{k["name"]}_e"> {k["name"]}: does something</label>'
                    f'<label><input type="checkbox" name="{k["name"]}_s"> {k["name"]}: holds a notable posture</label></div>' for k in key)
    (media / "sheet.html").write_text(SHEET % (cells, len(key)))


def score(a):
    key = {k["name"]: k for k in csv.DictReader(open(a.out / "key.csv"))}
    rd = list(csv.DictReader(open(a.score)))
    marks = {m["name"]: m["has_behavior"] == "1" for m in rd}
    posture = {m["name"]: m.get("has_posture") == "1" for m in rd}
    res = {}
    for kind, label in (("masked", "miss_rate"), ("annotated", "hit_rate")):
        names = [n for n, k in key.items() if k["kind"] == kind and n in marks]
        k_ = sum(marks[n] for n in names)
        kp = sum(posture[n] for n in names)
        res[kind] = {label: round(k_ / len(names), 3), "ci95": wilson(k_, len(names)), "ticked": k_, "n": len(names),
                     "posture_rate": round(kp / len(names), 3), "posture_ci95": wilson(kp, len(names)), "posture_ticked": kp}
    res["marked_masked_windows"] = [key[n]["window_id"] for n in key if key[n]["kind"] == "masked" and marks.get(n)]
    res["posture_masked_windows"] = [key[n]["window_id"] for n in key if key[n]["kind"] == "masked" and posture.get(n)]
    res["missed_annotated_categories"] = sorted({c for n in key if key[n]["kind"] == "annotated" and n in marks and not marks[n]
                                                 for c in key[n]["categories"].split("|")})
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows")
    ap.add_argument("--media", type=Path, default=D / "mask_check")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--score", type=Path, help="marks.csv exported from the sheet")
    ap.add_argument("--sheet", action="store_true", help="rebuild sheet.html from key.csv without re-rendering")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.make:
        make(a)
    if a.sheet:
        write_sheet(list(csv.DictReader(open(a.out / "key.csv"))), a.media)
    if a.score:
        score(a)
    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "windows": str(a.windows),
                                                 "media": str(a.media), "seed": a.seed, "seconds": round(time.time() - t0, 1)}, indent=1))


if __name__ == "__main__":
    main()
