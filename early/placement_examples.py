# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib"]
# ///
"""Two rows per turn, the real listener and the model, over the same partner words, tokens as colored chips.
usage: placement_fig.py <gen.jsonl> <real.jsonl> <tokens.json> <out.png> <id> [<id> ...]"""
import json, re, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
gen_p, real_p, tok_p, out, ids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
TOK = json.load(open(tok_p))
def name(p):
    if p == "<END_B>": return "movement ends"
    d = TOK.get(p, p)
    if " movement " in d: d = d.split(" movement ")[0]
    elif d.startswith("movement "): d = "shape " + d.split()[1].lstrip("CH0") if False else d.split()[1][0] + " " + d.split()[1][1:].lstrip("0")
    return d
plt.rcParams["font.family"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
gen = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(gen_p)}; real = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(real_p)}
NAMES = {"<PAUSE_SHORT>": "pause", "<PAUSE_LONG>": "long pause"}
def span(t):
    m = re.search(r"<PARTNER>(.*?)<SELF>", t, re.S); return re.sub(r"<T>", "", m.group(1)).strip()
rows = []
for i in ids:
    rows.append(("real listener", span(real[i]))); rows.append(("model", span(gen[i]))); rows.append(None)
rows = rows[:-1]
fig = plt.figure(figsize=(11, 8)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 11); ax.set_ylim(0, 8); ax.axis("off"); rend = fig.canvas.get_renderer()
def chip(x, y, p):
    if p.startswith("<"):
        pause = p.startswith("<PAUSE"); lab = NAMES.get(p, name(p))
        t = ax.text(x, y, lab, fontsize=10.5, color="#888" if pause else "#b03a2e", va="center", ha="left", bbox=dict(boxstyle="round,pad=0.22", fc="#f2f2f2" if pause else "#fbe9e7", ec="none"))
        return t, t.get_window_extent(rend).transformed(ax.transData.inverted()).width + 0.22
    t = ax.text(x, y, p, fontsize=11.5, color="black", va="center", ha="left")
    return t, t.get_window_extent(rend).transformed(ax.transData.inverted()).width + 0.1
LH = 0.5; y = 7.6; maxw = 10.85
for r in rows:
    if r is None:
        y -= 0.45; continue
    label, text = r
    ax.text(0.15, y, label, fontsize=10.5, color="#666", va="center", ha="left", style="italic"); x = 1.5
    for p in re.findall(r"<[A-Z_][A-Z_0-9]*>|[^\s<]+", text):
        t, w = chip(x, y, p)
        if x + w > maxw:
            t.remove(); y -= LH; x = 1.5; t, w = chip(x, y, p)
        x += w
    y -= LH
used = 8 - y + 0.2
fig.set_size_inches(11, used); ax.set_ylim(8 - used, 8)
fig.savefig(out, dpi=220); print(out)
