# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""One self-contained HTML demo page for the in-class talk (t-20261012-demo).

Reads generate.py's output (--gen: v0.jsonl, real.jsonl, v0_sweep_<dial>.jsonl with five
percentile levels per dial), the test corpus for the partner lines, the dials table for the
real dials of the held-out people, and the mask-check GIFs (key.csv maps cNNN to window id
and categories; windows.csv adds side and timing). Writes --out, an HTML file with no
external fonts, scripts or images: at most --per-family annotated (never masked) clips per
behavior family embedded as base64 GIFs, four dial sliders over the sweep levels with three
fixed partner prompts, a persona panel with six held-out people (real dials, three real turns
beside three v0 turns), chips that play the matching clip, and a footer with model, training
size and date. Ends with a self-check: the file parses, every element id the script uses
exists, every chip family has a clip, every dial has its five levels.

    uv run analyses/demo_page.py --gen ~/Documents/research/backbone_data/v0/gen \\
        --out ../docs/talks/2026-10-19-demo.html
    uv run analyses/demo_page.py --smoke --out /tmp/demo_smoke.html
"""
import argparse, base64, csv, datetime, html, json, re, sys
from html.parser import HTMLParser
from pathlib import Path

D = Path.home() / "Documents/research/backbone_data"
HERE = Path(__file__).resolve().parents[2]

# family -> (chip name, key.csv categories)
FAMILIES = {
    "face": ("touches face", {"FACE_TOUCH"}),
    "head_hair": ("touches head or hair", {"HEAD_HAIR_TOUCH"}),
    "neck": ("touches neck", {"NECK_TOUCH"}),
    "body": ("touches body", {"BODY_TOUCH"}),
    "gesture": ("hand gesture", {"GESTURE_UNSPECIFIED", "OPEN_PALMS", "POINT_OUTWARD", "HANDS_RAISE", "DEPICT", "BEAT", "EMBLEM"}),
    "hands_together": ("hands together", {"HANDS_CLASPED", "HANDS_RUB_TAP"}),
    "posture": ("posture shift", {"LEAN_BACK", "LEAN_FORWARD", "LEAN_SIDE", "SHIFT_SWAY", "STRAIGHTEN", "SLUMP_HUNCH"}),
    "head": ("head movement", {"NOD", "HEAD_TURN", "HEAD_SHAKE", "HEAD_TILT", "HEAD_DOWN", "HEAD_UP"}),
}
TARGET_FAM = {"<FACE>": "face", "<HEAD_T>": "head_hair", "<NECK>": "neck", "<BODY>": "body"}
TOKEN_FAM = {"<ILLUSTRATOR>": "gesture", "<HANDS_TOGETHER>": "hands_together", "<POSTURE>": "posture", "<HEAD>": "head"}
SIDE = {"<L>": "left", "<R>": "right", "<BOTH>": "both hands"}
SIZE = {"<SMALL>": "small", "<MEDIUM>": "medium", "<LARGE>": "large"}
# sweep file suffix -> (slider name, unit, format)
DIALS = {
    "gesture_rate": ("gesture rate", "per speaking minute", "{:.1f}"),
    "adaptor_share": ("self-touch share", "of hand movements", "{:.0%}"),
    "amplitude": ("movement size", "shoulder widths", "{:.2f}"),
    "intra_turn_pauses_per_100w": ("pauses", "per 100 words", "{:.1f}"),
}
TOK = re.compile(r"<[A-Z_]+>|[^<\s]+")


def jl(p):
    return [json.loads(l) for l in open(p)]


def segments(text):
    """Turn a generated string into [{'t': words}] and chip dicts for the page."""
    toks = TOK.findall(text.split("\n")[-1] if text.startswith("feeling:") else text)
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t == "<SELF_CONTACT>" or t in TOKEN_FAM:
            fam, parts, i = (None if t == "<SELF_CONTACT>" else TOKEN_FAM[t]), [], i + 1
            while i < len(toks) and toks[i] in SIDE | SIZE | TARGET_FAM:
                if toks[i] in TARGET_FAM:
                    fam = TARGET_FAM[toks[i]]
                else:
                    parts.append((SIDE | SIZE)[toks[i]])
                i += 1
            name = FAMILIES[fam][0] if fam else "touches self"
            fam = fam or "face"  # ponytail: untargeted self-touch plays the face clip
            out.append({"c": ", ".join([name, *parts]), "f": fam})
            continue
        if t.startswith("<PAUSE"):
            out.append({"c": "…" if t == "<PAUSE_SHORT>" else "… …", "k": "pause"})
        elif t.startswith("<LAT"):
            out.append({"c": "answers quickly" if t == "<LAT_SHORT>" else "answers after a wait", "k": "lat"})
        elif t == "<END_B>":
            n = 1
            while i + n < len(toks) and toks[i + n] == "<END_B>":
                n += 1
            out.append({"c": "end" + (f" ×{n}" if n > 1 else ""), "k": "end"})
            i += n
            continue
        elif t.startswith("<"):
            out.append({"c": t.strip("<>").lower(), "k": "end"})
        else:
            if out and "t" in out[-1]:
                out[-1]["t"] += " " + t
            else:
                out.append({"t": t})
        i += 1
    return out


def n_fam(text):
    return sum(1 for s in segments(text) if "f" in s)


def pick_clips(key_csv, windows_csv, media, per_family, max_bytes):
    win = {r["window_id"]: r for r in csv.DictReader(open(windows_csv))}
    rows = [r for r in csv.DictReader(open(key_csv)) if r["kind"] == "annotated"]
    clips = {}
    for fam, (name, cats) in FAMILIES.items():
        cand = []
        for r in rows:
            rc = set(r["categories"].split("|"))
            if not rc & cats:
                continue
            size = (media / f"{r['name']}.gif").stat().st_size
            if size <= max_bytes:
                cand.append((len(rc - cats), size, r))
        cand.sort(key=lambda c: (c[0], c[1]))
        clips[fam] = []
        for _, size, r in cand[:per_family]:
            w = win.get(r["window_id"], {})
            dur = f"{float(w['end_s']) - float(w['start_s']):.0f} s" if w else ""
            label = r["annotation"].strip() or name
            meta = ", ".join(x for x in [name, w.get("side", ""), dur] if x)
            clips[fam].append({"src": "data:image/gif;base64," + base64.b64encode((media / f"{r['name']}.gif").read_bytes()).decode(),
                               "label": label, "meta": f"{meta} (clip {r['name']}, {size / 1e6:.1f} MB)"})
    return clips


CSS = """body{font-family:Helvetica,Arial,sans-serif;color:#000;background:#fff;margin:0;font-size:24px;line-height:1.4}
h1{font-size:36px;margin:0 0 8px}h2{font-size:30px;margin:28px 0 8px;border-top:3px solid #000;padding-top:12px}
#main{margin-right:34vw;padding:24px}#side{position:fixed;top:0;right:0;width:32vw;height:100vh;border-left:3px solid #000;padding:24px;box-sizing:border-box;overflow:auto}
#side img{width:100%;image-rendering:auto}#clipname{font-size:22px;margin-top:8px}#clipmeta{font-size:18px;color:#555}
.dials{display:grid;grid-template-columns:1fr 1fr;gap:16px 40px}.dial label{font-weight:bold}.dial input{width:100%}
.ticks{display:flex;justify-content:space-between;font-size:16px;color:#333}.ticks span{width:19%;text-align:center}
.turn{margin:14px 0;padding:10px 14px;border-left:6px solid #ccc}.partner{color:#666;font-size:22px}.patient{margin-top:4px}
.chip{display:inline-block;border-radius:14px;padding:1px 12px;margin:2px 3px;font-size:19px;cursor:pointer;border:2px solid transparent;vertical-align:middle}
.chip.beh{background:#cfe3ff;border-color:#2b6cb0}.chip.beh:hover{background:#2b6cb0;color:#fff}.chip.pause{background:#eee;color:#000;letter-spacing:2px}
.chip.lat{background:#f3ecd2;font-size:16px}.chip.end{background:none;color:#aaa;font-size:14px;padding:0 4px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:24px}.cols h3{margin:8px 0;font-size:24px}.sub{color:#555;font-size:20px}
table{border-collapse:collapse;font-size:20px;margin:8px 0}td{padding:2px 16px 2px 0}select{font-size:22px}
footer{margin-top:40px;border-top:3px solid #000;padding-top:10px;font-size:18px;color:#333}"""

JS = """const D=DATA;const S=document.getElementById('side');let last={};
function chips(segs){return segs.map(s=>'t'in s?' '+esc(s.t)+' ':`<span class="chip ${s.f?'beh':s.k}" ${s.f?`data-f="${s.f}"`:''}>${esc(s.c)}</span>`).join('')}
function esc(x){return x.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function turn(p,segs){return `<div class="turn"><div class="partner">${esc(p)}</div><div class="patient">${chips(segs)}</div></div>`}
function showDial(d){const i=+document.getElementById('sl_'+d).value;const L=D.sweeps[d].levels[i];
document.getElementById('dialtitle').textContent=`${D.sweeps[d].name} at the ${L.pct}th percentile (${L.label}); the other three dials at their median`;
document.getElementById('dialturns').innerHTML=D.sweeps[d].turns[i].map(t=>turn(t.p,t.s)).join('')}
function showPerson(){const p=D.people[document.getElementById('person').value];
document.getElementById('pdials').innerHTML=p.dials.map(r=>`<tr><td>${esc(r[0])}</td><td><b>${esc(r[1])}</b></td></tr>`).join('');
document.getElementById('realturns').innerHTML=p.turns.map(t=>turn(t.p,t.r)).join('');
document.getElementById('genturns').innerHTML=p.turns.map(t=>turn(t.p,t.g)).join('')}
document.addEventListener('click',e=>{const f=e.target.dataset&&e.target.dataset.f;if(!f)return;const cs=D.clips[f];if(!cs.length)return;
last[f]=((last[f]??-1)+1)%cs.length;const c=cs[last[f]];document.getElementById('clip').src=c.src;
document.getElementById('clipname').textContent=c.label;document.getElementById('clipmeta').textContent=c.meta;
document.getElementById('clipchip').textContent=e.target.textContent});
for(const d of Object.keys(D.sweeps)){document.getElementById('sl_'+d).oninput=()=>showDial(d)}
document.getElementById('person').onchange=showPerson;showDial(Object.keys(D.sweeps)[0]);showPerson();"""

IDS = ["side", "clip", "clipname", "clipmeta", "clipchip", "dialtitle", "dialturns", "person", "pdials", "realturns", "genturns"]


def build(a):
    test = {f"{e['file_id']}:{e['turn']}": e for e in jl(a.corpus / "test.jsonl")}

    def partner(i):
        m = test[i]["messages"]
        return m[-2]["content"] if m[-2]["role"] == "user" else ""

    # sweeps: five levels per dial, same prompts everywhere
    sweeps, per_id = {}, {}
    for d in DIALS:
        rows = jl(a.gen / f"v0_sweep_{d}.jsonl")
        lv = {}
        for r in rows:
            lv.setdefault(r["dial_setting"]["percentile"], {"value": r["dial_setting"]["value"], "turns": {}})["turns"][r["id"]] = r
            per_id.setdefault(r["id"], []).append(min(n_fam(r["text"]), 4) + (r["n_words"] >= 2))
        sweeps[d] = dict(sorted(lv.items()))
    ids = [i for i in per_id if len(partner(i).split()) >= 5 and all(i in L["turns"] for s in sweeps.values() for L in s.values())]
    ids.sort(key=lambda i: (-sum(per_id[i]), i))
    prompts = ids[: 1 if a.smoke else 3]
    sweeps_out = {}
    for d, (name, unit, fmt) in DIALS.items():
        lv = sweeps[d]
        sweeps_out[d] = {"name": name, "unit": unit,
                         "levels": [{"pct": p, "value": L["value"], "label": fmt.format(L["value"]) + " " + unit} for p, L in lv.items()],
                         "turns": [[{"p": partner(i), "s": segments(L["turns"][i]["text"])} for i in prompts] for L in lv.values()]}

    # persona panel
    v0 = {r["id"]: r for r in jl(a.gen / "v0.jsonl")}
    real = {r["id"]: r for r in jl(a.gen / "real.jsonl")}
    dials = {r["participant"]: r for r in csv.DictReader(open(a.dials))}
    by_p = {}
    for i, r in v0.items():
        if i in real and len(partner(i).split()) >= 3 and real[i]["n_words"] >= 4 and r["n_words"] >= 1:
            by_p.setdefault(r["participant"], []).append(i)
    people = sorted(by_p, key=lambda p: (-sum(n_fam(v0[i]["text"]) > 0 for i in by_p[p]), p))[: 2 if a.smoke else 6]
    people_out = {}
    for p in people:
        tids = sorted(by_p[p], key=lambda i: (-(n_fam(v0[i]["text"]) > 0), -real[i]["n_words"], i))[:3]
        d = dials[p]
        people_out[p] = {"dials": [("gesture rate", f"{float(d['gesture_rate']):.1f} per speaking minute"),
                                   ("self-touch share", f"{float(d['adaptor_share']):.0%} of hand movements"),
                                   ("movement size", f"{float(d['amplitude']):.2f} shoulder widths"),
                                   ("answers after", f"{float(d['pre_answer_latency_s']):.1f} s"),
                                   ("pauses", f"{float(d['intra_turn_pauses_per_100w']):.1f} per 100 words"),
                                   ("speaking time in the data", f"{float(d['speaking_min']):.0f} min, {int(d['n_words']):,} words")],
                         "turns": [{"p": partner(i), "r": segments(real[i]["text"]), "g": segments(v0[i]["text"])} for i in tids]}

    clips = pick_clips(a.key, a.windows, a.media, 1 if a.smoke else a.per_family, a.max_clip_mb * 1e6)
    run = json.load(open(a.gen / "run.json"))
    cr = json.load(open(a.corpus_results))
    train_n, train_people = cr["examples_per_split"]["train"], cr["people_per_split"]["train"]
    data = {"sweeps": sweeps_out, "people": people_out, "clips": clips}

    sliders = "".join(
        f'<div class="dial"><label for="sl_{d}">{html.escape(s["name"])}</label>'
        f'<input type="range" id="sl_{d}" min="0" max="4" step="1" value="2">'
        f'<div class="ticks">{"".join(f"<span>{L['pct']}th<br>{html.escape(L['label'].split(' ')[0])}</span>" for L in s["levels"])}</div>'
        f'<div class="sub">{html.escape(s["unit"])}</div></div>' for d, s in sweeps_out.items())
    options = "".join(f'<option value="{p}">{p}</option>' for p in people_out)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>backbone demo, {a.date}</title><style>{CSS}</style></head><body>
<div id="main">
<h1>One stream: words, pauses and body movements</h1>
<div class="sub">Grey line: what the conversation partner just said. Below it: the generated patient turn. Blue chips are body movements (click one to see a real clip of that movement on the right); grey &hellip; chips are pauses.</div>
<h2>1. Turn one dial</h2>
<div class="dials">{sliders}</div>
<div class="sub" id="dialtitle"></div>
<div id="dialturns"></div>
<h2>2. Play a real person</h2>
<div>Held-out participant <select id="person">{options}</select> (never seen in training)</div>
<table id="pdials"></table>
<div class="cols"><div><h3>What they really did</h3><div id="realturns"></div></div><div><h3>Generated for them (v0)</h3><div id="genturns"></div></div></div>
<footer>Model: {html.escape(run.get("model", ""))} with a LoRA adapter (v0) and 20 new behavior tokens; trained on {train_n:,} turns of {train_people} Seamless Interaction participants; the {len(people_out)} people above are among the {run.get("n_people", "")} held out; generation seed {run.get("args", {}).get("seed", "")}; page built {a.date}. Clips: Seamless Interaction skeletons, annotated moments only.</footer>
</div>
<div id="side"><h2 style="margin-top:0;border:0;padding:0">Clip</h2><div class="sub">Click a blue chip. <span id="clipchip"></span></div><img id="clip" alt="" src=""><div id="clipname"></div><div id="clipmeta"></div></div>
<script>const DATA={json.dumps(data, separators=(",", ":"))};{JS}</script>
</body></html>"""
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(page)
    return data


def check(out, data):
    class P(HTMLParser):
        ids = set()

        def handle_starttag(self, tag, attrs):
            self.ids.update(v for k, v in attrs if k == "id")
    p = P()
    p.feed(out.read_text())
    missing = [i for i in IDS if i not in p.ids] + [f"sl_{d}" for d in data["sweeps"] if f"sl_{d}" not in p.ids]
    fams = {s["f"] for sw in data["sweeps"].values() for lv in sw["turns"] for t in lv for s in t["s"] if "f" in s}
    fams |= {s["f"] for pp in data["people"].values() for t in pp["turns"] for k in "rg" for s in t[k] if "f" in s}
    no_clip = sorted(f for f in fams if not data["clips"].get(f))
    short = {d: len(s["levels"]) for d, s in data["sweeps"].items() if len(s["levels"]) != 5}
    assert not missing, f"missing ids {missing}"
    assert not short, f"dials without five levels {short}"
    n = sum(len(c) for c in data["clips"].values())
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB, {n} clips, families used {sorted(fams)}, families without clip {no_clip}, "
          f"dials {list(data['sweeps'])} all five levels, {len(data['people'])} people")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", type=Path, default=D / "v0/gen", help="generate.py output dir (v0.jsonl, real.jsonl, v0_sweep_*.jsonl, run.json)")
    ap.add_argument("--corpus", type=Path, default=D / "corpus_v1")
    ap.add_argument("--corpus-results", type=Path, default=HERE / "docs/reports/2026-10-15-corpus-v1/results.json")
    ap.add_argument("--dials", type=Path, default=HERE / "docs/reports/2026-10-13-dials/tables/dials_per_participant.csv")
    ap.add_argument("--key", type=Path, default=HERE / "docs/reports/2026-10-04-mask-check/key.csv")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows/windows.csv")
    ap.add_argument("--media", type=Path, default=D / "mask_check")
    ap.add_argument("--per-family", type=int, default=2)
    ap.add_argument("--max-clip-mb", type=float, default=2.0, help="skip GIFs larger than this")
    ap.add_argument("--date", default=str(datetime.date.today()))
    ap.add_argument("--out", type=Path, required=True, help="the HTML file to write")
    ap.add_argument("--smoke", action="store_true", help="1 prompt, 2 people, 1 clip per family")
    a = ap.parse_args()
    check(a.out, build(a))


if __name__ == "__main__":
    main()
