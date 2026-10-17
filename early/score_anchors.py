# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Score the composed anchors (compose_anchors.py on the GPU machine: anchors.jsonl and judge.jsonl under --dir) against the human
sentences and labels. Writes results.json, tables/judge.csv (mean PoseScore and its SE per comparison: composed sentence,
raw fragment text, free video caption where present, a random other human sentence; share scored 4 or 5),
tables/category.csv (the composed category against the human labels, any-of match, per label precision and recall, plus
the rule labels' any-of match), tables/kinds.csv (kind and intent counts), figures/judge.png/pdf, and sheet.html (human
sentence, composed sentence, fragment text, words, scores) for reading.
    uv run analyses/score_anchors.py --dir ../docs/reports/2026-10-18-motion-fragments/moments/ --out ../docs/reports/2026-10-18-anchors/moments/
"""
import argparse, collections, csv, html, json, subprocess, sys, time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    A = [json.loads(l) for l in open(a.dir / "anchors.jsonl")]
    J = [json.loads(l) for l in open(a.dir / "judge.jsonl")] if (a.dir / "judge.jsonl").exists() else []
    res = dict(anchors=len(A), parsed=sum(1 for x in A if x["parsed"]), judged_pairs=len(J))
    # judge
    by = collections.defaultdict(list)
    for j in J:
        if isinstance(j["score"], (int, float)) and 1 <= j["score"] <= 5:
            by[j["kind"]].append(float(j["score"]))
    rows = []
    for k, v in sorted(by.items(), key=lambda kv: -np.mean(kv[1])):
        v = np.array(v); rows.append(dict(comparison=k, n=len(v), mean_pose_score=round(float(v.mean()), 3), se=round(float(v.std(ddof=1) / np.sqrt(len(v))), 3), share_4_or_5=round(float((v >= 4).mean()), 3), share_1=round(float((v == 1).mean()), 3)))
    with open(a.out / "tables" / "judge.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["comparison", "n", "mean_pose_score", "se", "share_4_or_5", "share_1"]); w.writeheader(); w.writerows(rows)
    res["judge"] = rows
    # paired: composed minus fragments per unit
    per = collections.defaultdict(dict)
    for j in J:
        if isinstance(j["score"], (int, float)):
            per[j["unit"]][j["kind"]] = j["score"]
    d = [p["composed"] - p["fragments"] for p in per.values() if "composed" in p and "fragments" in p]
    if d:
        res["composed_minus_fragments"] = dict(n=len(d), mean=round(float(np.mean(d)), 3), se=round(float(np.std(d, ddof=1) / np.sqrt(len(d))), 3))
    dv = [p["composed"] - p["video_caption"] for p in per.values() if "composed" in p and "video_caption" in p]
    if dv:
        res["composed_minus_video"] = dict(n=len(dv), mean=round(float(np.mean(dv)), 3), se=round(float(np.std(dv, ddof=1) / np.sqrt(len(dv))), 3))
    # category
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter(); hit = rule_hit = hit2 = 0; n_lab = 0
    kinds, intents = collections.Counter(), collections.Counter()
    for x in A:
        p = x["parsed"] or {}; cats = set(x["human_cats"])
        kinds[p.get("kind", "?")] += 1; intents[p.get("intent", "?")] += 1
        if not cats:
            continue
        n_lab += 1; c = p.get("category")
        hit += c in cats; hit2 += c in cats or bool(set(p.get("secondary") or []) & cats); rule_hit += bool(set(x["rule_labels"]) & cats)
        if c:
            (tp if c in cats else fp)[c] += 1
        for cc in cats - {c}:
            fn[cc] += 1
    res["category"] = dict(n=n_lab, composed_any_match=round(hit / max(1, n_lab), 4), composed_or_secondary=round(hit2 / max(1, n_lab), 4), rule_labels_any_match=round(rule_hit / max(1, n_lab), 4))
    with open(a.out / "tables" / "category.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["category", "human", "composed", "tp", "precision", "recall"])
        for c in sorted(set(tp) | set(fp) | set(fn)):
            hu, co = tp[c] + fn[c], tp[c] + fp[c]
            w.writerow([c, hu, co, tp[c], round(tp[c] / co, 3) if co else "", round(tp[c] / hu, 3) if hu else ""])
    with open(a.out / "tables" / "kinds.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["field", "value", "n"])
        for k, n in kinds.most_common(): w.writerow(["kind", k, n])
        for k, n in intents.most_common(): w.writerow(["intent", k, n])
    res["kinds"] = dict(kinds); res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / "run.json", "w"), indent=1)
    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.bar(range(len(rows)), [r["mean_pose_score"] for r in rows], yerr=[r["se"] for r in rows], color="C0")
    ax.set_xticks(range(len(rows)), [r["comparison"].replace("_", "\n") for r in rows]); ax.set_ylabel("PoseScore vs human (1 to 5)"); ax.set_ylim(1, 5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"judge.{ext}")
    # sheet
    frag = {json.loads(l)["unit"]: json.loads(l) for l in open(a.dir / "fragments.jsonl")} if (a.dir / "fragments.jsonl").exists() else {}
    parts = []
    for x in A[:600]:
        p = x["parsed"] or {}; sc = per.get(x["unit"], {}); f = frag.get(x["unit"], {})
        hum = "<br>".join(f'<b>{html.escape(h["label"])}</b> {html.escape(h["text"])}' for h in x["human"]) or "(no human moment)"
        parts.append(f'<div class="r"><div class="h">{hum}</div><div class="c"><b>{html.escape(str(p.get("category")))}</b> · {html.escape(str(p.get("kind")))} · {html.escape(str(p.get("intent")))} · {html.escape(str(p.get("handedness")))} · scores {html.escape(json.dumps(sc))}<br>{html.escape(str(p.get("sentence")))}</div><div class="w">said: {html.escape(x["words"] or "(silent)")}</div><div class="f">{html.escape(f.get("text", ""))}</div></div>')
    (a.out / "sheet.html").write_text('<!doctype html><meta charset="utf-8"><title>anchors</title><style>body{font-family:system-ui;margin:16px;font-size:13px} .r{border-bottom:1px solid #ddd;padding:8px 0} .h{color:#333} .c{background:#eef3ff;padding:4px;margin:4px 0} .w{color:#666} .f{color:#777;font-size:11px}</style>' + "".join(parts))
    print(json.dumps({k: res[k] for k in ("judge", "category", "composed_minus_fragments") if k in res}, indent=1))


if __name__ == "__main__":
    main()
