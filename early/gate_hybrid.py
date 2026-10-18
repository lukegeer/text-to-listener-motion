# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Assemble the gate hybrid from cached generations: for every turn, the joint model's reply (v0.jsonl) stands when it has
fewer than --threshold words, otherwise the 9B writer's words with the adapter's tokens (two-stage-9b.jsonl). The judge
cache of the chosen source is copied per turn, so compare_designs.py can score the hybrid without a new judge run.
Writes <gen>/gate-hybrid[-<threshold>].jsonl and judge_gate-hybrid[-<threshold>].jsonl (the four-word hybrid keeps the bare name).

    uv run analyses/gate_hybrid.py --gen ~/Documents/research/backbone_data/gen_hybrid --threshold 4
"""
import argparse, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gen", type=Path, required=True); ap.add_argument("--threshold", type=int, default=4)
    ap.add_argument("--short", default="v0", help="mode file whose reply stands when short"); ap.add_argument("--long", default="two-stage-9b")
    a = ap.parse_args()
    load = lambda f: {json.loads(l)["id"]: json.loads(l) for l in open(f)}
    s, l = load(a.gen / f"{a.short}.jsonl"), load(a.gen / f"{a.long}.jsonl")
    js, jl = load(a.gen / f"judge_{a.short}.jsonl"), load(a.gen / f"judge_{a.long}.jsonl")
    name = "gate-hybrid" if a.threshold == 4 else f"gate-hybrid-{a.threshold}"
    n = 0
    with open(a.gen / f"{name}.jsonl", "w") as fh, open(a.gen / f"judge_{name}.jsonl", "w") as jh:
        for i in l:
            short = s[i]["n_words"] < a.threshold; n += short
            r = dict(s[i] if short else l[i]); r["mode"] = name; r["gate"] = a.short if short else a.long; fh.write(json.dumps(r) + "\n")
            j = dict(js[i] if short else jl[i]); j["mode"] = name; jh.write(json.dumps(j) + "\n")
    print(f"{name}: {len(l)} turns, {n} from {a.short}")


if __name__ == "__main__":
    main()
