# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scikit-learn"]
# ///
"""Does the dense head model put head movement where the human annotator marked a nod or a head shake? (2026-11-05)

Reads score_tokens.py's per-position dump (tables/positions.csv and positions_probs.npy, choice order from results.json)
for a dense head corpus, gives every listening movement token its time (the k-th movement token in a listening span is
the k-th unit of movement.csv before the own turn's start minus the event lead), and compares the positions inside the
annotator's NOD windows (HEAD_SHAKE likewise) with the other listening positions of the same recordings: the model's
probability of any movement and of a pitch-type (yaw-type) movement, the gold share of the same, the greedy prediction,
and the AUC of each probability for inside vs outside. The gold rows say whether the tokens see the marked nods at all.

    uv run analyses/head_nod_check.py --score <score dir> --corpus ~/Documents/research/backbone_data/corpus_v13h --out <report dir>
"""
import argparse, collections, csv, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, wilson  # noqa: E402

CHECKS = {"nod": ("NOD", ("down", "up")), "head_shake": ("HEAD_SHAKE", ("left", "right"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--score", type=Path, required=True, help="score_tokens.py output dir with tables/positions.csv")
    ap.add_argument("--corpus", type=Path, default=D / "corpus_v13h")
    ap.add_argument("--tokens", type=Path, default=D / "seamless_head_tokens", help="head_tokens.py output (movement.csv, centers.json)")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--event-lead", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from sklearn.metrics import roc_auc_score
    a.out.mkdir(parents=True, exist_ok=True)
    choice = json.load(open(a.score / "results.json"))["choice_set"]
    names = json.load(open(a.tokens / "centers.json"))["movement"]["names"]
    name_of = {f"<C{j:03d}>": n for j, n in enumerate(names)}
    kind = {t: ("still" if n == "still" else "pitch" if ("down" in n or "up" in n) and "tilt" not in n else "yaw" if ("left" in n or "right" in n) and "tilt" not in n else "roll") for t, n in name_of.items()}
    cols = {k: np.array([i for i, t in enumerate(choice) if kind.get(t) == k]) for k in ("still", "pitch", "yaw", "roll")}
    turn_start = {f"{e['file_id']}:{e['turn']}": (e["file_id"], float(e["start_s"])) for e in map(json.loads, open(a.corpus / "test.jsonl"))}
    units, clus = collections.defaultdict(list), collections.defaultdict(list)
    for r in csv.DictReader(open(a.tokens / "movement.csv")):
        units[r["file_id"]].append(float(r["start_s"])); clus[r["file_id"]].append(f"<C{int(r['cluster']):03d}>")
    P = np.load(a.score / "tables" / "positions_probs.npy")
    rows = list(csv.DictReader(open(a.score / "tables" / "positions.csv")))
    assert len(rows) == len(P)
    by_turn = collections.defaultdict(list)
    for i, r in enumerate(rows):
        if r["listening"] == "1" and r["gold"].startswith("<C"):
            by_turn[r["turn"]].append(i)
    pos = []  # (file_id, t, p_move, p_pitch, p_yaw, gold_kind, pred_kind)
    bad = aligned = 0
    for turn, idx in by_turn.items():
        f, s = turn_start[turn]
        us = [u for u in units[f] if u < s - a.event_lead]
        if len(us) < len(idx):
            bad += 1; continue
        aligned += [rows[i]["gold"] for i in idx] == clus[f][len(us) - len(idx):len(us)]  # the gold tokens equal the units' clusters at the assigned times
        for t, i in zip(us[-len(idx):], idx):
            p = P[i]
            pos.append((f, t, 1 - p[cols["still"]].sum(), p[cols["pitch"]].sum(), p[cols["yaw"]].sum(), kind[rows[i]["gold"]], kind.get(rows[i]["pred"], "rest")))
    files = {p[0] for p in pos}
    marks = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(open(a.windows)):
        if r["kind"] == "annotated" and r["file_id"] in files:
            for k, (cat, _) in CHECKS.items():
                if cat in r["categories"].split("|"):
                    marks[k][r["file_id"]].append((float(r["annot_start_s"]), float(r["annot_end_s"])))
    res = dict(n_listening_movement_positions=len(pos), n_recordings=len(files), n_turns_unmatched=bad, n_turns=len(by_turn), n_turns_aligned_exactly=aligned)
    for k, (cat, _) in CHECKS.items():
        axis = "pitch" if k == "nod" else "yaw"
        inside = np.array([any(s0 <= t <= s1 for s0, s1 in marks[k].get(f, [])) for f, t, *_ in pos])
        if inside.sum() == 0:
            res[k] = dict(n_inside=0); continue
        pm = np.array([p[2] for p in pos]); pa = np.array([p[3] if axis == "pitch" else p[4] for p in pos])
        gm = np.array([p[5] != "still" for p in pos]); ga = np.array([p[5] == axis for p in pos])
        dm = np.array([p[6] != "still" for p in pos]); da = np.array([p[6] == axis for p in pos])
        n_in, n_out = int(inside.sum()), int((~inside).sum())
        row = dict(n_inside=n_in, n_outside=n_out, n_windows=sum(len(v) for v in marks[k].values()), n_recordings_with_marks=len(marks[k]))
        for nm, x in (("gold_moves", gm), ("gold_" + axis, ga), ("pred_moves", dm), ("pred_" + axis, da)):
            row[nm] = dict(inside=round(float(x[inside].mean()), 3), outside=round(float(x[~inside].mean()), 3),
                           inside_ci=wilson(int(x[inside].sum()), n_in), outside_ci=wilson(int(x[~inside].sum()), n_out))
        for nm, x in (("p_moves", pm), ("p_" + axis, pa)):
            row[nm] = dict(inside=round(float(x[inside].mean()), 3), outside=round(float(x[~inside].mean()), 3), auc_inside_vs_outside=round(float(roc_auc_score(inside, x)), 3))
        res[k] = row
    json.dump(res, open(a.out / "nod_check.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
