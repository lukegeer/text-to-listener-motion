# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""The four persona dials (docs/plan.md, locked 2026-09-30) from the event lists and transcripts.

Per recording, from <events-dir>/<file_id>.csv (label_corpus.py) and the word-timestamped
transcript.jsonl / vad.jsonl in seamless_pose/<file_id>/:
  gesture_rate      hand-family events (illustrator, self_contact, hands_together) overlapping
                    the person's own speech (vad), per minute of own speaking time; posture and
                    head excluded (analyst choice, head labeler weak; not in the plan's locked text).
                    gesture_rate_with_head adds the head family.
  adaptor_share     self_contact / (self_contact + illustrator) over the recording's events.
  amplitude         mean size (wrist travel from rest / shoulder width) over hand-family events.
  pre_answer_latency_s   median over turns of own first word start minus partner's last word
                    end (negative = started while the partner was still talking); a turn is a
                    switch from partner to self in the merged word stream where both runs have
                    at least --min-turn-words words (drops backchannels). Needs the partner
                    recording (same interaction id, other participant); NaN otherwise.
  intra_turn_pauses_per_100w   gaps >= --pause s between consecutive own words inside a turn,
                    per 100 own words. A turn breaks at a partner word (when the partner
                    recording exists) or at a gap over --turn-gap s.
Per participant (P#### without the A/B suffix): pooled over all their recordings (counts and
minutes summed, event sizes and turn latencies pooled). Between-person sd is the sd over
participants, the normaliser of the plan's reward.
Outputs under --out: tables/dials_per_recording.csv, tables/dials_per_participant.csv,
results.json, run.json, figures/dials_dist.png/pdf.

    uv run analyses/dials.py --out ../docs/reports/<date>-dials/
    uv run analyses/dials.py --smoke --events-dir <scratch>/events --out <scratch>/dials
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402

HAND = ("illustrator", "self_contact", "hands_together")
DIALS = ["gesture_rate", "adaptor_share", "amplitude", "pre_answer_latency_s", "intra_turn_pauses_per_100w"]


def participant(file_id):
    return file_id.split("_")[-1].rstrip("AB")


def partner_id(file_id, poses):
    """The other recording of the same interaction (same V_S_I prefix), if fetched."""
    pre = file_id.rsplit("_", 1)[0]
    others = [d.name for d in poses.glob(f"{pre}_*") if d.name != file_id]
    return others[0] if len(others) == 1 else None


def words(pose_dir):
    ws = [w for l in open(pose_dir / "transcript.jsonl") for w in json.loads(l)["words"] if w.get("start") is not None]
    return sorted(ws, key=lambda w: w["start"])


def pauses_and_latencies(own, partner, pause, turn_gap, min_words):
    """(n_pauses, n_words, latencies) over own turns in the merged word stream."""
    stream = sorted([(w["start"], w["end"], 0) for w in own] + [(w["start"], w["end"], 1) for w in partner])
    runs = []  # [who, start, end, n_words, n_pauses]: maximal runs of one speaker
    for s, e, who in stream:
        if runs and runs[-1][0] == who:
            gap = s - runs[-1][2]
            runs[-1][4] += pause <= gap <= turn_gap
            runs[-1][2] = max(runs[-1][2], e); runs[-1][3] += 1
        else:
            runs.append([who, s, e, 1, 0])
    lat = [r[1] - runs[i - 1][2] for i, r in enumerate(runs)
           if i and r[0] == 0 and r[3] >= min_words and runs[i - 1][0] == 1 and runs[i - 1][3] >= min_words]
    return sum(r[4] for r in runs if r[0] == 0), len(own), lat


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events-dir", type=Path, default=D / "seamless_events")
    ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--pause", type=float, default=0.25, help="intra-turn pause: min gap between own words, s")
    ap.add_argument("--turn-gap", type=float, default=2.0, help="a gap over this many seconds ends a turn")
    ap.add_argument("--min-turn-words", type=int, default=3, help="latency: both the partner's run and the answer need this many words")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="5 recordings only")
    a = ap.parse_args()
    t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)

    recs = sorted(f.stem for f in a.events_dir.glob("*.csv") if f.stem != "events_all")
    if a.smoke:
        recs = recs[:5]
    rows, per_p = [], collections.defaultdict(lambda: collections.defaultdict(float))
    pooled = collections.defaultdict(lambda: {"sizes": [], "lat": []})
    for f in recs:
        ev = list(csv.DictReader(open(a.events_dir / f"{f}.csv")))
        pd = a.poses / f
        vad = [json.loads(l) for l in open(pd / "vad.jsonl")]
        speak_min = sum(v["end"] - v["start"] for v in vad) / 60
        hand = [e for e in ev if e["family"] in HAND]
        during = lambda e: any(float(e["start_s"]) < v["end"] and float(e["end_s"]) > v["start"] for v in vad)
        n_speech = sum(during(e) for e in hand)
        n_speech_head = n_speech + sum(during(e) for e in ev if e["family"] == "head")
        n_self = sum(e["family"] == "self_contact" for e in ev)
        n_ill = sum(e["family"] == "illustrator" for e in ev)
        sizes = [float(e["size"]) for e in hand if e["size"]]
        own = words(pd)
        pid = partner_id(f, a.poses)
        has_partner = pid is not None and (a.poses / pid / "transcript.jsonl").exists()
        partner = words(a.poses / pid) if has_partner else []
        n_pause, n_words, lat = pauses_and_latencies(own, partner, a.pause, a.turn_gap, a.min_turn_words)
        rows.append({"file_id": f, "participant": participant(f), "has_partner": int(has_partner),
                     "speaking_min": round(speak_min, 2), "n_words": n_words, "n_turns": len(lat),
                     "n_hand_events": len(hand), "n_hand_events_in_speech": n_speech,
                     "gesture_rate": round(n_speech / speak_min, 3) if speak_min > 0 else np.nan,
                     "gesture_rate_with_head": round(n_speech_head / speak_min, 3) if speak_min > 0 else np.nan,
                     "adaptor_share": round(n_self / (n_self + n_ill), 3) if n_self + n_ill else np.nan,
                     "amplitude": round(float(np.mean(sizes)), 3) if sizes else np.nan,
                     "pre_answer_latency_s": round(float(np.median(lat)), 3) if lat else np.nan,
                     "intra_turn_pauses_per_100w": round(100 * n_pause / n_words, 3) if n_words else np.nan})
        p = per_p[participant(f)]
        p["recordings"] += 1; p["speaking_min"] += speak_min; p["n_words"] += n_words; p["n_turns"] += len(lat)
        p["n_hand_events_in_speech"] += n_speech; p["n_head_in_speech"] += n_speech_head - n_speech
        p["n_self"] += n_self; p["n_ill"] += n_ill; p["n_pause"] += n_pause
        pooled[participant(f)]["sizes"] += sizes; pooled[participant(f)]["lat"] += lat
    prow = []
    for pid, p in sorted(per_p.items()):
        q = pooled[pid]
        prow.append({"participant": pid, "recordings": int(p["recordings"]), "speaking_min": round(p["speaking_min"], 2),
                     "n_words": int(p["n_words"]), "n_turns": int(p["n_turns"]),
                     "gesture_rate": round(p["n_hand_events_in_speech"] / p["speaking_min"], 3) if p["speaking_min"] > 0 else np.nan,
                     "gesture_rate_with_head": round((p["n_hand_events_in_speech"] + p["n_head_in_speech"]) / p["speaking_min"], 3) if p["speaking_min"] > 0 else np.nan,
                     "adaptor_share": round(p["n_self"] / (p["n_self"] + p["n_ill"]), 3) if p["n_self"] + p["n_ill"] else np.nan,
                     "amplitude": round(float(np.mean(q["sizes"])), 3) if q["sizes"] else np.nan,
                     "pre_answer_latency_s": round(float(np.median(q["lat"])), 3) if q["lat"] else np.nan,
                     "intra_turn_pauses_per_100w": round(100 * p["n_pause"] / p["n_words"], 3) if p["n_words"] else np.nan})
    for name, rs in (("dials_per_recording.csv", rows), ("dials_per_participant.csv", prow)):
        with open(a.out / "tables" / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)

    def summ(rs, k):
        v = np.array([r[k] for r in rs], float); v = v[~np.isnan(v)]
        return {"n": int(len(v)), "mean": round(float(v.mean()), 3), "sd": round(float(v.std(ddof=1)), 3),
                "median": round(float(np.median(v)), 3)} if len(v) > 1 else {"n": int(len(v))}
    res = {"recordings": len(rows), "participants": len(prow), "recordings_with_partner": int(sum(r["has_partner"] for r in rows)),
           "pause_s": a.pause, "turn_gap_s": a.turn_gap, "min_turn_words": a.min_turn_words,
           "dials": {k: {"per_recording": summ(rows, k), "per_participant": summ(prow, k),
                         "between_person_sd": summ(prow, k).get("sd")} for k in DIALS + ["gesture_rate_with_head"]},
           "seconds": round(time.time() - t0, 1)}
    (a.out / "results.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    labels = {"gesture_rate": "gesture rate (hand events / min speaking)", "adaptor_share": "adaptor share (0-1)",
              "amplitude": "amplitude (wrist travel / shoulder width)", "pre_answer_latency_s": "pre-answer latency (s)",
              "intra_turn_pauses_per_100w": "intra-turn pauses per 100 words"}
    fig, axes = plt.subplots(1, 5, figsize=(10, 2.2))
    for ax, k, letter in zip(axes, DIALS, "abcde"):
        v = np.array([r[k] for r in prow], float); v = v[~np.isnan(v)]
        ax.hist(v, bins=25)
        ax.set_xlabel(labels[k]); ax.set_title(f"({letter}) n = {len(v)} people", loc="left")
    fig.supylabel("participants")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"dials_dist.{ext}")

    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "repo_commit": None,
                                                 "events_dir": str(a.events_dir), "poses": str(a.poses),
                                                 "seconds": round(time.time() - t0, 1)}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
