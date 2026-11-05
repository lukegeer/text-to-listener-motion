# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Corpus v1: one chat-format training example per own-speech turn, interleaving words with
pause, latency and behavior tokens (docs/plan.md §3, survey 2026-10-13 "What we borrow").

Per recording (all 1,663 with events in <events-dir>; the partner recording is the other file of
the same interaction, as in dials.py):
  turn      a maximal run of own words in the merged own+partner word stream (any partner word
            ends it), additionally cut at gaps over --turn-gap s. Without a partner recording
            only the gap rule applies and the example is flagged has_partner = 0.
  system    persona: the speaker's participant-level dials (dials_per_participant.csv) as plain
            words (terciles over participants) and numbers.
  user      the partner's previous run (text), preceded by up to --history earlier runs
            (partner / own alternating) as extra messages; empty when there is none.
  assistant "feeling: <3P-IS annotation>" line when a 3P-IS moment overlaps the turn, then the
            words with: <LAT_SHORT>/<LAT_LONG> first (latency = own first word start minus the
            partner's last word end, split at --lat-split, default 0.3 s);
            <PAUSE_SHORT> (250-600 ms) / <PAUSE_LONG> (> 600 ms) between words; a family token
            (<ILLUSTRATOR> <SELF_CONTACT> <HANDS_TOGETHER> <POSTURE> <HEAD>) before the word whose
            start is closest to the event start, followed by <L>/<R>/<BOTH> when the event has a
            side, <SMALL>/<MEDIUM>/<LARGE> for the hand families (size is wrist travel), and
            <FACE>/<HEAD_T>/<NECK>/<BODY> for a targeted self-contact; <END_B> after the word whose
            end is closest to the event end when that is a later word. An event belongs to the turn
            in which it starts (from --event-lead s before the first word to the last word); events
            starting outside every own turn are not in the corpus (share in results.json).
  split     windows.csv's split column by participant (train / test); val = --val-share of the
            train people, fixed seed; participants absent from windows.csv are assigned by the same
            seed. text_only = 1 marks --text-only-share of the train examples (the trainer strips
            the tokens from those; survey item 3).
Outputs: <corpus-dir>/{tokens.json,train.jsonl,val.jsonl,test.jsonl} and under --out results.json,
run.json, tables/token_counts.csv, figures/tokens_per_100_words.png/pdf.

    uv run analyses/build_corpus.py --out ../docs/reports/<date>-corpus-v1/
    uv run analyses/build_corpus.py --smoke --corpus-dir <scratch>/corpus --out <scratch>/report
"""
import argparse, re, collections, csv, json, random, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, participant, partner_id, words  # noqa: E402

HAND = ("illustrator", "self_contact", "hands_together")
FAMILY = {"illustrator": "<ILLUSTRATOR>", "self_contact": "<SELF_CONTACT>", "hands_together": "<HANDS_TOGETHER>",
          "posture": "<POSTURE>", "head": "<HEAD>"}
SIDE = {"left": "<L>", "right": "<R>", "both": "<BOTH>"}
SIZE = {"small": "<SMALL>", "medium": "<MEDIUM>", "large": "<LARGE>"}
NO_END = False  # --no-end-token
TARGET = {"face": "<FACE>", "head": "<HEAD_T>", "neck": "<NECK>", "body": "<BODY>"}
# token -> plain name; the trainer initialises each new row from the sub-words of the name
TOKENS = {"<LAT_SHORT>": "answers quickly", "<LAT_LONG>": "answers after a wait",
          "<PAUSE_SHORT>": "short pause", "<PAUSE_LONG>": "long pause",
          "<ILLUSTRATOR>": "hand gesture", "<SELF_CONTACT>": "touches self", "<HANDS_TOGETHER>": "hands together",
          "<POSTURE>": "posture shift", "<HEAD>": "head movement",
          "<L>": "left hand", "<R>": "right hand", "<BOTH>": "both hands",
          "<SMALL>": "small movement", "<MEDIUM>": "medium movement", "<LARGE>": "large movement",
          "<FACE>": "touches face", "<HEAD_T>": "touches head", "<NECK>": "touches neck", "<BODY>": "touches body",
          "<END_B>": "movement ends"}
DIAL_WORDS = {"gesture_rate": ("rarely gestures", "gestures now and then", "gestures a lot"),
              "adaptor_share": ("almost never touches themself", "sometimes touches themself", "often touches themself"),
              "amplitude": ("small movements", "medium-sized movements", "large movements"),
              "pre_answer_latency_s": ("answers right away", "answers after a short wait", "answers slowly"),
              "intra_turn_pauses_per_100w": ("rarely pauses mid-sentence", "pauses mid-sentence now and then", "pauses mid-sentence often")}
PERSONA_HEAD = "You are a person in a face-to-face conversation. Reply as they would, with their feeling, words, pauses and body movements."


def tercile_words(v, cuts, names):
    return names[int(np.searchsorted(cuts, v))]


def persona(d, cuts):
    """System prompt from one participant's dials row; plain words and numbers."""
    f = lambda k: float(d[k]) if d[k] not in ("", "nan") else None
    parts = []
    g = f("gesture_rate")
    if g is not None:
        parts.append(f"{tercile_words(g, cuts['gesture_rate'], DIAL_WORDS['gesture_rate'])} ({g:.0f} gestures per speaking minute)")
    s = f("adaptor_share")
    if s is not None:
        parts.append(f"{tercile_words(s, cuts['adaptor_share'], DIAL_WORDS['adaptor_share'])} ({100 * s:.0f}% of hand movements are self-touch)")
    m = f("amplitude")
    if m is not None:
        parts.append(f"{tercile_words(m, cuts['amplitude'], DIAL_WORDS['amplitude'])} (wrists travel {m:.2f} shoulder widths)")
    lat = f("pre_answer_latency_s")
    if lat is not None:
        parts.append(f"{tercile_words(lat, cuts['pre_answer_latency_s'], DIAL_WORDS['pre_answer_latency_s'])} (after {lat:.1f} s)")
    p = f("intra_turn_pauses_per_100w")
    if p is not None:
        parts.append(f"{tercile_words(p, cuts['intra_turn_pauses_per_100w'], DIAL_WORDS['intra_turn_pauses_per_100w'])} ({p:.0f} pauses per 100 words)")
    return PERSONA_HEAD + " This person " + "; ".join(parts) + "."


EMOTIONS = ["angry", "contemptuous", "disgusted", "afraid", "happy", "neutral", "sad", "surprised"]  # emotion_scores channel order (Seamless Interaction README)


def load_emotion(mdir, f):
    """Per-frame valence (n,), arousal (n,), emotion scores (n, 8) of a recording, or None."""
    ps = [mdir / k / f"{f}.npy" for k in ("emotion_valence", "emotion_arousal", "emotion_scores")]
    if not all(p.exists() for p in ps):
        return None
    v, ar, sc = (np.load(p).astype(np.float32) for p in ps)
    return v.ravel(), ar.ravel(), sc


def emotion_line(emo, s, e, fps=30):
    """One sentence on the speaker's face-model emotion over the turn (from 1 s before the first word)."""
    v, ar, sc = emo
    i, j = max(0, int((s - 1) * fps)), min(len(v), int(e * fps) + 1)
    if j - i < 5:
        return ""
    val, aro = float(np.nanmean(v[i:j])), float(np.nanmean(ar[i:j]))
    top = EMOTIONS[int(np.bincount(sc[i:j].argmax(1), minlength=8).argmax())]
    vw = "positive" if val > 0.1 else "negative" if val < -0.1 else "neutral in mood"
    aw = "worked up" if aro > 0.5 else "calm" if aro < 0.2 else "moderately engaged"
    return f" Right now they look {top}, {vw} and {aw} (valence {val:+.2f}, arousal {aro:.2f})."


def runs_of(own, partner, turn_gap):
    """Runs [(who, [words])] of the merged word stream; own runs also cut at gaps over turn_gap."""
    stream = sorted([(w["start"], w["end"], 0, w) for w in own] + [(w["start"], w["end"], 1, w) for w in partner],
                    key=lambda x: (x[0], x[1]))
    runs = []
    for s, e, who, w in stream:
        if runs and runs[-1][0] == who and not (who == 0 and s - runs[-1][1][-1]["end"] > turn_gap):
            runs[-1][1].append(w)
        else:
            runs.append((who, [w]))
    return runs


def attach_prosody(ws, path, pause_short):
    """Prosody tokens on phrase-end words (next gap >= pause_short or the last word) from extract_prosody.py's
    per-word rows, thresholds per speaker: pitch fell or rose by a semitone from the word before, final pitch in
    the speaker's lowest quarter, loudness in the top quarter. Skipped when the rows do not match the words."""
    rows = list(csv.DictReader(open(path)))
    if len(rows) != len(ws):
        return 0
    f0 = np.array([float(r["f0_st"]) if r["f0_st"] else np.nan for r in rows]); db = np.array([float(r["db"]) if r["db"] else np.nan for r in rows])
    q_low, q_loud = np.nanpercentile(f0, 25), np.nanpercentile(db, 75)
    n = 0
    for i, w in enumerate(ws):
        if i + 1 < len(ws) and ws[i + 1]["start"] - w["end"] < pause_short:
            continue
        toks = []
        if i and not np.isnan(f0[i]) and not np.isnan(f0[i - 1]) and w["start"] - ws[i - 1]["end"] < pause_short:
            if f0[i] - f0[i - 1] <= -1:
                toks.append("<P_FALL>")
            elif f0[i] - f0[i - 1] >= 1:
                toks.append("<P_RISE>")
        if f0[i] <= q_low:
            toks.append("<P_LOW>")
        if db[i] >= q_loud:
            toks.append("<P_LOUD>")
        w["pros"] = toks; n += len(toks)
    return n


def text(ws):
    return " ".join(w["word"] for w in ws)


def render(ws, events, lat_tok, pause_short, pause_long):
    """Words interleaved with tokens; returns (string, n_behavior_tokens, families present)."""
    starts = np.array([w["start"] for w in ws]); ends = np.array([w["end"] for w in ws])
    before, after = collections.defaultdict(list), collections.defaultdict(list)
    fams = set()
    for e in events:
        i = int(np.argmin(np.abs(starts - e["start"]))); j = int(np.argmin(np.abs(ends - e["end"])))
        toks = [FAMILY[e["family"]]]
        if e["side"] in SIDE:
            toks.append(SIDE[e["side"]])
        if e["family"] in HAND and e["size_bin"] in SIZE:
            toks.append(SIZE[e["size_bin"]])
        if e["family"] in ("self_contact", "face_touch") and e["target"] in TARGET:
            toks.append(TARGET[e["target"]])
        before[i] += toks
        if j > i and not NO_END:
            after[j].append("<END_B>")
        fams.add(e["family"])
    out, n_tok = ([lat_tok] if lat_tok else []), 0
    for i, w in enumerate(ws):
        if i:
            gap = w["start"] - ws[i - 1]["end"]
            if gap > pause_long:
                out.append("<PAUSE_LONG>")
            elif gap >= pause_short:
                out.append("<PAUSE_SHORT>")
        out += before[i]; out.append(w["word"]); out += w.get("pros", []); out += after[i]
        n_tok += len(before[i]) + len(after[i])
    return " ".join(out), n_tok, fams


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events-dir", type=Path, default=D / "seamless_events")
    ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--feelings", type=Path, default=D / "seamless_annotations" / "3P-IS")
    ap.add_argument("--dials", type=Path, default=Path(__file__).resolve().parents[2] / "docs/reports/2026-10-13-dials/tables/dials_per_participant.csv")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--corpus-dir", type=Path, default=D / "corpus_v1")
    ap.add_argument("--codebook", type=Path, nargs="+", help="corpus v2: a units_clusters_*.csv from cluster_codebook.py; its units replace the family events, one token <Cnnn> per cluster (named by the cluster's majority human label), units flagged unlabeled are skipped, no side, size or target tokens. Two tables (corpus v3) are two streams, the first gets <Cnnn> tokens, the second <Hnnn>")
    ap.add_argument("--pause-short", type=float, default=0.25, help="s; gap >= this is <PAUSE_SHORT>")
    ap.add_argument("--pause-long", type=float, default=0.6, help="s; gap > this is <PAUSE_LONG>")
    ap.add_argument("--turn-gap", type=float, default=2.0, help="a gap over this many seconds ends an own turn")
    ap.add_argument("--event-lead", type=float, default=1.0, help="s before a turn's first word in which an event onset still belongs to the turn")
    ap.add_argument("--history", type=int, default=2, help="earlier runs added before the partner's previous run")
    ap.add_argument("--no-history-tokens", action="store_true", help="render the speaker's earlier runs in the history as plain text, no behavior tokens")
    ap.add_argument("--emotion", type=Path, help="corpus v6: seamless_movement dir; adds the speaker's current emotion over the turn (face model valence, arousal, dominant category) to the system prompt when the recording has the files")
    ap.add_argument("--ticks", type=float, default=0.0, help="with --dyadic: a given <T> token before the partner word at which each --ticks seconds of the partner's run has elapsed (elapsed time the listener can see); 0 = none")
    ap.add_argument("--attach-listen", action="store_true", help="with --dyadic (corpus v8): the speaker's own tokens inside the partner span are written with no space before them (word<C028> next), so the act-or-not decision is one step for the model; pauses keep their space")
    ap.add_argument("--dyadic", action="store_true", help="corpus v7, the listener: the assistant message starts with <PARTNER>, the partner's previous run as given words with pause tokens and the speaker's own behavior tokens that start while listening, then <SELF> and the own turn as before; the trainer masks the partner words out of the loss")
    ap.add_argument("--val-share", type=float, default=0.1, help="share of train people moved to val")
    ap.add_argument("--text-only-share", type=float, default=0.25, help="share of train examples flagged text_only")
    ap.add_argument("--lat-split", type=float, default=0.3, help="s; latency above this is <LAT_LONG> (0 = corpus median)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prosody", type=Path, help="extract_prosody.py's folder: pitch and loudness tokens after the partner's phrase-end words (<P_FALL>, <P_RISE>, <P_LOW>, <P_LOUD>)")
    ap.add_argument("--classes", action="store_true", help="events from the five-class labeler (label_corpus.py --model labeler_v2*): nod, head_shake, face_touch, hand_gesture, other")
    ap.add_argument("--smoke", action="store_true", help="10 recordings only")
    ap.add_argument("--no-end-token", action="store_true", help="dense codebooks (corpus v13h): never write <END_B>, every token is a fixed step")
    ap.add_argument("--recs-from-codebook", action="store_true", help="with --codebook: only recordings that have codebook units (the events dir still names the split)")
    a = ap.parse_args()
    codebook = collections.defaultdict(list)
    global FAMILY, HAND, TOKENS, NO_END
    NO_END = a.no_end_token
    if a.classes:
        FAMILY = {"nod": "<NOD>", "head_shake": "<HEAD_SHAKE>", "face_touch": "<FACE_TOUCH>", "hand_gesture": "<HAND_GESTURE>", "other": "<OTHER>"}
        HAND = ("face_touch", "hand_gesture")
        TOKENS = {k: v for k, v in TOKENS.items() if not k.startswith(("<ILLUSTRATOR>", "<SELF_CONTACT>", "<HANDS_TOGETHER>", "<POSTURE>", "<HEAD>"))}
        TOKENS.update({"<NOD>": "nods", "<HEAD_SHAKE>": "shakes head", "<FACE_TOUCH>": "touches face", "<HAND_GESTURE>": "hand gesture", "<OTHER>": "other movement"})
    if a.codebook:
        names = {}
        for table, pre in zip(a.codebook, "CH"):
            for r in csv.DictReader(open(table)):
                if r["unlabeled"] == "1":
                    continue
                c = f"{pre}{int(r['cluster']):03d}"; names.setdefault(c, r["majority"])
                codebook[r["file_id"]].append({"start": float(r["start_s"]), "end": float(r["end_s"]), "family": c, "side": "", "size_bin": "", "target": ""})
        for f in codebook:
            codebook[f].sort(key=lambda e: e["start"])
        FAMILY = {c: f"<{c}>" for c in sorted(names)}
        HAND = ()
        TOKENS = {k: v for k, v in TOKENS.items() if k.startswith(("<LAT_", "<PAUSE_"))}
        TOKENS.update({f"<{c}>": (names[c].lower().replace("_", " ") + f" movement {c}") if names[c] else f"movement {c}" for c in sorted(names)})
        if not NO_END:
            TOKENS["<END_B>"] = "movement ends"
    if a.dyadic:
        TOKENS["<PARTNER>"] = "the partner speaks"; TOKENS["<SELF>"] = "own turn"
        if a.ticks:
            TOKENS["<T>"] = f"{a.ticks:g} s of the partner's run elapsed"
    if a.prosody:
        TOKENS.update({"<P_FALL>": "pitch falls", "<P_RISE>": "pitch rises", "<P_LOW>": "low pitch", "<P_LOUD>": "loud"})
    t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    a.corpus_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    dials = {r["participant"]: r for r in csv.DictReader(open(a.dials))}
    cuts = {}
    for k in DIAL_WORDS:
        v = np.array([float(r[k]) for r in dials.values() if r[k] not in ("", "nan")])
        cuts[k] = np.percentile(v, [100 / 3, 200 / 3]).tolist()
    # split by participant: windows.csv where present, seeded otherwise; val carved from train people
    split = {}
    for r in csv.DictReader(open(a.windows)):
        split[r["participant"]] = r["split"]
    recs = sorted(f.stem for f in a.events_dir.glob("*.csv") if f.stem != "events_all")
    if a.recs_from_codebook:
        recs = [f for f in recs if f in codebook]
    if a.smoke:
        recs = recs[:10]
    people = sorted({participant(f) for f in recs})
    for p in people:
        if p not in split:
            split[p] = "test" if rng.random() < 0.2 else "train"
    train_people = sorted(p for p in people if split[p] == "train")
    rng.shuffle(train_people)
    for p in train_people[:max(1, round(a.val_share * len(train_people)))]:
        split[p] = "val"

    files = {s: open(a.corpus_dir / f"{s}.jsonl", "w") for s in ("train", "val", "test")}
    stats = collections.defaultdict(int); latencies, pending = [], []
    # pass 1: turns and their latencies (the latency token needs the corpus median)
    for f in recs:
        pd = a.poses / f
        ev = []
        if a.codebook:
            ev = codebook.get(f, [])
        else:
            for e in csv.DictReader(open(a.events_dir / f"{f}.csv")):
                ev.append({"start": float(e["start_s"]), "end": float(e["end_s"]), "family": e["family"],
                           "side": e["side"], "size_bin": e["size_bin"], "target": e["target"]})
        feel = [json.loads(l) for l in open(a.feelings / f"{f}.json")] if (a.feelings / f"{f}.json").exists() else []
        emo_rec = load_emotion(a.emotion, f) if a.emotion else None
        pid = partner_id(f, a.poses)
        has_partner = pid is not None and (a.poses / pid / "transcript.jsonl").exists()
        pws_all = words(a.poses / pid) if has_partner else []
        if a.prosody and pws_all and (a.prosody / f"{pid}.csv").exists():
            stats["prosody_tokens"] += attach_prosody(pws_all, a.prosody / f"{pid}.csv", a.pause_short)
            stats["prosody_recordings"] += 1
        runs = runs_of(words(pd), pws_all, a.turn_gap)
        for i, (who, ws) in enumerate(runs):
            if who != 0:
                continue
            lat = ws[0]["start"] - runs[i - 1][1][-1]["end"] if i and runs[i - 1][0] == 1 else None
            if lat is not None:
                latencies.append(lat)
            s, e = ws[0]["start"], ws[-1]["end"]
            emo = emotion_line(emo_rec, s, e) if emo_rec else ""
            pws = runs[i - 1][1] if (a.dyadic and i and runs[i - 1][0] == 1) else []
            if pws:
                emo = emotion_line(emo_rec, pws[0]["start"], e) if emo_rec else ""
            pending.append({"file_id": f, "participant": participant(f), "has_partner": int(has_partner), "turn": i, "emotion": emo,
                            "runs": runs, "all_events": ev, "events": [x for x in ev if s - a.event_lead <= x["start"] <= e],
                            "partner_ws": pws, "listen_events": [x for x in ev if pws and pws[0]["start"] <= x["start"] < s - a.event_lead],
                            "feeling": "; ".join(x["annotation"] for x in feel if x["start_ts"] < e and x["end_ts"] + 1 > s),
                            "lat": lat, "start_s": round(s, 3), "end_s": round(e, 3)})
            stats["events_placed"] += len(pending[-1]["events"]); stats["events_listening"] += len(pending[-1]["listen_events"])
        stats["events_total"] += len(ev)
    lat_median = float(np.median(latencies)) if latencies else 0.0
    if a.lat_split > 0:
        lat_median = a.lat_split

    # pass 2: render and write
    tok_counts = collections.Counter(); fam_counts = collections.Counter()
    n_tok_ex, n_words_ex, rec_rate = [], [], collections.defaultdict(lambda: [0, 0])
    for t in pending:
        runs, i = t["runs"], t["turn"]
        ws = runs[i][1]
        lat_tok = None if t["lat"] is None else ("<LAT_LONG>" if t["lat"] > lat_median else "<LAT_SHORT>")
        body, n_tok, fams = render(ws, t["events"], lat_tok, a.pause_short, a.pause_long)
        n_listen = 0
        if t["partner_ws"]:
            pbody, n_listen, pfams = render(t["partner_ws"], t["listen_events"], None, a.pause_short, a.pause_long)
            if a.ticks:  # a <T> before the first partner word past each tick boundary
                pieces = re.findall(r"<[A-Z_][A-Z_0-9]*>|[^\s<]+", pbody); out = []; wi = 0; ps0 = t["partner_ws"][0]["start"]; due = a.ticks
                for pc in pieces:
                    if not pc.startswith("<"):
                        while wi < len(t["partner_ws"]) and t["partner_ws"][wi]["start"] - ps0 >= due:
                            out.append("<T>"); due += a.ticks
                        wi += 1
                    out.append(pc)
                pbody = " ".join(out)
            if a.attach_listen:
                pbody = re.sub(r" (" + "|".join(map(re.escape, list(FAMILY.values()) + ["<END_B>"])) + ")", r"\1", " " + pbody).lstrip()
            body = ("<PARTNER>" if a.attach_listen and pbody.startswith("<") else "<PARTNER> ") + pbody + " <SELF> " + body; fams = fams | pfams
        assistant = (f"feeling: {t['feeling']}\n" if t["feeling"] else "") + body
        sp = split[t["participant"]]
        text_only = int(sp == "train" and rng.random() < a.text_only_share)
        msgs = [{"role": "system", "content": (persona(dials[t["participant"]], cuts) if t["participant"] in dials else PERSONA_HEAD) + t["emotion"]}]
        hist = runs[max(0, i - 1 - a.history):i]  # earlier runs incl. the partner's previous one
        if t["partner_ws"]:
            hist = runs[max(0, i - 1 - a.history):i - 1]  # the partner's previous run is in the assistant stream
        if not hist or hist[-1][0] != 1:
            hist.append((1, []))  # no partner run before this turn: empty user message
        for who, hw in hist:
            if who == 1:
                m = {"role": "user", "content": text(hw)}
            else:  # earlier own run, rendered the same way (no latency token)
                m = {"role": "assistant", "content": text(hw) if a.no_history_tokens else render(hw, [x for x in t["all_events"] if hw[0]["start"] - a.event_lead <= x["start"] <= hw[-1]["end"]], None, a.pause_short, a.pause_long)[0]}
            if msgs[-1]["role"] == m["role"]:  # two own runs cut by a gap: one message
                msgs[-1]["content"] = (msgs[-1]["content"] + " " + m["content"]).strip()
            else:
                msgs.append(m)
        if msgs[1]["role"] != "user":
            msgs.insert(1, {"role": "user", "content": ""})
        msgs.append({"role": "assistant", "content": assistant})
        ex = {"messages": msgs, "file_id": t["file_id"], "participant": t["participant"], "split": sp, "turn": i,
              "has_partner": t["has_partner"], "has_feeling": int(bool(t["feeling"])), "has_emotion": int(bool(t["emotion"])), "text_only": text_only,
              "start_s": t["start_s"], "end_s": t["end_s"], "n_words": len(ws), "n_behavior_tokens": n_tok,
              "n_partner_words": len(t["partner_ws"]), "n_listen_tokens": n_listen,
              "latency_s": None if t["lat"] is None else round(t["lat"], 3), "families": sorted(fams)}
        files[sp].write(json.dumps(ex) + "\n")
        stats[f"examples_{sp}"] += 1; stats["examples"] += 1
        stats["with_feeling"] += ex["has_feeling"]; stats["with_partner"] += t["has_partner"]; stats["text_only"] += text_only; stats["with_emotion"] += ex["has_emotion"]
        stats["with_latency_token"] += lat_tok is not None; stats["short_turns_under_3_words"] += len(ws) < 3
        for fam in fams:
            fam_counts[fam] += 1
        for tok in body.split():
            if tok in TOKENS:
                tok_counts[tok] += 1
        n_tok_ex.append(n_tok); n_words_ex.append(len(ws))
        rec_rate[t["file_id"]][0] += n_tok; rec_rate[t["file_id"]][1] += len(ws)
    for fh in files.values():
        fh.close()
    (a.corpus_dir / "tokens.json").write_text(json.dumps(TOKENS, indent=1))

    with open(a.out / "tables" / "token_counts.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["token", "plain_name", "count", "per_100_words"])
        for tok, name in TOKENS.items():
            w.writerow([tok, name, tok_counts[tok], round(100 * tok_counts[tok] / max(1, sum(n_words_ex)), 3)])
    n_words = int(sum(n_words_ex)); n = stats["examples"]
    beh = sum(v for k, v in tok_counts.items() if k in FAMILY.values())
    res = {"recordings": len(recs), "participants": len(people),
           "people_per_split": {s: sum(1 for p in people if split[p] == s) for s in ("train", "val", "test")},
           "examples_per_split": {s: stats[f"examples_{s}"] for s in ("train", "val", "test")}, "examples": n,
           "examples_with_partner": stats["with_partner"], "examples_without_partner": n - stats["with_partner"],
           "words_total": n_words, "words_per_example": {"mean": round(float(np.mean(n_words_ex)), 2), "median": float(np.median(n_words_ex))},
           "tokens_per_example": {"mean": round(float(np.mean(n_tok_ex)), 2), "median": float(np.median(n_tok_ex))},
           "family_tokens_per_100_words": round(100 * beh / n_words, 3),
           "all_behavior_tokens_per_100_words": round(100 * sum(n_tok_ex) / n_words, 3),
           "pause_tokens_per_100_words": round(100 * (tok_counts["<PAUSE_SHORT>"] + tok_counts["<PAUSE_LONG>"]) / n_words, 3),
           "share_with_feeling": round(stats["with_feeling"] / n, 4), "examples_with_feeling": stats["with_feeling"], "share_with_emotion": round(stats["with_emotion"] / n, 4),
           "share_with_family": {k: round(fam_counts[k] / n, 4) for k in FAMILY},
           "share_with_any_family": round(sum(1 for x in n_tok_ex if x) / n, 4),
           "events_total": stats["events_total"], "events_placed": stats["events_placed"], "events_listening": stats["events_listening"],
           "share_events_placed": round(stats["events_placed"] / max(1, stats["events_total"]), 4),
           "share_with_latency_token": round(stats["with_latency_token"] / n, 4), "latency_median_s": round(lat_median, 3),
           "share_short_turns_under_3_words": round(stats["short_turns_under_3_words"] / n, 4),
           "text_only_train_examples": stats["text_only"], "token_counts": dict(tok_counts), "dial_tercile_cuts": cuts,
           "seconds": round(time.time() - t0, 1)}
    (a.out / "results.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    rates = np.array([100 * t / w for t, w in rec_rate.values() if w])
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    axes[0].hist(rates, bins=30); axes[0].set_xlabel("behavior tokens per 100 words (per recording)"); axes[0].set_ylabel("recordings")
    axes[0].set_title(f"(a) n = {len(rates)} recordings, median {np.median(rates):.1f}", loc="left")
    axes[1].bar(range(len(FAMILY)), [100 * tok_counts[v] / n_words for v in FAMILY.values()])
    axes[1].set_xticks(range(len(FAMILY)), [k.replace("_", "\n") for k in FAMILY], fontsize=7)
    axes[1].set_ylabel(("cluster" if a.codebook else "family") + " tokens per 100 words"); axes[1].set_title("(b) whole corpus", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"tokens_per_100_words.{ext}")

    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "repo_commit": None,
                                                 "events_dir": str(a.events_dir), "poses": str(a.poses), "feelings": str(a.feelings),
                                                 "dials": str(a.dials), "windows": str(a.windows), "corpus_dir": str(a.corpus_dir),
                                                 "seed": a.seed, "seconds": round(time.time() - t0, 1)}, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "token_counts"}, indent=1))


if __name__ == "__main__":
    main()
