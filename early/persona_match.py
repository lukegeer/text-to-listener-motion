# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Persona match and calibration on the generated streams of generate.py (docs/plan.md §5.1, §5.2).

Every <mode>.jsonl under --gen is parsed into words and the 20 tokens and pooled per participant;
the four dials are measured as far as a text stream allows (dials.py measures them on time):
  gesture_rate_per_100w   hand-family tokens (<ILLUSTRATOR> <SELF_CONTACT> <HANDS_TOGETHER>) per 100 words.
                          Speaking time is unknown for generated text, so the real target (hand events
                          per speaking minute, dials_per_participant.csv) is converted to the same unit
                          with that participant's own words per speaking minute (n_words / speaking_min
                          in the same table); the between-person sd is the sd of the converted targets.
  adaptor_share           <SELF_CONTACT> / (<SELF_CONTACT> + <ILLUSTRATOR>); target and sd from the dials report.
  amplitude_bin           mean size bin over <SMALL>=1 <MEDIUM>=2 <LARGE>=3; the real dial is in shoulder
                          widths, so the target is the same mean bin over ALL the participant's real test
                          turns in the corpus and the sd is over the test participants.
  pauses_per_100w         <PAUSE_SHORT> + <PAUSE_LONG> per 100 words; target and sd from the dials report
                          (intra_turn_pauses_per_100w, same 0.25 s floor and 2 s turn cut).
  lat_long_share          <LAT_LONG> / (<LAT_SHORT> + <LAT_LONG>); target from the real test turns; reported,
                          not one of the four dials of the error table or the identification.
Per mode and dial: mean over participants of |measured - target| / between-person sd. Identification: the
participant whose target vector (sd units, four dials) is nearest to the generated profile; top-1 and
top-5 among the test people (chance 1/n and 5/n); a dial that could not be measured for a participant is
set to the mode's mean before the distance. Floor = no-persona, ceiling = real (the labeler's own tokens
on the same sampled turns, so the ceiling carries label and sampling noise).
Calibration: every <mode>_sweep_<dial>.jsonl: per level, the swept dial measured over all turns against the
commanded value (gesture rate commanded per minute is converted with the median words per speaking minute
over participants); least-squares slope, Spearman over the five levels, and the other dials per level.
Outputs under --out: tables/persona_match.csv, tables/per_participant.csv, tables/calibration.csv,
figures/persona_match.png/pdf, figures/calibration.png/pdf, results.json, run.json.

    uv run analyses/persona_match.py --gen <generate.py --out> --out ../docs/reports/<date>-persona-match/
    uv run analyses/persona_match.py --smoke --gen <scratch>/eval_smoke/gen --out <scratch>/eval_smoke/match
"""
import argparse, collections, csv, json, re, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402

HAND = ("<ILLUSTRATOR>", "<SELF_CONTACT>", "<HANDS_TOGETHER>")
SIZE = {"<SMALL>": 1, "<MEDIUM>": 2, "<LARGE>": 3}
DIALS = ["gesture_rate_per_100w", "adaptor_share", "amplitude_bin", "pauses_per_100w"]
EXTRA = ["lat_long_share"]
SWEEP_OF = {"gesture_rate": "gesture_rate_per_100w", "adaptor_share": "adaptor_share", "amplitude": "amplitude_bin",
            "intra_turn_pauses_per_100w": "pauses_per_100w", "pre_answer_latency_s": "lat_long_share"}
LABEL = {"gesture_rate_per_100w": "hand tokens per 100 words", "adaptor_share": "adaptor share (0-1)",
         "amplitude_bin": "mean size bin (1-3)", "pauses_per_100w": "pause tokens per 100 words", "lat_long_share": "<LAT_LONG> share"}
MODE_ORDER = ["v0", "no-persona", "prompted", "two-stage", "v0b", "no-persona-v0b", "two-stage-v0b", "v0b-bias", "no-persona-v0b-bias", "real"]


def parse(text, tok_re):
    toks = tok_re.findall(text)
    plain = tok_re.sub("", text)
    if plain.lstrip().lower().startswith("feeling:"):
        plain = plain.split("\n", 1)[1] if "\n" in plain else ""
    return collections.Counter(toks), len(plain.split())


def measure(rows, tok_re):
    """The dials over a set of turns (dicts with text)."""
    c, words = collections.Counter(), 0
    for r in rows:
        t, w = parse(r["text"], tok_re); c += t; words += w
    hand = sum(c[t] for t in HAND); si = c["<SELF_CONTACT>"] + c["<ILLUSTRATOR>"]
    sizes = sum(c[t] for t in SIZE); lat = c["<LAT_SHORT>"] + c["<LAT_LONG>"]
    f = lambda num, den: num / den if den else np.nan
    return {"gesture_rate_per_100w": f(100 * hand, words), "adaptor_share": f(c["<SELF_CONTACT>"], si),
            "amplitude_bin": f(sum(v * c[t] for t, v in SIZE.items()), sizes), "pauses_per_100w": f(100 * (c["<PAUSE_SHORT>"] + c["<PAUSE_LONG>"]), words),
            "lat_long_share": f(c["<LAT_LONG>"], lat), "n_words": words, "n_turns": len(rows), "n_tokens": sum(c.values())}


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gen", type=Path, required=True, help="generate.py's --out")
    ap.add_argument("--corpus", type=Path, default=D / "corpus_v1")
    ap.add_argument("--dials", type=Path, default=Path(__file__).resolve().parents[2] / "docs/reports/2026-10-13-dials/tables/dials_per_participant.csv")
    ap.add_argument("--dials-results", type=Path, default=Path(__file__).resolve().parents[2] / "docs/reports/2026-10-13-dials/results.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="tolerate missing modes and tiny samples")
    a = ap.parse_args()
    t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    tokens = json.load(open(a.corpus / "tokens.json"))
    tok_re = re.compile("|".join(re.escape(t) for t in tokens))

    gen = {f.stem: [json.loads(l) for l in open(f)] for f in sorted(a.gen.glob("*.jsonl"))}
    modes = {k: v for k, v in gen.items() if "_sweep_" not in k}
    sweeps = {k: v for k, v in gen.items() if "_sweep_" in k}
    people = sorted({r["participant"] for v in modes.values() for r in v})
    if not modes and not a.smoke:
        sys.exit("no <mode>.jsonl under --gen")

    # targets
    dials = {r["participant"]: r for r in csv.DictReader(open(a.dials))}
    sd = {k: v["between_person_sd"] for k, v in json.load(open(a.dials_results))["dials"].items()}
    wpm = {p: float(r["n_words"]) / float(r["speaking_min"]) for p, r in dials.items() if float(r["speaking_min"]) > 0}
    conv = {p: float(r["gesture_rate"]) * 100 / wpm[p] for p, r in dials.items() if p in wpm and r["gesture_rate"] not in ("", "nan")}
    real_all = collections.defaultdict(list)
    for e in map(json.loads, open(a.corpus / "test.jsonl")):
        real_all[e["participant"]].append({"text": e["messages"][-1]["content"]})
    real_m = {p: measure(real_all[p], tok_re) for p in people}
    target = {p: {"gesture_rate_per_100w": conv.get(p, np.nan),
                  "adaptor_share": float(dials[p]["adaptor_share"]) if p in dials and dials[p]["adaptor_share"] not in ("", "nan") else np.nan,
                  "amplitude_bin": real_m[p]["amplitude_bin"],
                  "pauses_per_100w": float(dials[p]["intra_turn_pauses_per_100w"]) if p in dials and dials[p]["intra_turn_pauses_per_100w"] not in ("", "nan") else np.nan,
                  "lat_long_share": real_m[p]["lat_long_share"]} for p in people}
    nsd = lambda k: float(np.nanstd([target[p][k] for p in people], ddof=1)) if len(people) > 1 else float("nan")
    bsd = {"gesture_rate_per_100w": float(np.std(list(conv.values()), ddof=1)), "adaptor_share": sd["adaptor_share"],
           "amplitude_bin": nsd("amplitude_bin"), "pauses_per_100w": sd["intra_turn_pauses_per_100w"], "lat_long_share": nsd("lat_long_share")}
    bsd_source = {"gesture_rate_per_100w": "sd over all participants of the per-minute dial converted with each person's words per speaking minute",
                  "adaptor_share": "dials report", "amplitude_bin": f"sd over the {len(people)} test people of the real-turn mean bin",
                  "pauses_per_100w": "dials report", "lat_long_share": f"sd over the {len(people)} test people of the real-turn share"}

    # per mode: error and identification
    T = np.array([[target[p][k] for k in DIALS] for p in people], float) / np.array([bsd[k] for k in DIALS])
    T = np.where(np.isnan(T), np.nanmean(T, 0), T)
    per_p, match, res_modes = [], [], {}
    for mode in sorted(modes, key=lambda m: MODE_ORDER.index(m) if m in MODE_ORDER else 99):
        by_p = collections.defaultdict(list)
        for r in modes[mode]:
            by_p[r["participant"]].append(r)
        M = {p: measure(by_p[p], tok_re) for p in people}
        err = {k: [abs(M[p][k] - target[p][k]) / bsd[k] for p in people] for k in DIALS + EXTRA}
        X = np.array([[M[p][k] for k in DIALS] for p in people], float) / np.array([bsd[k] for k in DIALS])
        X = np.where(np.isnan(X), np.nanmean(X, 0), X); X = np.where(np.isnan(X), 0, X)
        dist = np.linalg.norm(X[:, None, :] - T[None, :, :], axis=2)
        rank = np.array([int((dist[i] < dist[i, i]).sum()) for i in range(len(people))])  # 0 = nearest is self
        top1, top5 = float((rank == 0).mean()), float((rank < 5).mean())
        row = {"mode": mode, "n_people": len(people), "n_turns": len(modes[mode]),
               "words_per_turn": round(sum(M[p]["n_words"] for p in people) / max(1, len(modes[mode])), 2),
               "tokens_per_100w": round(100 * sum(M[p]["n_tokens"] for p in people) / max(1, sum(M[p]["n_words"] for p in people)), 2)}
        for k in DIALS + EXTRA:
            v = np.array(err[k], float); ok = v[~np.isnan(v)]
            row[f"err_sd_{k}"] = round(float(ok.mean()), 3) if len(ok) else None
            row[f"err_sd_{k}_sem"] = round(float(ok.std(ddof=1) / np.sqrt(len(ok))), 3) if len(ok) > 1 else None
            row[f"n_measured_{k}"] = int(len(ok))
        row.update({"top1": round(top1, 3), "top5": round(top5, 3), "chance_top1": round(1 / len(people), 3), "chance_top5": round(min(1, 5 / len(people)), 3),
                    "mean_rank": round(float(rank.mean()) + 1, 2)})
        match.append(row); res_modes[mode] = row
        for i, p in enumerate(people):
            per_p.append({"mode": mode, "participant": p, **{f"measured_{k}": round(M[p][k], 4) if not np.isnan(M[p][k]) else "" for k in DIALS + EXTRA},
                          **{f"target_{k}": round(target[p][k], 4) if not np.isnan(target[p][k]) else "" for k in DIALS + EXTRA},
                          "n_words": M[p]["n_words"], "n_turns": M[p]["n_turns"], "rank": int(rank[i]) + 1})
    for name, rs in (("persona_match.csv", match), ("per_participant.csv", per_p)):
        if rs:
            with open(a.out / "tables" / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)

    # calibration
    med_wpm = float(np.median(list(wpm.values())))
    cal, res_cal = [], {}
    for name, rows in sweeps.items():
        mode, dial = name.split("_sweep_")
        k = SWEEP_OF[dial]
        by_lvl = collections.defaultdict(list)
        for r in rows:
            by_lvl[r["dial_setting"]["percentile"]].append(r)
        cmd, meas, lv = [], [], []
        for pct in sorted(by_lvl):
            v = by_lvl[pct][0]["dial_setting"]["value"]
            c = v * 100 / med_wpm if dial == "gesture_rate" else v
            m = measure(by_lvl[pct], tok_re)
            cmd.append(c); meas.append(m[k]); lv.append(pct)
            cal.append({"mode": mode, "dial": dial, "measured_as": k, "percentile": pct, "commanded": round(v, 4), "commanded_converted": round(c, 4),
                        "measured": round(m[k], 4) if not np.isnan(m[k]) else "", "n_turns": m["n_turns"], "n_words": m["n_words"],
                        **{f"other_{o}": round(m[o], 4) if not np.isnan(m[o]) else "" for o in DIALS + EXTRA if o != k}})
        x, y = np.array(cmd), np.array(meas, float); ok = ~np.isnan(y)
        slope = float(np.polyfit(x[ok], y[ok], 1)[0]) if ok.sum() > 1 else np.nan
        res_cal[name] = {"mode": mode, "dial": dial, "measured_as": k, "percentiles": lv, "commanded_converted": [round(c, 4) for c in cmd],
                         "measured": [round(float(m), 4) if not np.isnan(m) else None for m in meas], "slope": round(slope, 4),
                         "spearman": round(spearman(x[ok], y[ok]), 3) if ok.sum() > 2 else None,
                         "unit_note": "commanded per speaking minute converted with the median words per speaking minute" if dial == "gesture_rate"
                         else "commanded in shoulder widths, measured in size bins; slope in bins per shoulder width" if dial == "amplitude"
                         else "commanded in seconds, measured as the <LAT_LONG> share" if dial == "pre_answer_latency_s" else "same unit"}
    if cal:
        with open(a.out / "tables" / "calibration.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in cal for k in r))); w.writeheader(); w.writerows(cal)

    # figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"
    if style.exists():
        plt.style.use(style)
    if match:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3), gridspec_kw={"width_ratios": [3, 1.6]})
        ax = axes[0]; w = 0.8 / len(match); xs = np.arange(len(DIALS))
        for j, row in enumerate(match):
            ax.bar(xs + j * w - 0.4 + w / 2, [row[f"err_sd_{k}"] if row[f"err_sd_{k}"] is not None else np.nan for k in DIALS], w,
                   yerr=[row[f"err_sd_{k}_sem"] or 0 for k in DIALS], label=row["mode"])
        ax.set_xticks(xs); ax.set_xticklabels(["gesture rate", "adaptor share", "amplitude", "pauses"])
        ax.set_ylabel("|measured - target| / between-person sd"); ax.set_title(f"(a) per-dial error, {len(people)} people", loc="left"); ax.legend(fontsize=7)
        ax = axes[1]; xs = np.arange(len(match))
        ax.bar(xs - 0.2, [r["top1"] for r in match], 0.4, label="top-1"); ax.bar(xs + 0.2, [r["top5"] for r in match], 0.4, label="top-5")
        ax.axhline(1 / len(people), ls=":", lw=0.8, color="k"); ax.axhline(min(1, 5 / len(people)), ls="--", lw=0.8, color="k")
        ax.set_xticks(xs); ax.set_xticklabels([r["mode"] for r in match], rotation=30, ha="right")
        ax.set_ylabel("identification accuracy"); ax.set_title("(b) nearest real person (chance dotted / dashed)", loc="left"); ax.legend(fontsize=7)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(a.out / "figures" / f"persona_match.{ext}")
    if res_cal:
        nc = min(4, len(res_cal)); nr = -(-len(res_cal) // nc)
        fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 3 * nr), squeeze=False)
        for ax, (name, r), letter in zip(axes.flat, res_cal.items(), "abcdefghijklmnop"):
            x = np.array(r["commanded_converted"]); y = np.array([np.nan if m is None else m for m in r["measured"]])
            ax.plot(x, y, "o-", label="measured")
            if r["unit_note"] == "same unit" or r["dial"] == "gesture_rate":
                lo, hi = min(x.min(), np.nanmin(y)), max(x.max(), np.nanmax(y)); ax.plot([lo, hi], [lo, hi], ":", color="k", lw=0.8, label="diagonal")
            ax.set_xlabel(f"commanded {r['dial']}" + (" (per 100 words)" if r["dial"] == "gesture_rate" else "")); ax.set_ylabel(LABEL[r["measured_as"]])
            ax.set_title(f"({letter}) {r['mode']}: slope {r['slope']:.2f}, rho {r['spearman']}", loc="left", fontsize=8); ax.legend(fontsize=7)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(a.out / "figures" / f"calibration.{ext}")

    res = {"n_people": len(people), "people": people, "modes": res_modes, "calibration": res_cal, "between_person_sd": {k: round(v, 4) for k, v in bsd.items()},
           "between_person_sd_source": bsd_source, "median_words_per_speaking_min": round(med_wpm, 2), "floor": "no-persona", "ceiling": "real",
           "seconds": round(time.time() - t0, 1)}
    if (a.out / "results.json").exists():  # keep keys other scripts wrote (train_curve, loops, bias_calibration)
        res = {**json.load(open(a.out / "results.json")), **res}
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    gen_run = a.gen / "run.json"
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "gen": str(a.gen), "corpus": str(a.corpus),
                                                 "dials": str(a.dials), "generate_run": json.load(open(gen_run)) if gen_run.exists() else None,
                                                 "seconds": round(time.time() - t0, 1)}, indent=1))
    print(json.dumps({"modes": res_modes, "calibration": res_cal}, indent=1))


if __name__ == "__main__":
    main()
