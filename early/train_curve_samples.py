# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Training curve, generated-turn samples and token-loop counts for the persona-match report.

--log takes one or more train.py log.jsonl files as <label>=<path> (one JSON line per logged step and eval):
figures/train_curve.png/pdf shows each run's train loss per step (rolling mean over --window steps) with its eval
points and the stage 1 / stage 2 boundary. --gen is generate.py's --out (or a folder of links to several):
tables/generation_samples.md lists --n-samples partner prompts with the reply under every <mode>.jsonl found
(v0, no-persona, prompted, two-stage, v0b, ...) and the real turn, with the person's dials sentence;
tables/loops.csv counts per mode the share of turns with a token loop (the same whitespace-separated token 4 or
more times in a row) and the share with at least one family token (<ILLUSTRATOR> <SELF_CONTACT>
<HANDS_TOGETHER> <POSTURE> <HEAD>). The numbers are merged into --out/results.json under "train_curve" (per label)
and "loops" (persona_match.py writes that file first; this script adds to it).

    uv run analyses/train_curve_samples.py --log v0=~/Documents/research/backbone_data/v0/log.jsonl \
        v0b=~/Documents/research/backbone_data/v0b/log.jsonl --gen ~/Documents/research/backbone_data/v0/gen_union \
        --out ../docs/reports/<date>-persona-match/
    uv run analyses/train_curve_samples.py --smoke --log v0=<log.jsonl> --out <scratch>   # tolerates a missing --gen
"""
import argparse, collections, csv, json, re, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402

FAMILY = ("<ILLUSTRATOR>", "<SELF_CONTACT>", "<HANDS_TOGETHER>", "<POSTURE>", "<HEAD>")
MODE_ORDER = ["v0", "no-persona", "prompted", "two-stage", "v0b", "no-persona-v0b", "two-stage-v0b", "v0b-bias", "no-persona-v0b-bias", "real"]
PERSONA_SPLIT = " This person "


def loop_run(text, n=4):
    """Longest run of one identical whitespace token; a loop is a run of n or more."""
    best = run = 0; prev = None
    for w in text.split():
        run = run + 1 if w == prev else 1
        best = max(best, run); prev = w
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", nargs="+", default=[f"v0={D / 'v0' / 'log.jsonl'}"], help="<label>=<log.jsonl>, one per training run")
    ap.add_argument("--gen", type=Path, default=D / "v0" / "gen")
    ap.add_argument("--corpus", type=Path, default=D / "corpus_v1")
    ap.add_argument("--window", type=int, default=25, help="rolling-mean window over logged train steps")
    ap.add_argument("--n-samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="tolerate a missing --gen")
    a = ap.parse_args()
    t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    res_path = a.out / "results.json"
    res = json.load(open(res_path)) if res_path.exists() else {}

    # training curves
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"
    if style.exists():
        plt.style.use(style)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    res["train_curve"] = {}
    for spec, color in zip(a.log, plt.rcParams["axes.prop_cycle"].by_key()["color"]):
        label, _, path = spec.partition("=")
        L = [json.loads(l) for l in open(Path(path).expanduser())]
        tr = {e["step"]: e for e in L if e["event"] == "train"}  # last line per step wins
        ev = {e["step"]: e["eval_loss"] for e in L if e["event"] == "eval"}
        steps = np.array(sorted(tr)); loss = np.array([tr[s]["loss"] for s in steps])
        k = min(a.window, len(loss)); smooth = np.convolve(loss, np.ones(k) / k, mode="valid"); s_steps = steps[k - 1:]
        stage1_end = max([s for s in steps if tr[s]["stage"] == 1], default=0)
        done = next((e for e in L if e["event"] == "done"), {}); data = next((e for e in L if e["event"] == "data"), {})
        res["train_curve"][label] = {"log": path, "logged_steps": int(len(steps)), "last_step": int(steps.max()), "stage1_end_step": int(stage1_end),
                                     "train_examples": data.get("train"), "train_encoded": data.get("train_encoded"), "val_eval": data.get("val_eval"),
                                     "train_loss_first": float(loss[0]), "train_loss_last_smoothed": round(float(smooth[-1]), 4), "window": k,
                                     "train_loss_min_smoothed": round(float(smooth.min()), 4),
                                     "eval": {str(s): ev[s] for s in sorted(ev)}, "eval_min": min(ev.values()), "eval_min_step": min(ev, key=ev.get),
                                     "total_steps": done.get("steps"), "train_seconds": done.get("seconds"),
                                     "train_hours": round(done["seconds"] / 3600, 2) if done.get("seconds") else None}
        ax.plot(steps, loss, lw=0.4, alpha=0.25, color=color)
        ax.plot(s_steps, smooth, lw=1.2, color=color, label=f"{label} train loss, rolling mean over {k} logged steps")
        ax.plot(sorted(ev), [ev[s] for s in sorted(ev)], "o--", ms=4, color=color, label=f"{label} eval loss (val)")
        if stage1_end:
            ax.axvline(stage1_end, ls=":", color="k", lw=0.8)
    ax.text(stage1_end, ax.get_ylim()[1] * 0.95, " stage 2 starts", fontsize=7, va="top")
    ax.set_xlabel("optimizer step"); ax.set_ylabel("loss (nats per assistant token)"); ax.set_title("(a) training curves", loc="left")
    ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"train_curve.{ext}")

    # samples and loops from the generations
    found = sorted((f.stem for f in a.gen.glob("*.jsonl") if "_sweep_" not in f.stem), key=lambda m: (MODE_ORDER.index(m) if m in MODE_ORDER else 99, m)) if a.gen.exists() else []
    gen = {m: [json.loads(l) for l in open(a.gen / f"{m}.jsonl")] for m in found}
    gen_modes = [m for m in gen if m != "real"]
    if not gen and not a.smoke:
        sys.exit(f"no <mode>.jsonl under {a.gen}")
    loops = []
    for m, rows in gen.items():
        loops.append({"mode": m, "n_turns": len(rows), "loop_share": round(float(np.mean([loop_run(r["text"]) >= 4 for r in rows])), 4),
                      "family_token_share": round(float(np.mean([any(t in r["text"] for t in FAMILY) for r in rows])), 4),
                      "empty_share": round(float(np.mean([r["n_words"] == 0 for r in rows])), 4),
                      "mean_words": round(float(np.mean([r["n_words"] for r in rows])), 2), "median_words": float(np.median([r["n_words"] for r in rows]))})
    if loops:
        with open(a.out / "tables" / "loops.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(loops[0])); w.writeheader(); w.writerows(loops)
        res["loops"] = {r["mode"]: r for r in loops}
    if "real" in gen and gen_modes:
        test = {f"{e['file_id']}:{e['turn']}": e for e in map(json.loads, open(a.corpus / "test.jsonl"))}
        by_id = {m: {r["id"]: r for r in rows} for m, rows in gen.items()}
        ids = [i for i in by_id["real"] if all(i in by_id[m] for m in gen_modes)]
        tok_re = re.compile(r"<[A-Z_]+>")
        good = [i for i in ids if len(test[i]["messages"][-2]["content"].split()) >= 5 and len(tok_re.sub("", by_id["real"][i]["text"]).split()) >= 8]
        import random
        pick = random.Random(a.seed).sample(good or ids, min(a.n_samples, len(good or ids)))
        lines = ["# Generated turns, same partner prompts under every mode", "",
                 f"{len(pick)} partner prompts drawn with seed {a.seed} from the test turns whose partner line has 5+ words and whose real reply has 8+ words. "
                 "The dials line is the person's system prompt as the model saw it. Real is the corpus's own turn (labeler tokens).", ""]
        for n, i in enumerate(pick, 1):
            sysmsg = test[i]["messages"][0]["content"]
            lines += [f"## Sample {n}: participant {by_id['real'][i]['participant']}, turn `{i}`", "",
                      f"- **Dials**: {sysmsg.split(PERSONA_SPLIT, 1)[1] if PERSONA_SPLIT in sysmsg else sysmsg}",
                      f"- **Partner said**: {test[i]['messages'][-2]['content']}", ""]
            for m in gen_modes + ["real"]:
                lines.append(f"- **{m}**: `{by_id[m][i]['text'].replace(chr(10), ' / ')}`")
            lines.append("")
        (a.out / "tables" / "generation_samples.md").write_text("\n".join(lines))
        res["samples"] = {"ids": pick, "n_candidates": len(good)}
    res_path.write_text(json.dumps(res, indent=1))
    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    run_path = a.out / "run.json"
    run = json.load(open(run_path)) if run_path.exists() else {}
    run["train_curve_samples"] = {"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "log": a.log, "gen": str(a.gen), "seconds": round(time.time() - t0, 1)}
    run_path.write_text(json.dumps(run, indent=1))
    print(json.dumps({"train_curve": res["train_curve"], "loops": res.get("loops")}, indent=1))


if __name__ == "__main__":
    main()
