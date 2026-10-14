# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Compare labeler candidates against v0 on the same test people (labeler v1, 2026-10-13).

Reads the per_category.csv tables written by train_labeler.py, train_labeler_gcn.py and
train_labeler_emage.py: v0 from --v0 (its 39-category run at the root, the family run under
families/), each candidate from <out>/<name>/ (39 categories) and <out>/<name>_families/.
Writes under --out: tables/per_category_<name>.csv and per_category_<name>_families.csv (copies),
tables/compare_families.csv (one row per family and labeler: AP, best-F1 precision and recall,
positives, CV-by-person AP), figures/compare_families.png/pdf, results.json (every number in the
tables, plus which candidate beats v0 per family and the fine-category mean AP), run.json (this
command plus each candidate's run.json: command, commit, device, seconds).

    uv run analyses/compare_labelers.py --candidates headrhythm gcn emage emage_v0 --out ../docs/reports/<date>-labeler-v1/
"""
import argparse, csv, json, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

FAMILIES = ["illustrator", "self_contact", "hands_together", "posture", "head"]


def table(path):
    if not path.exists():
        return {}
    d = {}
    for r in csv.DictReader(open(path)):
        if r["setting"] != "skipped":
            d.setdefault(r["category"], {})[r["setting"]] = {k: float(r[k]) if k in ("ap", "precision", "recall", "threshold") else int(r[k]) for k in ("ap", "precision", "recall", "n_pos", "n_neg") if r[k]}
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v0", type=Path, default=Path("../docs/reports/2026-10-11-labeler"))
    ap.add_argument("--candidates", nargs="+", default=["headrhythm", "gcn", "emage", "emage_v0"])
    ap.add_argument("--labels", nargs="+", default=None, help="display names, same order as --candidates")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="tolerate missing candidate folders")
    a = ap.parse_args()
    t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    labels = dict(zip(a.candidates, a.labels or a.candidates))
    runs = {"v0": {"fine": table(a.v0 / "tables" / "per_category.csv"), "families": table(a.v0 / "families" / "tables" / "per_category.csv")}}
    run_info = {}
    for c in a.candidates:
        runs[c] = {"fine": table(a.out / c / "tables" / "per_category.csv"), "families": table(a.out / f"{c}_families" / "tables" / "per_category.csv")}
        if not a.smoke and not (runs[c]["fine"] and runs[c]["families"]):
            sys.exit(f"missing tables for {c}")
        for kind, src, dst in (("fine", a.out / c / "tables" / "per_category.csv", a.out / "tables" / f"per_category_{c}.csv"),
                               ("families", a.out / f"{c}_families" / "tables" / "per_category.csv", a.out / "tables" / f"per_category_{c}_families.csv")):
            if src.exists():
                shutil.copy(src, dst)
            rj = src.parents[1] / "run.json"
            if rj.exists():
                run_info[f"{c}_{kind}"] = json.loads(rj.read_text())

    rows, res = [], {"families": {}, "fine": {}, "beats_v0": {}}
    for f in FAMILIES:
        res["families"][f] = {}
        for name, r in runs.items():
            e = r["families"].get(f, {})
            t, cv = e.get("test_people"), e.get("cv_by_participant")
            if not t:
                continue
            chance = t["n_pos"] / (t["n_pos"] + t["n_neg"])
            rec = {"ap": t["ap"], "precision": t["precision"], "recall": t["recall"], "n_pos": t["n_pos"], "n_neg": t["n_neg"],
                   "chance": round(chance, 3), "cv_by_participant_ap": cv["ap"] if cv else None}
            res["families"][f][name] = rec
            rows.append([f, labels.get(name, name), rec["ap"], rec["precision"], rec["recall"], rec["n_pos"], rec["chance"], rec["cv_by_participant_ap"]])
        v0 = res["families"][f].get("v0", {}).get("ap")
        res["beats_v0"][f] = {name: round(rec["ap"] - v0, 3) for name, rec in res["families"][f].items() if name != "v0" and v0 is not None}
    for name, r in runs.items():
        aps = {c: e["test_people"]["ap"] for c, e in r["fine"].items() if e.get("test_people")}
        res["fine"][name] = {"mean_ap_test_people": round(float(np.mean(list(aps.values()))), 3) if aps else None, "categories_scored": len(aps), "per_category_ap": aps}
    common = set.intersection(*[set(r["per_category_ap"]) for r in res["fine"].values() if r["per_category_ap"]]) if any(r["per_category_ap"] for r in res["fine"].values()) else set()
    res["fine_common"] = {"categories": sorted(common), **{name: round(float(np.mean([r["per_category_ap"][c] for c in common])), 3) for name, r in res["fine"].items() if r["per_category_ap"]}} if common else {}
    res["fine_wins_over_v0"] = {name: sorted([c for c in common if r["per_category_ap"][c] > res["fine"]["v0"]["per_category_ap"][c] + 0.05])
                                for name, r in res["fine"].items() if name != "v0" and r["per_category_ap"]}
    res["fine_losses_to_v0"] = {name: sorted([c for c in common if r["per_category_ap"][c] < res["fine"]["v0"]["per_category_ap"][c] - 0.05])
                                for name, r in res["fine"].items() if name != "v0" and r["per_category_ap"]}

    with open(a.out / "tables" / "compare_families.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["family", "labeler", "ap_test_people", "precision_best_f1", "recall_best_f1", "n_pos_test", "chance", "ap_cv_by_participant"]); w.writerows(rows)
    (a.out / "results.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    names = ["v0"] + [c for c in a.candidates if any(c in res["families"][f] for f in FAMILIES)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [3, 1.2]})
    ax = axes[0]; x = np.arange(len(FAMILIES)); wdt = 0.8 / len(names)
    for i, name in enumerate(names):
        ax.bar(x + (i - (len(names) - 1) / 2) * wdt, [res["families"][f].get(name, {}).get("ap", 0) for f in FAMILIES], wdt, label=labels.get(name, name))
    for j, f in enumerate(FAMILIES):
        ch = next(iter(res["families"][f].values()))["chance"] if res["families"][f] else 0
        ax.plot([j - 0.4, j + 0.4], [ch, ch], color="k", lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(FAMILIES); ax.set_ylim(0, 1); ax.set_ylabel("average precision, held-out people")
    ax.set_title("a  family labels (dotted: chance)", loc="left"); ax.legend(fontsize=7)
    ax = axes[1]
    fine = [(labels.get(n, n), res["fine_common"].get(n)) for n in names if res["fine_common"].get(n) is not None]
    ax.bar(range(len(fine)), [v for _, v in fine]); ax.set_xticks(range(len(fine))); ax.set_xticklabels([n for n, _ in fine], rotation=30, ha="right", fontsize=7)
    ax.set_ylim(0, max([v for _, v in fine] + [0.3]) * 1.3); ax.set_ylabel("mean AP, fine categories")
    ax.set_title(f"b  {len(common)} fine categories", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"compare_families.{ext}", dpi=200)

    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "v0": str(a.v0), "seconds": round(time.time() - t0, 1),
                                                 "candidate_runs": run_info}, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "fine"}, indent=1))


if __name__ == "__main__":
    main()
