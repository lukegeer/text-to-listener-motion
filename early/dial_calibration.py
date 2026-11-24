# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib"]
# ///
"""Calibration figure for the per-clip dial models: one panel per dial, commanded z (-2, 0, +2 std) against the
realized statistic of the generated clips in z units of the training clips, the identity as a dashed line, the
across-people correlation of commanded against realized z in the panel title. Reads persona_eval.py's json (sweep,
clip_corr) and the trainer's "clip dials:" line (mean +- std per dial) copied from the run log.

    uv run analyses/dial_calibration.py --eval <persona_eval_g1.json> --stats <run.log> --out <dir> [--name head]
"""
import argparse, csv, json, math, re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--eval", required=True)
ap.add_argument("--stats", required=True, help="file holding the trainer's 'clip dials: name m +- s, ...' line")
ap.add_argument("--out", required=True)
ap.add_argument("--name", default="dials")
a = ap.parse_args()

ev = json.load(open(a.eval))
line = next(l for l in open(a.stats) if l.startswith("clip dials:"))
ms = {m.group(1): (float(m.group(2)), float(m.group(3))) for m in re.finditer(r"(\w+) (-?[\d.]+) \+- ([\d.]+)", line)}
dials = [d for d, s in ev["sweep"].items() if d in ms and not any(math.isnan(v) for v in s["own"])]
X = [-2, 0, 2]
rows = []
for d in dials:
    mu, sd = ms[d]
    rows.append([d] + [(v - mu) / sd for v in ev["sweep"][d]["own"]] + [ev["clip_corr"].get(d, float("nan"))])

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
with open(out / f"dial_calibration_{a.name}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["dial", "realized_z_at_-2", "realized_z_at_0", "realized_z_at_+2", "people_corr"]); w.writerows(rows)

plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
nc = 4 if len(dials) <= 12 else 6
nr = math.ceil(len(dials) / nc)
fig, axes = plt.subplots(nr, nc, figsize=(1.75 * nc, 1.6 * nr), sharex=True, sharey=True, squeeze=False)
for ax, r in zip(axes.flat, rows):
    ax.plot([-2.5, 2.5], [-2.5, 2.5], "--", color="0.7", lw=0.8)
    ax.plot(X, r[1:4], "o-", color="#0072B2")
    ax.set_title(f"{r[0].replace('_', ' ')}  r={r[4]:.2f}", fontsize=7)
    ax.set_xticks(X); ax.set_ylim(-2.6, 3.2)
for ax in axes.flat[len(rows):]:
    ax.axis("off")
fig.supxlabel("commanded (std)"); fig.supylabel("realized (std of real clips)")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(out / f"dial_calibration_{a.name}.{ext}")
print(out / f"dial_calibration_{a.name}.png", len(rows), "dials")
