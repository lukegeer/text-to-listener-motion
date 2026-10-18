# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Which motion features change with emotion, and by how much, for the body? (follow-up to emotion_in_motion.py, which
showed the motion of one unit reads its person-centered emotion only weakly, AUC 0.61 to 0.67.) Same body units, same
tokens and the same person-centered valence and arousal. For all body units and for each of the five named tokens
(face touch, hands clasped, hands on hips, open palms, point outward), every motion feature (the 84 hand-built unit
features plus the unit's duration, peak energy and hand / torso energy share from units.csv) gets a Cohen's d between
the top and bottom tercile of centered arousal, and of centered valence, over all people (descriptive, not predictive),
with a bootstrap 95% CI over units and the same d on the test people alone as a sign check. Floor: the emotion labels
shuffled within person (5 seeds), the 95th percentile of |d| across features. Writes tables/effects_<group>.csv,
tables/top_features.csv, figures/effects.png/pdf, results.json, run.json.

    uv run analyses/emotion_effects.py --out ../docs/reports/2026-10-19-emotion-in-motion/effects/
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D  # noqa: E402
from emotion_in_motion import load_units  # noqa: E402

TOKENS = ["face touch", "hands clasped", "hands on hips", "open palms", "point outward"]
EXTRA = ["duration_s", "peak_energy", "share_hands", "share_torso"]


def unit_of(name):
    if name in ("duration_s",):
        return "s"
    if name == "peak_energy":
        return "shoulder widths/s"
    if name.startswith("share_"):
        return "fraction of energy"
    if "speed" in name:
        return "m/s"
    if name.startswith(("lean_change", "head_")):
        return "degrees"
    if name.startswith("lean_"):
        return "fraction (unit vector)"
    return "m"


def cohens_d(a, b):
    """d of a (top) minus b (bottom) per column, pooled sd."""
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(0, ddof=1) + (nb - 1) * b.var(0, ddof=1)) / (na + nb - 2))
    return (a.mean(0) - b.mean(0)) / np.where(sp > 0, sp, np.nan)


def boot_ci(a, b, rng, n_boot):
    ds = np.empty((n_boot, a.shape[1]))
    for k in range(n_boot):
        ds[k] = cohens_d(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))])
    return np.nanpercentile(ds, [2.5, 97.5], 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement"); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=1000); ap.add_argument("--smoke", action="store_true", help="3,000 units, 50 bootstraps")
    a = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(0)
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    body = D / "seamless_units_body"
    names = json.load(open(body / "units_feature_names.json")) + EXTRA
    meta = list(csv.DictReader(open(body / "units.csv")))
    X, U = load_units(body / "units_clusters_v6.csv", body / "units.csv", [body / "units_features.npy"], a.movement)
    X = np.concatenate([X, np.array([[float(m[k]) for k in EXTRA] for m in meta], np.float32)], 1)
    if a.smoke:
        U = [U[i] for i in rng.choice(len(U), 3000, replace=False)]; a.n_boot = 50
    pm = collections.defaultdict(list)
    for u in U:
        pm[u[2]].append((u[4], u[5]))
    pmean = {p: np.mean(v, 0) for p, v in pm.items()}
    idx = np.array([u[0] for u in U]); tokn = np.array([u[1] for u in U]); split = np.array([u[3] for u in U]); people = np.array([u[2] for u in U])
    cent = {"valence": np.array([u[4] - pmean[u[2]][0] for u in U]), "arousal": np.array([u[5] - pmean[u[2]][1] for u in U])}
    print(f"{len(U)} units with emotion, {len(pmean)} people, {len(names)} features", flush=True)

    def terciles(t):
        lo, hi = np.percentile(t, [100 / 3, 200 / 3]); return t >= hi, t <= lo

    res = dict(n_units=len(U), n_people=len(pmean), n_features=len(names), groups={}); top_rows = []
    groups = [("all body", np.ones(len(U), bool))] + [(t, tokn == t) for t in TOKENS]
    for gname, gm in groups:
        Xg = X[idx[gm]]; te = split[gm] == "test"; pg = people[gm]
        g = dict(n_units=int(gm.sum()), n_test_units=int(te.sum()), n_people=len(set(pg)), features={}); shuf = {}
        for tgt in ("arousal", "valence"):
            t = cent[tgt][gm]; hi, lo = terciles(t)
            g[f"n_top_{tgt}"], g[f"n_bottom_{tgt}"] = int(hi.sum()), int(lo.sum())
            d = cohens_d(Xg[hi], Xg[lo]); ci = boot_ci(Xg[hi], Xg[lo], rng, a.n_boot)
            d_te = cohens_d(Xg[hi & te], Xg[lo & te]) if (hi & te).sum() > 1 and (lo & te).sum() > 1 else np.full(len(names), np.nan)
            # floor: labels shuffled within person, 5 seeds
            fl = []
            for s in range(5):
                r2 = np.random.default_rng(100 + s); ts = t.copy()
                for p in np.unique(pg):
                    sel = np.flatnonzero(pg == p); ts[sel] = ts[r2.permutation(sel)]
                h2, l2 = terciles(ts); fl.append(np.abs(cohens_d(Xg[h2], Xg[l2])))
            shuf[tgt] = np.concatenate(fl)
            for j, n in enumerate(names):
                f = g["features"].setdefault(n, dict(feature=n, unit=unit_of(n)))
                mt, mb = float(Xg[hi, j].mean()), float(Xg[lo, j].mean())
                f.update({f"d_{tgt}": round(float(d[j]), 3), f"d_{tgt}_ci_lo": round(float(ci[0, j]), 3), f"d_{tgt}_ci_hi": round(float(ci[1, j]), 3),
                          f"d_{tgt}_test": round(float(d_te[j]), 3), f"mean_top_{tgt}": round(mt, 4), f"mean_bottom_{tgt}": round(mb, 4),
                          f"pct_change_{tgt}": round(100 * (mt - mb) / abs(mb), 1) if mb != 0 else None})
        allf = np.concatenate([shuf["arousal"], shuf["valence"]])
        g["floor_abs_d"] = round(float(np.nanpercentile(allf, 95)), 3)
        g["floor_abs_d_arousal"] = round(float(np.nanpercentile(shuf["arousal"], 95)), 3); g["floor_abs_d_valence"] = round(float(np.nanpercentile(shuf["valence"], 95)), 3)
        for tgt in ("arousal", "valence"):
            ds = {n: f[f"d_{tgt}"] for n, f in g["features"].items()}
            g[f"n_above_floor_{tgt}"] = int(sum(abs(v) > g["floor_abs_d"] for v in ds.values() if not np.isnan(v)))
            g[f"n_sign_holds_on_test_{tgt}"] = int(sum(np.sign(f[f"d_{tgt}"]) == np.sign(f[f"d_{tgt}_test"]) for f in g["features"].values() if abs(f[f"d_{tgt}"]) > g["floor_abs_d"]))
            top = sorted(ds, key=lambda n: -abs(ds[n]) if not np.isnan(ds[n]) else 0)[:5]
            g[f"top_{tgt}"] = [dict(feature=n, d=ds[n], ci=[g["features"][n][f"d_{tgt}_ci_lo"], g["features"][n][f"d_{tgt}_ci_hi"]], d_test=g["features"][n][f"d_{tgt}_test"],
                                    mean_top=g["features"][n][f"mean_top_{tgt}"], mean_bottom=g["features"][n][f"mean_bottom_{tgt}"], pct_change=g["features"][n][f"pct_change_{tgt}"], unit=g["features"][n]["unit"]) for n in top]
            top_rows += [dict(group=gname, target=tgt, **r) for r in g[f"top_{tgt}"]]
        res["groups"][gname] = g
        with open(a.out / "tables" / f"effects_{gname.replace(' ', '_')}.csv", "w", newline="") as fh:
            rows = list(g["features"].values()); w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(gname, g["n_units"], "floor", g["floor_abs_d"], "above floor", g["n_above_floor_arousal"], g["n_above_floor_valence"], "top arousal", [(r["feature"], r["d"]) for r in g["top_arousal"][:3]], flush=True)
    with open(a.out / "tables" / "top_features.csv", "w", newline="") as fh:
        for r in top_rows:
            r["ci"] = f"{r['ci'][0]} to {r['ci'][1]}"
        w = csv.DictWriter(fh, fieldnames=list(top_rows[0])); w.writeheader(); w.writerows(top_rows)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
                   inputs=[str(body / f) for f in ("units_clusters_v6.csv", "units.csv", "units_features.npy", "units_feature_names.json")] + [str(a.movement)], start=t0, end=time.time(), seconds=res["seconds"]),
              open(a.out / "run.json", "w"), indent=1)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sty = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"
    if sty.exists():
        plt.style.use(sty)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
    for ax, lab, (gname, _) in zip(axes.ravel(), "abcdef", groups):
        g = res["groups"][gname]; ds = {n: f["d_arousal"] for n, f in g["features"].items() if not np.isnan(f["d_arousal"])}
        top = sorted(ds, key=lambda n: -abs(ds[n]))[:10][::-1]; vals = [ds[n] for n in top]
        ax.barh(range(len(top)), vals, color=["#c0504d" if v > 0 else "#4f81bd" for v in vals])
        err = np.array([[ds[n] - g["features"][n]["d_arousal_ci_lo"], g["features"][n]["d_arousal_ci_hi"] - ds[n]] for n in top]).T
        ax.errorbar(vals, range(len(top)), xerr=np.abs(err), fmt="none", ecolor="k", elinewidth=0.6, capsize=1.5)
        for x in (g["floor_abs_d"], -g["floor_abs_d"]):
            ax.axvline(x, color="gray", ls="--", lw=0.8)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_yticks(range(len(top)), [n.replace("_", " ") for n in top], fontsize=6.5)
        ax.set_title(f"({lab}) {gname}, n {g['n_units']:,}", fontsize=8, loc="left"); ax.set_xlabel("Cohen's d, top vs bottom arousal tercile", fontsize=7); ax.tick_params(axis="x", labelsize=7)
    fig.suptitle("Red: larger at high arousal. Blue: smaller. Dashed: 95th percentile of |d| with labels shuffled within person", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"effects.{ext}")


if __name__ == "__main__":
    main()
