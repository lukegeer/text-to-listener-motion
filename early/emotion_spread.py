# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""How much emotion is there to condition on?
Over the V00 recordings that have Meta's face-model outputs (seamless_movement/: valence and arousal in -1..1, eight
emotion logits per frame at 30 fps, is_valid): per frame, the valence and arousal distributions and the share of frames
whose largest logit is each category; per movement unit (body codebook v6 and the head codebook), the unit's mean
valence and arousal and its majority category; per token, the number of units with emotion, the within-token standard
deviation of valence and arousal against the overall one, the share of non-neutral units (|valence| > 0.2 or
arousal > 0.4), the category shares, and the between-token share of variance (how much of the emotion variance the
token explains); the same split by person (how much is a per-person offset). Writes results.json, tables/per_token.csv,
tables/per_frame_categories.csv, figures/emotion_spread.png/pdf.

    uv run analyses/emotion_spread.py --out ../docs/reports/2026-10-19-emotion-spread/
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS  # noqa: E402

CATS = ["angry", "contemptuous", "disgusted", "afraid", "happy", "neutral", "sad", "surprised"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement")
    ap.add_argument("--body", type=Path, default=D / "seamless_units_body" / "units_clusters_v6.csv")
    ap.add_argument("--head", type=Path, default=D / "seamless_units_head_trk1s" / "units_clusters_clf_knn_k32_features.csv")
    ap.add_argument("--min-units", type=int, default=100); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    files = sorted(p.stem for p in (a.movement / "emotion_scores").glob("*.npy"))
    units = collections.defaultdict(list)  # file -> [(token, start, end, participant)]
    for table, pre in ((a.body, "C"), (a.head, "H")):
        for r in csv.DictReader(open(table)):
            if r["unlabeled"] == "1":
                continue
            name = r["majority"].lower().replace("_", " ") if r["majority"] else f"cluster {pre}{int(r['cluster']):03d}"
            units[r["file_id"]].append((pre, name, float(r["start_s"]), float(r["end_s"]), r["participant"]))
    V, A, C = [], [], np.zeros(8, int); per_unit = []
    for n, f in enumerate(files):
        v = np.load(a.movement / "emotion_valence" / f"{f}.npy").ravel(); ar = np.load(a.movement / "emotion_arousal" / f"{f}.npy").ravel()
        sc = np.load(a.movement / "emotion_scores" / f"{f}.npy"); ok = np.load(a.movement / "is_valid" / f"{f}.npy").ravel() > 0.5 if (a.movement / "is_valid" / f"{f}.npy").exists() else np.ones(len(v), bool)
        ok &= np.isfinite(v) & np.isfinite(ar)
        V.append(v[ok]); A.append(ar[ok]); C += np.bincount(sc[ok].argmax(1), minlength=8)
        for pre, name, s, e, p in units.get(f, []):
            fs, fe = int(round(s * FPS)), int(round(e * FPS)); m = ok[fs:fe]
            if m.sum() < 3:
                continue
            per_unit.append((pre, name, p, float(v[fs:fe][m].mean()), float(ar[fs:fe][m].mean()), int(np.bincount(sc[fs:fe][m].argmax(1), minlength=8).argmax())))
        if n % 300 == 0:
            print(f"{n}/{len(files)} ({time.time() - t0:.0f} s)", flush=True)
    V = np.concatenate(V); A = np.concatenate(A)
    res = dict(recordings=len(files), frames=int(len(V)), units_with_emotion=len(per_unit),
               frame=dict(valence_mean=round(float(V.mean()), 3), valence_sd=round(float(V.std()), 3), arousal_mean=round(float(A.mean()), 3), arousal_sd=round(float(A.std()), 3),
                          valence_pct=[round(float(x), 3) for x in np.percentile(V, [5, 25, 50, 75, 95])], arousal_pct=[round(float(x), 3) for x in np.percentile(A, [5, 25, 50, 75, 95])],
                          share_abs_valence_over_0_2=round(float((np.abs(V) > 0.2).mean()), 3), share_arousal_over_0_4=round(float((A > 0.4).mean()), 3),
                          category_share={c: round(float(x / C.sum()), 3) for c, x in zip(CATS, C)}))
    with open(a.out / "tables" / "per_frame_categories.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["category", "share_of_frames"]); [w.writerow([c, round(float(x / C.sum()), 4)]) for c, x in zip(CATS, C)]
    uv = np.array([u[3] for u in per_unit]); ua = np.array([u[4] for u in per_unit]); names = np.array([f"{u[0]}:{u[1]}" for u in per_unit]); people = np.array([u[2] for u in per_unit]); ucat = np.array([u[5] for u in per_unit])
    def between_share(groups, x):
        tot = x.var(); mu = x.mean(); b = 0.0
        for g in np.unique(groups):
            m = groups == g; b += m.sum() * (x[m].mean() - mu) ** 2
        return float(b / len(x) / tot) if tot > 0 else 0.0
    res["unit"] = dict(valence_sd=round(float(uv.std()), 3), arousal_sd=round(float(ua.std()), 3), share_non_neutral=round(float(((np.abs(uv) > 0.2) | (ua > 0.4)).mean()), 3),
                       between_token_share_valence=round(between_share(names, uv), 4), between_token_share_arousal=round(between_share(names, ua), 4),
                       between_person_share_valence=round(between_share(people, uv), 4), between_person_share_arousal=round(between_share(people, ua), 4),
                       category_share={c: round(float((ucat == k).mean()), 3) for k, c in enumerate(CATS)})
    rows = []
    for nm in sorted(set(names), key=lambda s: -(names == s).sum()):
        m = names == nm
        if m.sum() < a.min_units:
            continue
        rows.append(dict(token=nm, units=int(m.sum()), valence_mean=round(float(uv[m].mean()), 3), valence_sd=round(float(uv[m].std()), 3), arousal_mean=round(float(ua[m].mean()), 3), arousal_sd=round(float(ua[m].std()), 3),
                         share_non_neutral=round(float(((np.abs(uv[m]) > 0.2) | (ua[m] > 0.4)).mean()), 3), share_valence_pos=round(float((uv[m] > 0.2).mean()), 3), share_valence_neg=round(float((uv[m] < -0.2).mean()), 3),
                         **{f"share_{c}": round(float((ucat[m] == k).mean()), 3) for k, c in enumerate(CATS)}))
    with open(a.out / "tables" / "per_token.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    res["tokens_reported"] = len(rows); res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / "run.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sty = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"
    if sty.exists():
        plt.style.use(sty)
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
    axes[0].hist2d(uv, ua, bins=40, range=[[-1, 1], [0, 1]], cmap="Greys"); axes[0].set_xlabel("valence per unit"); axes[0].set_ylabel("arousal per unit"); axes[0].set_title("(a) all units", loc="left")
    named = [r for r in rows if not r["token"].split(":")[1].startswith("cluster")][:8]
    for r in named:
        m = names == r["token"]; axes[1].errorbar(uv[m].mean(), ua[m].mean(), xerr=uv[m].std(), yerr=ua[m].std(), fmt="o", ms=3, capsize=2, label=r["token"].split(":")[1])
    axes[1].set_xlim(-0.6, 0.6); axes[1].set_ylim(0, 0.8); axes[1].set_xlabel("valence, mean and sd"); axes[1].set_ylabel("arousal"); axes[1].legend(fontsize=5, frameon=False, ncol=2); axes[1].set_title("(b) named tokens", loc="left")
    axes[2].bar(range(8), [res["unit"]["category_share"][c] for c in CATS]); axes[2].set_xticks(range(8), CATS, rotation=45, fontsize=6, ha="right"); axes[2].set_ylabel("share of units"); axes[2].set_title("(c) majority category per unit", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"emotion_spread.{ext}")
    print(json.dumps({k: v for k, v in res.items() if k != "frame"}, indent=1)); print(json.dumps(res["frame"], indent=1))


if __name__ == "__main__":
    main()
