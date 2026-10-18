# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scikit-learn", "matplotlib"]
# ///
"""After the mouth is taken out of arousal, how much of the body's arousal reading is left? (follow-up to
emotion_speaking.py and arousal_mouth.py: six facial action units, FAUValue columns 9, 20, 21, 13, 7, 16, move with
speech and explain 20% of within-recording arousal.)
Per recording, frame arousal is regressed on the six speech units over the valid frames (ordinary least squares with
intercept, as arousal_mouth.py does) and the residual is averaged over each body unit's valid frames, then centered on
the person's mean like the raw targets. The emotion_speaking.py reader (logistic, standardized, balanced, C 0.3, same
train and test people) is rerun on all body units with the token one-hot and on face touch, hands clasped, hands on
hips and open palms, for three targets, raw arousal (reproduces the parent numbers), residual arousal and raw valence,
each as top against bottom tercile with the within-person shuffle floor averaged over three seeds; and the same inside
speaking units (own-vad share >= 0.5) and listening units (share 0) for all body and face touch.
Writes tables/auc_residual.csv, figures/auc_residual.png/pdf, results.json, run.json.

    uv run analyses/emotion_residual.py --out ../docs/reports/2026-10-19-emotion-in-motion/residual/
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D, FPS  # noqa: E402
from emotion_in_motion import load_units  # noqa: E402
from emotion_speaking import speaking_share, tercile_labels  # noqa: E402
from arousal_mouth import residualize  # noqa: E402

SPEECH_UNITS = [9, 20, 21, 13, 7, 16]
TOKENS = ["face touch", "hands clasped", "hands on hips", "open palms"]
TARGETS = ("arousal", "arousal_residual", "valence")
N_SEEDS = 3


def residual_arousal(U, rows, movement, speech):
    """Per unit, mean over its valid frames of arousal residualized on the speech action units within the recording."""
    out = np.full(len(U), np.nan); by = collections.defaultdict(list)
    for k, u in enumerate(U):
        by[rows[u[0]]["file_id"]].append(k)
    kept = []
    for f, ks in by.items():
        ar = np.load(movement / "emotion_arousal" / f"{f}.npy").ravel().astype(np.float64)
        fau = np.load(movement / "FAUValue" / f"{f}.npy").astype(np.float64)
        ok = np.load(movement / "is_valid" / f"{f}.npy").ravel() > 0.5
        n = min(len(ar), len(fau), len(ok)); ar, fau, ok = ar[:n], fau[:n], ok[:n]
        res = np.full(n, np.nan); res[ok] = residualize(ar[ok], fau[ok][:, speech])
        kept.append(1 - res[ok].var() / ar[ok].var() if ar[ok].var() > 0 else np.nan)
        for k in ks:
            r = rows[U[k][0]]; fs, fe = int(round(float(r["start_s"]) * FPS)), int(round(float(r["end_s"]) * FPS)); seg = res[fs:fe]
            out[k] = np.nanmean(seg) if np.isfinite(seg).any() else np.nan
    return out, float(np.nanmean(kept))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement"); ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--smoke", action="store_true", help="8,000 units")
    a = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(0)
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    body = D / "seamless_units_body"
    meta = list(csv.DictReader(open(body / "units.csv"))); rows = list(csv.DictReader(open(body / "units_clusters_v6.csv")))
    X, U = load_units(body / "units_clusters_v6.csv", body / "units.csv", [body / "units_features.npy", body / "units_embed_v2_big.npy"], a.movement)
    if a.smoke:
        U = [U[i] for i in rng.choice(len(U), 8000, replace=False)]
    ar_res, var_explained = residual_arousal(U, rows, a.movement, SPEECH_UNITS)
    good = np.isfinite(ar_res); U = [u for u, g in zip(U, good) if g]; ar_res = ar_res[good]
    # person-centered targets over all the person's units, before any speaking split (as the earlier scripts)
    people = np.array([u[2] for u in U]); raw = {"valence": np.array([u[4] for u in U]), "arousal": np.array([u[5] for u in U]), "arousal_residual": ar_res}
    cent = {k: v.copy() for k, v in raw.items()}
    for k, v in raw.items():
        for p in np.unique(people):
            m = people == p; cent[k][m] = v[m] - v[m].mean()
    idx = np.array([u[0] for u in U]); tokn = np.array([u[1] for u in U]); split = np.array([u[3] for u in U])
    share = speaking_share(meta, idx, a.poses); has = ~np.isnan(share)
    cond = {"all": np.ones(len(U), bool), "speaking": has & (share >= 0.5), "listening": has & (share == 0)}
    res = dict(n_units=len(U), n_people=len(np.unique(people)), n_dropped_no_residual=int((~good).sum()), speech_units=SPEECH_UNITS,
               arousal_variance_explained_by_speech_units_frame_level=round(var_explained, 4),
               corr_unit_raw_vs_residual_arousal_centered=round(float(np.corrcoef(cent["arousal"], cent["arousal_residual"])[0, 1]), 4),
               sd_centered={k: round(float(v.std()), 4) for k, v in cent.items()},
               n_speaking=int(cond["speaking"].sum()), n_listening=int(cond["listening"].sum()), n_seeds_floor=N_SEEDS)
    print({k: v for k, v in res.items() if not isinstance(v, dict)}, flush=True)

    names = sorted(set(tokn)); oh = np.array([[t == n for n in names] for t in tokn], np.float32)
    groups = [("all body", np.ones(len(U), bool))] + [(t, tokn == t) for t in TOKENS]
    plan = [(g, c) for g, _ in groups for c in ("all", "speaking", "listening") if c == "all" or g in ("all body", "face touch")]
    out_rows = []; res["auc"] = {}
    for gname, cname in plan:
        gm = dict(groups)[gname]; m = gm & cond[cname]; Xm = X[idx[m]]
        if gname == "all body":
            Xm = np.concatenate([Xm, oh[m]], 1)
        tr = split[m] == "train"; te = split[m] == "test"; pg = people[m]
        if tr.sum() < 200 or te.sum() < 60:
            print("skip", gname, cname, int(tr.sum()), int(te.sum()), flush=True); continue
        Z = StandardScaler().fit(Xm[tr]).transform(Xm)
        for tgt in TARGETS:
            y = tercile_labels(cent[tgt][m], tr); m_tr, m_te = tr & (y >= 0), te & (y >= 0)
            clf = LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced").fit(Z[m_tr], y[m_tr])
            auc = float(roc_auc_score(y[m_te], clf.decision_function(Z[m_te])))
            floors = []
            for s in range(N_SEEDS):
                r2 = np.random.default_rng(s); ys = y.copy()
                for p in np.unique(pg[m_tr]):
                    sel = np.flatnonzero(m_tr & (pg == p)); ys[sel] = ys[r2.permutation(sel)]
                clf_s = LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced").fit(Z[m_tr], ys[m_tr])
                floors.append(float(roc_auc_score(y[m_te], clf_s.decision_function(Z[m_te]))))
            e = dict(group=gname, condition=cname, target=tgt, n_units=int(m.sum()), n_train=int(m_tr.sum()), n_test=int(m_te.sum()),
                     auc=round(auc, 3), floor=round(float(np.mean(floors)), 3), floor_seeds=[round(f, 3) for f in floors], above_floor=round(auc - float(np.mean(floors)), 3))
            out_rows.append(e); res["auc"][f"{gname}|{cname}|{tgt}"] = e; print(e, flush=True)
    with open(a.out / "tables" / "auc_residual.csv", "w", newline="") as fh:
        keys = [k for k in out_rows[0] if k != "floor_seeds"]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(out_rows)
    # the headline: how much of the above-floor arousal reading survives residualization
    res["retained"] = {}
    for gname, cname in plan:
        r, q = res["auc"].get(f"{gname}|{cname}|arousal"), res["auc"].get(f"{gname}|{cname}|arousal_residual")
        if r and q and r["above_floor"] > 0:
            res["retained"][f"{gname}|{cname}"] = round(q["above_floor"] / r["above_floor"], 3)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    sha = lambda cwd: subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=cwd).stdout.strip()
    json.dump(dict(argv=sys.argv, commit_repo=sha(Path(__file__).resolve().parent),
                   inputs=[str(body / f) for f in ("units_clusters_v6.csv", "units.csv", "units_features.npy", "units_embed_v2_big.npy")]
                   + [str(a.movement / k) for k in ("emotion_arousal", "emotion_valence", "FAUValue", "is_valid")] + [str(a.poses / "<file_id>" / "vad.jsonl")],
                   start=t0, end=time.time(), seconds=res["seconds"]), open(a.out / "run.json", "w"), indent=1)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    panels = [("all", [g for g, _ in groups]), ("speaking", ["all body", "face touch"]), ("listening", ["all body", "face touch"])]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True, gridspec_kw=dict(width_ratios=[5, 2, 2]))
    cols = {"arousal": "#c0504d", "arousal_residual": "#f2a097", "valence": "#4f81bd"}; labs = {"arousal": "raw arousal", "arousal_residual": "arousal, mouth units removed", "valence": "valence"}
    for ax, lab, (cname, gs) in zip(axes, "abc", panels):
        xs = np.arange(len(gs)); w = 0.27
        for k, tgt in enumerate(TARGETS):
            rr = [res["auc"].get(f"{g}|{cname}|{tgt}") for g in gs]
            ax.bar(xs + (k - 1) * w, [r["auc"] if r else np.nan for r in rr], w, color=cols[tgt], label=labs[tgt])
            ax.plot(xs + (k - 1) * w, [r["floor"] if r else np.nan for r in rr], "k_", ms=9, label="labels shuffled within person (3 seeds)" if k == 0 else None)
        ax.axhline(0.5, color="gray", lw=0.8, ls="--"); ax.set_xticks(xs, gs, rotation=25, ha="right", fontsize=7); ax.set_ylim(0.4, 0.8)
        ax.set_title(f"({lab}) {cname} units", fontsize=8, loc="left")
    axes[0].set_ylabel("AUC, top vs bottom tercile, held-out people"); axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"auc_residual.{ext}")


if __name__ == "__main__":
    main()
