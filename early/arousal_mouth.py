# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scikit-learn", "matplotlib"]
# ///
"""Is the face model's arousal score reading the mouth? (follow-up to emotion_speaking.py, which found face-model
arousal half an sd higher while the person speaks, d 0.55 at the unit level.)
Per frame (every 3rd valid frame of a random sample of recordings), with arousal, valence and the 24 facial action
units (FAUValue) centered on the recording's own mean, and a speaking flag from the person's own vad.jsonl:
(1) the Pearson correlation of arousal and of valence with each action unit per recording, averaged over recordings
through Fisher z; the units are not named in the local data, so the speech units are found empirically as the ones
whose speaking-vs-listening Cohen's d (pooled over recordings) is largest, the top --n-speech of them;
(2) ridge regression from the speech units to arousal (and valence), R^2 on held-out participants (5-fold GroupKFold),
against the same from the non-speech units and from all 24;
(3) arousal residualized on the speech units within each recording (ordinary least squares per recording), then the
frame-level Cohen's d of raw and of residual arousal between speaking and listening frames, pooled and as the mean of
per-recording d's, and the per-recording sd of raw and residual arousal;
(4) the same for valence.
Writes tables/au_speech.csv, tables/variance.csv, figures/arousal_mouth.png/pdf, results.json, run.json.

    uv run analyses/arousal_mouth.py --out ../docs/reports/2026-10-19-emotion-in-motion/mouth/
"""
import argparse, csv, json, subprocess, sys, time, warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS  # noqa: E402

N_AU = 24


def cohens_d(a, b):
    sp = np.sqrt((a.var(0, ddof=1) * (len(a) - 1) + b.var(0, ddof=1) * (len(b) - 1)) / (len(a) + len(b) - 2))
    return (a.mean(0) - b.mean(0)) / np.where(sp > 0, sp, np.nan)


def load(movement, poses, f, step):
    """(fau, arousal, valence, speaking) for one recording, valid frames only, every step-th frame, recording-centered."""
    ok = np.load(movement / "is_valid" / f"{f}.npy").ravel() > 0.5
    fau = np.load(movement / "FAUValue" / f"{f}.npy").astype(np.float32)
    ar = np.load(movement / "emotion_arousal" / f"{f}.npy").ravel().astype(np.float32)
    va = np.load(movement / "emotion_valence" / f"{f}.npy").ravel().astype(np.float32)
    n = min(len(ok), len(fau), len(ar), len(va)); ok = ok[:n]
    v = np.array([[x["start"], x["end"]] for x in map(json.loads, open(poses / f / "vad.jsonl"))], float).reshape(-1, 2)
    t = np.arange(n) / FPS
    spk = np.zeros(n, bool)
    for s, e in v:
        spk[int(np.ceil(s * FPS)):int(np.floor(e * FPS)) + 1] = True
    sel = np.flatnonzero(ok)[::step]
    if len(sel) < 2:
        return None
    fau, ar, va, spk = fau[sel], ar[sel], va[sel], spk[sel]
    return fau - fau.mean(0), ar - ar.mean(), va - va.mean(), spk


def residualize(y, X):
    """y minus its least-squares fit on X (with intercept)."""
    A = np.c_[np.ones(len(X)), X]
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement"); ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--n-rec", type=int, default=400, help="random recordings to use"); ap.add_argument("--step", type=int, default=3, help="keep every step-th valid frame")
    ap.add_argument("--n-speech", type=int, default=6, help="how many top speaking-vs-listening units count as speech units")
    ap.add_argument("--min-frames", type=int, default=200, help="minimum speaking and listening frames per recording")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--smoke", action="store_true", help="20 recordings")
    a = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(0); warnings.filterwarnings("ignore", "Mean of empty slice")
    if a.smoke:
        a.n_rec = 20
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold

    files = sorted(p.stem for p in (a.movement / "FAUValue").glob("*.npy") if (a.poses / p.stem / "vad.jsonl").exists()
                   and all((a.movement / k / p.name).exists() for k in ("emotion_arousal", "emotion_valence", "is_valid")))
    files = [files[i] for i in sorted(rng.choice(len(files), min(a.n_rec, len(files)), replace=False))]
    recs = []; skipped = 0
    for f in files:
        got = load(a.movement, a.poses, f, a.step)
        if got is None or got[3].sum() < a.min_frames or (~got[3]).sum() < a.min_frames:
            skipped += 1; continue
        recs.append((f, f.split("_")[3], *got))
    FAU = np.concatenate([r[2] for r in recs]); AR = np.concatenate([r[3] for r in recs]); VA = np.concatenate([r[4] for r in recs])
    SPK = np.concatenate([r[5] for r in recs]); REC = np.concatenate([np.full(len(r[3]), i) for i, r in enumerate(recs)])
    GRP = np.concatenate([np.full(len(r[3]), r[1]) for r in recs])
    res = dict(n_recordings=len(recs), n_skipped_too_few_frames=skipped, n_participants=len(set(r[1] for r in recs)), n_frames=int(len(AR)),
               n_speaking=int(SPK.sum()), n_listening=int((~SPK).sum()), step=a.step, seconds_of_frames=round(len(AR) * a.step / FPS, 1))
    print("frames", res["n_frames"], "speaking", res["n_speaking"], "recordings", len(recs), "participants", res["n_participants"], flush=True)

    # (1) per-recording correlations, Fisher z mean; speaking-vs-listening d per unit
    def pearson(fau, y):
        sd = fau.std(0); r = np.full(N_AU, np.nan); good = (sd > 1e-6) & (y.std() > 1e-6)
        r[good] = ((fau[:, good] - fau[:, good].mean(0)) * (y - y.mean())[:, None]).mean(0) / (sd[good] * y.std())
        return np.arctanh(np.clip(r, -0.999, 0.999))
    z = {"arousal": [], "valence": [], "arousal_spk": [], "valence_spk": []}; d_rec = []
    for _, _, fau, ar, va, spk in recs:
        for name, y in (("arousal", ar), ("valence", va)):
            z[name].append(pearson(fau, y)); z[name + "_spk"].append(pearson(fau[spk], y[spk]))
        d_rec.append(cohens_d(fau[spk], fau[~spk]))
    corr = {k: np.tanh(np.nanmean(v, 0)) for k, v in z.items()}
    d_pooled = cohens_d(FAU[SPK], FAU[~SPK]); d_mean = np.nanmean(d_rec, 0)
    # the local FAUValue has an all-zero column and an exactly duplicated pair; both are reported, duplicates count once
    const = [int(j) for j in np.flatnonzero(FAU.std(0) < 1e-6)]
    dup = [(int(i), int(j)) for i in range(N_AU) for j in range(i + 1, N_AU) if j not in const and np.allclose(FAU[:, i], FAU[:, j])]
    res["constant_units"] = const; res["duplicate_units"] = dup
    speech = []
    for j in np.argsort(-np.abs(np.nan_to_num(d_pooled))):
        if j in const or any(k in speech for i, k in dup if i == j) or any(k in speech for k, i in dup if i == j):
            continue
        speech.append(int(j))
        if len(speech) == a.n_speech:
            break
    speech = np.sort(speech); non = np.array([j for j in range(N_AU) if j not in speech and j not in const])
    rows = []
    for j in range(N_AU):
        rows.append(dict(unit=j, speech_unit=int(j in speech), mean_speaking=round(float(FAU[SPK, j].mean()), 4), mean_listening=round(float(FAU[~SPK, j].mean()), 4),
                         d_pooled=round(float(d_pooled[j]), 3), d_mean_per_recording=round(float(d_mean[j]), 3),
                         corr_arousal=round(float(corr["arousal"][j]), 3), corr_valence=round(float(corr["valence"][j]), 3),
                         corr_arousal_speaking_frames=round(float(corr["arousal_spk"][j]), 3), corr_valence_speaking_frames=round(float(corr["valence_spk"][j]), 3),
                         sd_all=round(float(FAU[:, j].std()), 4)))
    with open(a.out / "tables" / "au_speech.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    res["units"] = rows; res["speech_units"] = [int(j) for j in speech]
    res["top_corr"] = {k: [dict(unit=int(j), r=round(float(corr[k][j]), 3), d_speaking=round(float(d_pooled[j]), 3)) for j in np.argsort(-np.abs(np.nan_to_num(corr[k])))[:6]] for k in ("arousal", "valence")}
    print("speech units", res["speech_units"], "d", [round(float(d_pooled[j]), 2) for j in speech])
    print("top arousal corr", res["top_corr"]["arousal"], flush=True)

    # (2) ridge R^2 on held-out participants, (3)/(4) residualization
    gkf = GroupKFold(n_splits=5); var_rows = []
    for name, Y in (("arousal", AR), ("valence", VA)):
        g = {}
        for fname, cols in (("speech_units", speech), ("non_speech_units", non), ("all_units", np.arange(N_AU))):
            r2 = []
            for tr, te in gkf.split(FAU, Y, GRP):
                m = Ridge(alpha=1.0).fit(FAU[tr][:, cols], Y[tr]); p = m.predict(FAU[te][:, cols])
                r2.append(1 - ((Y[te] - p) ** 2).sum() / ((Y[te] - Y[te].mean()) ** 2).sum())
            g[fname] = dict(r2_mean=round(float(np.mean(r2)), 4), r2_sd=round(float(np.std(r2)), 4), n_units=len(cols))
        RES = np.empty_like(Y)
        for i in range(len(recs)):
            m = REC == i; RES[m] = residualize(Y[m], FAU[m][:, speech])
        sd_raw = np.array([Y[REC == i].std() for i in range(len(recs))]); sd_res = np.array([RES[REC == i].std() for i in range(len(recs))])
        d_raw_rec = np.array([cohens_d(Y[(REC == i) & SPK, None], Y[(REC == i) & ~SPK, None])[0] for i in range(len(recs))])
        d_res_rec = np.array([cohens_d(RES[(REC == i) & SPK, None], RES[(REC == i) & ~SPK, None])[0] for i in range(len(recs))])
        g.update(d_raw_pooled=round(float(cohens_d(Y[SPK, None], Y[~SPK, None])[0]), 3), d_residual_pooled=round(float(cohens_d(RES[SPK, None], RES[~SPK, None])[0]), 3),
                 d_raw_mean_per_recording=round(float(d_raw_rec.mean()), 3), d_raw_per_recording_sd=round(float(d_raw_rec.std()), 3),
                 d_residual_mean_per_recording=round(float(d_res_rec.mean()), 3), d_residual_per_recording_sd=round(float(d_res_rec.std()), 3),
                 share_recordings_d_raw_positive=round(float((d_raw_rec > 0).mean()), 3), share_recordings_d_residual_positive=round(float((d_res_rec > 0).mean()), 3),
                 mean_raw_speaking=round(float(Y[SPK].mean()), 4), mean_raw_listening=round(float(Y[~SPK].mean()), 4),
                 mean_residual_speaking=round(float(RES[SPK].mean()), 4), mean_residual_listening=round(float(RES[~SPK].mean()), 4),
                 sd_raw_per_recording_mean=round(float(sd_raw.mean()), 4), sd_residual_per_recording_mean=round(float(sd_res.mean()), 4),
                 variance_kept=round(float((sd_res ** 2).mean() / (sd_raw ** 2).mean()), 4))
        res[name] = g
        for fname in ("speech_units", "non_speech_units", "all_units"):
            var_rows.append(dict(target=name, features=fname, **g[fname]))
        var_rows.append(dict(target=name, features="residualized on speech units", **{k: v for k, v in g.items() if not isinstance(v, dict)}))
        print(name, {k: v for k, v in g.items() if k.startswith(("d_", "sd_", "variance")) or isinstance(v, dict)}, flush=True)
        if name == "arousal":
            AR_RES = RES
    keys = list(dict.fromkeys(k for r in var_rows for k in r))
    with open(a.out / "tables" / "variance.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(var_rows)

    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    sha = lambda cwd: subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=cwd).stdout.strip()
    json.dump(dict(argv=sys.argv, commit_repo=sha(Path(__file__).resolve().parent),
                   inputs=[str(a.movement / k) for k in ("FAUValue", "emotion_arousal", "emotion_valence", "is_valid")] + [str(a.poses / "<file_id>" / "vad.jsonl")],
                   recordings=[r[0] for r in recs], start=t0, end=time.time(), seconds=res["seconds"]), open(a.out / "run.json", "w"), indent=1)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sty = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"
    if sty.exists():
        plt.style.use(sty)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axes[0]; xs = np.arange(N_AU)
    ax.bar(xs, d_pooled, color=["#c0504d" if j in speech else "#bbbbbb" for j in xs], label="speaking vs listening d (bars)")
    ax.axhline(0, color="k", lw=0.6); ax.set_xticks(xs, [str(j) for j in xs], fontsize=6); ax.set_xlabel("facial action unit index (FAUValue column)")
    ax.set_ylabel("Cohen's d, speaking minus listening frames (sd units)")
    ax2 = ax.twinx(); sc = ax2.scatter(xs, corr["arousal"], c=corr["arousal"], cmap="coolwarm", vmin=-0.5, vmax=0.5, edgecolor="k", s=28, zorder=3, label="correlation with arousal (markers)")
    lim = 1.1 * float(np.nanmax(np.abs(d_pooled))); ax.set_ylim(-lim, lim)
    ax2.set_ylabel("mean within-recording r with arousal"); ax2.set_ylim(-0.55, 0.55); ax2.axhline(0, color="gray", lw=0.5, ls=":")
    fig.colorbar(sc, ax=ax2, pad=0.12, fraction=0.04).set_label("r with arousal")
    ax.set_title(f"(a) which units move with speech, and do they track arousal (red bars: speech units {','.join(map(str, speech))})", fontsize=8, loc="left")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=6, frameon=False, loc="lower left")
    ax = axes[1]; bins = np.linspace(-0.6, 0.6, 81)
    for Y, nm, ls in ((AR, "raw", "-"), (AR_RES, "residual on speech units", "--")):
        for m, cond, col in ((SPK, "speaking", "#c0504d"), (~SPK, "listening", "#4f81bd")):
            ax.hist(Y[m], bins=bins, density=True, histtype="step", color=col, ls=ls, lw=1.1, label=f"{nm}, {cond}")
    ax.set_xlabel("arousal, centered on the recording mean (face model score)"); ax.set_ylabel("density")
    ax.set_title(f"(b) arousal by speaking state: raw d {res['arousal']['d_raw_pooled']}, residual d {res['arousal']['d_residual_pooled']}", fontsize=8, loc="left")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"arousal_mouth.{ext}")


if __name__ == "__main__":
    main()
