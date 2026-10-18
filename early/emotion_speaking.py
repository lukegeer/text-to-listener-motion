# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scikit-learn", "matplotlib"]
# ///
"""Does the body's emotion trace survive holding speaking fixed? (follow-up to emotion_in_motion.py and
emotion_effects.py, whose stated confound is that talking brings more gesturing and more facial expression together.)
Every body unit gets a speaking share: the fraction of its duration overlapped by the person's own speech
(seamless_pose/<file_id>/vad.jsonl, the same source dials.py uses). Speaking units have share >= 0.5, listening units
share == 0, the rest are dropped. Within speaking units only and within listening units only: (1) the held-out-people
AUC for the top against bottom tercile of person-centered arousal and valence (terciles within condition and group,
cutoffs from the train people), all body units with the token one-hot and each of the five named tokens, the same
logistic reader as emotion_in_motion.py (balanced, standardized, C 0.3) with its within-person shuffle floor;
(2) the five largest Cohen's d features for arousal as emotion_effects.py computes them (bootstrap CI, shuffle floor);
(3) the plain association: mean centered arousal and valence in speaking against listening units, and the AUC of the
speaking share alone for the all-units arousal and valence terciles. Writes tables/auc_by_speaking.csv,
tables/effects_by_speaking.csv, tables/speaking_assoc.csv, figures/auc_by_speaking.png/pdf, results.json, run.json.

    uv run analyses/emotion_speaking.py --out ../docs/reports/2026-10-19-emotion-in-motion/speaking/
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D  # noqa: E402
from emotion_in_motion import load_units  # noqa: E402
from emotion_effects import TOKENS, EXTRA, cohens_d, boot_ci, unit_of  # noqa: E402

CONDITIONS = ("speaking", "listening")


def speaking_share(meta, idx, poses):
    """Fraction of each unit's duration overlapped by own speech (vad.jsonl); nan when the file has no vad."""
    share = np.full(len(idx), np.nan); by = collections.defaultdict(list)
    for k, i in enumerate(idx):
        by[meta[i]["file_id"]].append(k)
    for f, ks in by.items():
        p = poses / f / "vad.jsonl"
        if not p.exists():
            continue
        v = np.array([[x["start"], x["end"]] for x in map(json.loads, open(p))], float).reshape(-1, 2)
        s = np.array([float(meta[idx[k]]["start_s"]) for k in ks]); e = np.array([float(meta[idx[k]]["end_s"]) for k in ks])
        ov = np.clip(np.minimum(e[:, None], v[None, :, 1]) - np.maximum(s[:, None], v[None, :, 0]), 0, None).sum(1) if len(v) else np.zeros(len(ks))
        share[ks] = ov / np.maximum(e - s, 1e-6)
    return share


def tercile_labels(t, tr):
    lo, hi = np.percentile(t[tr], [100 / 3, 200 / 3]); return np.where(t >= hi, 1, np.where(t <= lo, 0, -1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement"); ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--ref", type=Path, default=Path(__file__).resolve().parents[2] / "docs/reports/2026-10-19-emotion-in-motion/results.json", help="earlier all-units results.json for the reference markers")
    ap.add_argument("--n-boot", type=int, default=1000); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="8,000 units, 50 bootstraps")
    a = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(0)
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    body = D / "seamless_units_body"
    meta = list(csv.DictReader(open(body / "units.csv"))); fnames = json.load(open(body / "units_feature_names.json"))
    X, U = load_units(body / "units_clusters_v6.csv", body / "units.csv", [body / "units_features.npy", body / "units_embed_v2_big.npy"], a.movement)
    n_hand = len(fnames); Xeff_extra = np.array([[float(m[k]) for k in EXTRA] for m in meta], np.float32)
    if a.smoke:
        U = [U[i] for i in rng.choice(len(U), 8000, replace=False)]; a.n_boot = 50
    # person-centered emotion over all the person's units, as before (before the speaking split)
    pm = collections.defaultdict(list)
    for u in U:
        pm[u[2]].append((u[4], u[5]))
    pmean = {p: np.mean(v, 0) for p, v in pm.items()}
    idx = np.array([u[0] for u in U]); tokn = np.array([u[1] for u in U]); split = np.array([u[3] for u in U]); people = np.array([u[2] for u in U])
    cent = {"valence": np.array([u[4] - pmean[u[2]][0] for u in U]), "arousal": np.array([u[5] - pmean[u[2]][1] for u in U])}
    share = speaking_share(meta, idx, a.poses)
    has = ~np.isnan(share); cond = {"speaking": has & (share >= 0.5), "listening": has & (share == 0)}
    between = has & (share > 0) & (share < 0.5)
    res = dict(n_units=len(U), n_people=len(pmean), n_units_with_vad=int(has.sum()), n_speaking=int(cond["speaking"].sum()), n_listening=int(cond["listening"].sum()),
               n_between=int(between.sum()), share_mean=round(float(np.nanmean(share)), 4), share_median=round(float(np.nanmedian(share)), 4),
               speaking_rule=">= 0.5 of the unit's duration inside own vad speech", listening_rule="no overlap with own vad speech")
    print({k: v for k, v in res.items() if k.startswith("n_")}, flush=True)

    # (3) plain association
    assoc = []; te_all = split == "test"
    for tgt in ("arousal", "valence"):
        t = cent[tgt]
        row = dict(target=tgt, mean_speaking=round(float(t[cond["speaking"]].mean()), 4), mean_listening=round(float(t[cond["listening"]].mean()), 4),
                   mean_between=round(float(t[between].mean()), 4), sd_all=round(float(t.std()), 4))
        row["d_speaking_vs_listening"] = round(float(cohens_d(t[cond["speaking"], None], t[cond["listening"], None])[0]), 3)
        # AUC of the speaking share alone for the all-units tercile (cutoffs from train people, scored on test people)
        y = tercile_labels(t, split == "train"); m = te_all & (y >= 0) & has
        row["auc_share_alone_test"] = round(float(roc_auc_score(y[m], share[m])), 3); row["n_test"] = int(m.sum())
        mb = m & (cond["speaking"] | cond["listening"])
        row["auc_flag_alone_test"] = round(float(roc_auc_score(y[mb], cond["speaking"][mb].astype(float))), 3); row["n_test_flag"] = int(mb.sum())
        row["share_high_tercile"] = round(float(share[(y == 1) & has].mean()), 4); row["share_low_tercile"] = round(float(share[(y == 0) & has].mean()), 4)
        assoc.append(row); print(row, flush=True)
    res["association"] = {r["target"]: r for r in assoc}
    with open(a.out / "tables" / "speaking_assoc.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(assoc[0])); w.writeheader(); w.writerows(assoc)

    # (1) reader per condition and group; (2) effects per condition and group
    ref = json.load(open(a.ref)) if a.ref.exists() else {}
    ref_auc = {"all body": ref.get("all_units", {}).get("body", {})} | {t: ref.get("per_token", {}).get(f"body:{t}", {}) for t in TOKENS}
    names = sorted(set(tokn)); oh = np.array([[t == n for n in names] for t in tokn], np.float32)
    groups = [("all body", np.ones(len(U), bool))] + [(t, tokn == t) for t in TOKENS]
    auc_rows = []; eff_rows = []; res["auc"] = {}; res["effects"] = {}
    for gname, gm in groups:
        for cname in CONDITIONS:
            m = gm & cond[cname]; Xm = X[idx[m]]
            if gname == "all body":
                Xm = np.concatenate([Xm, oh[m]], 1)
            tr = split[m] == "train"; te = split[m] == "test"; pg = people[m]
            e = dict(group=gname, condition=cname, n=int(m.sum()), n_train=int(tr.sum()), n_test=int(te.sum()), n_people=len(set(pg)))
            for tgt in ("arousal", "valence"):
                e[f"auc_{tgt}_ref_all_units"] = ref_auc[gname].get(f"auc_{tgt}")
            if tr.sum() >= 200 and te.sum() >= 60:
                sc = StandardScaler().fit(Xm[tr]); Z = sc.transform(Xm)
                for tgt in ("arousal", "valence"):
                    y = tercile_labels(cent[tgt][m], tr); m_tr, m_te = tr & (y >= 0), te & (y >= 0)
                    clf = LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced").fit(Z[m_tr], y[m_tr])
                    e[f"auc_{tgt}"] = round(float(roc_auc_score(y[m_te], clf.decision_function(Z[m_te]))), 3)
                    ys = y.copy()
                    for p in np.unique(pg[m_tr]):
                        sel = np.flatnonzero(m_tr & (pg == p)); ys[sel] = ys[rng.permutation(sel)]
                    clf_s = LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced").fit(Z[m_tr], ys[m_tr])
                    e[f"auc_{tgt}_shuffled"] = round(float(roc_auc_score(y[m_te], clf_s.decision_function(Z[m_te]))), 3); e[f"n_test_{tgt}"] = int(m_te.sum())
            auc_rows.append(e); res["auc"][f"{gname}|{cname}"] = e; print(e, flush=True)
            # effects: hand-built features plus the cutter's four, arousal terciles within condition and group over all people
            if m.sum() < 100:
                continue
            Xg = np.concatenate([X[idx[m]][:, :n_hand], Xeff_extra[idx[m]]], 1); feat = fnames + EXTRA
            t = cent["arousal"][m]; lo, hi = np.percentile(t, [100 / 3, 200 / 3]); top, bot = t >= hi, t <= lo
            d = cohens_d(Xg[top], Xg[bot]); ci = boot_ci(Xg[top], Xg[bot], rng, a.n_boot)
            d_te = cohens_d(Xg[top & te], Xg[bot & te]) if (top & te).sum() > 1 and (bot & te).sum() > 1 else np.full(len(feat), np.nan)
            fl = []
            for s in range(5):
                r2 = np.random.default_rng(100 + s); ts = t.copy()
                for p in np.unique(pg):
                    sel = np.flatnonzero(pg == p); ts[sel] = ts[r2.permutation(sel)]
                l2, h2 = np.percentile(ts, [100 / 3, 200 / 3]); fl.append(np.abs(cohens_d(Xg[ts >= h2], Xg[ts <= l2])))
            floor = float(np.nanpercentile(np.concatenate(fl), 95))
            order = [j for j in np.argsort(-np.abs(np.nan_to_num(d)))][:5]
            g = dict(n_units=int(m.sum()), n_top=int(top.sum()), n_bottom=int(bot.sum()), floor_abs_d=round(floor, 3),
                     n_above_floor=int((np.abs(np.nan_to_num(d)) > floor).sum()), largest_abs_d=round(float(np.nanmax(np.abs(d))), 3), top_arousal=[])
            for j in order:
                mt, mb = float(Xg[top, j].mean()), float(Xg[bot, j].mean())
                r = dict(group=gname, condition=cname, feature=feat[j], d=round(float(d[j]), 3), ci_lo=round(float(ci[0, j]), 3), ci_hi=round(float(ci[1, j]), 3), d_test=round(float(d_te[j]), 3),
                         mean_top=round(mt, 4), mean_bottom=round(mb, 4), pct_change=round(100 * (mt - mb) / abs(mb), 1) if mb != 0 else None, unit=unit_of(feat[j]), floor_abs_d=round(floor, 3))
                g["top_arousal"].append(r); eff_rows.append(r)
            # the speed, duration and energy features the effects report quoted, for the same comparison
            g["quoted"] = {feat[j]: dict(d=round(float(d[j]), 3), mean_top=round(float(Xg[top, j].mean()), 4), mean_bottom=round(float(Xg[bot, j].mean()), 4))
                           for j in range(len(feat)) if feat[j] in ("right_wrist_speed_mean", "right_wrist_speed_max", "duration_s", "peak_energy", "right_tip_to_lap_max", "right_hand_forward_min")}
            res["effects"][f"{gname}|{cname}"] = g
            print(gname, cname, "floor", g["floor_abs_d"], "above", g["n_above_floor"], "top", [(r["feature"], r["d"]) for r in g["top_arousal"][:3]], flush=True)
    for fn, rows in (("auc_by_speaking.csv", auc_rows), ("effects_by_speaking.csv", eff_rows)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(a.out / "tables" / fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    sha = lambda cwd: subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=cwd).stdout.strip()
    json.dump(dict(argv=sys.argv, commit_repo=sha(Path(__file__).resolve().parent),
                   inputs=[str(body / f) for f in ("units_clusters_v6.csv", "units.csv", "units_features.npy", "units_embed_v2_big.npy", "units_feature_names.json")] + [str(a.movement), str(a.poses / "<file_id>" / "vad.jsonl"), str(a.ref)],
                   start=t0, end=time.time(), seconds=res["seconds"]), open(a.out / "run.json", "w"), indent=1)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sty = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"
    if sty.exists():
        plt.style.use(sty)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True); xs = np.arange(len(groups)); w = 0.36
    for ax, lab, tgt in zip(axes, "ab", ("arousal", "valence")):
        for k, (cname, col) in enumerate(zip(CONDITIONS, ("#c0504d", "#4f81bd"))):
            rows = [res["auc"][f"{g}|{cname}"] for g, _ in groups]
            ax.bar(xs + (k - 0.5) * w, [r.get(f"auc_{tgt}", np.nan) for r in rows], w, color=col, label=f"{cname} units")
            ax.plot(xs + (k - 0.5) * w, [r.get(f"auc_{tgt}_shuffled", np.nan) for r in rows], "k_", ms=9, label="labels shuffled within person" if k == 0 else None)
        ax.plot(xs, [ref_auc[g].get(f"auc_{tgt}", np.nan) for g, _ in groups], "D", color="k", mfc="none", ms=5, label="all units, earlier report")
        ax.axhline(0.5, color="gray", lw=0.8, ls="--"); ax.set_xticks(xs, [g for g, _ in groups], rotation=25, ha="right", fontsize=7)
        ax.set_title(f"({lab}) {'worked up vs calm (centered arousal)' if tgt == 'arousal' else 'positive vs negative (centered valence)'}", fontsize=8, loc="left")
        ax.set_ylim(0.4, 0.8)
    axes[0].set_ylabel("AUC, held-out people"); axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"auc_by_speaking.{ext}")


if __name__ == "__main__":
    main()
