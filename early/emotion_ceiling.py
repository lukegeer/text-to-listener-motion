# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "scikit-learn", "torch>=2.4", "matplotlib"]
# ///
"""How much emotion is really in the body of one behavior, and how much in the face?
Same units and person-centered valence/arousal tercile targets as emotion_in_motion.py (train people to test people),
three readers per behavior token with 800+ units and over all units of a stream:
  linear     logistic regression on the summary features (the emotion_in_motion number, for reference);
  boosted    gradient-boosted trees on the same features (nonlinear, same information);
  frames     a small 1-D convolutional network on the unit's raw joints (pelvis-centered, 48 frames resampled,
             70 joints x 3), trained per task on the train people, early-stopped on 10% of the train people;
  face       logistic regression on the unit's mean and sd of the 24 facial action units (FAUValue), the face side.
             The emotion scores come from the same face model as the action units, so the face number is an upper
             bound on what a face reader can recover, not an independent signal.
Writes results.json, tables/ceiling.csv, figures/ceiling.png/pdf.

    uv run analyses/emotion_ceiling.py --out ../docs/reports/2026-10-19-emotion-in-motion/ceiling/
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D, FPS  # noqa: E402
from emotion_in_motion import load_units  # noqa: E402

T = 48


def unit_frames(J, s, e):
    seg = J[int(round(s * FPS)):int(round(e * FPS))]
    if len(seg) < 2:
        return None
    seg = seg - seg[:, [0]]  # pelvis-centered
    idx = np.linspace(0, len(seg) - 1, T); lo = np.floor(idx).astype(int); hi = np.minimum(lo + 1, len(seg) - 1); w = (idx - lo)[:, None, None]
    return (seg[lo] * (1 - w) + seg[hi] * w).reshape(T, -1).astype(np.float16)


def conv_auc(Xtr, ytr, Xte, yte, people_tr, seed=0):
    import torch, torch.nn as nn
    torch.manual_seed(seed); dev = "mps" if torch.backends.mps.is_available() else "cpu"
    mu, sd = Xtr.mean((0, 1), keepdims=True), Xtr.std((0, 1), keepdims=True) + 1e-4
    norm = lambda X: torch.tensor(((X - mu) / sd).astype(np.float32)).permute(0, 2, 1)
    ppl = np.unique(people_tr); rng = np.random.default_rng(seed); hold = set(rng.choice(ppl, max(1, len(ppl) // 10), replace=False))
    m_es = np.array([p in hold for p in people_tr])
    Xa, ya, Xv, yv, Xt = norm(Xtr[~m_es]).to(dev), torch.tensor(ytr[~m_es]).float().to(dev), norm(Xtr[m_es]).to(dev), ytr[m_es], norm(Xte).to(dev)
    net = nn.Sequential(nn.Conv1d(Xa.shape[1], 64, 5, padding=2), nn.ReLU(), nn.Conv1d(64, 64, 5, padding=2, stride=2), nn.ReLU(), nn.Conv1d(64, 64, 3, padding=1, stride=2), nn.ReLU(),
                        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); pos = ya.mean().item(); wpos = (1 - pos) / max(pos, 1e-3)
    from sklearn.metrics import roc_auc_score
    best, best_state, bad = 0, None, 0
    for ep in range(30):
        net.train(); perm = torch.randperm(len(Xa), device=dev)
        for i in range(0, len(Xa), 128):
            b = perm[i:i + 128]; out = net(Xa[b])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(out, ya[b], pos_weight=torch.tensor(wpos, device=dev)); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            sv = torch.cat([net(Xv[i:i + 512])[:, 0] for i in range(0, len(Xv), 512)]).cpu().numpy()
        auc = roc_auc_score(yv, sv) if len(set(yv.tolist())) > 1 else 0.5
        if auc > best:
            best, bad, best_state = auc, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        st = torch.cat([net(Xt[i:i + 512])[:, 0] for i in range(0, len(Xt), 512)]).cpu().numpy()
    return roc_auc_score(yte, st), ep + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement"); ap.add_argument("--joints", type=Path, default=D / "seamless_joints")
    ap.add_argument("--min-units", type=int, default=800); ap.add_argument("--max-all", type=int, default=30000); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    rows = []
    for stream, table, ucsv, feats in (("body", D / "seamless_units_body" / "units_clusters_v6.csv", D / "seamless_units_body" / "units.csv", [D / "seamless_units_body" / "units_features.npy", D / "seamless_units_body" / "units_embed_v2_big.npy"]),
                                       ("head", D / "seamless_units_head_trk1s" / "units_clusters_clf_knn_k32_features.csv", D / "seamless_units_head_trk1s" / "units.csv", [D / "seamless_units_head_trk1s" / "units_features.npy"])):
        X, U = load_units(table, ucsv, feats, a.movement)
        rows_t = list(csv.DictReader(open(table)))
        pm = collections.defaultdict(list)
        for u in U:
            pm[u[2]].append((u[4], u[5]))
        pmean = {p: np.mean(v, 0) for p, v in pm.items()}
        tokn = np.array([u[1] for u in U]); split = np.array([u[3] for u in U]); people = np.array([u[2] for u in U]); idx = np.array([u[0] for u in U])
        cv = np.array([u[4] - pmean[u[2]][0] for u in U]); ca = np.array([u[5] - pmean[u[2]][1] for u in U])
        # frames and face per unit
        rng = np.random.default_rng(0); keep = np.zeros(len(U), bool)
        for name in set(tokn):
            m = np.flatnonzero(tokn == name)
            if len(m) >= a.min_units and not name.startswith("cluster"):
                keep[m] = True
        rest = np.flatnonzero(~keep); keep[rng.choice(rest, min(len(rest), max(0, a.max_all - keep.sum())), replace=False)] = True
        sel = np.flatnonzero(keep); print(f"{stream}: {len(U)} units, loading frames for {len(sel)}", flush=True)
        F = np.zeros((len(sel), T, 210), np.float16); FA = np.zeros((len(sel), 48), np.float32); ok = np.ones(len(sel), bool)
        by_file = collections.defaultdict(list)
        for k, i in enumerate(sel):
            by_file[rows_t[idx[i]]["file_id"]].append(k)
        for n, (f, ks) in enumerate(by_file.items()):
            J = np.nan_to_num(np.load(a.joints / f"{f}.npy").astype(np.float32)); fau = np.load(a.movement / "FAUValue" / f"{f}.npy").astype(np.float32)
            for k in ks:
                r = rows_t[idx[sel[k]]]; s, e = float(r["start_s"]), float(r["end_s"]); fr = unit_frames(J, s, e)
                if fr is None:
                    ok[k] = False; continue
                F[k] = fr; seg = fau[int(round(s * FPS)):int(round(e * FPS))]; FA[k] = np.concatenate([seg.mean(0), seg.std(0)]) if len(seg) else 0
            if n % 300 == 0:
                print(f"  {n}/{len(by_file)} recordings ({time.time() - t0:.0f} s)", flush=True)
        sel = sel[ok]; F = F[ok]; FA = FA[ok]
        tok_s, sp_s, pp_s, Xs = tokn[sel], split[sel], people[sel], X[idx[sel]]
        tasks = [(f"all {stream}", np.ones(len(sel), bool))] + [(nm, tok_s == nm) for nm in sorted(set(tok_s), key=lambda s: -(tok_s == s).sum()) if (tok_s == nm).sum() >= a.min_units and not nm.startswith("cluster")]
        for name, m in tasks:
            e = dict(token=name, stream=stream, n_train=int((m & (sp_s == "train")).sum()), n_test=int((m & (sp_s == "test")).sum()))
            for tname, tgt in (("valence", cv[sel]), ("arousal", ca[sel])):
                tr = m & (sp_s == "train"); te = m & (sp_s == "test")
                lo, hi = np.percentile(tgt[tr], [100 / 3, 200 / 3]); y = np.where(tgt >= hi, 1, np.where(tgt <= lo, 0, -1)); tr &= y >= 0; te &= y >= 0
                sc = StandardScaler().fit(Xs[tr]); Z = sc.transform(Xs)
                e[f"linear_{tname}"] = round(float(roc_auc_score(y[te], LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced").fit(Z[tr], y[tr]).decision_function(Z[te]))), 3)
                e[f"boosted_{tname}"] = round(float(roc_auc_score(y[te], HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0).fit(Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1])), 3)
                auc, eps = conv_auc(F[tr].astype(np.float32), y[tr], F[te].astype(np.float32), y[te], pp_s[tr]); e[f"frames_{tname}"] = round(float(auc), 3); e[f"frames_epochs_{tname}"] = int(eps)
                scf = StandardScaler().fit(FA[tr]); e[f"face_{tname}"] = round(float(roc_auc_score(y[te], LogisticRegression(max_iter=3000, C=0.3, class_weight="balanced").fit(scf.transform(FA[tr]), y[tr]).decision_function(scf.transform(FA[te])))), 3)
            rows.append(e); print(e, flush=True)
    with open(a.out / "tables" / "ceiling.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(rows=rows, seconds=round(time.time() - t0, 1)), open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / "run.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sty = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"
    if sty.exists():
        plt.style.use(sty)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, tname in zip(axes, ("valence", "arousal")):
        xs = np.arange(len(rows)); w = 0.2
        for k, rd in enumerate(("linear", "boosted", "frames", "face")):
            ax.bar(xs + (k - 1.5) * w, [r[f"{rd}_{tname}"] for r in rows], w, label=rd)
        ax.axhline(0.5, color="gray", lw=0.8, ls="--"); ax.set_xticks(xs, [r["token"] for r in rows], rotation=30, ha="right", fontsize=6); ax.set_title(tname, loc="left")
    axes[0].set_ylabel("AUC, held-out people"); axes[0].set_ylim(0.4, 1.0); axes[1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"ceiling.{ext}")


if __name__ == "__main__":
    main()
