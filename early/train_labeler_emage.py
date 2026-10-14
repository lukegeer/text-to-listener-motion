# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "scipy", "scikit-learn", "matplotlib", "torch", "joblib"]
# ///
"""Labeler v1 candidate 1: EMAGE's upper-body and hand VQ-VAE encoders as frozen features, with a
one-vs-rest logistic-regression head per category (or per family with --families).

Encoders: the released EMAGE (Liu et al., CVPR 2024) VQ-VAE encoders for the upper body (13 joints,
78 inputs) and the hands (30 joints, 180 inputs), trained on BEAT2 at 30 fps; weights from
https://huggingface.co/H-Liu1997/emage_audio (emage_vq/upper and emage_vq/hands, Apache-2.0),
downloaded to --pretrained if absent. Each encoder is three 1-D convolutions with two residual
blocks (no temporal downsampling), 256 channels per frame; the pre-quantisation output is used.
Input conversion, per the PantoMatrix repo: SMPL-H axis-angle rotations (Seamless stores full
axis-angle, 15 hand joints x 3 per hand) are placed into the 55-joint SMPL-X layout (global orient
at joint 0, body 1-21, jaw and eyes 22-24 left at zero, left hand 25-39, right hand 40-54), turned
into rotation matrices and then the 6-D form (first two rows of the matrix); the upper encoder reads
joints 3, 6, 9, 12-21, the hands encoder joints 25-54. No normalisation (the repo feeds raw 6-D).
Features per window: mean and max over frames of each encoder's 256 channels (1,024 numbers);
--with-v0 appends the 86 window statistics of train_labeler.py.
Head: standardised logistic regression, class_weight balanced, one per category; same folds and
settings as train_labeler.py (5-fold by participant, clip-level 5-fold on the same people, fixed
test people, and for event categories the masked-only and annotated-only test splits).
Outputs under --out: tables/per_category.csv (same columns as train_labeler.py), figures/pr.png/pdf,
results.json, run.json, the fitted heads under --models (labeler_v1_emage[_v0][_families].joblib).

    uv run analyses/train_labeler_emage.py --out ../docs/reports/<date>-labeler-v1/emage/
    uv run analyses/train_labeler_emage.py --families --with-v0 --out <dir>
"""
import argparse, csv, json, subprocess, sys, time, urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402
from analyses.train_labeler import FAMILY, MIN_POS, STATE, features  # noqa: E402

HF = "https://huggingface.co/H-Liu1997/emage_audio/resolve/main/emage_vq/{part}/pytorch_model.bin"
UPPER = [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]  # EMAGE joint_mask_upper, SMPL-X indices
HANDS = list(range(25, 55))


def rot6d(angles):
    """angles: (n, 156) SMPL-H axis-angle -> (n, 55, 6) SMPL-X rotation-6d (first two matrix rows)."""
    from scipy.spatial.transform import Rotation
    n = len(angles)
    aa = np.zeros((n, 55, 3), np.float32)
    aa[:, 0] = angles[:, 0:3]; aa[:, 1:22] = angles[:, 3:66].reshape(n, 21, 3)
    aa[:, 25:40] = angles[:, 66:111].reshape(n, 15, 3); aa[:, 40:55] = angles[:, 111:156].reshape(n, 15, 3)
    R = Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(n, 55, 3, 3)
    return R[:, :, :2, :].reshape(n, 55, 6).astype(np.float32)


def build_encoder(in_dim):
    import torch.nn as nn

    class ResBlock(nn.Module):
        def __init__(s, c):
            super().__init__(); s.model = nn.Sequential(nn.Conv1d(c, c, 3, 1, 1), nn.LeakyReLU(0.2, True), nn.Conv1d(c, c, 3, 1, 1))
        def forward(s, x):
            return s.model(x) + x

    class Enc(nn.Module):
        def __init__(s):
            super().__init__()
            s.main = nn.Sequential(nn.Conv1d(in_dim, 256, 3, 1, 1), nn.LeakyReLU(0.2, True), ResBlock(256),
                                   nn.Conv1d(256, 256, 3, 1, 1), nn.LeakyReLU(0.2, True), ResBlock(256))
        def forward(s, x):  # x: (bs, t, in_dim) -> (bs, t, 256)
            return s.main(x.permute(0, 2, 1)).permute(0, 2, 1)
    return Enc()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows")
    ap.add_argument("--models", type=Path, default=D / "labeler")
    ap.add_argument("--pretrained", type=Path, default=D / "labeler" / "pretrained" / "emage_vq")
    ap.add_argument("--families", action="store_true")
    ap.add_argument("--with-v0", action="store_true", help="append the 86 train_labeler.py features")
    ap.add_argument("--C", type=float, default=0.1, help="inverse regularisation of the logistic head")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="500 windows, 3 categories")
    a = ap.parse_args()
    t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    import torch, joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import average_precision_score, precision_recall_curve
    from sklearn.model_selection import GroupKFold
    torch.set_num_threads(4)

    enc = {}
    for part, dim in (("upper", 78), ("hands", 180)):
        p = a.pretrained / part / "pytorch_model.bin"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve(HF.format(part=part), p)
        sd = torch.load(p, map_location="cpu")
        e = build_encoder(dim); e.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=True)
        enc[part] = e.eval()

    rows = list(csv.DictReader(open(a.windows / "windows.csv")))
    if a.smoke:
        rows = rows[:500]
    F = np.load(a.windows / "frames.npy", mmap_mode="r")
    X, names = [], None
    with torch.no_grad():
        for r in rows:
            o, n = int(r["frame_offset"]), int(r["n_frames"])
            rec = np.asarray(F[o:o + n]).astype(np.float32)
            r6 = rot6d(rec[:, :156])
            f, names = [], []
            for part, idx in (("upper", UPPER), ("hands", HANDS)):
                z = enc[part](torch.from_numpy(r6[:, idx].reshape(1, n, -1)))[0].numpy()
                f += list(z.mean(0)) + list(z.max(0)); names += [f"{part}_{s}_{i}" for s in ("mean", "max") for i in range(256)]
            if a.with_v0:
                f0, n0 = features(rec[:, 156:].reshape(n, 70, 3)); f += f0; names += n0
            X.append(f)
    X = np.array(X, dtype=np.float32)
    cats = sorted({c for r in rows for c in r["categories"].split("|") if c})
    min_pos = 5 if a.smoke else MIN_POS
    if a.smoke:
        cats = ["FACE_TOUCH", "HANDS_CLASPED", "OPEN_PALMS"]
    Y = {c: np.array([c in r["categories"].split("|") for r in rows]) for c in cats}
    if a.families:
        fam_all = dict(FAMILY, head=["NOD", "HEAD_SHAKE", "HEAD_TILT", "HEAD_TURN", "HEAD_DOWN", "HEAD_UP", "HEAD_OTHER"])
        Y = {f: np.array([bool(set(r["categories"].split("|")) & set(m)) for r in rows]) for f, m in fam_all.items()}
        cats = list(Y); STATE.add("posture")
    kind = np.array([r["kind"] for r in rows]); split = np.array([r["split"] for r in rows])
    groups = np.array([r["participant"] for r in rows])
    usable = np.array([float(r["valid_frac"]) for r in rows]) >= 0.5

    def fit(Xtr, ytr):
        return make_pipeline(StandardScaler(), LogisticRegression(C=a.C, class_weight="balanced", max_iter=3000, random_state=a.seed)).fit(Xtr, ytr)

    def evaluate(y, p, mask):
        y, p = y[mask], p[mask]
        if y.sum() == 0 or (~y).sum() == 0:
            return None
        ap_ = float(average_precision_score(y, p))
        pr, rc, th = precision_recall_curve(y, p)
        f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
        k = int(np.argmax(f1[:-1])) if len(th) else 0
        return {"ap": round(ap_, 3), "precision": round(float(pr[k]), 3), "recall": round(float(rc[k]), 3),
                "threshold": round(float(th[k]), 3) if len(th) else None, "n_pos": int(y.sum()), "n_neg": int((~y).sum())}

    per_cat, models = {}, {}
    tr = (split == "train") & usable
    te = (split == "test") & usable
    for c in cats:
        y = Y[c]
        rows_ok = usable & ((kind != "masked") if c in STATE else np.ones(len(rows), bool))
        if (y & tr & rows_ok).sum() < min_pos:
            per_cat[c] = {"skipped": f"only {int((y & tr & rows_ok).sum())} train positives"}
            continue
        p_cv = np.full(len(rows), np.nan)
        idx = np.flatnonzero(tr & rows_ok)
        for fold_tr, fold_te in GroupKFold(5).split(idx, groups=groups[idx]):
            m = fit(X[idx[fold_tr]], y[idx[fold_tr]])
            p_cv[idx[fold_te]] = m.predict_proba(X[idx[fold_te]])[:, 1]
        p_clip = np.full(len(rows), np.nan)
        perm = np.random.default_rng(a.seed).permutation(idx)
        for k in range(5):
            fold_te = perm[k::5]; fold_tr = np.setdiff1d(idx, fold_te)
            m = fit(X[fold_tr], y[fold_tr])
            p_clip[fold_te] = m.predict_proba(X[fold_te])[:, 1]
        m = fit(X[idx], y[idx]); models[c] = m
        p_te = np.full(len(rows), np.nan)
        tidx = np.flatnonzero(te & rows_ok)
        p_te[tidx] = m.predict_proba(X[tidx])[:, 1]
        d = {"cv_by_participant": evaluate(y, p_cv, ~np.isnan(p_cv)),
             "cv_by_clip_same_people": evaluate(y, p_clip, ~np.isnan(p_clip)),
             "test_people": evaluate(y, p_te, ~np.isnan(p_te))}
        if c not in STATE:
            d["test_people_vs_masked_only"] = evaluate(y, p_te, ~np.isnan(p_te) & (y | (kind == "masked")))
            d["test_people_vs_annotated_only"] = evaluate(y, p_te, ~np.isnan(p_te) & (kind != "masked"))
        per_cat[c] = d
        print(c, d["test_people"], flush=True)

    a.models.mkdir(parents=True, exist_ok=True)
    stem = "labeler_v1_emage" + ("_v0" if a.with_v0 else "") + ("_families" if a.families else "")
    joblib.dump({"models": models, "feature_names": names, "state": sorted(STATE), "encoders": str(a.pretrained), "upper": UPPER, "hands": HANDS}, a.models / f"{stem}.joblib")

    with open(a.out / "tables" / "per_category.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "state", "setting", "ap", "precision", "recall", "threshold", "n_pos", "n_neg"])
        for c, d in per_cat.items():
            if "skipped" in d:
                w.writerow([c, c in STATE, "skipped", d["skipped"], "", "", "", "", ""]); continue
            for setting, e in d.items():
                if e:
                    w.writerow([c, c in STATE, setting, e["ap"], e["precision"], e["recall"], e["threshold"], e["n_pos"], e["n_neg"]])
    fam = {}
    for name, members in FAMILY.items():
        members = [name] if a.families else members
        aps = [per_cat[c]["test_people"]["ap"] for c in members if c in per_cat and per_cat[c].get("test_people")]
        fam[name] = {"mean_ap_test_people": round(float(np.mean(aps)), 3) if aps else None, "categories_scored": len(aps)}
    res = {"windows_used": int(usable.sum()), "train_windows": int(tr.sum()), "test_windows": int(te.sum()),
           "features": len(names), "with_v0": a.with_v0, "C": a.C, "encoders": {p: HF.format(part=p) for p in enc},
           "categories_scored": sum("skipped" not in d for d in per_cat.values()),
           "categories_skipped": [c for c, d in per_cat.items() if "skipped" in d],
           "per_category": per_cat, "families": fam,
           "mean_ap_test_people": round(float(np.mean([d["test_people"]["ap"] for d in per_cat.values() if d.get("test_people")])), 3),
           "mean_ap_cv_participant": round(float(np.mean([d["cv_by_participant"]["ap"] for d in per_cat.values() if d.get("cv_by_participant")])), 3),
           "mean_ap_cv_clip_same_people": round(float(np.mean([d["cv_by_clip_same_people"]["ap"] for d in per_cat.values() if d.get("cv_by_clip_same_people")])), 3)}
    (a.out / "results.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    sc = sorted([(c, d["test_people"]["ap"], d["cv_by_clip_same_people"]["ap"]) for c, d in per_cat.items() if d.get("test_people") and d.get("cv_by_clip_same_people")], key=lambda t: -t[1])
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(sc) + 1.2)); yy = np.arange(len(sc))
    ax.barh(yy + 0.2, [t[2] for t in sc], 0.4, label="same people, held-out clips")
    ax.barh(yy - 0.2, [t[1] for t in sc], 0.4, label="held-out people")
    ax.set_yticks(yy); ax.set_yticklabels([t[0] for t in sc], fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("average precision (1 = perfect ranking; chance = share of positives)"); ax.set_xlim(0, 1); ax.legend(loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"pr.{ext}", dpi=200)

    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "windows": str(a.windows), "models": str(a.models),
                                                 "pretrained": str(a.pretrained), "seed": a.seed, "seconds": round(time.time() - t0, 1)}, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_category"}, indent=1))


if __name__ == "__main__":
    main()
