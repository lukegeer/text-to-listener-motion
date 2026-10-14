# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "scikit-learn", "matplotlib", "torch"]
# ///
"""Labeler v1 candidate 2: CTR-GCN pretrained on NTU RGB+D 120 (joint stream), fine-tuned on the
pose windows with one sigmoid output per category (or per family with --families).

Model: CTR-GCN (Chen et al., ICCV 2021) as implemented in pyskl, 10 graph-and-time blocks over the
25-joint NTU skeleton, 1.4 M parameters. Pretrained weights: pyskl's NTU120 X-Sub joint-stream
checkpoint (http://download.openmmlab.com/mmaction/pyskl/ckpt/ctrgcn/ctrgcn_pyskl_ntu120_xsub_3dkp/j.pth,
top-1 84.0 on NTU120 X-Sub), downloaded to --pretrained if absent; the 120-way head is replaced by a
new linear layer with one logit per category. --scratch trains the same network from random weights.

SMPL-X to NTU-25 joint lookup (NTU index: NTU name <- index into the 70 cached joints of
build_windows.py, which are SMPL-X joints 0-54 then nose, eyes, ears, ten fingertips):
  0 base of spine <- 0 pelvis            1 middle of spine <- 6 spine2
  2 neck <- 12 neck                      3 head <- 15 head
  4 left shoulder <- 16                  5 left elbow <- 18          6 left wrist <- 20
  7 left hand <- 28 left middle1 (the knuckle, where Kinect puts the hand centre)
  8 right shoulder <- 17                 9 right elbow <- 19        10 right wrist <- 21
 11 right hand <- 43 right middle1
 12 left hip <- 1    13 left knee <- 4    14 left ankle <- 7    15 left foot <- 10 (toes)
 16 right hip <- 2   17 right knee <- 5   18 right ankle <- 8   19 right foot <- 11
 20 spine (shoulder) <- 9 spine3
 21 tip of left hand <- 62 left middle fingertip   22 left thumb <- 60 left thumb tip
 23 tip of right hand <- 67 right middle fingertip 24 right thumb <- 65 right thumb tip
Preprocessing follows pyskl's PreNormalize3D: subtract the spine-mid joint of the first frame,
rotate so the spine (base to mid) points along z and the shoulders along x, using the first frame.
Every window is resampled by linear interpolation to 64 frames (the checkpoint was trained on 100-frame
clips of 30 fps NTU; 64 keeps a 3 s window near its native rate while fitting the time cap). NTU's
empty second-person slot is dropped: only the first 75 of the 150 input-normalisation channels are
used, which changes the pooled features by a constant the new head absorbs. Training augmentation:
random rotation about z (+-15 degrees) and 1 cm noise. Backbone learning rate is a fifth of the head's.
Loss: binary cross-entropy per output with pos_weight = negatives / positives (capped at 50); state
categories (held postures) get no loss and no score on masked windows, as in train_labeler.py.
Folds: the same 5-fold GroupKFold by participant on the train split, then the fixed test people.
Early stopping: 15 percent of each fold's training people are held out and the epoch with the best
mean AP on them is kept (patience --patience), so the scored fold never picks its own epoch.
Not run: the clip-level split of v0 (cv_by_clip_same_people), to stay inside the time cap.
Outputs under --out: tables/per_category.csv (same columns as train_labeler.py), figures/pr.png/pdf,
results.json, run.json, the final model under --models (labeler_v1_gcn[_families].pt).

    uv run analyses/train_labeler_gcn.py --out ../docs/reports/<date>-labeler-v1/gcn/
    uv run analyses/train_labeler_gcn.py --families --out ../docs/reports/<date>-labeler-v1/gcn_families/
"""
import argparse, csv, json, subprocess, sys, time, urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D  # noqa: E402
from analyses.train_labeler import FAMILY, MIN_POS, STATE  # noqa: E402

NTU_FROM_SMPLX = [0, 6, 12, 15, 16, 18, 20, 28, 17, 19, 21, 43, 1, 4, 7, 10, 2, 5, 8, 11, 9, 62, 60, 67, 65]
NTU_INWARD = [(1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6), (8, 7), (9, 21), (10, 9), (11, 10), (12, 11),
              (13, 1), (14, 13), (15, 14), (16, 15), (17, 1), (18, 17), (19, 18), (20, 19), (22, 8), (23, 8), (24, 12), (25, 12)]
CKPT_URL = "http://download.openmmlab.com/mmaction/pyskl/ckpt/ctrgcn/ctrgcn_pyskl_ntu120_xsub_3dkp/j.pth"
CLIP_LEN = 64


# ---------- preprocessing (pyskl PreNormalize3D, vectorised over frames) ----------
def _rot(axis, theta):
    if np.abs(axis).sum() < 1e-6 or abs(theta) < 1e-6:
        return np.eye(3)
    axis = axis / np.sqrt(axis @ axis)
    a = np.cos(theta / 2); b, c, d = -axis * np.sin(theta / 2)
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c + a * d), 2 * (b * d - a * c)],
                     [2 * (b * c - a * d), a * a + c * c - b * b - d * d, 2 * (c * d + a * b)],
                     [2 * (b * d + a * c), 2 * (c * d - a * b), a * a + d * d - b * b - c * c]])


def _align(v, target):
    v = v / np.linalg.norm(v); ang = np.arccos(np.clip(v @ target, -1, 1))
    return _rot(np.cross(v, target), ang)


def to_ntu(J):
    """J: (n, 70, 3) -> (CLIP_LEN, 25, 3) centred and aligned like pyskl, resampled to CLIP_LEN."""
    S = J[:, NTU_FROM_SMPLX].astype(np.float64)
    S = S - S[0, 1]
    S = S @ _align(S[0, 1] - S[0, 0], np.array([0., 0., 1.])).T
    S = S @ _align(S[0, 8] - S[0, 4], np.array([1., 0., 0.])).T
    t_old = np.linspace(0, 1, len(S)); t_new = np.linspace(0, 1, CLIP_LEN)
    return np.stack([np.interp(t_new, t_old, S[:, j, c]) for j in range(25) for c in range(3)], 1).reshape(CLIP_LEN, 25, 3).astype(np.float32)


# ---------- CTR-GCN (pyskl layout, so the released state_dict loads strictly) ----------
def build_model(num_out):
    import torch, torch.nn as nn

    def graph():
        n = 25
        def mat(links):
            A = np.zeros((n, n))
            for i, j in links:
                A[j, i] = 1
            return A
        def norm(A):
            Dl = A.sum(0); Dn = np.diag([1 / d if d > 0 else 0 for d in Dl]); return A @ Dn
        inward = [(i - 1, j - 1) for i, j in NTU_INWARD]
        return np.stack([mat([(i, i) for i in range(n)]), norm(mat(inward)), norm(mat([(j, i) for i, j in inward]))])

    class CTRGC(nn.Module):
        def __init__(s, cin, cout):
            super().__init__()
            r = 8 if cin <= 16 else cin // 8
            s.conv1, s.conv2 = nn.Conv2d(cin, r, 1), nn.Conv2d(cin, r, 1)
            s.conv3, s.conv4 = nn.Conv2d(cin, cout, 1), nn.Conv2d(r, cout, 1)
            s.tanh = nn.Tanh()
        def forward(s, x, A, alpha):
            x1, x2, x3 = s.conv1(x).mean(-2), s.conv2(x).mean(-2), s.conv3(x)
            x1 = s.conv4(s.tanh(x1.unsqueeze(-1) - x2.unsqueeze(-2))) * alpha + A[None, None]
            return torch.einsum("ncuv,nctu->nctv", x1, x3)

    class UnitCTRGCN(nn.Module):
        def __init__(s, cin, cout, A):
            super().__init__()
            s.convs = nn.ModuleList([CTRGC(cin, cout) for _ in range(A.shape[0])])
            s.down = nn.Sequential(nn.Conv2d(cin, cout, 1), nn.BatchNorm2d(cout)) if cin != cout else (lambda x: x)
            s.A = nn.Parameter(A.clone()); s.alpha = nn.Parameter(torch.zeros(1))
            s.bn = nn.BatchNorm2d(cout); s.relu = nn.ReLU(inplace=True)
        def forward(s, x):
            y = sum(c(x, s.A[i], s.alpha) for i, c in enumerate(s.convs))
            return s.relu(s.bn(y) + s.down(x))

    class UnitTCN(nn.Module):
        def __init__(s, cin, cout, k=9, stride=1, dilation=1):
            super().__init__()
            pad = (k + (k - 1) * (dilation - 1) - 1) // 2
            s.conv = nn.Conv2d(cin, cout, (k, 1), padding=(pad, 0), stride=(stride, 1), dilation=(dilation, 1))
            s.bn = nn.BatchNorm2d(cout)
        def forward(s, x):
            return s.bn(s.conv(x))

    class MSTCN(nn.Module):
        def __init__(s, cin, cout, k=5, stride=1, dilations=(1, 2)):
            super().__init__()
            nb = len(dilations) + 2; bc = cout // nb; rem = cout - bc * (nb - 1)
            s.branches = nn.ModuleList([nn.Sequential(nn.Conv2d(cin, bc, 1), nn.BatchNorm2d(bc), nn.ReLU(inplace=True),
                                                      UnitTCN(bc, bc, k, stride, d)) for d in dilations])
            s.branches.append(nn.Sequential(nn.Conv2d(cin, bc, 1), nn.BatchNorm2d(bc), nn.ReLU(inplace=True),
                                            nn.MaxPool2d((3, 1), (stride, 1), (1, 0)), nn.BatchNorm2d(bc)))
            s.branches.append(nn.Sequential(nn.Conv2d(cin, rem, 1, stride=(stride, 1)), nn.BatchNorm2d(rem)))
            s.act = nn.ReLU(inplace=True)
        def forward(s, x):
            return s.act(torch.cat([b(x) for b in s.branches], 1))

    class Block(nn.Module):
        def __init__(s, cin, cout, A, stride=1, residual=True):
            super().__init__()
            s.gcn1 = UnitCTRGCN(cin, cout, A); s.tcn1 = MSTCN(cout, cout, stride=stride); s.relu = nn.ReLU(inplace=True)
            if not residual:
                s.residual = lambda x: 0
            elif cin == cout and stride == 1:
                s.residual = lambda x: x
            else:
                s.residual = UnitTCN(cin, cout, k=1, stride=stride)
        def forward(s, x):
            return s.relu(s.tcn1(s.gcn1(x)) + s.residual(x))

    class CTRGCN(nn.Module):
        def __init__(s):
            super().__init__()
            A = torch.tensor(graph(), dtype=torch.float32)
            s.register_buffer("A", A)
            s.data_bn = nn.BatchNorm1d(2 * 3 * 25)  # NTU's two-person layout, so the checkpoint loads; only the first 75 channels are used
            blocks, c = [Block(3, 64, A.clone(), residual=False)], 64
            for i in range(2, 11):
                cout = {5: 128, 6: 128, 7: 128, 8: 256, 9: 256, 10: 256}.get(i, 64)
                blocks.append(Block(c, cout, A.clone(), stride=1 + (i in (5, 8)))); c = cout
            s.net = nn.ModuleList(blocks)
        def forward(s, x):  # x: N, T, V, C (one person)
            N, T, V, C = x.shape
            x = x.permute(0, 2, 3, 1).contiguous().view(N, V * C, T)
            bn = s.data_bn
            x = nn.functional.batch_norm(x, bn.running_mean[:V * C], bn.running_var[:V * C], bn.weight[:V * C], bn.bias[:V * C], s.training, bn.momentum, bn.eps)
            x = x.view(N, V, C, T).permute(0, 2, 3, 1).contiguous()
            for b in s.net:
                x = b(x)
            return x.mean((2, 3))  # N, 256: pyskl GCNHead pooling over time and joints

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.backbone = CTRGCN(); s.head = nn.Linear(256, num_out)
        def forward(s, x):
            return s.head(s.backbone(x))
    return Net()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows")
    ap.add_argument("--models", type=Path, default=D / "labeler")
    ap.add_argument("--pretrained", type=Path, default=D / "labeler" / "pretrained" / "ctrgcn_ntu120_xsub_3dkp_j.pth")
    ap.add_argument("--scratch", action="store_true", help="random init instead of the NTU120 weights")
    ap.add_argument("--families", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="500 windows, 3 categories, 2 epochs")
    a = ap.parse_args()
    t0 = time.time()
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    import torch
    from sklearn.metrics import average_precision_score, precision_recall_curve
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(4)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    rows = list(csv.DictReader(open(a.windows / "windows.csv")))
    if a.smoke:
        rows = rows[:500]; a.epochs = 2
    F = np.load(a.windows / "frames.npy", mmap_mode="r")
    X = np.stack([to_ntu(np.asarray(F[int(r["frame_offset"]):int(r["frame_offset"]) + int(r["n_frames"]), 156:]).astype(np.float32).reshape(-1, 70, 3)) for r in rows])
    n_long = int(sum(int(r["n_frames"]) > 300 for r in rows))
    cats = sorted({c for r in rows for c in r["categories"].split("|") if c})
    if a.smoke:
        cats = ["FACE_TOUCH", "HANDS_CLASPED", "OPEN_PALMS"]
    Y = {c: np.array([c in r["categories"].split("|") for r in rows]) for c in cats}
    if a.families:
        fam_all = dict(FAMILY, head=["NOD", "HEAD_SHAKE", "HEAD_TILT", "HEAD_TURN", "HEAD_DOWN", "HEAD_UP", "HEAD_OTHER"])
        Y = {f: np.array([bool(set(r["categories"].split("|")) & set(m)) for r in rows]) for f, m in fam_all.items()}
        cats = list(Y); STATE.add("posture")
    Ym = np.stack([Y[c] for c in cats], 1).astype(np.float32)
    is_state = np.array([c in STATE for c in cats])
    kind = np.array([r["kind"] for r in rows]); split = np.array([r["split"] for r in rows])
    groups = np.array([r["participant"] for r in rows])
    usable = np.array([float(r["valid_frac"]) for r in rows]) >= 0.5
    L = np.ones_like(Ym)  # loss / score mask: state categories ignore masked windows
    L[np.ix_(kind == "masked", is_state)] = 0
    tr, te = (split == "train") & usable, (split == "test") & usable
    min_pos = 5 if a.smoke else MIN_POS
    scored = np.array([(Ym[tr, k] * L[tr, k]).sum() >= min_pos for k in range(len(cats))])

    def batches(idx, train):
        rng = np.random.default_rng(a.seed + int(train))
        order = rng.permutation(idx) if train else idx
        for i in range(0, len(order), a.batch):
            b = order[i:i + a.batch]; x = X[b].copy()
            if train:  # rotation about z (the spine after alignment) and coordinate noise
                th = rng.uniform(-np.pi / 12, np.pi / 12, len(b)); c, s = np.cos(th), np.sin(th)
                R = np.zeros((len(b), 3, 3)); R[:, 0, 0] = c; R[:, 0, 1] = -s; R[:, 1, 0] = s; R[:, 1, 1] = c; R[:, 2, 2] = 1
                x = (np.einsum("nij,ntvj->ntvi", R, x) + rng.normal(0, 0.01, x.shape)).astype(np.float32)
            x = torch.from_numpy(x).to(dev)  # N, T, V, C
            yield b, x

    def predict(model, idx):
        model.eval(); out = np.zeros((len(idx), len(cats)), np.float32); k = 0
        with torch.no_grad():
            for b, x in batches(idx, False):
                out[k:k + len(b)] = torch.sigmoid(model(x)).cpu().numpy(); k += len(b)
        return out

    def mean_ap(P, idx):
        aps = [average_precision_score(Ym[idx, k][L[idx, k] > 0], P[L[idx, k] > 0, k]) for k in np.flatnonzero(scored)
               if 0 < Ym[idx, k][L[idx, k] > 0].sum() < (L[idx, k] > 0).sum()]
        return float(np.mean(aps)) if aps else 0.0

    def train(idx_fit, idx_val, tag):
        model = build_model(len(cats))
        if not a.scratch:
            if not a.pretrained.exists():
                a.pretrained.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve(CKPT_URL, a.pretrained)
            sd = torch.load(a.pretrained, map_location="cpu", weights_only=False)
            sd = sd.get("state_dict", sd)
            sd = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
            model.backbone.load_state_dict(sd, strict=True)
        model.to(dev)
        pos = (Ym[idx_fit] * L[idx_fit]).sum(0); neg = ((1 - Ym[idx_fit]) * L[idx_fit]).sum(0)
        pw = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1, 50), dtype=torch.float32, device=dev)
        opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": a.lr / 5}, {"params": model.head.parameters()}], lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
        best, best_state, bad, hist = -1, None, 0, []
        for ep in range(a.epochs):
            model.train(); tot = 0
            for b, x in batches(idx_fit, True):
                y = torch.from_numpy(Ym[b]).to(dev); m = torch.from_numpy(L[b]).to(dev)
                loss = (torch.nn.functional.binary_cross_entropy_with_logits(model(x), y, pos_weight=pw, reduction="none") * m).sum() / m.sum()
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
            sched.step()
            val = mean_ap(predict(model, idx_val), idx_val); hist.append({"epoch": ep, "loss": round(tot / len(idx_fit), 4), "val_mean_ap": round(val, 4)})
            print(f"{tag} epoch {ep} loss {tot / len(idx_fit):.4f} val mAP {val:.3f}", flush=True)
            if val > best:
                best, bad, best_state = val, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
        model.load_state_dict(best_state)
        return model, hist

    def inner(idx):  # hold out 15 percent of the people for early stopping
        fit, val = next(GroupShuffleSplit(1, test_size=0.15, random_state=a.seed).split(idx, groups=groups[idx]))
        return idx[fit], idx[val]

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

    # 5-fold by participant on the train split
    p_cv = np.full((len(rows), len(cats)), np.nan, np.float32)
    idx = np.flatnonzero(tr); folds = []
    for f, (fold_tr, fold_te) in enumerate(GroupKFold(5).split(idx, groups=groups[idx])):
        fit, val = inner(idx[fold_tr])
        m, hist = train(fit, val, f"fold{f}")
        p_cv[idx[fold_te]] = predict(m, idx[fold_te]); folds.append({"fold": f, "epochs": hist})
    # final model on all train people, scored on the test people
    fit, val = inner(idx)
    model, hist = train(fit, val, "final")
    tidx = np.flatnonzero(te)
    p_te = np.full((len(rows), len(cats)), np.nan, np.float32); p_te[tidx] = predict(model, tidx)

    per_cat = {}
    for k, c in enumerate(cats):
        y = Y[c]; ok = L[:, k] > 0
        if not scored[k]:
            per_cat[c] = {"skipped": f"only {int((y & tr & ok).sum())} train positives"}; continue
        cvm = ~np.isnan(p_cv[:, k]) & ok; tem = ~np.isnan(p_te[:, k]) & ok
        d = {"cv_by_participant": evaluate(y, p_cv[:, k], cvm), "test_people": evaluate(y, p_te[:, k], tem)}
        if c not in STATE:
            d["test_people_vs_masked_only"] = evaluate(y, p_te[:, k], tem & (y | (kind == "masked")))
            d["test_people_vs_annotated_only"] = evaluate(y, p_te[:, k], tem & (kind != "masked"))
        per_cat[c] = d
        print(c, d["test_people"], flush=True)

    a.models.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "categories": cats, "state": sorted(STATE), "clip_len": CLIP_LEN,
                "ntu_from_smplx": NTU_FROM_SMPLX, "pretrained": None if a.scratch else str(a.pretrained)},
               a.models / ("labeler_v1_gcn_families.pt" if a.families else "labeler_v1_gcn.pt"))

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
           "windows_longer_than_10s_resampled": n_long, "clip_len": CLIP_LEN, "device": str(dev),
           "pretrained": None if a.scratch else CKPT_URL, "parameters": sum(p.numel() for p in model.parameters()),
           "categories_scored": int(scored.sum()), "categories_skipped": [c for c, d in per_cat.items() if "skipped" in d],
           "per_category": per_cat, "families": fam, "folds": folds, "final_epochs": hist,
           "mean_ap_test_people": round(float(np.mean([d["test_people"]["ap"] for d in per_cat.values() if d.get("test_people")])), 3),
           "mean_ap_cv_participant": round(float(np.mean([d["cv_by_participant"]["ap"] for d in per_cat.values() if d.get("cv_by_participant")])), 3)}
    (a.out / "results.json").write_text(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    sc = sorted([(c, d["test_people"]["ap"], d["cv_by_participant"]["ap"]) for c, d in per_cat.items() if d.get("test_people") and d.get("cv_by_participant")], key=lambda t: -t[1])
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(sc) + 1.2)); yy = np.arange(len(sc))
    ax.barh(yy + 0.2, [t[2] for t in sc], 0.4, label="CV by person, training people")
    ax.barh(yy - 0.2, [t[1] for t in sc], 0.4, label="held-out people")
    ax.set_yticks(yy); ax.set_yticklabels([t[0] for t in sc], fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("average precision (1 = perfect ranking; chance = share of positives)"); ax.set_xlim(0, 1); ax.legend(loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"pr.{ext}", dpi=200)

    git = lambda *x: subprocess.run(["git", *x], capture_output=True, text=True).stdout.strip()
    (a.out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"), "windows": str(a.windows), "models": str(a.models),
                                                 "pretrained": str(a.pretrained), "device": str(dev), "seed": a.seed, "seconds": round(time.time() - t0, 1)}, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_category", "folds", "final_epochs")}, indent=1))


if __name__ == "__main__":
    main()
