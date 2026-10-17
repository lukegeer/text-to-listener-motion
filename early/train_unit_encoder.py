# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch>=2.4", "matplotlib"]
# ///
"""Learned movement description for the codebook (plan 2026-10-16-codebook step 2).

Two stages.
--prep (this Mac, where the joints cache is): for every unit in units.csv cut its frames from
~/Documents/research/backbone_data/seamless_joints/<file_id>.npy, center each frame on the pelvis
(joint 0), divide by the recording's shoulder width, resample to --frames frames (linear in time),
and write units_frames.npy (n, frames, 210) float16 plus units_anchors.json (unit index -> the
categories of the human moments it is anchored to, cluster_codebook.anchor's half-overlap rule).
--train (GPU machine): a small transformer encoder over the frames (positions and frame-to-frame
velocities, d 128, 4 layers, 4 heads, mean pooled to a 64-d embedding) trained with two losses,
  masked frame prediction on every unit (--mask share of frames replaced by a mask token, MSE on
  those frames; the self-supervised signal from all 147 h), and
  supervised contrastive loss on the anchored train units in the batch (two units are a positive
  pair when they share a category; temperature --tau; the signal that pulls apart what people named).
Each batch is --batch random units plus --batch-anchored anchored train units. After every epoch
the test anchored units are scored by k-nearest-neighbor majority (k 10 over anchored train units)
in the embedding, against the same scorer on the 94 hand-built features (units_features.npy), and
the best epoch's encoder is kept. Writes <units-dir>/units_embed.npy (n, 64) float32 aligned to
units.csv, encoder.pt, log.jsonl and results.json under --out.

--part head (two codebook streams): --prep writes head-relative frames only, per
frame the head rotation vs the shoulder frame (pitch, yaw, roll, radians, lib.seamless.head_pose)
plus nose, both ears and neck expressed in the shoulder frame (relative to the shoulder midpoint,
divided by the shoulder width), 15 numbers; the kNN anchors are restricted to the head categories
(HEAD_CATS). --part body: the whole-body frames with the head joints (15, 22, 23, 24, 55 to 59)
zeroed, neck 12 kept; anchors restricted to every other category. Units come from and the embedding
goes to seamless_units_head/ or seamless_units_body/. The encoder's input width follows the data.

    uv run analyses/train_unit_encoder.py --prep --out <dir>                 # Mac, ~2 min
    uv run analyses/train_unit_encoder.py --train --out ~/backbone/runs/codebook/enc   # GPU machine
    uv run analyses/train_unit_encoder.py --prep --train --smoke --out <scratch>   # 2,000 units, 2 epochs
"""
import argparse, collections, csv, json, math, random, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS, head_pose  # noqa: E402

SHOULDER = (16, 17)
PELVIS = 0
HEAD_JOINTS = [15, 22, 23, 24, 55, 56, 57, 58, 59]  # head, jaw, eyes, nose, eyes, ears (neck 12 stays)
HEAD_POINTS = [55, 58, 59, 12]  # nose, right ear, left ear, neck
HEAD_CATS = {"NOD", "HEAD_SHAKE", "HEAD_TILT", "HEAD_TURN", "HEAD_DOWN", "HEAD_UP", "FACE_PARTNER", "HEAD_OTHER"}
UNITS_DIR = {"whole": "seamless_units", "head": "seamless_units_head", "body": "seamless_units_body"}


def head_input(J, sw):
    """(n, 15) per-frame head description: pitch, yaw, roll (radians) vs the shoulders, then nose, ears and neck
    in the shoulder frame, relative to the shoulder midpoint, in shoulder widths."""
    eul, Rs, mid = head_pose(J)
    p = np.einsum("nji,npj->npi", Rs, J[:, HEAD_POINTS] - mid[:, None]) / sw  # Rs^T (p - mid)
    return np.concatenate([eul, p.reshape(len(J), -1)], 1)


def prep(a, rows):
    from cluster_codebook import anchor
    width = 15 if a.part == "head" else 210
    frames = np.zeros((len(rows), a.frames, width), dtype=np.float16)
    by_file = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_file[r["file_id"]].append(i)
    t = np.linspace(0, 1, a.frames)
    for n, (fid, idx) in enumerate(by_file.items()):
        J = np.load(a.joints / f"{fid}.npy").astype(np.float32)
        sw = float(np.median(np.linalg.norm(J[:, SHOULDER[0]] - J[:, SHOULDER[1]], axis=1))) or 1.0
        for i in idx:
            s, e = int(round(float(rows[i]["start_s"]) * FPS)), int(round(float(rows[i]["end_s"]) * FPS))
            u = J[s:max(e, s + 2)]
            if a.part == "head":
                u = head_input(u, sw)
            else:
                u = (u - u[:, [PELVIS]]) / sw
                if a.part == "body":
                    u[:, HEAD_JOINTS] = 0.0
                u = u.reshape(len(u), -1)
            src = np.linspace(0, 1, len(u))
            res = np.stack([np.interp(t, src, u[:, c]) for c in range(width)], axis=1)  # (frames, width)
            frames[i] = np.nan_to_num(res).astype(np.float16)
        if n % 200 == 0:
            print(f"prep {n}/{len(by_file)} recordings", flush=True)
    moments = [{"file_id": r["file_id"], "split": r["split"], "s": float(r["annot_start_s"]), "e": float(r["annot_end_s"]),
                "cats": {c for c in r["categories"].split("|") if c}}
               for r in csv.DictReader(open(a.windows)) if r["kind"] == "annotated"]
    cats, _, _ = anchor(rows, moments)
    np.save(a.units_dir / "units_frames.npy", frames)
    json.dump({str(i): sorted(c) for i, c in enumerate(cats) if c}, open(a.units_dir / "units_anchors.json", "w"))
    return frames, cats


def knn_match(Etr, cats_tr, Ete, cats_te, k=10, per_category=False):
    """Share of test anchored units whose k nearest anchored train units vote one of its categories.
    per_category: also return {category: (n_test, share of its test units with the category among the top 3 votes)}."""
    import torch
    A = torch.tensor(Etr); B = torch.tensor(Ete)
    A = A / A.norm(dim=1, keepdim=True).clamp_min(1e-6); B = B / B.norm(dim=1, keepdim=True).clamp_min(1e-6)
    nn = (B @ A.T).topk(k, dim=1).indices.numpy()
    hit, tot_c, hit_c = 0, collections.Counter(), collections.Counter()
    for i, row in enumerate(nn):
        votes = collections.Counter(c for j in row for c in cats_tr[j])
        hit += bool(votes) and votes.most_common(1)[0][0] in cats_te[i]
        top3 = {c for c, _ in votes.most_common(3)}
        for c in cats_te[i]:
            tot_c[c] += 1; hit_c[c] += c in top3
    m = hit / max(1, len(cats_te))
    return (m, {c: (tot_c[c], hit_c[c] / tot_c[c]) for c in tot_c}) if per_category else m


def train(a, frames, cats, is_tr, X94):
    import torch, torch.nn as nn, torch.nn.functional as F
    dev = a.device
    torch.manual_seed(a.seed); random.seed(a.seed)
    n, T, Dm = frames.shape
    anch = [i for i in range(n) if cats[i]]
    anch_tr = [i for i in anch if is_tr[i]]; anch_te = [i for i in anch if not is_tr[i]]
    tr_idx = np.flatnonzero(is_tr)
    cat_list = sorted({c for i in anch for c in cats[i]}); cid = {c: k for k, c in enumerate(cat_list)}
    Y = np.zeros((n, len(cat_list)), dtype=np.float32)
    for i in anch:
        for c in cats[i]:
            Y[i, cid[c]] = 1
    Y = torch.tensor(Y, device=dev)
    Xf = torch.tensor(frames, device=dev)  # float16 on device, (n, T, 210), ~1.3 GB

    class Enc(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Linear(2 * Dm, a.d); s.pos = nn.Parameter(torch.zeros(1, T, a.d)); s.mask_tok = nn.Parameter(torch.zeros(1, 1, a.d))
            layer = nn.TransformerEncoderLayer(a.d, 4, 4 * a.d, dropout=0.1, batch_first=True, norm_first=True)
            s.enc = nn.TransformerEncoder(layer, a.layers); s.norm = nn.LayerNorm(a.d)
            s.proj = nn.Sequential(nn.Linear(a.d, a.d), nn.GELU(), nn.Linear(a.d, a.embed)); s.recon = nn.Linear(a.d, Dm)
        def tokens(s, x):
            v = torch.cat([x[:, :1] * 0, x[:, 1:] - x[:, :-1]], 1) * FPS / 10  # velocity, scaled near unit
            return s.inp(torch.cat([x, v], -1))
        def forward(s, x, mask=None):
            h = s.tokens(x)
            if mask is not None:
                h = torch.where(mask[..., None], s.mask_tok.expand_as(h), h)
            h = s.norm(s.enc(h + s.pos))
            return s.proj(h.mean(1)), s.recon(h)

    model = Enc().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps_per_epoch = max(1, len(tr_idx) // a.batch); total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.1)
    log = open(a.out / "log.jsonl", "w")

    @torch.no_grad()
    def embed_all():
        model.eval(); out = []
        for s in range(0, n, 1024):
            out.append(model(Xf[s:s + 1024].float())[0].cpu())
        model.train(); return torch.cat(out).numpy()

    def supcon(z, y):
        """y: (b, C) multi-hot; positives share a category."""
        z = F.normalize(z, dim=1); sim = z @ z.T / a.tau
        pos = (y @ y.T > 0).float(); eye = torch.eye(len(z), device=dev); pos = pos * (1 - eye)
        logits = sim - 1e9 * eye
        logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        has = pos.sum(1) > 0
        return -((logp * pos).sum(1)[has] / pos.sum(1)[has]).mean() if has.any() else z.sum() * 0

    base94 = knn_match(X94[anch_tr], [cats[i] for i in anch_tr], X94[anch_te], [cats[i] for i in anch_te])
    print(f"{n} units, {len(anch_tr)} anchored train, {len(anch_te)} anchored test, {len(cat_list)} categories; knn match on {X94.shape[1]} features {base94:.3f}", flush=True)
    best, best_state, step = -1.0, None, 0
    t0 = time.time()
    for ep in range(a.epochs):
        perm = np.random.default_rng(a.seed + ep).permutation(tr_idx)
        for s in range(0, len(perm) - a.batch + 1, a.batch):
            idx = np.concatenate([perm[s:s + a.batch], np.random.default_rng(step).choice(anch_tr, a.batch_anchored)])
            x = Xf[idx].float()
            mask = torch.rand(len(idx), T, device=dev) < a.mask
            z, rec = model(x, mask)
            l_rec = ((rec - x) ** 2)[mask].mean()
            l_con = supcon(z[a.batch:], Y[idx[a.batch:]])
            loss = l_rec + a.lam * l_con
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            if step % 50 == 0:
                log.write(json.dumps(dict(step=step, epoch=ep, loss=round(float(loss), 4), rec=round(float(l_rec), 4), con=round(float(l_con), 4), s=round(time.time() - t0, 1))) + "\n"); log.flush()
        E = embed_all()
        m = knn_match(E[anch_tr], [cats[i] for i in anch_tr], E[anch_te], [cats[i] for i in anch_te])
        log.write(json.dumps(dict(epoch=ep, knn_match_test=round(m, 4), s=round(time.time() - t0, 1))) + "\n"); log.flush()
        print(f"epoch {ep} knn match test {m:.3f} ({time.time() - t0:.0f} s)", flush=True)
        if m > best:
            best, best_state, best_E, best_ep = m, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, E, ep
    torch.save(dict(state=best_state, args={k: str(v) for k, v in vars(a).items()}, categories=cat_list), a.out / "encoder.pt")
    np.save(a.units_dir / a.embed_name, best_E.astype(np.float32))
    ctr, cte = [cats[i] for i in anch_tr], [cats[i] for i in anch_te]
    _, pc_e = knn_match(best_E[anch_tr], ctr, best_E[anch_te], cte, per_category=True)
    _, pc_f = knn_match(X94[anch_tr], ctr, X94[anch_te], cte, per_category=True)
    (a.out / "tables").mkdir(exist_ok=True)
    with open(a.out / "tables" / "per_category.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["category", "n_test", "top3_recall_embed", "top3_recall_94_features"])
        for c, (nt, r) in sorted(pc_e.items(), key=lambda kv: -kv[1][0]):
            w.writerow([c, nt, round(r, 3), round(pc_f[c][1], 3)])
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    cs = [c for c, (nt, _) in sorted(pc_e.items(), key=lambda kv: -kv[1][0]) if nt >= 20]
    fig, ax = plt.subplots(figsize=(7, 3)); x = np.arange(len(cs))
    ax.bar(x - 0.2, [pc_f[c][1] for c in cs], 0.4, label=f"{X94.shape[1]} hand-built features"); ax.bar(x + 0.2, [pc_e[c][1] for c in cs], 0.4, label="learned description")
    ax.set_xticks(x, [f"{c.lower().replace('_', ' ')}\n{pc_e[c][0]}" for c in cs], rotation=90, fontsize=6); ax.set_ylabel("share of held-out units with the\ncategory among the top 3 neighbor votes"); ax.legend(frameon=False)
    (a.out / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"per_category.{ext}", bbox_inches="tight")
    return dict(units=n, anchored_train=len(anch_tr), anchored_test=len(anch_te), categories=len(cat_list), hand_features=int(X94.shape[1]), knn_match_94_features=round(base94, 4),
                knn_match_embed_best=round(best, 4), best_epoch=best_ep, epochs=a.epochs, steps=step, seconds=round(time.time() - t0, 1),
                params=sum(p.numel() for p in model.parameters()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=list(UNITS_DIR), default="whole", help="whole body (default), head-relative input and head anchors, or body with the head joints zeroed")
    ap.add_argument("--units-dir", type=Path, default=None, help="default ~/Documents/research/backbone_data/<seamless_units | seamless_units_head | seamless_units_body>")
    ap.add_argument("--joints", type=Path, default=D / "seamless_joints")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--prep", action="store_true"); ap.add_argument("--train", action="store_true")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=4); ap.add_argument("--embed", type=int, default=64)
    ap.add_argument("--mask", type=float, default=0.3); ap.add_argument("--tau", type=float, default=0.1); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=192); ap.add_argument("--batch-anchored", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embed-name", default="units_embed.npy", help="file name of the embedding written into --units-dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="2,000 units, 2 epochs")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    import torch
    a.device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    a.units_dir = a.units_dir or D / UNITS_DIR[a.part]
    a.out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    rows = list(csv.DictReader(open(a.units_dir / "units.csv")))
    if a.smoke:
        a.epochs, a.batch, a.batch_anchored = 2, 64, 32
        keep = sorted(random.Random(0).sample(range(len(rows)), 2000))
        X94 = np.load(a.units_dir / "units_features.npy")[keep]
        a.units_dir = a.out / "units"; a.units_dir.mkdir(exist_ok=True)
        rows = [rows[i] for i in keep]
        with open(a.units_dir / "units.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
        np.save(a.units_dir / "units_features.npy", X94)
    res = dict(argv=sys.argv, part=a.part)
    if a.prep:
        frames, cats = prep(a, rows)
        res["prep"] = dict(units=len(rows), frames=a.frames, anchored=sum(bool(c) for c in cats), seconds=round(time.time() - t0, 1))
    if a.train:
        frames = np.load(a.units_dir / "units_frames.npy")
        anchors = json.load(open(a.units_dir / "units_anchors.json"))
        cats = [set(anchors.get(str(i), [])) for i in range(len(rows))]
        if a.part != "whole":  # head stream: head categories only; body stream: everything else
            cats = [c & HEAD_CATS if a.part == "head" else c - HEAD_CATS for c in cats]
        is_tr = np.array([r["split"] == "train" for r in rows])
        X94 = np.nan_to_num(np.load(a.units_dir / "units_features.npy").astype(np.float32))
        X94 = (X94 - np.median(X94[is_tr], 0)) / (np.percentile(X94[is_tr], 75, 0) - np.percentile(X94[is_tr], 25, 0) + 1e-6)
        res["train"] = train(a, frames, cats, is_tr, np.clip(X94, -5, 5))
    res["commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "argv"}, indent=1))


if __name__ == "__main__":
    main()
