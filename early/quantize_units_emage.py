# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "scipy", "torch"]
# ///
"""Opaque-code baseline for the codebook (task t-20261017-cbk6): quantize every movement unit with
EMAGE's released VQ-VAE codebooks instead of our clustered, named entries.

EMAGE (Liu et al., CVPR 2024) ships an upper-body and a hands VQ-VAE trained on BEAT2, each with a
256-entry codebook over 256-channel per-frame encodings (weights under --pretrained, downloaded by
train_labeler_emage.py). Per recording the SMPL-H angles are turned into EMAGE's 6-D rotation input
(train_labeler_emage.rot6d), run through each encoder, and per unit (units.csv of --units-dir) the
mean encoding over the unit's frames is snapped to its nearest codebook entry. That gives one upper
code and one hands code per unit, written as two tables in the same columns as cluster_codebook's
units_clusters_*.csv so build_corpus.py --codebook can read either:
<units-dir>/units_clusters_emage_upper.csv and units_clusters_emage_hands.csv (cluster = code id,
majority = "emage upper <id>" so the trainer's token name carries no human meaning). Also under
--out: results.json (codes used, usage entropy, the per-code majority human label and purity by the
same anchoring as cluster_codebook, majority match on test units) and tables/codes_<part>.csv.

    uv run analyses/quantize_units_emage.py --out ../docs/reports/2026-10-18-codebook-emage/
    uv run analyses/quantize_units_emage.py --smoke --out <scratch>     # 20 recordings
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.seamless import D, FPS  # noqa: E402
from cluster_codebook import anchor  # noqa: E402
from train_labeler_emage import HANDS, UPPER, build_encoder, rot6d  # noqa: E402


def angles(pose_dir):
    """SMPL-H axis-angle per frame (n, 156), as build_windows.angles."""
    p = {n: np.load(pose_dir / f"{n}.npy") for n in ["global_orient", "body_pose", "left_hand_pose", "right_hand_pose"]}
    n = len(p["body_pose"])
    return np.concatenate([p["global_orient"].reshape(n, -1), p["body_pose"].reshape(n, -1), p["left_hand_pose"].reshape(n, -1), p["right_hand_pose"].reshape(n, -1)], axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--units-dir", type=Path, default=D / "seamless_units")
    ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--pretrained", type=Path, default=D / "labeler" / "pretrained" / "emage_vq")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    (a.out / "tables").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    enc, book = {}, {}
    for part, dim in (("upper", 78), ("hands", 180)):
        sd = torch.load(a.pretrained / part / "pytorch_model.bin", map_location="cpu")
        e = build_encoder(dim); e.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}, strict=True)
        enc[part] = e.eval().to(dev); book[part] = sd["quantizer.embedding.weight"].float().to(dev)  # (256, 256)

    rows = list(csv.DictReader(open(a.units_dir / "units.csv")))
    by = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by[r["file_id"]].append(i)
    files = sorted(by)
    if a.smoke:
        files = files[:20]; rows = [rows[i] for f in files for i in by[f]]; by = collections.defaultdict(list)
        for i, r in enumerate(rows):
            by[r["file_id"]].append(i)
    codes = {p: np.full(len(rows), -1, int) for p in enc}
    with torch.no_grad():
        for n, f in enumerate(files):
            A = angles(a.poses / f).astype(np.float32)
            r6 = torch.from_numpy(rot6d(np.nan_to_num(A))).to(dev)
            for part, idx in (("upper", UPPER), ("hands", HANDS)):
                z = enc[part](r6[:, idx].reshape(1, len(r6), -1))[0]  # (frames, 256)
                for i in by[f]:
                    s, e = int(round(float(rows[i]["start_s"]) * FPS)), int(round(float(rows[i]["end_s"]) * FPS))
                    m = z[s:max(e, s + 1)].mean(0)
                    codes[part][i] = int(torch.cdist(m[None], book[part]).argmin())
            if n % 100 == 0:
                print(f"{n}/{len(files)} ({time.time() - t0:.0f} s)", flush=True)

    moments = [{"file_id": r["file_id"], "split": r["split"], "s": float(r["annot_start_s"]), "e": float(r["annot_end_s"]),
                "cats": {c for c in r["categories"].split("|") if c}} for r in csv.DictReader(open(a.windows)) if r["kind"] == "annotated"]
    cats, _, _ = anchor(rows, moments)
    is_tr = np.array([r["split"] == "train" for r in rows])
    res = dict(units=len(rows), recordings=len(files), parts={})
    for part in enc:
        c = codes[part]
        votes = collections.defaultdict(collections.Counter)
        for i in np.flatnonzero(is_tr):
            for cat in cats[i]:
                votes[c[i]][cat] += 1
        top = {k: v.most_common(1)[0][0] for k, v in votes.items()}
        purity = {k: votes[k][top[k]] / sum(votes[k].values()) for k in votes}
        te = [i for i in np.flatnonzero(~is_tr) if cats[i]]
        match = np.mean([top.get(c[i]) in cats[i] for i in te]) if te else float("nan")
        use = np.bincount(c[is_tr], minlength=256) / is_tr.sum(); p = use[use > 0]
        res["parts"][part] = dict(codes_used_train=int((use > 0).sum()), usage_entropy_bits=round(float(-(p * np.log2(p)).sum()), 3),
                                  codes_named=len(top), weighted_purity=round(float(sum(purity[k] * sum(votes[k].values()) for k in purity) / max(1, sum(sum(v.values()) for v in votes.values()))), 4),
                                  majority_match_test=round(float(match), 4), anchored_test=len(te))
        with open(a.units_dir / f"units_clusters_emage_{part}.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["unit", "file_id", "participant", "split", "start_s", "end_s", "cluster", "unlabeled", "majority"])
            for i, r in enumerate(rows):
                w.writerow([i, r["file_id"], r["participant"], r["split"], r["start_s"], r["end_s"], int(c[i]), 0, f"emage {part} {int(c[i])}"])
        with open(a.out / "tables" / f"codes_{part}.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["code", "n_train", "n_test", "majority", "purity", "top3"])
            ntr, nte = collections.Counter(c[is_tr].tolist()), collections.Counter(c[~is_tr].tolist())
            for k in sorted(ntr, key=lambda k: -ntr[k]):
                w.writerow([k, ntr[k], nte[k], top.get(k, ""), round(purity[k], 3) if k in purity else "", "|".join(f"{x}:{n}" for x, n in votes[k].most_common(3)) if k in votes else ""])
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()),
              open(a.out / "run.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
