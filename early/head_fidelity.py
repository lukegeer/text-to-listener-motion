# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""How much of the head trace the dense head tokens keep, on the held-out recordings (2026-11-05).

For every test-split recording with a working tracker: the movement pieces as head_tokens.py cuts them (0.5 s, relative
to their first frame, trailing-mean rest removed), each assigned to its nearest movement center, and the mean absolute
degrees per frame of the piece itself, of the piece minus its center (what the token loses), and of the piece minus the
single count-weighted mean piece (one shape for everything); the rest layer against its nearest rest state and against
the training median pose. Writes fidelity.json under --out.

    uv run analyses/head_fidelity.py --out <report dir>/tables
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D, participant  # noqa: E402
from head_tokens import load, pieces  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--tokens", type=Path, default=D / "seamless_head_tokens")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    C = json.load(open(a.tokens / "centers.json"))
    Mc = np.array(C["movement"]["centers"]); cnt = np.array(C["movement"]["counts"], float); mp = (Mc * cnt[:, None]).sum(0) / cnt.sum()
    Rc = np.array(C["rest"]["centers"]); med = np.array(C["rest"]["median_train"])
    split = {r["participant"]: r["split"] for r in csv.DictReader(open(a.windows))}
    fids = sorted(p.stem for p in (a.movement / "alignment_head_rotation").glob("*.npy") if split.get(participant(p.stem)) == a.split)
    per, tot = [], dict(trace=0.0, token=0.0, one_shape=0.0, rest_token=0.0, rest_from_median=0.0, n=0)
    for f in fids:
        mov, rest, v = load(a.movement, f)
        if mov is None:
            continue
        X, Rs, ok = pieces(mov, rest, v); X, Rs = X[ok], Rs[ok]
        if not len(X):
            continue
        j = ((X[:, None, :] - Mc[None]) ** 2).sum(-1).argmin(1); jr = ((Rs[:, None, :] - Rc[None]) ** 2).sum(-1).argmin(1)
        r = {k: float(v) for k, v in dict(trace=np.abs(X).mean(), token=np.abs(X - Mc[j]).mean(), one_shape=np.abs(X - mp).mean(), rest_token=np.abs(Rs - Rc[jr]).mean(), rest_from_median=np.abs(Rs - med).mean()).items()}
        per.append(r)
        for k, val in r.items():
            tot[k] += val * len(X)
        tot["n"] += len(X)
    res = dict(split=a.split, n_recordings=len(per), n_pieces=tot["n"], unit="mean absolute degrees per frame",
               **{k: round(tot[k] / tot["n"], 3) for k in per[0]},
               **{f"{k}_sd_over_recordings": round(float(np.std([r[k] for r in per])), 3) for k in per[0]})
    json.dump(res, open(a.out / "fidelity.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
