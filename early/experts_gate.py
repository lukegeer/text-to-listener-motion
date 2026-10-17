# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "scikit-learn", "matplotlib"]
# ///
"""Mixture of labeling experts with a per-category gate: which source labels which human
category best, on the 4,652 human-labeled moments split by person (windows.csv train/test).

Experts, each a per-category one-vs-rest logistic regression on its own features of the moment's span:
  rules     the geometry facts of motion_fragments.py (--segments moments) flattened to numbers, plus its rule labels
  features  the hand-built window features of train_labeler (features + head_rhythm) over the moment frames
  codebook  counts of the v5 body and head codebook entry names of the units overlapping the moment
  stacked   all of the above concatenated
Gate: per category the expert with the best average precision on a validation split (15% of train people), scored
on the test people; oracle gate picks on test (an upper bound). Also top-1 any-of match per expert (the highest
scoring category is one of the moment's labels), the number comparable to the codebook's majority match.
Writes results.json, tables/experts.csv (per category: test positives, AP per expert, gate choice), figures/experts.png/pdf.

    uv run analyses/experts_gate.py --out ../docs/reports/2026-10-18-experts-gate/
    uv run analyses/experts_gate.py --smoke --out <scratch>     # 300 moments
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D, FPS  # noqa: E402
from train_labeler import features, head_rhythm  # noqa: E402

CAT = ["level", "horiz", "depth", "elbow", "reach", "palm", "shape"]
ORD = {"elbow": ["sharply bent", "bent", "slightly bent", "straight"], "reach": ["near body", "mid reach", "extended"], "shape": ["index pointing", "open flat", "open relaxed", "curled", "fist"]}
ENUM = {"horiz": ["crossed inward", "body center", "torso side", "extended outward"], "depth": ["beside or behind torso", "at torso", "in front of torso"], "palm": ["inward", "outward", "up", "down", "the partner", "self"],
        "path": ["still", "straight", "back and forth", "circular"], "dirs": ["rises", "lowers", "moves outward", "moves inward", "moves forward", "pulls back"]}
RULE_LABELS = "FACE_TOUCH HEAD_HAIR_TOUCH NECK_TOUCH BODY_TOUCH HANDS_RAISE POINT_OUTWARD POINT_SELF OPEN_PALMS BEAT DEPICT HANDS_CLASPED HANDS_RUB_TAP HANDS_ON_HIPS ARMS_CROSSED HANDS_AT_REST SHRUG LEAN_FORWARD LEAN_BACK LEAN_SIDE BODY_TURN NOD HEAD_SHAKE HEAD_DOWN HEAD_UP HEAD_TURN HEAD_TILT GESTURE_UNSPECIFIED".split()


def rule_vec(F, labs):
    v = []
    for h in ("left", "right"):
        H = F["hands"][h]
        for se in ("start", "end"):
            s = H[se]; v += [s["level"], s["y"], s["x"], s["z"], ORD["elbow"].index(s["elbow"]), ORD["reach"].index(s["reach"]), ORD["shape"].index(s["shape"]), s.get("curl_index", 0), s.get("curl_others", 0)]
            for k in ("horiz", "depth", "palm"):
                v += [float(s[k] == e) for e in ENUM[k]]
        p = H["path"]; v += [float(p["kind"] == e) for e in ENUM["path"]] + [p["reversals"], p["loops"], p["length"], p["net"], H["peak_speed"], H["max_level"]]
        v += [float(d in H["dirs"]) for d in ENUM["dirs"]] + [H["dist_cm"][r] for r in ("face", "head", "neck", "chest", "hip", "lap", "other hand")]
    v += [F["hands_together_frac"], F["symmetry"], *F["wrist_dist_start_end"], F["torso"]["shrug"], F["torso"]["lean_forward_deg"], F["torso"]["lean_side_deg"], F["torso"]["turn_deg"], float(F["head"]["source"] == "tracker")]
    for ax in ("pitch", "yaw", "roll"):
        h = F["head"][ax]; v += [h["range"], h["net"], h["peaks_per_s"], h["n_peaks"]]
    v += [float(l in labs) for l in RULE_LABELS]
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--fragments", type=Path, default=D / "anchors" / "moments" / "fragments.jsonl")
    ap.add_argument("--joints", type=Path, default=D / "seamless_joints")
    ap.add_argument("--body-codebook", type=Path, default=D / "seamless_units_body" / "units_clusters_clf_lr_k64_v2_big.csv")
    ap.add_argument("--head-codebook", type=Path, default=D / "seamless_units_head_trk1s" / "units_clusters_clf_knn_k32_features.csv")
    ap.add_argument("--min-test", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(a.seed)
    for sub in ("figures", "tables"):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    M = [r for r in csv.DictReader(open(a.windows)) if r["kind"] == "annotated"]
    if a.smoke:
        M = [M[i] for i in sorted(rng.choice(len(M), 300, replace=False))]
    key = lambda r: (r["file_id"], float(r["annot_start_s"]), float(r["annot_end_s"]))  # noqa: E731
    frag = {}
    for l in open(a.fragments):
        x = json.loads(l); frag[(x["file_id"], x["start_s"], x["end_s"])] = x
    M = [r for r in M if key(r) in frag]
    cats = [set(c for c in r["categories"].split("|") if c) for r in M]
    allc = sorted({c for s in cats for c in s})
    Y = np.array([[c in s for c in allc] for s in cats], float)
    is_tr = np.array([r["split"] == "train" for r in M]); people = np.array([r["participant"] for r in M])
    print(f"{len(M)} moments, {is_tr.sum()} train, {(~is_tr).sum()} test, {len(allc)} categories", flush=True)
    # expert features
    X = {}
    X["rules"] = np.array([rule_vec(frag[key(r)]["fragments"], frag[key(r)]["rule_labels"]) for r in M], float)
    by = collections.defaultdict(list)
    for i, r in enumerate(M):
        by[r["file_id"]].append(i)
    feat = [None] * len(M)
    for n, (f, idx) in enumerate(by.items()):
        J = np.nan_to_num(np.load(a.joints / f"{f}.npy").astype(np.float32))
        for i in idx:
            s, e = int(float(M[i]["annot_start_s"]) * FPS), int(float(M[i]["annot_end_s"]) * FPS); Ju = J[s:max(e, s + 4)]
            f1, _ = features(Ju); f2, _ = head_rhythm(Ju); feat[i] = f1 + f2
        if n % 300 == 0:
            print(f"features {n}/{len(by)} ({time.time() - t0:.0f} s)", flush=True)
    X["features"] = np.nan_to_num(np.array(feat, float))
    names_b, names_h = [], []
    cb = collections.defaultdict(list)
    for tag, path, names in (("b", a.body_codebook, names_b), ("h", a.head_codebook, names_h)):
        for u in csv.DictReader(open(path)):
            cb[u["file_id"]].append((float(u["start_s"]), float(u["end_s"]), f"{tag}:{u['majority']}"))
            if f"{tag}:{u['majority']}" not in names: names.append(f"{tag}:{u['majority']}")
    ent = sorted(set(names_b) | set(names_h)); ei = {e: i for i, e in enumerate(ent)}
    C = np.zeros((len(M), len(ent)))
    for i, r in enumerate(M):
        ms, me = float(r["annot_start_s"]), float(r["annot_end_s"])
        for us, ue, nm in cb.get(r["file_id"], []):
            ov = min(ue, me) - max(us, ms)
            if ov > 0 and (ov >= 0.5 * (ue - us) or (us >= ms and ue <= me)):
                C[i, ei[nm]] += 1
    X["codebook"] = C
    X["stacked"] = np.concatenate([X["rules"], X["features"], X["codebook"]], 1)
    # splits: validation = 15% of train people
    ptr = sorted(set(people[is_tr])); rng.shuffle(ptr); val_p = set(ptr[: max(1, len(ptr) * 15 // 100)])
    is_val = is_tr & np.isin(people, list(val_p)); is_fit = is_tr & ~is_val
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.preprocessing import StandardScaler
    experts = ["rules", "features", "codebook", "stacked"]
    P = {ex: {sp: np.zeros((int(m.sum()), len(allc))) for sp, m in (("val", is_val), ("test", ~is_tr))} for ex in experts}
    Pfull = {ex: np.zeros((int((~is_tr).sum()), len(allc))) for ex in experts}  # fit on all train, score test
    for ex in experts:
        for fit_mask, outs in ((is_fit, (("val", is_val),)), (is_tr, (("full", ~is_tr),))):
            sc = StandardScaler().fit(X[ex][fit_mask]); Xf = sc.transform(X[ex][fit_mask])
            for j, c in enumerate(allc):
                y = Y[fit_mask, j]
                if y.sum() < 3 or y.sum() == len(y):
                    continue
                clf = LogisticRegression(max_iter=2000, C=0.3, class_weight="balanced").fit(Xf, y)
                for sp, m in outs:
                    pr = clf.predict_proba(sc.transform(X[ex][m]))[:, 1]
                    (P[ex]["val"] if sp == "val" else Pfull[ex])[:, j] = pr
        print(f"{ex} fitted ({time.time() - t0:.0f} s)", flush=True)
    Yv, Yt = Y[is_val], Y[~is_tr]
    rows = []; gate_pred = np.zeros_like(Pfull["rules"]); oracle = np.zeros_like(gate_pred); chosen = {}
    for j, c in enumerate(allc):
        nt = int(Yt[:, j].sum()); nv = int(Yv[:, j].sum())
        ap_t = {ex: (round(float(average_precision_score(Yt[:, j], Pfull[ex][:, j])), 4) if nt else None) for ex in experts}
        ap_v = {ex: (float(average_precision_score(Yv[:, j], P[ex]["val"][:, j])) if nv else 0.0) for ex in experts}
        best_v = max(experts, key=lambda e: ap_v[e]); chosen[c] = best_v
        gate_pred[:, j] = Pfull[best_v][:, j]
        best_t = max(experts, key=lambda e: ap_t[e] or 0); oracle[:, j] = Pfull[best_t][:, j]
        rows.append(dict(category=c, test_pos=nt, prevalence=round(nt / len(Yt), 4), **{f"ap_{ex}": ap_t[ex] for ex in experts}, gate=best_v, ap_gate=ap_t[best_v], oracle=best_t, ap_oracle=ap_t[best_t]))
    with open(a.out / "tables" / "experts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    keep = [j for j, c in enumerate(allc) if int(Yt[:, j].sum()) >= a.min_test]
    macro = {ex: round(float(np.mean([rows[j][f"ap_{ex}"] for j in keep])), 4) for ex in experts}
    macro["gate"] = round(float(np.mean([rows[j]["ap_gate"] for j in keep])), 4); macro["oracle"] = round(float(np.mean([rows[j]["ap_oracle"] for j in keep])), 4)
    macro["prevalence"] = round(float(np.mean([rows[j]["prevalence"] for j in keep])), 4)
    top1 = {}
    for ex, Pm in list(Pfull.items()) + [("gate", gate_pred), ("oracle", oracle)]:
        top1[ex] = round(float(np.mean([Yt[i, int(np.argmax(Pm[i]))] > 0 for i in range(len(Yt))])), 4)
    one = allc[int(np.argmax(Y[is_tr].sum(0)))]; top1["one_name_floor"] = round(float(np.mean([one in s for s, t in zip(cats, is_tr) if not t])), 4)
    res = dict(moments=len(M), train=int(is_tr.sum()), test=int((~is_tr).sum()), categories=len(allc), scored_categories=len(keep), macro_ap=macro, top1_any_match=top1, gate=chosen,
               gate_counts=dict(collections.Counter(chosen[allc[j]] for j in keep)), features={ex: int(X[ex].shape[1]) for ex in experts}, seconds=round(time.time() - t0, 1))
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / "run.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.style.use(Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle")
    ks = sorted(keep, key=lambda j: -rows[j]["ap_oracle"]); fig, ax = plt.subplots(figsize=(7.5, 3.2)); w = 0.2
    for k, ex in enumerate(("rules", "features", "codebook", "stacked")):
        ax.bar(np.arange(len(ks)) + (k - 1.5) * w, [rows[j][f"ap_{ex}"] for j in ks], w, label=ex)
    ax.plot(np.arange(len(ks)), [rows[j]["prevalence"] for j in ks], "k_", label="prevalence")
    ax.set_xticks(np.arange(len(ks)), [allc[j].lower().replace("_", "\n") for j in ks], fontsize=5); ax.set_ylabel("average precision, test people"); ax.legend(fontsize=6, frameon=False, ncol=5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / "figures" / f"experts.{ext}")
    print(json.dumps(dict(macro_ap=macro, top1=top1, gate_counts=res["gate_counts"]), indent=1))


if __name__ == "__main__":
    main()
