"""Campaign 6 metric: does one dial vector give the described listener, differently each time?
sameness S = how alike the clips of one probe are in what the eye sees, the mean over the probes and over four groups (wrist positions,
elbow positions, neck position, head and neck rotation; each series' own time mean removed) of the mean |correlation| between two clips;
1 = one motion, 0 = unrelated, as between real clips. obedience O = the mean commanded-against-realized correlation across the held-out
people over the motion and posture dials (persona_eval.py json, clip_corr). score = O * (1 - S).
    python variety_score.py <probe dir with persona0..4> <persona_eval json>    # on the GPU machine in the amuse env"""
import glob, json, sys, numpy as np, torch
src = open("/home/user/backbone/amuse_ft/pose_check.py").read().split("def stats")[0]; exec(src)
def groups(g):
    aa = torch.from_numpy(np.stack([np.load(f)["poses"].reshape(-1, 55, 3)[:, :22] for f in sorted(glob.glob(g))]).astype(np.float32)).to(dev); P = fk(aa)
    return dict(wrists=P[:, :, [20, 21]].flatten(1), elbows=P[:, :, [18, 19]].flatten(1), neck=P[:, :, [12]].flatten(1), head=aa[:, :, [12, 15]].flatten(1)), aa.shape[1]
def same(g):
    G, T_ = groups(g); out = {}
    for k, X in G.items():
        X = X.view(X.shape[0], T_, -1); X = (X - X.mean(1, keepdim=True)).flatten(1); X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-9); C = (X @ X.T).abs()
        n = len(X); out[k] = ((C.sum() - C.diag().sum()) / (n * (n - 1))).item()
    return out
if __name__ == "__main__":
    d = sys.argv[1]; S = []
    for p in sorted(glob.glob(d + "/persona[0-9]")):
        s = same(p + "/*.npz"); S.append(np.mean(list(s.values()))); print("%-10s sameness %.2f  (%s)" % (p.split("/")[-1], S[-1], ", ".join("%s %.2f" % kv for kv in s.items())))
    if glob.glob(d + "/real/*.npz"): s = same(d + "/real/*.npz"); print("%-10s sameness %.2f  (%s)" % ("real", np.mean(list(s.values())), ", ".join("%s %.2f" % kv for kv in s.items())))
    S = float(np.mean(S)); cc = json.load(open(sys.argv[2]))["clip_corr"]; O = float(np.mean([v for k, v in cc.items() if k not in ("valence", "arousal")]))
    print(json.dumps(dict(score=round(O * (1 - S), 3), sameness=round(S, 3), obedience=round(O, 3))))
