# ruff: noqa: F821  (names come from text_dials.py executed below)
"""Render the hand-written personas with a saved text encoder at a chosen number of sampling steps, no training. Same 16 held-out clips
and seed as text_dials.py, npz per clip under AMUSE_OUT/{real,persona<k>}/. Runs on the GPU machine from hf/amuse-lpdm in the amuse env.
    AMUSE_CKPT=<ckpt> AMUSE_OUT=<dir> AMUSE_TEXT=<text_dials.pt> AMUSE_EXTRA="<trainer flags> --steps 16" AMUSE_GUIDANCE=1 AMUSE_PERSONAS=0,4 python persona_steps.py
Without AMUSE_TEXT the personas are five hand-set dial vectors (DP). AMUSE_SWAP=1 also renders persona<k>_swap, the same noise and dials with the next clip's audio. AMUSE_RESID=1.0 gives every clip the written dials plus a real within-person residual (times that scale), so the clips of one persona differ. AMUSE_KEEP=1.0 zeroes the written dials under that size (left to the model). Two-model sampling goes through the trainer flags in AMUSE_EXTRA (--early <second ckpt> --early-t 62)."""
import os
from pathlib import Path
TD = open(Path(__file__).resolve().parents[1] / "model" / "text_dials.py").read()  # not "src", the head below rebinds that name
exec(compile(TD.split("enc = Enc().to(dev)")[0], "text_dials_head", "exec"))  # data, phrasings, the Enc class
TEXT = os.environ.get("AMUSE_TEXT")  # unset: the personas are the hand-set dial vectors DP below, no text encoder needed (a check on a model whose encoder is not trained yet)
if TEXT: enc = Enc().to(dev); enc.load_state_dict(torch.load(TEXT, map_location=dev)["enc"]); enc.eval()
DP = [dict(hands_together=2, hand_height=-1, still=1.5, head_pitch=1), dict(hands_together=-1.5, openness=1.5, hand_height=1.5, arms_speed=1.5, hands_speed=1.5, reach=1.5, hand_excursions=1.5, still=-1.5),
      dict(hand_side=-2, lean=1.5), dict(hand_side=2, lean=-1.5), dict(hand_excursions=2, touch_events=1.5, still=-1.5, hands_jitter=-1)]  # calm clasped low, open lively high, hands right leaning forward, hands left leaning back, fidgety
def dial_vec(k):
    d = np.zeros(len(DIAL_NAMES), np.float32)
    for n, v in DP[k].items():
        if n in DIAL_NAMES: d[DIAL_NAMES.index(n)] = v
    return d
exec(compile("def zstats" + TD.split("def zstats")[1].split("by_p = {}")[0], "text_dials_gen", "exec"))  # zstats, gen
tail = TD.split("# hand-written personas")[1]
PERSONAS = eval("[" + tail.split("PERSONAS = [")[1].split("]\n")[0] + "]")
idx = te_idx[::max(1, len(te_idx) // 16)][:16]; full = poses[np.sort(idx)].astype(np.float32)
def dump(d, name, arr):
    d.mkdir(parents=True, exist_ok=True)
    for k, i in enumerate(np.sort(idx)):
        r = rows[i]
        np.savez(d / f"{r['file_id']}_{int(float(r['start_s'])):04d}_{name}.npz", betas=np.zeros(300, np.float32), poses=arr[k].reshape(T, 165).astype(np.float32),
                 expressions=np.zeros((T, 100), np.float32), trans=np.tile([0, 1.28, 0], (T, 1)).astype(np.float32), model="smplx2020", gender="neutral", mocap_frame_rate=30)
dump(OUT / "real", "gt", full)
RES = float(os.environ.get("AMUSE_RESID", 0))
MUL = eval(os.environ.get("AMUSE_MUL", "{}"))  # check: scale named dials after the text model or the hand-set vector, AMUSE_MUL="dict(arms_speed=0.5)"
if RES:
    Z = CLIPZ[tr_idx].cpu().numpy(); who = np.array([rows[i]["participant"] for i in tr_idx])
    POOL = np.concatenate([Z[who == p] - Z[who == p].mean(0) for p in np.unique(who) if (who == p).sum() >= 8])
    print("residual pool %d clips, std per dial %.2f; all training clips %.2f; the 16 clips' own dials %.2f" % (len(POOL), POOL.std(0).mean(), Z.std(0).mean(), CLIPZ[np.sort(idx)].cpu().numpy().std(0).mean()), flush=True)
    if os.environ.get("AMUSE_RESID_OWN"): POOL = None  # check: the 16 clips' own dials recentered on the written ones
with torch.no_grad():
    for k in [int(x) for x in os.environ.get("AMUSE_PERSONAS", "0,4").split(",")]:
        d = enc([PERSONAS[k]]).cpu().numpy()[0] if TEXT else dial_vec(k); d = d * (np.abs(d) >= float(os.environ.get("AMUSE_KEEP", 0)))
        d = d * np.array([MUL.get(n, 1) for n in DIAL_NAMES], np.float32); print("persona %d dials %s" % (k, {n: round(float(v), 2) for n, v in zip(DIAL_NAMES, d) if abs(v) >= 0.5}), flush=True)
        d = d[None]
        if RES:  # a person is a spread of clips: each clip gets the written dials plus how one real training clip differs from its own person's mean, scaled
            own = CLIPZ[np.sort(idx)].cpu().numpy()
            d = d + RES * (own - own.mean(0) if POOL is None else POOL[np.random.default_rng(k).choice(len(POOL), len(idx), replace=False)])
        torch.manual_seed(int(os.environ.get("AMUSE_PSEED", 0))); z, g = gen(idx, d); g = to_aa(z, full); dump(OUT / f"persona{k}", "gen", g)
        if os.environ.get("AMUSE_SWAP"):
            c = conds_of(idx, 0.0); c[4] = torch.as_tensor(d, dtype=torch.float32, device=dev).expand(len(idx), -1).clone()
            for j in (0, 1, 2, 5): c[j] = c[j].roll(1, 0)
            torch.manual_seed(0); z = sample(c, len(idx), a.guidance); dump(OUT / f"persona{k}_swap", "gen", to_aa(z, full))
        print("persona %d steps %s rendered" % (k, a.steps), flush=True)
print("PERSONA_STEPS_DONE", flush=True)
