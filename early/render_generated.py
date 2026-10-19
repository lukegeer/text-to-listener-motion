# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "matplotlib"]
# ///
"""Play a generated turn as motion: the model's token stream stitched from real movement clips, beside what the
person really did.

For each turn id in --ids (file_id:turn, from generate.py's jsonl under --gen) the real panel is the recording's
skeleton (seamless_joints, 70 joints at 30 fps) over the turn's own time span with the words as they were said.
The model panel builds a timeline from the generated text: --word-s per word, --pause-s per short and 2.5x per long
pause, a body token <Cnnn> opens a movement that lasts until its <END_B> (a stack, most recent first) or the end of
the turn, a head token <Hnnn> the same on the head channel. Each movement is rendered with a real unit of that
cluster (codebook tables), the same person's when they have one, else anyone's, chosen for the closest duration,
time-stretched to fit but never played faster than real time (the turn stretches instead), pelvis-aligned to the person's still frame at the turn start; head units move only the head
joints relative to the neck. Between movements the figure holds that still frame. Five-frame blends at joins.
--span listen plays the partner span of a corpus v7 turn (generate.py --mode listen-real): the real panel is the
listener's own skeleton while the partner's previous run is said, the model panel its listening tokens over those words,
played only from units recorded while that person was not speaking.
Writes figures/<id>.mp4 (front view, both panels, captions) and figures/<id>.png (eight frames each) plus
results.json with the timelines.

    uv run analyses/render_generated.py --gen ~/Documents/research/backbone_data/gen_v6 --ids V00_...:46 ... --out ../docs/reports/2026-10-18-generated-samples/
"""
import argparse, collections, csv, json, re, subprocess, sys, time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D, FPS, partner_id, words  # noqa: E402
from render_strips import draw  # noqa: E402

HEAD_JOINTS = [12, 15, 22, 55, 56, 57, 58, 59]
PARTNER_RE = re.compile(r"<PARTNER>(.*?)<SELF>", re.S)
NECK = 12


def stretch(J, n):
    """Resample a clip (m, 70, 3) to n frames."""
    if len(J) == n:
        return J
    src = np.linspace(0, len(J) - 1, n)
    lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, len(J) - 1); w = (src - lo)[:, None, None]
    return J[lo] * (1 - w) + J[hi] * w


class Clips:
    def __init__(self, table, units_csv, joints, poses=None, listen_only=False):
        """listen_only: keep only units recorded while the person said nothing (no own word within 0.5 s), so a
        listening token is played with a listening movement and not a speaker's version of the same cluster
       ."""
        self.joints = joints; self.by = collections.defaultdict(list)
        valid = {}
        if units_csv and units_csv.exists():
            valid = {i: float(r["valid_frac"]) for i, r in enumerate(csv.DictReader(open(units_csv)))}
        own_words = {}
        for i, r in enumerate(csv.DictReader(open(table))):
            if r["unlabeled"] == "1" or valid.get(i, 1.0) < 0.95:
                continue
            f, s, e = r["file_id"], float(r["start_s"]), float(r["end_s"])
            if listen_only:
                if f not in own_words:
                    own_words[f] = [(w["start"], w["end"]) for w in words(poses / f)]
                if any(a < e + 0.5 and b > s - 0.5 for a, b in own_words[f]):
                    continue
            self.by[int(r["cluster"])].append((f, r["participant"], s, e))
        self._cache = {}

    def frames(self, f):
        if f not in self._cache:
            self._cache[f] = np.nan_to_num(np.load(self.joints / f"{f}.npy", mmap_mode="r").astype(np.float32))
        return self._cache[f]

    def pick(self, cluster, participant, dur, rng):
        pool = self.by.get(cluster, [])
        own = [u for u in pool if u[1] == participant]
        pool = own if len(own) >= 3 else pool
        if not pool:
            return None, None
        pool = sorted(pool, key=lambda u: abs((u[3] - u[2]) - dur))[:5]
        f, p, s, e = pool[rng.integers(len(pool))]
        J = self.frames(f)[int(round(s * FPS)):int(round(e * FPS))]
        return (J if len(J) >= 2 else None), dict(file_id=f, participant=p, start_s=s, end_s=e, own=(p == participant))


def timeline(text, tokens, word_s, pause_s):
    """[(kind, value, t_start, t_end)] for words, pauses, body and head movements, in seconds."""
    rx = re.compile("|".join(re.escape(t) for t in tokens) + r"|[^\s<]+")
    items = rx.findall(text); t = 0.0; out = []; open_moves = []
    for it in items:
        if it in tokens:
            if it.startswith("<LAT_"):
                continue
            if it.startswith("<PAUSE_"):
                d = pause_s * (2.5 if "LONG" in it else 1.0); out.append(("pause", it, t, t + d)); t += d
            elif it == "<END_B>":
                if open_moves:
                    out[open_moves.pop()][3] = t
            elif it[1] in "CH":
                out.append(["body" if it[1] == "C" else "head", it, t, None]); open_moves.append(len(out) - 1)
        else:
            out.append(("word", it, t, t + word_s)); t += word_s
    end = max(t, 0.5)
    fixed = []
    for o in out:
        o = list(o)
        if o[3] is None:
            o[3] = end
        o[3] = max(o[3], o[2] + 0.4)  # a movement is at least 0.4 s
        fixed.append(tuple(o))
    return fixed, max(end, max(o[3] for o in fixed))


def model_motion(tl, total_s, base, person, body, head, rng):
    chosen = []
    for kind, tokn, s, e in tl:
        if kind not in ("body", "head"):
            continue
        clips = body if kind == "body" else head
        clip, info = clips.pick(int(tokn[2:5]), person, e - s, rng)
        if clip is not None:
            e = max(e, s + len(clip) / FPS)  # a clip is never played faster than real time
        chosen.append((kind, tokn, s, e, clip, info))
    total_s = max([total_s] + [e for _, _, _, e, _, _ in chosen])
    n = int(round(total_s * FPS)); J = np.repeat(base[None], n, 0).copy(); picks = []
    for kind, tokn, s, e, clip, info in chosen:
        fs, fe = int(round(s * FPS)), min(n, int(round(e * FPS)))
        if clip is None or fe <= fs:
            picks.append(dict(token=tokn, start_s=s, end_s=e, clip=None)); continue
        C = stretch(clip, fe - fs)
        if kind == "body":
            C = C - C[:, [0]] + base[0]  # pelvis-aligned to the person's still frame
            seg = C
        else:
            seg = J[fs:fe].copy(); seg[:, HEAD_JOINTS] = C[:, HEAD_JOINTS] - C[:, [NECK]] + seg[:, [NECK]]
        # blend in and out over 5 frames
        k = min(5, len(seg) // 2)
        for i in range(k):
            w = (i + 1) / (k + 1); seg[i] = J[fs + i] * (1 - w) + seg[i] * w; seg[-1 - i] = J[fe - 1 - i] * (1 - w) + seg[-1 - i] * w
        J[fs:fe] = seg
        picks.append(dict(token=tokn, start_s=s, end_s=e, clip=info))
    return J, picks, total_s


def caption(tl, t, names):
    said = " ".join(v for k, v, s, e in tl if k == "word" and s <= t)
    now = [names.get(v, v) for k, v, s, e in tl if k in ("body", "head", "pause") and s <= t < e]
    return said, " + ".join(now)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gen", type=Path, required=True, help="generate.py output dir with v0.jsonl and tokens.json")
    ap.add_argument("--corpus", type=Path, default=D / "corpus_v6")
    ap.add_argument("--body", type=Path, default=D / "seamless_units_body" / "units_clusters_v6.csv")
    ap.add_argument("--head", type=Path, default=D / "seamless_units_head_trk1s" / "units_clusters_clf_knn_k32_features.csv")
    ap.add_argument("--joints", type=Path, default=D / "seamless_joints"); ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--mode", default="v0", help="which generate.py file under --gen to play (v0 joint, two-stage-9b separated)")
    ap.add_argument("--ids", nargs="+", required=True); ap.add_argument("--word-s", type=float, default=0.3); ap.add_argument("--pause-s", type=float, default=0.4)
    ap.add_argument("--split", default="test", help="corpus split the generated turns came from")
    ap.add_argument("--span", choices=["all", "listen"], default="all", help="listen: the partner span of a corpus v7 turn, the listener's own skeleton while the partner talks")
    ap.add_argument("--fps", type=int, default=15); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); t0 = time.time(); rng = np.random.default_rng(a.seed)
    (a.out / "figures").mkdir(parents=True, exist_ok=True)
    tokens = json.load(open(a.gen / "tokens.json"))
    names = {k: re.sub(r" movement [CH]\d+", "", v) for k, v in tokens.items()}
    gen = {r["id"]: r for r in map(json.loads, open(a.gen / f"{a.mode}.jsonl"))}
    test = {f"{e['file_id']}:{e['turn']}": e for e in map(json.loads, open(a.corpus / f"{a.split}.jsonl"))}
    lo = a.span == "listen"
    body = Clips(a.body, a.body.parent / "units.csv", a.joints, a.poses, lo); head = Clips(a.head, None, a.joints, a.poses, lo)
    tokrx = re.compile("|".join(re.escape(t) for t in tokens))
    res = {}
    for tid in a.ids:
        e = test[tid]; g = gen[tid]; f = e["file_id"]; person = e["participant"]
        JR = body.frames(f)
        text, real_text, span_s, span_e, wsrc = g["text"], e["messages"][-1]["content"], e["start_s"], e["end_s"], words(a.poses / f)
        if a.span == "listen":  # the partner's previous run: its last n_partner_words words before the own turn
            m = PARTNER_RE.search(text); text = m.group(1) if m else ""
            m = PARTNER_RE.search(real_text); real_text = m.group(1) if m else ""
            pws = [w for w in words(a.poses / partner_id(f, a.poses)) if w["start"] < e["start_s"]][-e["n_partner_words"]:]
            span_s, span_e, wsrc = pws[0]["start"], e["start_s"], pws
        rs, re_ = int(round(span_s * FPS)), int(round(span_e * FPS))
        # the real panel starts 0.5 s before the first word so the movement that leads the words is visible
        rs0 = max(0, rs - FPS // 2); real = JR[rs0:max(re_, rs0 + FPS)]
        ws = [w for w in wsrc if span_s - 0.5 <= w["start"] <= span_e + 0.05]
        base = JR[rs0].copy()
        tl, total = timeline(text, tokens, a.word_s, a.pause_s)
        JM, picks, total = model_motion(tl, total, base, person, body, head, rng)
        n = max(len(real), len(JM))
        pad = lambda J: np.concatenate([J, np.repeat(J[-1:], n - len(J), 0)]) if len(J) < n else J
        real_p, JM_p = pad(real), pad(JM)
        lo = np.minimum(real_p.reshape(-1, 3).min(0), JM_p.reshape(-1, 3).min(0)); hi = np.maximum(real_p.reshape(-1, 3).max(0), JM_p.reshape(-1, 3).max(0))
        xl, yl = (lo[0] - .1, hi[0] + .1), (-hi[1] - .1, -lo[1] + .1)
        emo = re.search(r"Right now.*", e["messages"][0]["content"]); emo = emo.group() if emo else "no face reading for this recording"
        partner = " ".join(w["word"] for w in wsrc) if a.span == "listen" else e["messages"][-2]["content"]
        fig = plt.figure(figsize=(9, 5.6)); axes = [fig.add_axes([0.02, 0.22, 0.47, 0.66]), fig.add_axes([0.51, 0.22, 0.47, 0.66])]
        fig.text(0.5, 0.955, f"Partner said: {partner[:110]}", ha="center", fontsize=8.5)
        fig.text(0.5, 0.915, emo, ha="center", fontsize=8, color="gray")
        cap = [fig.text(0.255, 0.16, "", ha="center", va="top", fontsize=8, wrap=True), fig.text(0.745, 0.16, "", ha="center", va="top", fontsize=8, wrap=True)]
        now_txt = [fig.text(0.255, 0.20, "", ha="center", fontsize=8, color="C3"), fig.text(0.745, 0.20, "", ha="center", fontsize=8, color="C3")]

        def frame(fi):
            t = fi / FPS
            for ax, J, title in ((axes[0], real_p, "what they really did" + (" while listening" if a.span == "listen" else "")), (axes[1], JM_p, ("the model listening" if a.span == "listen" else "the joint model's turn" if a.mode == "v0" else "9B words + separate motion model") + ", played from real clips")):
                ax.cla(); draw(ax, J[min(fi, len(J) - 1)], "front"); ax.set_xlim(xl); ax.set_ylim(yl); ax.set_title(title, fontsize=9)
            said_r = " ".join(w["word"] for w in ws if w["start"] - (span_s - 0.5) <= t)
            cap[0].set_text(said_r[-160:]); said_m, now = caption(tl, t, names); cap[1].set_text(said_m[-160:]); now_txt[1].set_text(now)
            axes[0].text(0.02, 0.02, f"{t:.1f} s", transform=axes[0].transAxes, fontsize=7)
        step = max(1, FPS // a.fps)
        w = FFMpegWriter(fps=a.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
        stem = tid.replace(":", "_") + ("" if a.mode == "v0" else f"_{a.mode}") + ("_listen" if a.span == "listen" else "")
        with w.saving(fig, a.out / "figures" / f"{stem}.mp4", dpi=100):
            for fi in range(0, n, step):
                frame(fi); w.grab_frame()
        plt.close(fig)
        # strip: 8 frames of each
        fig, ax2 = plt.subplots(2, 8, figsize=(16, 5.2))
        for row, (J, lab) in enumerate(((real, "real"), (JM, "model"))):
            for k, fi in enumerate(np.linspace(0, len(J) - 1, 8).astype(int)):
                draw(ax2[row, k], J[fi], "front"); ax2[row, k].set_xlim(xl); ax2[row, k].set_ylim(yl); ax2[row, k].set_title(f"{lab} {fi / FPS:.1f} s", fontsize=8)
        fig.suptitle(f"{tid}  |  {emo}\nreal: {tokrx.sub(lambda m: '[' + names[m.group()] + ']', real_text)[:150]}\nmodel: {tokrx.sub(lambda m: '[' + names[m.group()] + ']', text)[:150]}", fontsize=8)
        fig.tight_layout(); fig.savefig(a.out / "figures" / f"{stem}.png", dpi=80); plt.close(fig)
        res[tid] = dict(real_s=round(len(real) / FPS, 2), model_s=round(total, 2), real_text=real_text, model_text=text, emotion=emo, picks=picks,
                        own_clips=sum(1 for p in picks if p["clip"] and p["clip"]["own"]), clips=sum(1 for p in picks if p["clip"]))
        print(tid, f"real {len(real) / FPS:.1f} s, model {total:.1f} s, clips {res[tid]['clips']} ({res[tid]['own_clips']} own) ({time.time() - t0:.0f} s)", flush=True)
    json.dump(res, open(a.out / ("results.json" if a.mode == "v0" else f"results_{a.mode}.json"), "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / ("run.json" if a.mode == "v0" else f"run_{a.mode}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
