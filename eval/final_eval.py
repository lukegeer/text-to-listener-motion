# ruff: noqa: F821  (names come from text_dials.py executed below, as in persona_steps.py)
"""Final evaluation of the saved model at the demo's sampling recipe, for the poster and report. The 23 held-out people with at
least 8 held-out clips, their first 8 clips, the style code zeroed. Conditions: own (each clip's own real dials), zero (every dial
average), shuffle (each clip gets the dials of the next person's clip), text (each person's mean dials written as a description,
read by the text model), retr_own and retr_text (baseline, the training clips nearest to those dials, real motion), sync (each clip's own dials with
its own partner audio and with the next person's audio, same noise, head and body speed over time correlated with the real listener's). Per condition and seed: the person's realized mean z of the 43 motion statistics against their real mean
(correlation across people per statistic), against the commanded one, nearest-person identification, and nods, speeds and still
share beside the same real clips. Also the split-half real reference (a person's clips 1-4 against 5-8) and the text model's
read-back of the written descriptions. Runs on the GPU machine from hf/amuse-lpdm in the amuse env with the env of demo_type.sh plus:
    EVAL_SEEDS=0,1,2 EVAL_CONDS=own,zero,shuffle,text EVAL_TAG=clip [EVAL_PEOPLE=2 for a smoke run] python final_eval.py
Writes AMUSE_OUT/<tag>.json and prints a summary line per condition."""
import os, json
from pathlib import Path
TD = open(Path(__file__).resolve().parents[1] / "model" / "text_dials.py").read().replace("max_length=256", "max_length=512")  # the full 45-dial descriptions run 280 to 320 tokens
exec(compile(TD.split("enc = Enc().to(dev)")[0], "text_dials_head", "exec"))  # data, model, phrasings, the Enc class, listen_score's measures
enc = Enc().to(dev); enc.load_state_dict(torch.load(os.environ["AMUSE_TEXT"], map_location=dev)["enc"]); enc.eval()
exec(compile("def zstats" + TD.split("def zstats")[1].split("by_p = {}")[0], "text_dials_gen", "exec"))  # zstats, gen
SEEDS = [int(s) for s in os.environ.get("EVAL_SEEDS", "0,1,2").split(",")]; CONDS = os.environ.get("EVAL_CONDS", "own,zero,shuffle,text").split(",")
MUL = np.array([eval(os.environ.get("AMUSE_MUL", "{}")).get(n, 1) for n in DIAL_NAMES], np.float32)
by_p = {}
for i in te_idx: by_p.setdefault(rows[i]["participant"], []).append(i)
people = sorted(p for p in by_p if len(by_p[p]) >= 8)[:int(os.environ.get("EVAL_PEOPLE", 999))]
IDX = {p: np.array(by_p[p][:8]) for p in people}; own = {p: Z[IDX[p]] for p in people}; trait = {p: own[p].mean(0) for p in people}
nxt = {p: people[(k + 1) % len(people)] for k, p in enumerate(people)}
corr = lambda A, B: [float(np.corrcoef(A[:, k], B[:, k])[0, 1]) for k in range(NS)]
ident = lambda R_, C: float((np.linalg.norm(R_[:, None] - C[None], axis=-1).argmin(1) == np.arange(len(R_))).mean())
TR = np.array([trait[p][:NS] for p in people])
with torch.no_grad():
    real_aa = {p: to_aa(feats_of(IDX[p])) for p in people}
real_m = [measures(x) for p in people for x in real_aa[p]]
texts = {p: describe(trait[p]) for p in people}; ntok = {p: len(tok(texts[p])["input_ids"]) for p in people}
with torch.no_grad(): tdials = {p: enc([texts[p]]).cpu().numpy()[0] for p in people}
res = dict(people=people, stats=STAT_NAMES, seeds=SEEDS, truth=TR.tolist(), real=dict(nod=float(np.mean([m["nod"] for m in real_m])), clips_with_nod=int(sum(m["nod"] > 0 for m in real_m)), clips=len(real_m),
           still=float(np.mean([m["still"] for m in real_m]))),
           split_half=corr(np.array([own[p][:4, :NS].mean(0) for p in people]), np.array([own[p][4:, :NS].mean(0) for p in people])),
           text=dict(readback=[float(np.corrcoef(TR[:, k], np.array([tdials[p][k] for p in people]))[0, 1]) for k in range(NS)], tokens=ntok, example=texts[people[0]]), runs={})
print("split-half real %.3f | text read-back %.3f | description tokens %d to %d (limit 512)" % (np.nanmean(res["split_half"]), np.nanmean(res["text"]["readback"]), min(ntok.values()), max(ntok.values())), flush=True)
pitch_cos = lambda a_, b_: float(np.dot(a_ - a_.mean(), b_ - b_.mean()) / (np.linalg.norm(a_ - a_.mean()) * np.linalg.norm(b_ - b_.mean()) + 1e-9))
draws = {}
TRP = np.array(tr_idx); ZP = np.nan_to_num(Z[TRP])  # retrieval pool, the training clips and their measured dials
def retrieve(d):  # per row of dials, the nearest training clip not yet taken (8 identical text rows give the 8 nearest)
    used, out = set(), []
    for row in np.nan_to_num(d):
        j = next(j for j in np.argsort(np.linalg.norm(ZP - row, axis=1)) if j not in used); used.add(j); out.append(TRP[j])
    return np.array(out)
for cond in [c for c in CONDS if c != "sync"]:
    for seed in SEEDS:
        RZ, CM, gm = [], [], []
        for k, p in enumerate(people):
            d = dict(own=own[p], zero=np.zeros_like(own[p]), shuffle=own[nxt[p]], text=np.tile(tdials[p] * MUL, (8, 1)), retr_own=own[p], retr_text=np.tile(tdials[p] * MUL, (8, 1)))[cond]
            if cond.startswith("retr"):  # baseline, real training motion with the nearest dials instead of generated motion
                with torch.no_grad(): z = feats_of(retrieve(d)); g = to_aa(z)
            else:
                torch.manual_seed(seed * 1000 + k)
                with torch.no_grad(): z, g = gen(IDX[p], d.astype(np.float32))
            RZ.append(zstats(z).mean(0)); CM.append(d[:, :NS].mean(0)); gm += [measures(x) for x in g]
            if cond == "own" and seed in SEEDS[:2]: draws.setdefault(seed, []).extend(head_pitch(x) for x in g)
        RZ, CM = np.array(RZ), np.array(CM); m = lambda key: float(np.mean([x[key] for x in gm]))
        r = dict(per_person=RZ.tolist(), vs_truth=corr(TR, RZ), vs_commanded=corr(CM, RZ) if cond != "zero" else None, ident_truth=ident(RZ, TR), ident_commanded=ident(RZ, CM) if cond != "zero" else None,
                 nod=m("nod"), clips_with_nod=int(sum(x["nod"] > 0 for x in gm)), head_speed_ratio=m("head_speed") / float(np.mean([x["head_speed"] for x in real_m])),
                 body_speed_ratio=m("body_speed") / float(np.mean([x["body_speed"] for x in real_m])), still=m("still"))
        res["runs"]["%s_%d" % (cond, seed)] = r
        print("%s seed %d: vs truth %.3f, vs commanded %s, ident %.2f (chance %.2f), nods %.2f, clips with a nod %d of %d (real %d), head speed %.2f, body speed %.2f, still %.2f (real %.2f)" % (
            cond, seed, np.nanmean(r["vs_truth"]), "%.3f" % np.nanmean(r["vs_commanded"]) if r["vs_commanded"] else "-", r["ident_truth"], 1 / len(people), r["nod"], r["clips_with_nod"], len(gm),
            res["real"]["clips_with_nod"], r["head_speed_ratio"], r["body_speed_ratio"], r["still"], res["real"]["still"]), flush=True)
env = lambda v: np.convolve(v, np.ones(15) / 15, "valid")  # speed over time, smoothed over 0.5 s, no padded ends
heads = lambda aa: env((speed(aa, 15) + speed(aa, 12))[:, 0]); bodys = lambda aa: env(speed(aa, slice(1, 22)).mean(1))
tcorr = lambda x, y: float(np.corrcoef(x, y)[0, 1])
if "sync" in CONDS:  # does the motion follow the partner's speech in time: same dials and noise, own audio against another clip's audio
    res["sync"] = {}
    for seed in SEEDS:
        out = {k: [] for k in ("matched_head", "matched_body", "mismatched_head", "mismatched_body", "gen_gen_head", "gen_gen_body")}
        for k, p in enumerate(people):
            gs = []
            for src in (IDX[p], IDX[nxt[p]]):
                torch.manual_seed(seed * 1000 + k)
                with torch.no_grad(): gs.append(gen(src, own[p].astype(np.float32))[1])
            for x, y, w in zip(real_aa[p], *gs):
                for part, f in (("head", heads), ("body", bodys)):
                    out["matched_" + part].append(tcorr(f(x), f(y))); out["mismatched_" + part].append(tcorr(f(x), f(w))); out["gen_gen_" + part].append(tcorr(f(y), f(w)))
        res["sync"][str(seed)] = out
        print("sync seed %d: head over time vs the real listener, own audio %.3f, other audio %.3f (the two generations %.3f); body %.3f, %.3f (%.3f)" % (
            seed, *[np.nanmean(out[k]) for k in ("matched_head", "mismatched_head", "gen_gen_head", "matched_body", "mismatched_body", "gen_gen_body")]), flush=True)
if len(draws) == 2:  # how alike two draws of one clip are (head pitch over time), beside two real clips of the same person
    res["draw_similarity"] = float(np.mean([abs(pitch_cos(x, y)) for x, y in zip(draws[SEEDS[0]], draws[SEEDS[1]])]))
    res["real_same_person_similarity"] = float(np.mean([abs(pitch_cos(head_pitch(real_aa[p][i]), head_pitch(real_aa[p][i + 1]))) for p in people for i in range(0, 8, 2)]))
    print("two draws of one clip, head pitch |cos| %.3f; two real clips of one person %.3f" % (res["draw_similarity"], res["real_same_person_similarity"]), flush=True)
json.dump(res, open(OUT / (os.environ.get("EVAL_TAG", "eval") + ".json"), "w"), indent=1); print("FINAL_EVAL_DONE", flush=True)
