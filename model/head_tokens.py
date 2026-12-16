# ruff: noqa: F821  (names come from the trainer head executed below, as in text_dials.py)
"""Head first, as tokens. Stage 1: a small VQ model turns a clip's head motion (neck and head rotations, the clip's own mean pose
removed) into 60 tokens, one per sixth of a second, from a vocabulary of 512 short pieces of real head motion. Stage 2: a masked
transformer fills in the 60 tokens from the speaker's per-frame audio and the dial vector, a few tokens per step, sampled, so the
output is always a sequence of real pieces and never an average of several. Then the check: generated head pitch beside real on the
standard 16 held-out clips (plot) and burst counts, timing and variety on 256 held-out clips. Saves head_tokens.pt.
Runs on the GPU machine from hf/amuse-lpdm in the amuse env.
    AMUSE_CKPT=<any three-stream ckpt, for the data head> AMUSE_OUT=<dir> AMUSE_EXTRA="<trainer flags, with --dial-source clip>" python head_tokens.py"""
import os, sys, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
OUT = Path(os.environ["AMUSE_OUT"]); OUT.mkdir(parents=True, exist_ok=True)
src = open(Path(__file__).resolve().parents[1] / "model" / "listen_score.py").read().split("idx_all = ")[0]
exec(compile(src, "listen_score_head", "exec"))
assert a.dial_source == "clip" and a.parts == "all"
torch.set_grad_enabled(True); torch.manual_seed(0); np.random.seed(0)
# the trainer executes the models section for --head-plan; it needs T, ND, dev and torch from the trainer head
# ---- models ----
import math
HC = [6 * j + k for j in (12, 15) for k in range(6)]; K, HOP = 512, 5; NT = T // HOP  # neck and head columns, vocabulary, frames per token, tokens per clip
PC = dict(head=HC, torso=[6 * j + k for j in (3, 6, 9, 13, 14, 16, 17, 18, 19, 20, 21) for k in range(6)], legs=[6 * j + k for j in (0, 1, 2, 4, 5, 7, 8, 10, 11) for k in range(6)])  # token columns per part; fingers, jaw, eyes and the root position stay with the diffuser
class VQ(nn.Module):
    def __init__(s, nf=12, d=256, c=64, g=1):  # g: codes per token slot, the latent cut in g equal pieces, each with its own vocabulary of K; ids are (B, NT * g), slot by slot
        super().__init__(); s.g = g; c -= c % g; g = nn.GELU
        s.enc = nn.Sequential(nn.Conv1d(nf, d, 5, padding=2), g(), nn.Conv1d(d, d, 5, padding=2), g(), nn.Conv1d(d, d, HOP, stride=HOP), g(), nn.Conv1d(d, d, 3, padding=1), g(), nn.Conv1d(d, c, 1))
        s.dec = nn.Sequential(nn.Conv1d(c, d, 3, padding=1), g(), nn.Conv1d(d, d, 3, padding=1), g(), nn.ConvTranspose1d(d, d, HOP, stride=HOP), g(), nn.Conv1d(d, d, 5, padding=2), g(), nn.Conv1d(d, nf, 5, padding=2))
        s.register_buffer("cb", torch.randn(s.g * K, c // s.g)); s.register_buffer("n", torch.zeros(s.g * K)); s.register_buffer("m", torch.zeros(s.g * K, c // s.g))
    def pick(s, z):  # (B,NT,c) -> the nearest code of each piece, (B,NT,g)
        zz, cb = z.reshape(len(z), -1, s.g, s.cb.shape[1]), s.cb.view(s.g, K, -1); return torch.stack([torch.cdist(zz[:, :, j], cb[j][None].expand(len(z), -1, -1)).argmin(-1) for j in range(s.g)], -1)
    def look(s, ids): return s.cb[ids.view(len(ids), -1, s.g) + K * torch.arange(s.g, device=ids.device)].flatten(2)  # (B,NT*g) -> (B,NT,c)
    def ids_of(s, x): return s.pick(s.enc(x.transpose(1, 2)).transpose(1, 2)).flatten(1)
    def decode(s, ids): return s.dec(s.look(ids).transpose(1, 2)).transpose(1, 2)
    def forward(s, x):
        z = s.enc(x.transpose(1, 2)).transpose(1, 2); zf = z.detach().reshape(-1, s.g, s.cb.shape[1])
        if s.training:  # codebook by moving average; a code nobody uses is moved onto a random encoder output of its own piece
            dead = (s.n < 0.01).nonzero()[:, 0]
            if len(dead): r = zf[torch.randint(0, len(zf), (len(dead),), device=zf.device), dead // K]; s.cb[dead] = r; s.m[dead] = r; s.n[dead] = 1
        ids = s.pick(z).flatten(1); q = s.look(ids)
        if s.training:
            oh = F.one_hot((ids.view(-1, s.g) + K * torch.arange(s.g, device=ids.device)).flatten(), s.g * K).float(); s.n.mul_(0.99).add_(oh.sum(0), alpha=0.01); s.m.mul_(0.99).add_(oh.T @ zf.flatten(0, 1), alpha=0.01); s.cb.copy_(s.m / s.n.clamp_min(1e-5)[:, None])
        return s.dec((z + (q - z).detach()).transpose(1, 2)).transpose(1, 2), ids, F.mse_loss(z, q.detach())

class Gen(nn.Module):
    def __init__(s, d=384, L=6, env=False, drop=0.1, g=1, envc=None):  # env: a body part's generator also gets one number per token slot, how much the head moves there; g: codes per slot, as in VQ
        super().__init__(); s.g = g  # envc: the head speed is divided by its mean over the clip (plus envc) first: the generator sees when the head moves, not how much; how much the part moves is the dials' job
        if envc is not None: s.register_buffer("envc", torch.tensor(float(envc)))
        s.env = nn.Linear(1, d) if env else None; s.tok = nn.Embedding(g * (K + 1), d); s.pos = nn.Parameter(torch.randn(1, NT * g + 1, d) * 0.02); s.aud = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d)); s.dial = nn.Linear(ND, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, drop, "gelu", batch_first=True, norm_first=True), L); s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, K))
    def forward(s, ids, aud, dials, env=None):  # ids: K means not chosen yet
        if env is not None and hasattr(s, "envc"): env = env / (env.mean(1, keepdim=True) + s.envc)
        return s.out(s.enc(torch.cat([s.dial(dials)[:, None], s.tok(ids + (K + 1) * (torch.arange(ids.shape[1], device=ids.device) % s.g)) + (s.aud(aud) + (s.env(env) if s.env is not None else 0)).repeat_interleave(s.g, 1)], 1) + s.pos)[:, 1:])

def env_of(h):  # (B,T,12) head moves -> (B,NT,1): the head's speed in each token slot, all a body part's generator sees of the head
    return 10 * F.pad(h.diff(dim=1).pow(2).mean(-1), (1, 0)).view(len(h), NT, HOP).mean(-1, keepdim=True).sqrt()
@torch.no_grad()
def gen_tokens(gen, aud, dials, steps=None, w=None, env=None):  # fill the tokens (60 slots times the codes per slot) over a few steps: sample every open slot, keep the most confident ones, reopen the rest; dial guidance w
    steps, w, B, N = steps or int(os.environ.get("TOK_STEPS", 12)), w or float(os.environ.get("HEAD_W", 2)), len(aud), NT * gen.g; ids = torch.full((B, N), K, device=dev)
    def probs(ids):
        lg = gen(ids, aud, dials, env)
        if w != 1: lu = gen(ids, aud, torch.zeros_like(dials), env); lg = lu + w * (lg - lu)
        return F.softmax(lg, -1)
    for i in range(steps):
        p = probs(ids); smp = torch.multinomial(p.flatten(0, 1), 1).view(B, N); conf = p.gather(-1, smp[..., None])[..., 0].log()
        open_ = ids == K; smp = torch.where(open_, smp, ids); n = int(N * math.cos(math.pi / 2 * (i + 1) / steps))
        if n == 0: break
        conf = torch.where(open_, conf - 4.5 * (1 - (i + 1) / steps) * torch.log(-torch.log(torch.rand_like(conf).clamp_min(1e-9))), torch.full_like(conf, float("inf")))
        ids = torch.where(conf <= conf.sort(1).values[:, n - 1:n], torch.full_like(smp, K), smp)
    for _ in range(int(os.environ.get("TOK_REFINE", 0))):  # a second look: with the whole sequence in view, the fifth of the tokens the model finds least likely are drawn again
        conf = probs(smp).gather(-1, smp[..., None])[..., 0]; redo = conf <= conf.sort(1).values[:, N // 5 - 1:N // 5]
        smp = torch.where(redo, torch.multinomial(probs(torch.where(redo, torch.full_like(smp, K), smp)).flatten(0, 1), 1).view(B, N), smp)
    return smp

# ---- data ----
PART = os.environ.get("PART", "head"); MC = PC[PART]  # PART=torso or legs: the same two stages for that part's columns, saved as <part>_tokens.pt
allidx = np.sort(np.concatenate([tr_idx, te_idx])); HEAD = torch.zeros(len(rows), T, 12); MOV = torch.zeros(len(rows), T, len(MC))
with torch.no_grad():
    for i in range(0, len(allidx), 200): f_ = feats_of(allidx[i:i + 200]); HEAD[allidx[i:i + 200]] = f_[..., HC].cpu(); MOV[allidx[i:i + 200]] = f_[..., MC].cpu()
HMEAN = HEAD.mean(1, keepdim=True); HEAD = HEAD - HMEAN; MOV = MOV - MOV.mean(1, keepdim=True)  # the moves; the mean pose is posture, the diffuser's job
ENV = None if PART == "head" else torch.cat([env_of(HEAD[i:i + 1000]) for i in range(0, len(HEAD), 1000)])
FA = np.load(ft / "frame_audio.npy", mmap_mode="r"); AUD = np.zeros((len(rows), NT, 768), np.float16)
for i in range(0, len(allidx), 256): b = allidx[i:i + 256]; AUD[b] = FA[b].astype(np.float32).reshape(len(b), NT, HOP, 768).mean(2)  # the speaker's audio at the token rate
print(PART, "moves std %.3f, clips %d train %d test" % (MOV[tr_idx].std().item(), len(tr_idx), len(te_idx)), flush=True)
def pitch_of(h, mean):  # (B,T,12) moves and (B,1,12) mean pose, normalized -> (B,T) head pitch in degrees (neck plus head, as pitch_plot.py)
    f = (h + mean) * SD[HC].to(h) + MU[HC].to(h); aa = p3d.matrix_to_axis_angle(p3d.rotation_6d_to_matrix(f.reshape(*f.shape[:2], 2, 6))); return torch.rad2deg(aa[..., 0, 0] + aa[..., 1, 0])

# ---- train ----
def env_at(idx): return None if ENV is None else ENV[idx].to(dev)
def aud_of(idx): return torch.from_numpy(AUD[idx]).to(dev).float() * (0.0 if os.environ.get("HEAD_NOAUD") else 1.0)  # HEAD_NOAUD=1: a generator that never hears the speaker
if __name__ == "__main__":
    tr, te = torch.from_numpy(tr_idx), torch.from_numpy(te_idx)
    # ---- stage 1: the vocabulary ----
    G = int(os.environ.get("VQ_G", 1)); vq = VQ(len(MC), g=G).to(dev); opt = torch.optim.AdamW(vq.parameters(), lr=3e-4)
    if os.environ.get("VQ_FROM"): vq.load_state_dict(torch.load(os.environ["VQ_FROM"], map_location=dev)["vq"])  # keep the vocabulary the diffuser was trained with, train the generator only
    for step in range(0 if os.environ.get("VQ_FROM") else int(os.environ.get("VQ_STEPS", 8000))):
        x = MOV[tr[torch.randint(0, len(tr), (256,))]].to(dev); rec, ids, com = vq(x)
        loss = F.l1_loss(rec, x) + 10 * F.l1_loss(rec.diff(dim=1), x.diff(dim=1)) + 0.25 * com; opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0: print("vq step", step, "loss %.4f" % loss.item(), "codes in batch", ids.unique().numel(), flush=True)
    vq.eval()
    with torch.no_grad():
        IDS = torch.zeros(len(rows), NT * G, dtype=torch.long)
        for i in range(0, len(allidx), 512): IDS[allidx[i:i + 512]] = vq.ids_of(MOV[allidx[i:i + 512]].to(dev)).cpu()
        x = MOV[te[:512]].to(dev); r = vq.decode(IDS[te[:512]].to(dev)); m = HMEAN[te[:512]].to(dev); pr, pg = (pitch_of(x, m), pitch_of(r, m)) if PART == "head" else (x.flatten(1), r.flatten(1))  # head: pitch in degrees; other parts: normalized units
        use = torch.bincount((IDS[tr].view(len(tr), NT, G) + K * torch.arange(G)).flatten(), minlength=G * K).float(); pp = use / use.sum()
        PH = [IDS]  # PHASES=n: the generator also trains on every clip started 1 to n-1 frames later (last frame held), n times the token sequences
        for sh in range(1, int(os.environ.get("PHASES", 1))):
            I2 = IDS.clone()
            for i in range(0, len(allidx), 512): mv = MOV[allidx[i:i + 512]].to(dev); I2[allidx[i:i + 512]] = vq.ids_of(torch.cat([mv[:, sh:], mv[:, -1:].expand(-1, sh, -1)], 1)).cpu()
            PH.append(I2)
        print("vocabulary, held-out: error %.2f mean (real moves %.2f std within a clip; degrees of pitch for the head, normalized units otherwise), speed ratio %.2f, move size kept %.2f, codes used %d of %d, perplexity %.0f" % ((pr - pg).abs().mean().item(), pr.std(1).mean().item(),
              (r.diff(dim=1).abs().mean() / x.diff(dim=1).abs().mean()).item(), (r.std(1).mean() / x.std(1).mean()).item(), int((use > 0).sum()), G * K, torch.exp(-(pp * (pp + 1e-12).log()).sum()).item()), flush=True)
    # ---- stage 2: the generator ----
    gen = Gen(env=PART != "head", drop=float(os.environ.get("GEN_DROP", 0.1)), g=G, envc=0.1 * ENV[tr].mean(1).median().item() if os.environ.get("ENV_NORM") else None).to(dev); opt = torch.optim.AdamW(gen.parameters(), lr=3e-4, weight_decay=0.05); CZ = CLIPZ.to(dev); best, best_sd, since = 1e9, None, 0
    def masked_ce(idx, g, shuffle=False):  # cross-entropy on the hidden tokens, the share hidden drawn as in sampling
        ids = IDS[idx].to(dev); hid = torch.rand(ids.shape, generator=g, device=dev) < torch.cos(math.pi / 2 * torch.rand((len(ids), 1), generator=g, device=dev)).clamp_min(1 / NT / G)
        au = aud_of(np.asarray(idx)); au = au.roll(1, 0) if shuffle else au
        return F.cross_entropy(gen(torch.where(hid, K, ids), au, CZ[idx], env_at(idx))[hid], ids[hid])
    save = lambda name: torch.save(dict(vq=vq.state_dict(), gen=gen.state_dict(), K=K, HOP=HOP, G=G, noaud=bool(os.environ.get("HEAD_NOAUD")), part=PART), OUT / name)
    KEEP = [int(s) for s in os.environ.get("GEN_KEEP", "").split(",") if s]  # GEN_KEEP=2000,4000: no early stop; the generator as it is after each of these steps is saved as <part>_tokens_<step>.pt and training ends at the last one. The copy with the best held-out token loss (saved as before) moves least like a real clip: frozen more often, fast moves of one speed peak (journal 2026-11-30)
    for step in range(max(KEEP) + 1 if KEEP else int(os.environ.get("GEN_STEPS", 20000))):
        if step in KEEP: save("%s_tokens_%d.pt" % (PART, step))
        idx = tr[torch.randint(0, len(tr), (256,))].sort().values; ids = PH[np.random.randint(len(PH))][idx].to(dev)
        hid = torch.rand(ids.shape, device=dev) < torch.cos(math.pi / 2 * torch.rand((len(ids), 1), device=dev)).clamp_min(1 / NT / G)
        d = CZ[idx] * (torch.rand((len(idx), 1), device=dev) >= 0.15)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(os.environ.get("GEN_AMP"))): loss = F.cross_entropy(gen(torch.where(hid, K, ids), aud_of(idx.numpy()), d, env_at(idx))[hid].float(), ids[hid])  # GEN_AMP=1: half-precision activations, for the 8-code generators on a shared card (480 tokens a clip at batch 256 needs more than 24 GB in full precision)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(gen.parameters(), 1.0); opt.step()
        if step % 500 == 0:
            gen.eval()
            with torch.no_grad():
                g = torch.Generator(device=dev).manual_seed(0); v = np.mean([masked_ce(te[i:i + 512].sort().values, g).item() for i in range(0, min(len(te), 2048), 512)])
                g = torch.Generator(device=dev).manual_seed(0); vs = np.mean([masked_ce(te[i:i + 512].sort().values, g, True).item() for i in range(0, min(len(te), 2048), 512)])
            gen.train(); print("gen step", step, "train %.3f held-out %.3f with another clip's audio %.3f (uniform %.3f)" % (loss.item(), v, vs, math.log(K)), flush=True)
            if v < best: best, best_sd, since = v, {k: t.clone() for k, t in gen.state_dict().items()}, 0
            else: since += 1
            if since >= 6 and not KEEP: break
    gen.load_state_dict(best_sd); gen.eval(); save(PART + "_tokens.pt")
    # ---- the check ----
    if PART != "head":  # speed of the part (normalized units per second, all its columns) in place of head pitch
        with torch.no_grad():
            ev = te[::max(1, len(te) // 256)][:256].sort().values; sp = lambda x: F.avg_pool1d(x.diff(dim=1).pow(2).mean(-1).sqrt()[:, None] * 30, 5, 1, 2)[:, 0]
            real = MOV[ev].to(dev); ga, gb = [vq.decode(gen_tokens(gen, aud_of(ev.numpy()), CZ[ev], env=env_at(ev))) for _ in range(2)]; th = torch.quantile(sp(real).flatten(), 0.85); lo = sp(real).mean() / 5
            cor = lambda x, y: torch.stack([torch.corrcoef(torch.stack([u, v]))[0, 1] for u, v in zip(x, y)]).nanmean().item()
            for n, x in (("real", real), ("tokens of the real clip", vq.decode(IDS[ev].to(dev))), ("generated", ga)):
                f = (sp(x) > th).float(); print("%-24s move size %.3f std within a clip, speed %.3f mean, p99 %.2f, fast moves %.1f per 10 s, share of frames under a fifth of the real mean speed %.2f" % (n, x.std(1).mean().item(), sp(x).mean().item(), torch.quantile(sp(x).flatten(), 0.99).item(), ((f[:, 1:] - f[:, :-1]) > 0).sum(1).float().mean().item(), (sp(x) < lo).float().mean().item()), flush=True)
            print("timing: generated against real speed, correlation %.3f; against the head's speed %.3f (real %.3f); variety: two draws of one clip, speed correlation %.3f (real against another real clip %.3f)" % (cor(sp(ga), sp(real)), cor(sp(ga), sp(HEAD[ev].to(dev))), cor(sp(real), sp(HEAD[ev].to(dev))), cor(sp(ga), sp(gb)), cor(sp(real), sp(real.roll(1, 0)))), flush=True)
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            pl = torch.from_numpy(np.sort(te_idx[::max(1, len(te_idx) // 16)][:16])[:4]); t = np.arange(T - 1) / 30
            rows_ = [("real", MOV[pl].to(dev)), ("tokens of the real clip", vq.decode(IDS[pl].to(dev)))] + [("generated, draw %d" % (i + 1), vq.decode(gen_tokens(gen, aud_of(pl.numpy()), CZ[pl], env=env_at(pl)))) for i in range(3)]
            fig, ax = plt.subplots(5, 4, figsize=(16, 11), sharex=True, sharey=True)
            for r_, (n, x) in enumerate(rows_):
                for c_ in range(4): ax[r_, c_].plot(t, sp(x)[c_].cpu().numpy(), lw=1, color="k" if r_ == 0 else "C%d" % r_); ax[r_, c_].set_title(n if c_ else n + "  (%s speed, normalized units per second)" % PART, fontsize=9, loc="left"); ax[r_, c_].grid(alpha=0.3)
            for x_ in ax[-1]: x_.set_xlabel("seconds")
            plt.tight_layout(); plt.savefig(OUT / (PART + "_tokens_speed.png"), dpi=80); print("PART_TOKENS_DONE", PART, flush=True)
        sys.exit()
    with torch.no_grad():
        ev = te[::max(1, len(te) // 256)][:256].sort().values; m = HMEAN[ev].to(dev); real = pitch_of(HEAD[ev].to(dev), m)
        ga, gb = [pitch_of(vq.decode(gen_tokens(gen, aud_of(ev.numpy()), CZ[ev])), m) for _ in range(2)]
        sp = lambda p: F.avg_pool1d(p.diff(dim=1).abs()[:, None] * 30, 5, 1, 2)[:, 0]; th = torch.quantile(sp(real).flatten(), 0.85)
        def bursts(p): f = (sp(p) > th).float(); return ((f[:, 1:] - f[:, :-1]) > 0).sum(1).float().mean().item()
        cor = lambda x, y: torch.stack([torch.corrcoef(torch.stack([u, v]))[0, 1] for u, v in zip(x, y)]).nanmean().item()
        for n, p in (("real", real), ("tokens of the real clip", pitch_of(vq.decode(IDS[ev].to(dev)), m)), ("generated", ga)):
            print("%-24s pitch range %.1f deg median, speed %.1f deg/s mean, p99 %.0f, fast moves %.1f per 10 s, share of frames under 2 deg/s %.2f" % (n, (p.max(1).values - p.min(1).values).median().item(), sp(p).mean().item(), torch.quantile(sp(p).flatten(), 0.99).item(), bursts(p), (sp(p) < 2).float().mean().item()), flush=True)
        print("timing: generated against real head speed, correlation %.3f; variety: two draws of one clip, pitch correlation %.3f (real against another real clip %.3f)" % (cor(sp(ga), sp(real)), cor(ga, gb), cor(real, real.roll(1, 0))), flush=True)
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        pl = torch.from_numpy(np.sort(te_idx[::max(1, len(te_idx) // 16)][:16])[:4]); mp = HMEAN[pl].to(dev); t = np.arange(T) / 30  # four of the standard 16 clips
        rows_ = [("real", pitch_of(HEAD[pl].to(dev), mp)), ("tokens of the real clip", pitch_of(vq.decode(IDS[pl].to(dev)), mp))] + [("generated, draw %d" % (i + 1), pitch_of(vq.decode(gen_tokens(gen, aud_of(pl.numpy()), CZ[pl])), mp)) for i in range(3)]
        fig, ax = plt.subplots(5, 4, figsize=(16, 11), sharex=True, sharey=True)
        for r_, (n, p) in enumerate(rows_):
            for c_ in range(4): y = p[c_].cpu().numpy(); ax[r_, c_].plot(t, y - y.mean(), lw=1, color="k" if r_ == 0 else "C%d" % r_); ax[r_, c_].set_title(n if c_ else n + "  (head pitch, degrees, mean removed)", fontsize=9, loc="left"); ax[r_, c_].grid(alpha=0.3)
        for x_ in ax[-1]: x_.set_xlabel("seconds")
        plt.tight_layout(); plt.savefig(OUT / "head_tokens_pitch.png", dpi=80); print("HEAD_TOKENS_DONE", flush=True)
