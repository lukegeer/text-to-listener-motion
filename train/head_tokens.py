# ruff: noqa: F821  (names come from the trainer head executed below, as in text_dials.py)
"""Head first, as tokens. Stage 1: a small VQ model turns a clip's head motion (neck and head rotations, the clip's own mean pose
removed) into 60 tokens, one per sixth of a second, from a vocabulary of 512 short pieces of real head motion. Stage 2: a masked
transformer fills in the 60 tokens from the speaker's per-frame audio and the dial vector, a few tokens per step, sampled, so the
output is always a sequence of real pieces and never an average of several. Then the check: generated head pitch beside real on the
standard 16 held-out clips (plot) and burst counts, timing and variety on 256 held-out clips. Saves head_tokens.pt.
Runs on the GPU machine from hf/amuse-lpdm in the amuse env.
    AMUSE_CKPT=<any three-stream ckpt, for the data head> AMUSE_OUT=<dir> AMUSE_EXTRA="<trainer flags, with --dial-source clip>" python head_tokens.py"""
import os, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
OUT = Path(os.environ["AMUSE_OUT"]); OUT.mkdir(parents=True, exist_ok=True)
src = open(Path(__file__).resolve().parent / "listen_score.py").read().split("idx_all = ")[0]
exec(compile(src, "listen_score_head", "exec"))
assert a.dial_source == "clip" and a.parts == "all"
torch.set_grad_enabled(True); torch.manual_seed(0); np.random.seed(0)
# the trainer executes the models section for --head-plan; it needs T, ND, dev and torch from the trainer head
# ---- models ----
import math
HC = [6 * j + k for j in (12, 15) for k in range(6)]; K, HOP = 512, 5; NT = T // HOP  # neck and head columns, vocabulary, frames per token, tokens per clip
class VQ(nn.Module):
    def __init__(s, d=256, c=64):
        super().__init__(); g = nn.GELU
        s.enc = nn.Sequential(nn.Conv1d(12, d, 5, padding=2), g(), nn.Conv1d(d, d, 5, padding=2), g(), nn.Conv1d(d, d, HOP, stride=HOP), g(), nn.Conv1d(d, d, 3, padding=1), g(), nn.Conv1d(d, c, 1))
        s.dec = nn.Sequential(nn.Conv1d(c, d, 3, padding=1), g(), nn.Conv1d(d, d, 3, padding=1), g(), nn.ConvTranspose1d(d, d, HOP, stride=HOP), g(), nn.Conv1d(d, d, 5, padding=2), g(), nn.Conv1d(d, 12, 5, padding=2))
        s.register_buffer("cb", torch.randn(K, c)); s.register_buffer("n", torch.zeros(K)); s.register_buffer("m", torch.zeros(K, c))
    def ids_of(s, x): return (lambda z: torch.cdist(z, s.cb[None].expand(len(z), -1, -1)).argmin(-1))(s.enc(x.transpose(1, 2)).transpose(1, 2))
    def decode(s, ids): return s.dec(s.cb[ids].transpose(1, 2)).transpose(1, 2)
    def forward(s, x):
        z = s.enc(x.transpose(1, 2)).transpose(1, 2); zf = z.detach().flatten(0, 1)
        if s.training:  # codebook by moving average; a code nobody uses is moved onto a random encoder output
            dead = s.n < 0.01
            if dead.any(): r = zf[torch.randint(0, len(zf), (int(dead.sum()),), device=zf.device)]; s.cb[dead] = r; s.m[dead] = r; s.n[dead] = 1
        ids = torch.cdist(z, s.cb[None].expand(len(z), -1, -1)).argmin(-1); q = s.cb[ids]
        if s.training:
            oh = F.one_hot(ids.flatten(), K).float(); s.n.mul_(0.99).add_(oh.sum(0), alpha=0.01); s.m.mul_(0.99).add_(oh.T @ zf, alpha=0.01); s.cb.copy_(s.m / s.n.clamp_min(1e-5)[:, None])
        return s.dec((z + (q - z).detach()).transpose(1, 2)).transpose(1, 2), ids, F.mse_loss(z, q.detach())

class Gen(nn.Module):
    def __init__(s, d=384, L=6):
        super().__init__(); s.tok = nn.Embedding(K + 1, d); s.pos = nn.Parameter(torch.randn(1, NT + 1, d) * 0.02); s.aud = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d)); s.dial = nn.Linear(ND, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True), L); s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, K))
    def forward(s, ids, aud, dials): return s.out(s.enc(torch.cat([s.dial(dials)[:, None], s.tok(ids) + s.aud(aud)], 1) + s.pos)[:, 1:])  # ids: K means not chosen yet

@torch.no_grad()
def gen_tokens(gen, aud, dials, steps=12, w=float(os.environ.get("HEAD_W", 2))):  # fill the 60 tokens over a few steps: sample every open slot, keep the most confident ones, reopen the rest; dial guidance w
    B = len(aud); ids = torch.full((B, NT), K, device=dev)
    for i in range(steps):
        lg = gen(ids, aud, dials)
        if w != 1: lu = gen(ids, aud, torch.zeros_like(dials)); lg = lu + w * (lg - lu)
        p = F.softmax(lg, -1); smp = torch.multinomial(p.flatten(0, 1), 1).view(B, NT); conf = p.gather(-1, smp[..., None])[..., 0].log()
        open_ = ids == K; smp = torch.where(open_, smp, ids); n = int(NT * math.cos(math.pi / 2 * (i + 1) / steps))
        if n == 0: return smp
        conf = torch.where(open_, conf - 4.5 * (1 - (i + 1) / steps) * torch.log(-torch.log(torch.rand_like(conf).clamp_min(1e-9))), torch.full_like(conf, float("inf")))
        ids = torch.where(conf <= conf.sort(1).values[:, n - 1:n], torch.full_like(smp, K), smp)
    return smp

# ---- data ----
allidx = np.sort(np.concatenate([tr_idx, te_idx])); HEAD = torch.zeros(len(rows), T, 12)
with torch.no_grad():
    for i in range(0, len(allidx), 200): HEAD[allidx[i:i + 200]] = feats_of(allidx[i:i + 200])[..., HC].cpu()
HMEAN = HEAD.mean(1, keepdim=True); HEAD = HEAD - HMEAN  # the moves; the mean pose is posture, the diffuser's job
FA = np.load(ft / "frame_audio.npy", mmap_mode="r"); AUD = np.zeros((len(rows), NT, 768), np.float16)
for i in range(0, len(allidx), 256): b = allidx[i:i + 256]; AUD[b] = FA[b].astype(np.float32).reshape(len(b), NT, HOP, 768).mean(2)  # the speaker's audio at the token rate
print("head moves std %.3f, clips %d train %d test" % (HEAD[tr_idx].std().item(), len(tr_idx), len(te_idx)), flush=True)
def pitch_of(h, mean):  # (B,T,12) moves and (B,1,12) mean pose, normalized -> (B,T) head pitch in degrees (neck plus head, as pitch_plot.py)
    f = (h + mean) * SD[HC].to(h) + MU[HC].to(h); aa = p3d.matrix_to_axis_angle(p3d.rotation_6d_to_matrix(f.reshape(*f.shape[:2], 2, 6))); return torch.rad2deg(aa[..., 0, 0] + aa[..., 1, 0])

# ---- train ----
def aud_of(idx): return torch.from_numpy(AUD[idx]).to(dev).float() * (0.0 if os.environ.get("HEAD_NOAUD") else 1.0)  # HEAD_NOAUD=1: a generator that never hears the speaker
if __name__ == "__main__":
    tr, te = torch.from_numpy(tr_idx), torch.from_numpy(te_idx)
    # ---- stage 1: the vocabulary ----
    vq = VQ().to(dev); opt = torch.optim.AdamW(vq.parameters(), lr=3e-4)
    for step in range(int(os.environ.get("VQ_STEPS", 8000))):
        x = HEAD[tr[torch.randint(0, len(tr), (256,))]].to(dev); rec, ids, com = vq(x)
        loss = F.l1_loss(rec, x) + 10 * F.l1_loss(rec.diff(dim=1), x.diff(dim=1)) + 0.25 * com; opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0: print("vq step", step, "loss %.4f" % loss.item(), "codes in batch", ids.unique().numel(), flush=True)
    vq.eval()
    with torch.no_grad():
        IDS = torch.zeros(len(rows), NT, dtype=torch.long)
        for i in range(0, len(allidx), 512): IDS[allidx[i:i + 512]] = vq.ids_of(HEAD[allidx[i:i + 512]].to(dev)).cpu()
        x = HEAD[te[:512]].to(dev); r = vq.decode(IDS[te[:512]].to(dev)); m = HMEAN[te[:512]].to(dev); pr, pg = pitch_of(x, m), pitch_of(r, m)
        use = torch.bincount(IDS[tr].flatten(), minlength=K).float(); pp = use / use.sum()
        print("vocabulary, held-out: pitch error %.2f deg mean (real pitch moves %.2f deg std within a clip), speed ratio %.2f, codes used %d of %d, perplexity %.0f" % ((pr - pg).abs().mean().item(), pr.std(1).mean().item(),
              (pg.diff(dim=1).abs().mean() / pr.diff(dim=1).abs().mean()).item(), int((use > 0).sum()), K, torch.exp(-(pp * (pp + 1e-12).log()).sum()).item()), flush=True)
    # ---- stage 2: the generator ----
    gen = Gen().to(dev); opt = torch.optim.AdamW(gen.parameters(), lr=3e-4, weight_decay=0.05); CZ = CLIPZ.to(dev); best, best_sd, since = 1e9, None, 0
    def masked_ce(idx, g, shuffle=False):  # cross-entropy on the hidden tokens, the share hidden drawn as in sampling
        ids = IDS[idx].to(dev); hid = torch.rand(ids.shape, generator=g, device=dev) < torch.cos(math.pi / 2 * torch.rand((len(ids), 1), generator=g, device=dev)).clamp_min(1 / NT)
        au = aud_of(np.asarray(idx)); au = au.roll(1, 0) if shuffle else au
        return F.cross_entropy(gen(torch.where(hid, K, ids), au, CZ[idx])[hid], ids[hid])
    for step in range(int(os.environ.get("GEN_STEPS", 20000))):
        idx = tr[torch.randint(0, len(tr), (256,))].sort().values; ids = IDS[idx].to(dev)
        hid = torch.rand(ids.shape, device=dev) < torch.cos(math.pi / 2 * torch.rand((len(ids), 1), device=dev)).clamp_min(1 / NT)
        d = CZ[idx] * (torch.rand((len(idx), 1), device=dev) >= 0.15)
        loss = F.cross_entropy(gen(torch.where(hid, K, ids), aud_of(idx.numpy()), d)[hid], ids[hid]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(gen.parameters(), 1.0); opt.step()
        if step % 500 == 0:
            gen.eval()
            with torch.no_grad():
                g = torch.Generator(device=dev).manual_seed(0); v = np.mean([masked_ce(te[i:i + 512].sort().values, g).item() for i in range(0, min(len(te), 2048), 512)])
                g = torch.Generator(device=dev).manual_seed(0); vs = np.mean([masked_ce(te[i:i + 512].sort().values, g, True).item() for i in range(0, min(len(te), 2048), 512)])
            gen.train(); print("gen step", step, "train %.3f held-out %.3f with another clip's audio %.3f (uniform %.3f)" % (loss.item(), v, vs, math.log(K)), flush=True)
            if v < best: best, best_sd, since = v, {k: t.clone() for k, t in gen.state_dict().items()}, 0
            else: since += 1
            if since >= 6: break
    gen.load_state_dict(best_sd); gen.eval(); torch.save(dict(vq=vq.state_dict(), gen=gen.state_dict(), K=K, HOP=HOP, noaud=bool(os.environ.get("HEAD_NOAUD"))), OUT / "head_tokens.pt")
    # ---- the check ----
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
