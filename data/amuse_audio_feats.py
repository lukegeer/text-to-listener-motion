"""Audio conditions for every chunk in chunks.csv through AMUSE's frozen audio encoder.

A `listen` chunk hears the partner, a `speak` chunk hears itself. Each 10 s of 16 kHz audio becomes the three vectors
AMUSE conditions on, content, emotion and style. Writes audio_feats.npz (con, emo, sty arrays, one row per chunk).
Runs on the GPU machine inside the amuse conda env from hf/amuse-lpdm:

    python amuse_audio_feats.py <amuse-audio checkpoint root> <amuse_ft dir with chunks.csv and audio16k/>
"""
import csv, os, sys, numpy as np, torch, torchaudio
from pathlib import Path
sys.path.insert(0, os.getcwd())  # AMUSE's hf/amuse-lpdm, where it runs from
import infer_npz as I

repo = I.resolve_repo_root(Path(I.__file__).resolve(), None)
cfg = I.load_config(repo, "base_new.json")
lpdm_dir = I.locate_checkpoint_dir(repo, cfg["TRAIN_PARAM"]["latent_diffusion"]["pretrained_lpdm"], I.is_lpdm_checkpoint_dir, "lpdm")
audio_dir = I.locate_checkpoint_dir(Path(sys.argv[1]).resolve(), cfg["TRAIN_PARAM"]["latent_diffusion"]["pretrained_ast"], I.is_audio_checkpoint_dir, "audio")
cfg["TRAIN_PARAM"]["latent_diffusion"]["pretrained_lpdm"] = lpdm_dir.name
cfg["TRAIN_PARAM"]["latent_diffusion"]["pretrained_ast"] = audio_dir.name
ft = Path(sys.argv[2]).resolve()
proc = I.prepare_runtime_root(repo, lpdm_dir, audio_dir, ft / ".amuse_runtime")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, _ = I.build_model(repo, cfg, proc, dev)

rows = list(csv.DictReader(open(ft / "chunks.csv")))
SR, L = 16000, 160000
wav_cache = {}
def wav(fid):
    if fid not in wav_cache:
        wav_cache.clear()
        a, sr = torchaudio.load(str(ft / "audio16k" / f"{fid}.wav")); assert sr == SR
        wav_cache[fid] = a.mean(0, keepdim=True)
    return wav_cache[fid]

out, missing = {"con": [], "emo": [], "sty": []}, 0
for i, r in enumerate(rows):
    src = r["partner_id"] if r["kind"] == "listen" else r["file_id"]
    p = ft / "audio16k" / f"{src}.wav"
    if not p.exists():
        missing += 1
        for k in out: out[k].append(None)
        continue
    s = int(float(r["start_s"]) * SR)
    chunk = wav(src)[:, s:s + L]
    if chunk.shape[-1] < L: chunk = torch.nn.functional.pad(chunk, (0, L - chunk.shape[-1]))
    chunk = chunk - chunk.mean()
    with torch.no_grad():
        con, emo, sty = model.process_single_seq(chunk, framerate=SR, baseline=False)
    for k, v in zip(("con", "emo", "sty"), (con, emo, sty)): out[k].append(v.squeeze(0).float().cpu().numpy())
    if i % 1000 == 0: print(i, len(rows), {k: out[k][-1].shape for k in out}, flush=True)

dims = {k: next(v for v in out[k] if v is not None).shape[0] for k in out}
arrs = {k: np.stack([v if v is not None else np.full(dims[k], np.nan, np.float32) for v in out[k]]) for k in out}
arrs["has_audio"] = np.array([v is not None for v in out["con"]])
np.savez(ft / "audio_feats.npz", **arrs)
print("saved", {k: a.shape for k, a in arrs.items()}, "missing audio", missing, "ALL_DONE", flush=True)
