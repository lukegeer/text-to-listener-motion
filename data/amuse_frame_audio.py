"""Frame-level audio for every chunk in chunks.csv: wav2vec 2.0 base (torchaudio's bundled weights, 768-d at 50 Hz, the
6th transformer layer) on the 10 s the chunk hears (partner for listen, self for speak), resampled in time to the 300
pose frames. Writes frame_audio.npy, a float16 memmap (n_chunks, 300, 768); chunks without audio stay zero (see
has_audio in audio_feats.npz). Runs on the GPU machine in the amuse conda env:

    python amuse_frame_audio.py ~/backbone/amuse_ft
"""
import csv, sys, numpy as np, torch, torchaudio, torch.nn.functional as F
from pathlib import Path
ft = Path(sys.argv[1]).resolve(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rows = list(csv.DictReader(open(ft / "chunks.csv"))); SR, L, T, LAYER = 16000, 160000, 300, 6
model = torchaudio.pipelines.WAV2VEC2_BASE.get_model().to(dev).eval()
out = np.lib.format.open_memmap(ft / "frame_audio.npy", mode="w+", dtype=np.float16, shape=(len(rows), T, 768))
wav_cache = {}
def wav(fid):
    if fid not in wav_cache:
        wav_cache.clear(); a_, sr = torchaudio.load(str(ft / "audio16k" / f"{fid}.wav")); assert sr == SR; wav_cache[fid] = a_.mean(0)
    return wav_cache[fid]
order = sorted(range(len(rows)), key=lambda i: (rows[i]["partner_id"] if rows[i]["kind"] == "listen" else rows[i]["file_id"], float(rows[i]["start_s"])))
batch, missing = [], 0
def flush():
    if not batch: return
    x = torch.stack([c for _, c in batch]).to(dev)
    with torch.no_grad():
        feats, _ = model.extract_features(x, num_layers=LAYER); h = feats[-1]                      # (B, 499, 768)
        h = F.interpolate(h.permute(0, 2, 1), size=T, mode="linear", align_corners=False).permute(0, 2, 1)
    for (i, _), hi in zip(batch, h.half().cpu().numpy()): out[i] = hi
    batch.clear()
for n, i in enumerate(order):
    r = rows[i]; src = r["partner_id"] if r["kind"] == "listen" else r["file_id"]
    if not (ft / "audio16k" / f"{src}.wav").exists(): missing += 1; continue
    s = int(float(r["start_s"]) * SR); c = wav(src)[s:s + L]
    if c.shape[-1] < L: c = F.pad(c, (0, L - c.shape[-1]))
    batch.append((i, c - c.mean()))
    if len(batch) == 32: flush()
    if n % 2000 == 0: print(n, len(rows), flush=True)
flush(); out.flush()
print("saved", out.shape, "missing audio", missing, "ALL_DONE", flush=True)
