"""Embed every behavior sentence with MiniLM (all-MiniLM-L6-v2, mean pooled, unit length) for the text-conditioned diffuser.

Runs on the GPU machine inside the amuse conda env (transformers is there):
    python amuse_text_feats.py ~/backbone/amuse_text        # reads sentences.txt, writes text_feats.npy (N, 384) float32
"""
import sys
from pathlib import Path
import numpy as np, torch
from transformers import AutoModel, AutoTokenizer

ft = Path(sys.argv[1]); name = "sentence-transformers/all-MiniLM-L6-v2"
sents = ft.joinpath("sentences.txt").read_text().splitlines()
tok, mdl = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval().cuda()
out = []
with torch.no_grad():
    for i in range(0, len(sents), 256):
        b = tok(sents[i:i + 256], padding=True, truncation=True, max_length=64, return_tensors="pt").to("cuda")
        h = mdl(**b).last_hidden_state; m = b["attention_mask"][..., None].float()
        out.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu())
feats = torch.cat(out).numpy().astype(np.float32)
np.save(ft / "text_feats.npy", feats); print(feats.shape, "TEXT_FEATS_DONE", flush=True)
