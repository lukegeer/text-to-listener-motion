# Training

`train.py` is the v0 LoRA trainer (docs/plan.md §3): Qwen3.5-9B text model + LoRA r16 on all linear layers + the 20 new token rows from `corpus_v1/tokens.json`, two stages (new rows only, then LoRA + new rows), loss on the final assistant message, 15% conditioning dropout, text-only examples stripped of tokens. Dependencies are inline (PEP 723): torch, transformers >= 5, peft >= 0.21; `uv run` resolves them. Smoke-tested on this Mac 2026-10-15 with Qwen3.5-0.8B (docs/reports/2026-10-15-corpus-v1/smoke_train.json). The 9B run on the GPU machine is **untested**: the GPU machine was unreachable (Tailscale logged out) when this was written.

## Smoke (this Mac, about 1 min after the 1.75 GB download)
```
cd scripts && nice caffeinate -i uv run train/train.py --smoke --out <scratch>/smoke
```

## Launch on the GPU machine (untested), one line from this Mac
```
rsync -a ~/Documents/research/backbone_data/corpus_v1/ gpu:~/backbone/corpus_v1/ && rsync -a ./train/ gpu:~/backbone/train/ && ssh gpu 'mkdir -p ~/backbone/runs && cd ~/backbone && UV_CACHE_DIR=~/backbone/.uv-cache nohup uv run train/train.py --corpus ~/backbone/corpus_v1 --out ~/backbone/runs/v0 > ~/backbone/runs/v0.log 2>&1 &'
```
- Needs `uv` on the GPU machine (`curl -LsSf https://astral.sh/uv/install.sh | sh` once) and about 20 GB free for the Qwen3.5-9B download in `~/.cache/huggingface`. The script's environment lives under `~/backbone/.uv-cache` (uv's cache for inline-dependency scripts; there is no separate venv to activate).
- Logs: `~/backbone/runs/v0.log` (stdout) and `~/backbone/runs/v0/log.jsonl` (one JSON line per logged step and eval); watch with `ssh gpu tail -f ~/backbone/runs/v0.log`.
- Outputs: `~/backbone/runs/v0/adapter/` (LoRA weights + new token rows + tokenizer, saved at every eval and at the end), `run.json`.
- Expected size: 78,026 train examples at batch 8 x accumulation 2 is about 4,900 steps, 200 of them stage 1; eval on 500 val examples every 500 steps. Memory: 9B bf16 is 18 GB plus LoRA and checkpointed activations; if it does not fit, `--batch 4 --grad-accum 4`, then `--model Qwen/Qwen3.5-4B` (the plan's fallback).
- Speed: Qwen3.5's linear-attention layers fall back to a slow pure-torch path unless `flash-linear-attention` and `causal-conv1d` are installed; add them with `uv run --with flash-linear-attention --with causal-conv1d train/train.py ...` if the first steps are slow. Not tested.
- Copy back: `rsync -a gpu:~/backbone/runs/v0/ ~/Documents/research/backbone_data/runs/v0/`.

## AMUSE fine-tune (listener diffuser, 2026-11-14)

AMUSE (MPI, CVPR 2024) is a latent diffusion speech-to-gesture model: a motion VAE squashes 10 s of SMPL-X motion into one 128-d token and a transformer denoiser diffuses that token conditioned on three audio vectors. Its frozen VAE does not reconstruct Seamless motion (about 21 deg per joint, head timing lost even on its own output; numbers in ~/Documents/research/backbone_data/demo_models/recon/), so we fine-tune VAE and denoiser together on Seamless listener chunks, with the summary grown to ten tokens per chunk and condition dropout for guidance. The code runs inside the AMUSE clone on the GPU machine (`~/backbone/demo_models/amuse`, conda env `amuse`, python 3.10 + torch 2.7 cu128, shims for pickle5 and pytorch3d) because of its dependencies; the three scripts are copied into `hf/amuse-lpdm/` there.

```
# Mac: chunks, then copy
cd scripts && uv run train/amuse_chunks.py --pose ~/Documents/research/backbone_data/seamless_pose --windows ~/Documents/research/backbone_data/seamless_windows/windows.csv --out ~/Documents/research/backbone_data/amuse_ft
rsync -a ~/Documents/research/backbone_data/amuse_ft/chunks.csv ~/Documents/research/backbone_data/amuse_ft/chunks_poses.npy gpu:~/backbone/amuse_ft/
# GPU machine: partner audio (dl_audio.sh in ~/backbone/amuse_ft, 16 kHz mono), audio conditions, fine-tune
cd ~/backbone/demo_models/amuse/hf/amuse-lpdm
~/miniconda3/envs/amuse/bin/python amuse_audio_feats.py ~/backbone/demo_models/amuse/hf/amuse-audio ~/backbone/amuse_ft
~/miniconda3/envs/amuse/bin/python amuse_finetune.py --audio-root ~/backbone/demo_models/amuse/hf/amuse-audio --ft ~/backbone/amuse_ft --out ~/backbone/amuse_ft/runs/listen_tok10 --latent-tokens 10 --epochs 100
```
- Speed: 0.23 s per step of 32 chunks, 225 steps per epoch, about 1 min per epoch with the eval on a 5090 shared with another job.
- Before training (held-out listen chunks, ten tokens): reconstruction MSE 0.048, joint error 22 deg, head-speed correlation 0.02. The eval line in log.jsonl has the same fields per epoch.
- Demo: `amuse_finetune.py ... --demo ~/backbone/amuse_ft/runs/listen_tok10/last.pt --guidance 2.5 --out <dir>` writes `<file>_<start>_{gt,rec,gen}.npz`; render with `~/backbone/demo_models/render_npz.py`.
