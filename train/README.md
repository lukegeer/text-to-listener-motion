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
