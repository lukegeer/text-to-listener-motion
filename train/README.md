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

### Raw-pose listener diffuser and persona dials (2026-11-15/16)

The VAE route is dead for listening: one latent per 10 s averages the head (head motion 20 % of real in every fine-tune, a velocity loss freezes it). AMUSE's own denoiser on raw 300 x 333 poses locks a pose and jitters (nine tenths of head energy above 1 Hz, nothing left after smoothing). What works is `--arch wide`: our 8-layer, 512-wide pre-norm transformer over the frames with the three audio vectors as prefix tokens, per-feature standardization (`--norm`), x0 prediction, DDIM-50 returning the clean prediction. 300 epochs at batch 16 take 4 h on the 5090; the held-out loss bottoms at epoch 160 (0.074), joint error 13-15 deg, head motion at real rate with real slow motion under it.

Nods are rare in the data: with a 1-4 Hz head-pitch detector (three half-swings over 1.5 deg inside a second) 30 % of held-out listener chunks have one, 0.46 per 10 s, typical amplitude 2 deg. The wide model makes 0.09 per 10 s and none on the heaviest real nodders, because AMUSE's audio vectors have no time axis. Frame-level partner audio is the planned fix.

Persona: `--persona` adds a dials token (and with `--persona-mode both` a person token for the 77 training people); both dropped at the audio rate. Resumed from the wide epoch 160 weights for 140 epochs. Commanded vs realized dials on 23 held-out people (`persona_eval.py`), correlation across people, and the one-dial sweep with dials-only guidance 6 (`dial_guide.py`):

| dial | plain listener | person + dials (ep 240) | dials only (ep 290) | dials-only sweep -2 -> +2 std, dials-only model |
|---|---|---|---|---|
| head speed | 0.34 | 0.59 | 0.43 | 0.23 -> 0.30 (people std 0.11) |
| nod rate | -0.02 | 0.12 | 0.17 | 0 -> 0 (0.06 -> 0.25 under plain guidance 2.5) |
| body speed | -0.11 | 0.43 | 0.52 | 0.19 -> 0.25 (std 0.10) |
| arm speed | -0.28 | 0.14 | 0.29 | 0.40 -> 0.44 (std 0.32) |
| stillness | 0.06 | 0.42 | 0.47 | 0.07 -> 0.49 (std 0.14) |
| spine speed | 0.29 | 0.37 | 0.50 | 0.05 -> 0.08 (std 0.03) |

The person token steals the job (dials weak, output sluggish at two thirds of real motion); dials only keeps real motion levels (realized means match real means) and tracks the dials better. Checkpoints on the GPU machine `~/backbone/amuse_ft/runs/{wide,persona,persona_dials}/`, evaluation json in `~/backbone/amuse_ft/persona_eval/`, clips under ~/Documents/research/backbone_data/demo_models/{wide,wide_nods2,dials}/.

```
# wide listener, then dials-only persona resumed from it (watchers run_wide.sh / run_persona_dials.sh in ~/backbone/amuse_ft on the GPU machine)
python amuse_finetune.py --audio-root <amuse-audio> --ft ~/backbone/amuse_ft --out runs/wide --arch wide --pred x0 --epochs 300 --batch 16
python amuse_finetune.py ... --out runs/persona_dials --arch wide --persona --persona-mode dials --pred x0 --epochs 300 --batch 16 --resume runs/wide/epoch159.pt
python persona_eval.py runs/persona_dials/epoch289.pt persona out.json dials; python dial_guide.py runs/persona_dials/epoch289.pt dials
```

### Frame-level audio and the conditioning check (2026-11-16)

`--frame-audio` adds wav2vec2 (base, layer 6) partner audio at 50 Hz to every frame token (`amuse_frame_audio.py` writes frame_audio.npy). Resumed from the dials-only weights for 140 epochs: nod rate 0.04 per 10 s (real 0.46), dial correlations head 0.33, nod 0.08, body 0.49, arm 0.28, stillness 0.57, spine 0.27. The diagnostic (`fa_use.py` on the GPU machine): held-out denoising loss at t = 100, 400 and 800 is identical to the third decimal with the full conditions, zeroed frame audio, shuffled frame audio, zeroed AMUSE audio and zeroed dials. The model ignores all of its conditions and learns generic listener motion; the persona effects are a faint lean that guidance amplifies.

### Text-conditioned behavior diffuser (2026-11-17)

diffuse on the Seamless 3P-V sentences ("The participant raised their right hand over their head and stood still.") instead of audio. `amuse_text_windows.py` cuts a 4 s window (120 frames) centered on each annotated moment, every frame tracked: 4,566 windows (3,638 train / 928 test by people, 193 people, 247 of them the face-only "still" rows). `amuse_text_feats.py` embeds each sentence with MiniLM (384-d). `--text --frames 120 --kinds annotated,still` trains the wide denoiser with a text token plus the dials token (zeros for the 91 people without listener dials), resumed from the wide listener epoch 160, batch 32, 6 s per epoch. Watcher `run_text.sh`, checks `text_eval.py` via `eval_text_when_done.sh` (held-out loss with real, no, shuffled sentence; behavior measures on generated clips with and without each category, real beside generated), log in `~/backbone/amuse_ft/persona_eval/text_eval.log`.

```
python amuse_finetune.py --audio-root <amuse-audio> --ft ~/backbone/amuse_text --out runs/text --arch wide --persona --persona-mode dials --text --frames 120 --kinds annotated,still --pred x0 --epochs 560 --batch 32 --resume runs/wide/epoch159.pt
AMUSE_CKPT=runs/text/epochNNN.pt python text_eval.py
```

Result (run `runs/text`, best held-out loss at epoch 190, then overfitting: train loss 0.094 -> 0.058 while held-out rose 0.088 -> 0.144 by epoch 560): the model ignores the sentence. Held-out denoising loss at t = 100 / 400 / 800 is 0.0274 / 0.0487 / 0.1518 with the real sentence, with no sentence, with a shuffled sentence and with no dials, identical to four decimals. On generated clips no category moves its measure (nods 0.010 with NOD in the sentence vs 0.016 without, real 0.64 vs 0.45; head shakes 0.043 vs 0.034, real 1.13 vs 0.51; arm speed 0.64 vs 0.63 for HANDS_RAISE, real 1.36 vs 1.06), and the output is the same slow average motion as the listener model (body speed 0.28 vs real 0.47, nods 0.015 per clip vs 0.47). Same failure as the audio, dials and frame audio: whatever is put in the prefix tokens, the wide denoiser learns the unconditional mean motion. The condition path is the problem, not the condition. Checked next by the research program (research/program.md): loss weighting, prediction target, chunk length.
