# Text-to-listener motion

Generates 10 seconds of full-body listening motion from the partner's speech and a typed description of the listener, for example "A restless, fidgety listener. The body never stops moving. Few nods."

![Sample](docs/sample.gif)

Top left is the real listener. The other five panels are generated on the same 10 s of partner speech from these descriptions, in order:

1. "A calm listener who sits very still with the hands clasped in the lap, looking down, and seems a bit down."
2. "A very cheerful, enthusiastic listener who nods a lot and makes big, reaching gestures with the hands."
3. "Barely reacts. Almost no head movement, very still, neutral in mood."
4. "A very open, relaxed listener leaning far back with the elbows wide and the hands far apart, looking straight ahead."
5. "A restless, fidgety listener. The body never stops moving. The hands never settle. Few nods."

Full resolution video in [docs/sample.mp4](docs/sample.mp4).

Class project for Multimodal Understanding and Generation, Johns Hopkins University, Fall 2026. The write-up is in [docs/report.pdf](docs/report.pdf) and the poster in [docs/poster.pdf](docs/poster.pdf).

![Method](docs/method.png)

## Method

1. A fine-tuned MPNet sentence encoder turns the description into 45 dials, each a z-score of something we can measure on a clip (nod rate, hand speed, stillness, lean, hands together, mood). Training descriptions are written from templates on each clip's real dial values.
2. For each body part (head, torso with arms and hands, legs with root) a VQ autoencoder learns a vocabulary of 512 motion pieces, one code per 5 frames. A masked transformer (MaskGIT style, 6 layers, 384 wide) predicts the 60 codes of a clip from the dials and the partner's wav2vec 2.0 features. The head plan is made first and its speed is passed to the other two parts.
3. A diffusion transformer with three streams (head, torso, legs, 8 layers, 512 wide each) generates the full 300-frame motion on top of the decoded plans. The streams read each other at every layer. It is conditioned on the dials and on AMUSE's audio vectors, predicts the clean motion, and is trained with a min-SNR loss weight. Sampling uses 16 DDIM steps, with a small gradient step at each one that pulls the 7 posture dials toward their targets.

The first approach, from September to early November, was a language model (Qwen3.5 with LoRA) that wrote a person's turn as words and named behavior tokens (NOD, TOUCH_FACE) labeled from the skeletons. The labels recovered from the skeleton stayed unreliable (most categories near chance against the human annotations), and a token could only pick a pre-made clip, so we moved to generating the motion itself. That code is in the history, last in commit 0cc7801.

## Data

Seamless Interaction (Meta), face-to-face conversations with tracked SMPL-X body pose. We cut 10 s windows where a person is listening. The plan generators and the last diffusion stage train on 38,193 clips from 694 people, and the description encoder on 7,207 of them. Evaluation uses 26 people who are never seen in training. The data is streamed from Hugging Face and not stored in this repo.

## Results

23 held-out people, 8 clips each, three seeds. Correlation is the mean over 36 dials of the correlation across people between the generated and the real dial values, with a 95% interval over resampled people. Identified is the share of people whose nearest real person is themselves (chance 4%).

| Condition | Correlation | Identified | Nods per clip | Still share | Body speed |
|---|---|---|---|---|---|
| Real clips | | | 0.59 | 0.14 | 1.00 |
| Real dials | 0.76 (0.69 to 0.80) | 52% | 0.45 | 0.29 | 0.57 |
| Typed description | 0.67 (0.58 to 0.73) | 46% | 0.35 | 0.25 | 0.57 |
| No dials | 0.10 (−0.01 to 0.24) | 4% | 0.14 | 0.81 | 0.28 |
| Swapped dials, scored against the dial owner | 0.75 (0.69 to 0.78) | 45% | 0.41 | 0.30 | 0.56 |
| Swapped dials, scored against the audio's person | −0.02 (−0.15 to 0.12) | 1% | | | |

The motion follows the dials and not the audio it was paired with. It still moves less than real listeners and barely follows the timing of the partner's speech. Both are discussed in the report.

## Code

| Folder | What is in it |
|---|---|
| `data/` | Download the Seamless recordings, cut the listening clips, join the two downloads, compute the AMUSE and wav2vec 2.0 audio features |
| `model/` | `text_dials.py` the description encoder, `head_tokens.py` the per-part VQ autoencoders and masked transformers, `diffusion.py` the diffusion trainer and sampler, `listen_score.py` the dial measures the others load |
| `eval/` | `final_eval.py` the evaluation above, `vocab_check.py` how much movement each vocabulary keeps, `same_check.py` how alike the clips of one description are |
| `demo/` | The typing demo. `demo_type.py` serves the page on the GPU machine, `demo_page.py` relays it to a laptop over ssh (host alias `gpu`), `render_npz_hq.py` renders the clips |
| `docs/` | The report, the poster, and `training_log.md`, the notes kept while training |

## Running

The diffusion code builds on [AMUSE](https://github.com/kiranchhatre/amuse) (Chhatre et al., CVPR 2024) for its audio encoder and runs inside AMUSE's conda environment, from its `hf/amuse-lpdm` folder. Run each script from that folder with its path in this repo, for example `python ~/text-to-listener-motion/eval/final_eval.py`. `<smplx>` is a folder with the SMPL-X body model. Rendering uses EMAGE's PantoMatrix tools, found through `PANTOMATRIX`. We trained on one RTX 5090 (32 GB).

Sample and evaluate with trained weights (`<w>` is the folder holding them, the weights are not in this repo):

```
B="--parts all --persona --persona-mode dials --dial-source clip --trait-stats --emotion --pose-stats --style-code 8 --event-stats --side-stats --smplx <smplx>/SMPLX_NEUTRAL.npz"
HP="--head-plan <w>/head_tokens.pt --plan-add --torso-plan <w>/torso_tokens.pt --legs-plan <w>/legs_tokens.pt"
AMUSE_MUL="dict(reach=0.4)" TOK_STEPS=36 HEAD_W=3 AMUSE_CKPT=<w>/last.pt AMUSE_TEXT=<w>/text_dials.pt AMUSE_GUIDANCE=1 AMUSE_OUT=<out> \
AMUSE_EXTRA="$B --streams --snr-floor 1 $HP --steps 16 --code-zero --dial-guide 0.5 --dial-guide-pose --dial-guide-pen 3000 --head-link 0.5 --plan-smooth 3" \
EVAL_SEEDS=0,1,2 EVAL_CONDS=own,zero,shuffle,text EVAL_TAG=final python <repo>/eval/final_eval.py
```

The same environment with `python <repo>/demo/demo_type.py` starts the typing demo, where a typed description becomes four rendered clips.

The final weights were trained in stages, each starting from the one before. Whole-body diffusion came first, then the dials, the posture and event dials, the split into three streams, the token plans, and last 8 epochs on all 38,193 clips. The commands for each stage are in `docs/training_log.md` and in the docstrings of the scripts.
