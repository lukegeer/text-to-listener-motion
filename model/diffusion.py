"""The diffusion model for listener motion, trainer and sampler.

The final model (`--arch wide --streams`) is our own pre-norm transformer over the 300 frames of a clip, trained from scratch
in the style of MDM (Tevet et al., 2023). It predicts the clean clip from the noisy one (`--pred x0`), with prefix tokens for
the diffusion step, AMUSE's three audio vectors (content, emotion, style), the 45 dials and a style code. With `--streams` the
body is three streams (head, torso, legs) that read each other at every layer, and with `--head-plan`, `--torso-plan` and
`--legs-plan` each stream diffuses what its decoded token plan (model/head_tokens.py) leaves out. The loss is weighted by
min-SNR (`--min-snr`, `--snr-floor`) and sampling uses DDIM. From AMUSE (Chhatre et al., 2024) it takes only the frozen audio
encoder, the noise schedule and the code environment.

`--arch amuse` is the first attempt, fine-tuning AMUSE's own motion VAE and latent denoiser. Its one latent per 10 s averaged
the head motion away, so it was replaced by the model above. It is kept as an option.

Runs on the GPU machine inside the amuse conda env, from AMUSE's hf/amuse-lpdm:
    python <repo>/model/diffusion.py --audio-root <amuse-audio> --ft <dir with chunks.csv, chunks_poses.npy, audio_feats.npz> --out <run dir> --arch wide ...
    python <repo>/model/diffusion.py ... --demo <checkpoint.pt>     # generate for test chunks, write npz for rendering
"""
import argparse, copy, csv, json, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.getcwd())  # AMUSE's hf/amuse-lpdm, where it runs from
import infer_npz as I
import pytorch3d.transforms as p3d
from scipy.spatial.transform import Rotation as R

ap = argparse.ArgumentParser()
ap.add_argument("--audio-root", required=True); ap.add_argument("--ft", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--kinds", default="listen"); ap.add_argument("--latent-tokens", type=int, default=1)
ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--cond-drop", type=float, default=0.1); ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (timing)")
ap.add_argument("--fresh-vae", action="store_true", help="re-initialize the VAE instead of starting from AMUSE's")
ap.add_argument("--resume", default=""); ap.add_argument("--demo", default="", help="checkpoint to sample from"); ap.add_argument("--guidance", type=float, default=2.5)
ap.add_argument("--demo-n", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--head-weight", type=float, default=1.0, help="weight of the neck and head rotation features in the reconstruction loss")
ap.add_argument("--vel-weight", type=float, default=0.0, help="weight of the frame-to-frame velocity reconstruction loss")
ap.add_argument("--raw", action="store_true", help="diffuse the 300 x 333 pose features directly, no VAE (AMUSE's diffusion_only mode)")
ap.add_argument("--pred", default="eps", choices=["eps", "x0"], help="denoiser target: the noise (AMUSE) or the clean sample (MDM)")
ap.add_argument("--fresh-den", action="store_true", help="re-initialize the denoiser instead of starting from AMUSE's weights")
ap.add_argument("--pre-norm", action="store_true", help="pre-norm transformer layers (AMUSE's are post-norm, which collapsed to a constant pose on 300-frame sequences)")
ap.add_argument("--sine-pe", action="store_true", help="fixed sine position encoding over the frames instead of AMUSE's learned table (random per frame when fresh)")
ap.add_argument("--arch", default="amuse", choices=["amuse", "wide"], help="wide: our own pre-norm transformer over the frames (implies --raw), AMUSE's audio conditions as prefix tokens")
ap.add_argument("--width", type=int, default=512); ap.add_argument("--layers", type=int, default=8)
ap.add_argument("--norm", action="store_true", help="standardize every pose feature with the training mean and std before diffusing (wide default)")
ap.add_argument("--persona", action="store_true", help="wide only: a learned token per training person and a token from the six persona dials (dials.csv), both dropped like the audio")
ap.add_argument("--persona-mode", default="both", choices=["both", "dials"], help="dials: no person token, so the dials are the only way to tell people apart")
ap.add_argument("--frame-audio", action="store_true", help="wide only: add the per-frame wav2vec feature (frame_audio.npy) to every frame token, dropped like the other conditions")
ap.add_argument("--text", action="store_true", help="wide only: a token from the sentence embedding of the chunk's behavior description (text_feats.npy), dropped like the other conditions")
ap.add_argument("--steps", type=int, default=0, help="sampling steps (0 = AMUSE's 50)"); ap.add_argument("--eta", type=float, default=-1, help="DDIM eta (negative = AMUSE's)")
ap.add_argument("--smooth", type=float, default=0, help="raw only: low-pass the sampled motion along time at this many Hz before returning it (sampling-time jitter removal); 0 = off")
ap.add_argument("--final", default="x0", choices=["x0", "sample"], help="x0: return the clean prediction of the last step (a conditional mean); sample: the last sample itself")
ap.add_argument("--cond-frames", action="store_true", help="wide: add the summed time and condition tokens to every frame token as well as keeping them as prefix tokens")
ap.add_argument("--cross-attn", action="store_true", help="wide: frame tokens self-attend among themselves and cross-attend to the time and condition tokens in every layer (decoder layers)")
ap.add_argument("--ema", type=float, default=0, help="keep an exponential moving average of the denoiser weights (decay, e.g. 0.999) and save that as the checkpoint; 0 = off")
ap.add_argument("--w-head", type=float, default=1, help="loss weight on the neck and head joints (12, 15) in the 6D feature layout")
ap.add_argument("--w-legs", type=float, default=1, help="loss weight on the leg joints (1, 2, 4, 5, 7, 8, 10, 11)")
ap.add_argument("--still-gate", action="store_true", help="wide: a per-clip prefix token with the target's stillness class (under 0.1, 0.1 to 0.3, over 0.3 of frames still; 3 = unknown), so holding still is a choice the model is told about")
ap.add_argument("--save-every", type=int, default=10, help="save an epochNNN.pt checkpoint every this many epochs (default 10)")
ap.add_argument("--parts", default="all", choices=["all", "head", "upper", "lower"], help="which joints the diffuser models (EMAGE-style split): head = neck and head; upper = spine, arms and hands; lower = root, hips and legs; all = every joint plus the root translation")
ap.add_argument("--still-weight", type=float, default=1, help="loss weight on frames whose target body speed is under 0.1 deg per frame (the listen_score stillness rule); 1 = off")
ap.add_argument("--min-snr", type=float, default=0, help="min-SNR loss weighting: per-step weight min(SNR, gamma) for x0 prediction (eps: divided by SNR); 0 = plain")
ap.add_argument("--head-plan", default="", help="streams: head first. Path of head_tokens.pt (head_tokens.py). Every stream gets the head's moves (neck and head, clip mean removed, 12 features per frame) as a per-frame input that is never dropped: in training the token reconstruction of the clip's own head, in sampling the tokens the head generator draws from the speaker audio and the dials given")
ap.add_argument("--plan-real", action="store_true", help="with --head-plan: sample with the real clip's head tokens instead of generated ones, the check that the diffuser follows the plan")
ap.add_argument("--plan-smooth", type=float, default=0, help="sampling: Gaussian blur along time (sigma in frames) on the generated torso and legs token plans, for softer starts and stops of the arm moves; the head plan is left alone; 0 = off")
ap.add_argument("--head-smooth", type=float, default=0, help="sampling: the same blur on the generated head plan (sigma in frames); nods are fast, so keep it under 2; 0 = off")
ap.add_argument("--body-w", type=float, default=0, help="sampling: dial guidance of the torso and legs token generators; 0 = the same as the head generator (HEAD_W)")
ap.add_argument("--body-dials", type=float, default=1, help="sampling: multiply the dial vector the torso and legs token generators see by this (0 = the average listener's body, 1 = as described); the head generator and the diffuser get the dials as they are")
ap.add_argument("--head-link", type=float, default=1, help="sampling: multiply the head speed the torso and legs token generators see by this (1 = as trained, 0 = they see a still head): how much a busy head makes a busy body")
ap.add_argument("--torso-gain", type=float, default=1, help="sampling: multiply the generated torso plan (spine and arm moves around the clip mean) by this, smaller or larger gestures with the same timing")
ap.add_argument("--plan-add", action="store_true", help="with --head-plan: only the head stream gets the head plan (torso and legs see the head through their links alone), and the head columns the model diffuses are the clip minus the plan (posture and fine detail); the plan is added back after sampling, so the planned moves keep their full size. Diffusion loss only, not with the losses that read the pose; sampling guidance reads the pose with the plans added")
ap.add_argument("--torso-plan", default="", help="with --plan-add: path of torso_tokens.pt (head_tokens.py with PART=torso). The torso stream gets its own token plan the way the head stream gets the head plan; its generator sees the head only as the head's speed per token slot")
ap.add_argument("--legs-plan", default="", help="with --plan-add: path of legs_tokens.pt, the same for the legs stream")
ap.add_argument("--coarse", type=float, default=0, help="wide: refine mode, the target low-passed below this Hz (posture, slow turns; what the backbone stands in for) is added to every frame token and never dropped, so the model only has to add the detail; 0 = off")
ap.add_argument("--no-audio", action="store_true", help="zero the three AMUSE audio vectors, so the dials (and text, gate) are the only conditions")
ap.add_argument("--dial-loss", type=float, default=0, help="wide, x0, persona: weight of the realized-dial loss, the head speed and nod-band pitch std of the clean prediction against the person's own values (z-scored across people), so the dial input is needed to lower the loss; 0 = off")
ap.add_argument("--dial-steps", type=int, default=0, help="with --dial-loss: score a short DDIM sample of this many steps (gradients through every step) instead of the clean prediction at a random noise level; 0 = clean prediction")
ap.add_argument("--dial-batch", type=int, default=8, help="with --dial-steps: clips per training step that get the short sample")
ap.add_argument("--event-stats", action="store_true", help="with --pose-stats: two complete-movement dials from the wrist paths, soft counts per clip of hand-to-hand touches (the wrists come within 15 cm) and hand excursions (a wrist leaves its resting spot by over 8 cm), each gate smoothed over 9 frames so a blip is not a movement")
ap.add_argument("--pen-loss", type=float, default=0, help="with --dial-steps: weight on the penetration penalty, the wrists of the short sample charged per meter they sit closer than 8 cm in front of the spine line while inside the trunk's outline (forward kinematics as in --pose-stats)")
ap.add_argument("--style-code", type=int, default=0, help="wide: width of a learned style code, a small encoder reads the real clip into this many numbers that go in as one more token; dropped per clip with --code-drop so the dials stay in charge")
ap.add_argument("--code-drop", type=float, default=0.5, help="share of training clips whose style code is zeroed")
ap.add_argument("--code-zero", action="store_true", help="evaluation: feed a zero style code instead of the clip's own")
ap.add_argument("--dial-nstats", type=int, default=0, help="with --dial-loss: how many of the statistics enter the loss (0 = all)")
ap.add_argument("--dial-source", default="person", choices=["person", "clip"], help="person: the six per-person dials from dials.csv; clip: each clip's own per-part statistics (speed, rate, swing, jitter per part, z-scored across clips) are its dials and its dial-loss targets")
ap.add_argument("--trait-stats", action="store_true", help="with --dial-source clip: two trait-shaped statistics join the dials and the dial loss, the share of still frames (body speed under 0.1 deg per frame, when the model covers the body) and the regularity of the head's nod rhythm (peakiness of the 1-4 Hz pitch spectrum)")
ap.add_argument("--pose-stats", action="store_true", help="full body with --dial-source clip: six posture and contact dials from the joint positions (forward kinematics from the SMPL-X rest joints, root orientation off): hands together share, openness (elbow spread over shoulder width), hand height over the chest, lean (deg forward), head pitch (deg, looking down positive), gesture reach (m)")
ap.add_argument("--smplx", default=os.path.expanduser("~/smplx/SMPLX_NEUTRAL.npz"))
ap.add_argument("--emotion", action="store_true", help="with --dial-source clip: two more dials, the clip's mean face-model valence and arousal (movement/emotion_*.npy over the frames where the face tracker is valid, at least half the clip, else unknown = 0), z-scored across clips; input only unless --emo-loss")
ap.add_argument("--emo-loss", type=float, default=0, help="with --emotion: weight of the emotion term of the dial loss, the generated clip's motion statistics read through a ridge fit (real clips: z-scored statistics -> valence, arousal) against the clip's own valence and arousal; 0 = the emotion dials are inputs only")
ap.add_argument("--dial-text", action="store_true", help="with --dial-source clip: the clip's statistics are written as one plain sentence (five words per statistic, very low to very high), embedded with MiniLM (384-d) and fed on the text token in place of the dial token; the dial-loss targets stay the clip's statistics")
ap.add_argument("--dec-loss", type=float, default=0, help="with --dial-text: weight of the decoder loss, a small MLP from the z-scored statistics back to the sentence embedding (cosine), fit on the real clips, and the generated clip's statistics must decode back to the sentence it was given; 0 = off")
ap.add_argument("--side-stats", action="store_true", help="with --pose-stats: one more posture dial, how far to the person's left of the pelvis the hands rest (wrist midpoint, m), so the description says where the hands sit side to side and the dial loss holds them there")
ap.add_argument("--pose-weight", type=float, default=1, help="with --pose-stats and --dial-loss: weight of the posture dials inside the dial loss (1 = same as the motion dials)")
ap.add_argument("--dial-pairs", action="store_true", help="with --dial-steps: the short sample is drawn twice per clip from two noises (half as many clips), and the dial loss is on the pair's mean statistics, so the description holds on average and the loss no longer pays the model to ignore the noise")
ap.add_argument("--div-loss", type=float, default=0, help="with --dial-pairs: weight on the squared correlation between the pair's movement in what the eye sees, the mean over wrist, elbow and neck positions and head rotation (time mean removed), so two noises give two differently timed motions in every one of them; posture is left to the dials")
ap.add_argument("--wob-loss", type=float, default=0, help="with --dial-steps: weight on the wobble penalty, per cm that the short sample's wrists, elbows, neck and head point sit further from their own 7-frame average (root mean square) than the same real clip's do, so --div-loss cannot be met with fast shaking")
ap.add_argument("--clip", type=float, default=0, help="clip the gradient norm of the denoiser to this value (0 = no clipping); the gradient through a 16-step sample can explode once the model is pushed to be sensitive to its starting noise")
ap.add_argument("--early", default="", help="sampling only: a second checkpoint whose denoiser takes the sampling steps at timestep --early-t and above, the loaded checkpoint takes the steps below it")
ap.add_argument("--early-t", type=float, default=62, help="with --early: the first timestep (counted from the noisy end) that still belongs to the second checkpoint; 62 leaves only the final step of a 16-step sample to the loaded one")
ap.add_argument("--early-smooth", type=float, default=0, help="with --early: low-pass (Hz) the second checkpoint's clean prediction at the hand-over, 0 = off")
ap.add_argument("--dial-guide", type=float, default=0, help="sampling only: dial guidance, at every step the clean prediction is moved down the gradient of its own dial error by this share of a Polyak step (0 = off, 1 = the step that would zero the linearized error)")
ap.add_argument("--dial-guide-t", type=float, default=1001, help="with --dial-guide: only at timesteps below this")
ap.add_argument("--dial-guide-cap", type=float, default=0.5, help="with --dial-guide: the largest root-mean-square size of one guidance step, in normalized feature units")
ap.add_argument("--dial-guide-pose", action="store_true", help="with --dial-guide: only the posture dials and the hand side are guided, the movement dials are left to the model's conditioning")
ap.add_argument("--dial-guide-pen", type=float, default=0, help="with --dial-guide: weight per meter of wrist penetration (pen_of) added to each sample's guided error; 100 makes 1 cm count like one standard deviation of one dial")
ap.add_argument("--snr-floor", type=float, default=0, help="with --min-snr: the diffusion loss weight is at least this at every noise level (0 = no floor). With x0 prediction the min-SNR weight is the SNR itself at high noise, about 0.01 at the first sampling steps, so those steps are trained by the sample losses alone")
ap.add_argument("--dial-last", type=int, default=0, help="with --dial-steps: only the last this many steps of the short sample carry gradient (0 = all), the noisy first steps are left to the diffusion loss")
ap.add_argument("--dial-drop", type=float, default=0, help="with --dial-source clip: share of each training clip's dials zeroed at random (unknown = average), in the diffusion loss and in the short sample, where the dial loss then counts only the dials that were given; the rest has to come from the noise and the audio; 0 = off")
ap.add_argument("--audio-guidance", type=float, default=0, help="sampling: guidance on the speaker audio alone, the second pass drops only the audio vectors and the frame audio and keeps the dials; replaces --guidance when set")
ap.add_argument("--dial-noise", type=float, default=0, help="with --dial-loss: std of Gaussian noise added to the z-scored dial inputs during training (the targets stay the person's own), so the dial vector cannot serve as a person id; 0 = off")
ap.add_argument("--streams", action="store_true", help="wide, full body: three streams in one denoiser (head with jaw and eyes; torso with arms and hands; legs with the root), each with its own input, transformer, output, condition and dial layers on its own feature columns. Before every layer a stream adds a small MLP of the other two streams' frame tokens, read without gradient, so a part's loss updates only its own stream. Resumed from a whole-body checkpoint, every stream starts as a copy of it")
ap.add_argument("--energy-loss", type=float, default=0, help="x0, full body: weight of the motion-energy floor (STEER, arXiv 2607.23840). Per region (neck and head; torso, arms and hands; legs) the energy is the root-mean-square frame-to-frame change of the clean prediction, here of its 5-frame average so frame-level shaking does not count as movement. The loss is charged only where the prediction moves less than 0.9 of its target clip, at every noise level as in the paper, or with --energy-snr c faded out at the noisy steps (weight min(SNR,c)/c), where the right prediction is the still mean")
ap.add_argument("--flow", action="store_true", help="x0, raw: flow matching (rectified flow) instead of diffusion. The noised input is the straight line from the clip (timestep 0) to the noise (timestep 1000), the training timesteps are 1000 times a logit-normal draw (most of the training at the middle noise levels), and sampling is Euler steps along the line. The network still outputs the clean clip, which on a straight line is the velocity up to a known factor, so the loss weights (--min-snr, --snr-floor, with the line's own signal-to-noise ratio), the losses on the clean prediction and a diffusion checkpoint as the start all carry over")
ap.add_argument("--spec-loss", type=float, default=0, help="x0, full body: weight of the spectrum loss. Per region the Fourier amplitude of the pose itself (not its speed) at 0.1 to 6 Hz, clip mean removed, and the clean prediction is charged for the distance of its log amplitudes from the target clip's (L1). A loss on speed counts a 3 degree wiggle at 2 Hz as more movement than a 20 degree tilt over a second; this one compares frequency by frequency, so it charges too much fast motion and too little slow motion alike")
ap.add_argument("--burst-loss", type=float, default=0, help="x0, full body: weight of the burst loss. Per region the motion energy is taken in every half-second window of the clip, the windows are sorted from busiest to stillest, and the clean prediction's sorted list is charged for its distance from the target clip's (L1). So a clip has to be still for as long, and busy for as long and as strongly, as its target, at any times it likes. The energy floor alone was met by a steady 1.3 Hz bob of 5 to 12 degrees for the whole clip, where real head movement is a few bursts between still stretches")
ap.add_argument("--energy-cap", type=float, default=0, help="with --energy-loss: also charge a region for moving more than this multiple of its target clip (1.1 = a band from 0.9 to 1.1); 0 = floor only. The floor alone at every noise level overshot: head and body 1.2 times real speed, nods in 58 of 96 chunks where real has 28, still frames 0.06 where real has 0.22")
ap.add_argument("--energy-snr", type=float, default=0, help="with --energy-loss: fade the energy floor out at the noisy steps, weight min(SNR,c)/c; 0 = every noise level counts the same. With c = 5 the floor was already met in training (loss 0.00003 beside a diffusion loss of 0.05) and did nothing")
ap.add_argument("--stats-rows", type=int, default=0, help="dial and emotion statistics from the chunks with an index below this only (0: all), so chunks added after them leave the meaning of every dial as it was")
ap.add_argument("--frames", type=int, default=300, help="frames per chunk (300 for the 10 s listener chunks, 120 for the 4 s behavior windows)")
a = ap.parse_args()
if a.arch == "wide": a.raw = True; a.norm = True
if a.dial_text: a.text = True
CK = 6 if a.dial_text else 4  # the condition slot the dial loss controls: the text token or the dial token
torch.manual_seed(a.seed); np.random.seed(a.seed)
PARTS = dict(all=list(range(55)), head=[12, 15], upper=[3, 6, 9, 13, 14, 16, 17, 18, 19, 20, 21] + list(range(25, 55)), lower=[0, 1, 2, 4, 5, 7, 8, 10, 11])
JOINTS = PARTS[a.parts]; NF = 6 * len(JOINTS) + (3 if a.parts == "all" else 0)  # features per frame: 6D rotation per modeled joint, plus the root translation for the full body
STREAMS = dict(head=[12, 15, 22, 23, 24], torso=PARTS["upper"], legs=PARTS["lower"])  # --streams: the jaw and eyes go with the head, the root translation with the legs
COLS = [[6 * j + k for j in js for k in range(6)] + ([330, 331, 332] if n == "legs" else []) for n, js in STREAMS.items()]; INV = np.argsort(sum(COLS, [])).tolist()  # feature columns per stream, and the order that puts the streams' outputs back in the 333 layout
assert not a.streams or (a.arch == "wide" and a.parts == "all" and not a.cross_attn and sorted(sum(COLS, [])) == list(range(NF)))
UPF = [6 * JOINTS.index(j) + k for j in (3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21) if j in JOINTS for k in range(6)]  # feature columns of the upper body
PART_JOINTS = {"head": [12, 15], "spine": [3, 6, 9], "arms": [16, 17, 18, 19], "hands": [20, 21]}
STAT_PARTS = [(n, [JOINTS.index(j) for j in js]) for n, js in PART_JOINTS.items() if all(j in JOINTS for j in js)]
STAT_NAMES = [f"{n}_{k}" for n, _ in STAT_PARTS for k in ("speed", "rate_pitch", "swing_pitch", "rate_yaw", "swing_yaw", "rate_roll", "swing_roll", "jitter")]
BODY_J = [JOINTS.index(j) for j in range(1, 22) if j in JOINTS]  # the listen_score body joints that this model covers
STAT_NAMES += ((["still"] if len(BODY_J) > 2 else []) + (["head_regular"] if 15 in JOINTS else [])) if a.trait_stats else []  # trait-shaped: share of still frames (body speed under 0.1 deg per frame), regularity of the head's 1-4 Hz pitch rhythm
POSE_NAMES = ["hands_together", "openness", "hand_height", "lean", "head_pitch", "reach"]
if a.pose_stats: assert all(j in JOINTS for j in range(22)); STAT_NAMES += POSE_NAMES
EVENT_NAMES = ["touch_events", "hand_excursions"]  # no face dial: real listening clips have 0.02 face approaches per clip, p95 zero (event_check.py 2026-11-25)
if a.event_stats: assert a.pose_stats; STAT_NAMES += EVENT_NAMES
if a.side_stats: assert a.pose_stats; STAT_NAMES += ["hand_side"]
NEW_BY_FLAG = dict(event_stats=EVENT_NAMES, side_stats=["hand_side"])  # dials a flag adds, for resuming a checkpoint trained without it
NS = len(STAT_NAMES)  # motion statistics, the ones stats_of measures
DIAL_NAMES = STAT_NAMES + (["valence", "arousal"] if a.emotion else [])
ND = len(DIAL_NAMES) if a.dial_source == "clip" else 6  # dial vector width
def slot(j): return JOINTS.index(j) * 6 if j in JOINTS else None
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if a.pose_stats or a.pen_loss:  # SMPL-X body rest joints and parents for forward kinematics inside the statistics and the penalty
    _m = np.load(a.smplx, allow_pickle=True); _J = (_m["J_regressor"] @ _m["v_template"])[:22]; FK_PAR = _m["kintree_table"][0, :22].astype(int)
    _J[1:] -= _J[FK_PAR[1:]]; FK_OFF = torch.tensor(_J, device=dev).float()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

# ---- pretrained AMUSE ----
_load = torch.load
torch.load = lambda *x, **k: _load(*x, **{**k, "map_location": "cpu"})
repo = I.resolve_repo_root(Path(I.__file__).resolve(), None)
cfg = I.load_config(repo, "base_new.json")
lpdm_dir = I.locate_checkpoint_dir(repo, cfg["TRAIN_PARAM"]["latent_diffusion"]["pretrained_lpdm"], I.is_lpdm_checkpoint_dir, "lpdm")
audio_dir = I.locate_checkpoint_dir(Path(a.audio_root).resolve(), cfg["TRAIN_PARAM"]["latent_diffusion"]["pretrained_ast"], I.is_audio_checkpoint_dir, "audio")
cfg["TRAIN_PARAM"]["latent_diffusion"]["pretrained_lpdm"] = lpdm_dir.name
cfg["TRAIN_PARAM"]["latent_diffusion"]["pretrained_ast"] = audio_dir.name
proc = I.prepare_runtime_root(repo, lpdm_dir, audio_dir, out / ".amuse_runtime")
model, _ = I.build_model(repo, cfg, proc, dev)
vae, den = model.pretrained_vae.vae_base_arch.to(dev), model.denoiser.to(dev)
import diffusers
nsc = model.ldm_cfg["noisy_scheduler"]
PT = "epsilon" if a.pred == "eps" else "sample"
train_sched = diffusers.DDPMScheduler(num_train_timesteps=nsc["num_train_timesteps"], beta_start=nsc["beta_start"], beta_end=nsc["beta_end"],
                                      beta_schedule=nsc["beta_schedule"], variance_type=nsc["variance_type"], clip_sample=nsc["clip_sample"], prediction_type=PT)
sc = model.ldm_cfg["scheduler"]
ddim = diffusers.DDIMScheduler(num_train_timesteps=sc["num_train_timesteps"], beta_start=sc["beta_start"], beta_end=sc["beta_end"], beta_schedule=sc["beta_schedule"],
                               set_alpha_to_one=sc["set_alpha_to_one"], steps_offset=sc["steps_offset"], prediction_type=PT)
def target_of(f, noise): return noise if a.pred == "eps" else f
assert not a.flow or (a.pred == "x0" and a.raw and not a.early and not a.dial_steps)
def draw_t(B): return (torch.sigmoid(torch.randn(B, device=dev)) * 1000).clamp(1, 999) if a.flow else torch.randint(0, nsc["num_train_timesteps"], (B,), device=dev)  # training timesteps
def noised(f, noise, t):  # the denoiser's input at timestep t: diffusion's variance-preserving mix, or with --flow the straight line from the clip to the noise
    if not a.flow: return train_sched.add_noise(f, noise, t)
    w = (t / 1000)[:, None, None]; return (1 - w) * f + w * noise
def snr_of(t):  # signal-to-noise ratio of the noised input at timestep t
    if a.flow: return ((1000 - t) / t) ** 2
    ac = train_sched.alphas_cumprod.to(dev)[t]; return ac / (1 - ac)
LAM_KL = model.ldm_cfg["losses"]["LAMBDA_KL"]
T, D = a.frames, 128

if a.fresh_vae:
    for m in vae.modules():
        if hasattr(m, "reset_parameters"): m.reset_parameters()
if a.latent_tokens != vae.latent_size:
    N = a.latent_tokens; tok = vae.global_motion_token.data; mu, lv = tok[:vae.latent_size], tok[vae.latent_size:]
    rep = lambda t: t.mean(0, keepdim=True).repeat(N, 1) + 0.02 * torch.randn(N, D, device=t.device)
    vae.global_motion_token = nn.Parameter(torch.cat([rep(mu), rep(lv)])); vae.latent_size = N
S = vae.latent_size
if a.raw:  # the denoiser works on the pose sequence itself; new in/out projections, the transformer keeps AMUSE's weights
    den.diffusion_only = True
    den.pose_embd = nn.Linear(333, den.latent_dim).to(dev); den.pose_proj = nn.Linear(den.latent_dim, 333).to(dev)
if a.fresh_den:
    for m in den.modules():
        if hasattr(m, "reset_parameters"): m.reset_parameters()
if a.pre_norm:
    n_pre = 0
    for m in den.modules():
        for attr in ("norm_first", "normalize_before"):
            if hasattr(m, attr): setattr(m, attr, True); n_pre += 1
    print(f"pre-norm set on {n_pre} modules", flush=True)
if a.sine_pe:
    class SinePE(nn.Module):
        def __init__(self, d, n=512):
            super().__init__(); pos = torch.arange(n)[:, None]; div = torch.exp(torch.arange(0, d, 2) * (-np.log(10000.0) / d))
            pe = torch.zeros(n, 1, d); pe[:, 0, 0::2] = torch.sin(pos * div); pe[:, 0, 1::2] = torch.cos(pos * div); self.register_buffer("pe", pe)
        def forward(self, x): return x + self.pe[:x.shape[0]]
    den.query_pos = SinePE(den.latent_dim).to(dev)
N_PEOPLE, PERSON, DIALS = 0, {}, {}
if a.persona:  # training people get indices 1..N, held-out people 0; dials standardized across all people, from their own chunks
    drows = list(csv.DictReader(open(Path(a.ft) / "dials.csv")))
    tr_people = sorted({r["participant"] for r in csv.DictReader(open(Path(a.ft) / "chunks.csv")) if r["split"] == "train"})
    PERSON = {p: i + 1 for i, p in enumerate(tr_people)}; N_PEOPLE = len(tr_people)
    DIALS = {r["participant"]: np.array([float(r["z_" + k]) for k in ("head_speed", "nod_rate", "body_speed", "arm_speed", "stillness", "spine_speed")], np.float32) for r in drows}
    print(f"persona: {N_PEOPLE} training people, dials for {len(DIALS)}", flush=True)
if a.arch == "wide":
    class WideDenoiser(nn.Module):
        """Plain pre-norm transformer encoder over [time, con, emo, sty] + 300 frame tokens, sine positions, x0 or eps out."""
        def __init__(s, d, L, heads=8, nf=NF, link=0, plan=0):
            super().__init__(); s.d = d
            s.inp = nn.Linear(nf, d); s.outp = nn.Linear(d, nf); s.cond = nn.ModuleList([nn.Linear(256, d) for _ in range(3)])
            s.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
            s.both = a.persona and a.persona_mode == "both"; s.np = 4 + a.persona + s.both + a.text + a.still_gate + bool(a.style_code)
            if a.still_gate: s.gate = nn.Embedding(4, d)
            if a.text: s.text = nn.Linear(384, d)
            if a.persona: s.dials = nn.Linear(ND, d)
            if a.frame_audio: s.aud = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d))
            if a.head_plan: s.hp = nn.Linear(12, d); nn.init.zeros_(s.hp.weight); nn.init.zeros_(s.hp.bias)
            if plan: s.pp = nn.Linear(plan, d); nn.init.zeros_(s.pp.weight); nn.init.zeros_(s.pp.bias)  # a body stream's own token plan
            if a.frame_audio: nn.init.zeros_(s.aud[1].weight); nn.init.zeros_(s.aud[1].bias)  # the audio starts at zero, so a checkpoint trained without it is unchanged at the start
            if a.coarse: s.crs = nn.Linear(nf, d)
            if s.both: s.person = nn.Embedding(N_PEOPLE + 1, d)  # person index 0 = unknown or dropped
            if a.style_code: s.cenc = nn.Sequential(nn.Linear(nf, 64), nn.GELU(), nn.Linear(64, 64)); s.cout = nn.Linear(128, a.style_code); s.code = nn.Linear(a.style_code, d)
            pos = torch.arange(T + s.np)[:, None]; div = torch.exp(torch.arange(0, d, 2) * (-np.log(10000.0) / d))
            pe = torch.zeros(T + s.np, d); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div); s.register_buffer("pe", pe)
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True), L)
            if a.cross_attn: s.enc = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, heads, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True), L)
            if link:  # a stream of --streams: one small MLP per layer over the other streams' frame tokens (ParCo's coordination), zero at the start so the streams begin independent
                s.link = nn.ModuleList([nn.Sequential(nn.LayerNorm(link), nn.Linear(link, d), nn.GELU(), nn.Linear(d, d)) for _ in range(L)])
                for m in s.link: nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
        def encode(s, f):  # (B,T,NF) normalized features -> (B, style_code): per-frame features pooled by mean and std over time
            h = s.cenc(f); return s.cout(torch.cat([h.mean(1), h.std(1)], -1))
        def embed(s, sample, timestep, con_hidden, emo_hidden, sty_hidden, lengths=None, person=None, dials=None, frame_audio=None, text=None, gate=None, coarse=None, code=None):  # -> the prefix tokens (list) and the frame tokens, before positions
            B = sample.shape[0]; t = torch.as_tensor(timestep, device=sample.device).expand(B).float()
            half = s.d // 2; fr = torch.exp(-np.log(10000.0) * torch.arange(half, device=sample.device) / half)
            te = s.time(torch.cat([torch.sin(t[:, None] * fr), torch.cos(t[:, None] * fr)], -1))[:, None]
            toks = [te] + [l(c) for l, c in zip(s.cond, (con_hidden, emo_hidden, sty_hidden))]
            if s.both: toks.append(s.person(person)[:, None])
            if a.persona: toks.append(s.dials(dials)[:, None])
            if a.text: toks.append(s.text(text)[:, None])
            if a.still_gate: toks.append(s.gate(gate)[:, None])
            if a.style_code: toks.append(s.code(code)[:, None])
            fr_tok = s.inp(sample) + (s.aud(frame_audio) if a.frame_audio else 0) + (s.crs(coarse) if a.coarse else (s.pp if hasattr(s, "pp") else s.hp)(coarse) if a.head_plan and coarse is not None else 0)
            if a.cond_frames: fr_tok = fr_tok + torch.stack(toks, 0).sum(0)
            return toks, fr_tok
        def forward(s, **k):
            toks, fr_tok = s.embed(**k)
            if a.cross_attn: return (s.outp(s.enc(fr_tok + s.pe[s.np:], torch.cat(toks, 1) + s.pe[:s.np])),)
            x = torch.cat(toks + [fr_tok], 1) + s.pe
            return (s.outp(s.enc(x)[:, s.np:]),)
    class PartDenoiser(nn.Module):
        """--streams: three WideDenoisers (head, torso, legs), each on its own feature columns with its own weights and its own condition and dial layers. Before every layer a stream adds its link MLP of the other two streams' frame tokens, read without gradient: the parts see each other, a part's loss updates only its own stream."""
        def __init__(s, d, L):
            super().__init__(); s.st = nn.ModuleList([WideDenoiser(d, L, nf=len(c), link=2 * d, plan=n) for c, n in zip(COLS, (0, 66 * bool(a.torso_plan), 54 * bool(a.legs_plan)))])
        def encode(s, f): return torch.cat([st.encode(f[..., c]) for st, c in zip(s.st, COLS)], -1)  # one style code per stream, side by side
        def forward(s, sample, coarse=None, code=None, **k):
            n, sc = s.st[0].np, a.style_code
            xs = [st.embed(sample=sample[..., c], coarse=coarse[..., c] if a.coarse else None if not a.head_plan else coarse if not a.plan_add else coarse[..., PSL[i][0]:PSL[i][1]] if i in PSL else None, code=code[:, i * sc:(i + 1) * sc] if sc else None, **k) for i, (st, c) in enumerate(zip(s.st, COLS))]
            xs = [torch.cat(toks + [fr], 1) + st.pe for st, (toks, fr) in zip(s.st, xs)]
            for l in range(len(s.st[0].enc.layers)):
                fr = [x[:, n:].detach() for x in xs]
                xs = [st.enc.layers[l](torch.cat([x[:, :n], x[:, n:] + st.link[l](torch.cat(fr[:i] + fr[i + 1:], -1))], 1)) for i, (st, x) in enumerate(zip(s.st, xs))]
            return (torch.cat([st.outp(x[:, n:]) for st, x in zip(s.st, xs)], -1)[..., INV],)
    den = (PartDenoiser if a.streams else WideDenoiser)(a.width, a.layers).to(dev)
    print(f"wide denoiser: {sum(p.numel() for p in den.parameters()) / 1e6:.1f} M params", flush=True)
for p in list(vae.parameters()) + list(den.parameters()): p.requires_grad = True
if a.head_plan:  # the head vocabulary and the head token generator, frozen
    assert a.streams and not a.coarse and a.dial_source == "clip"; assert not a.plan_add or not (a.energy_loss or a.burst_loss or a.spec_loss or a.dial_loss)
    exec(compile(open(Path(__file__).resolve().parents[1] / "model" / "head_tokens.py").read().split("# ---- models ----")[1].split("# ---- data ----")[0], "head_tokens_models", "exec"))
    hck = torch.load(a.head_plan, map_location=dev); PVQ, PGEN = VQ().to(dev).eval(), Gen().to(dev).eval(); PVQ.load_state_dict(hck["vq"]); PGEN.load_state_dict(hck["gen"]); PLAN_AUD = not hck.get("noaud")
    BODY = []  # (stream, columns, vocabulary, generator) of the body parts with their own token plan
    for i, (n, path) in enumerate((("torso", a.torso_plan), ("legs", a.legs_plan)), 1):
        if path: assert a.plan_add and len(PC[n]) == (66, 54)[i - 1]; k = torch.load(path, map_location=dev); v, g = VQ(len(PC[n]), g=k.get("G", 1)).to(dev).eval(), Gen(env=True, g=k.get("G", 1), envc=k["gen"].get("envc")).to(dev).eval(); v.load_state_dict(k["vq"]); g.load_state_dict(k["gen"]); BODY.append((i, PC[n], v, g))
    PALL, PSL = HC + sum((c for _, c, _, _ in BODY), []), {0: (0, 12)}  # the columns with a plan in the order of the plan's last axis, and each stream's slice of it
    for i, c, _, _ in BODY: PSL[i] = (max(e for _, e in PSL.values()), max(e for _, e in PSL.values()) + len(c))
    for p in [q for m in [PVQ, PGEN] + [m for b in BODY for m in b[2:]] for q in m.parameters()]: p.requires_grad = False
    print("head plan:", a.head_plan, "generator hears the speaker" if PLAN_AUD else "generator without audio", flush=True)

# ---- data ----
ft = Path(a.ft)
rows = list(csv.DictReader(open(ft / "chunks.csv")))
poses = np.load(ft / "chunks_poses.npy", mmap_mode="r")
af = np.load(ft / "audio_feats.npz") if (ft / "audio_feats.npz").exists() else None  # the behavior windows have no partner audio
FA = np.load(ft / "frame_audio.npy", mmap_mode="r") if a.frame_audio or a.head_plan else None
TX = np.load(ft / "text_feats.npy") if a.text and not a.dial_text else None
kinds = set(a.kinds.split(","))
ok = af["has_audio"] if af is not None else np.ones(len(rows), bool)
tr_idx = np.array([int(r["idx"]) for r in rows if r["split"] == "train" and r["kind"] in kinds and ok[int(r["idx"])]])
te_idx = np.array([int(r["idx"]) for r in rows if r["split"] == "test" and r["kind"] in kinds and ok[int(r["idx"])]])
print(f"train chunks {len(tr_idx)}, test chunks {len(te_idx)}, latent tokens {S}, device {dev}", flush=True)
TRANS = torch.tensor([0.0, 1.28, 0.0], device=dev)
FW = torch.ones(NF, device=dev)
for j in (12, 15):
    if slot(j) is not None: FW[slot(j):slot(j) + 6] = a.head_weight  # neck, head

def raw_feats_of(idx):  # chunk indices -> (B,300,NF) 6D rotations of the modeled joints (+ constant root for the full body)
    aa = torch.from_numpy(np.ascontiguousarray(poses[np.sort(idx)][:, :, JOINTS])).to(dev).float()
    r6 = p3d.matrix_to_rotation_6d(p3d.axis_angle_to_matrix(aa)).reshape(len(idx), T, 6 * len(JOINTS))
    return torch.cat([r6, TRANS.expand(len(idx), T, 3)], -1) if a.parts == "all" else r6
MU, SD = torch.zeros(NF, device=dev), torch.ones(NF, device=dev)
if a.norm:  # per-feature standardization from 2000 training chunks; constant features (root, jaw, eyes) keep std 1
    fs = torch.cat([raw_feats_of(tr_idx[i:i + 200]) for i in range(0, min(len(tr_idx), 2000), 200)]).reshape(-1, NF)
    MU, SD = fs.mean(0), fs.std(0); SD = torch.where(SD < 1e-4, torch.ones_like(SD), SD.clamp(min=0.01)); del fs
    print("norm: median feature std %.4f, head std %.4f" % (SD.median().item(), SD[slot(15):slot(15) + 6].mean().item() if slot(15) is not None else float("nan")), flush=True)
def feats_of(idx): return (raw_feats_of(idx) - MU) / SD
PW = torch.ones(NF, device=dev)
for js, w in (((12, 15), a.w_head), ((1, 2, 4, 5, 7, 8, 10, 11), a.w_legs)):
    for j in js:
        if slot(j) is not None: PW[slot(j):slot(j) + 6] = w
PART = a.w_head != 1 or a.w_legs != 1
def still_mask(idx):  # (B,T) frames whose target body speed (joints 1-21 mean geodesic angle per frame) is under 0.1 deg, as in listen_score
    m = p3d.axis_angle_to_matrix(torch.from_numpy(np.ascontiguousarray(poses[np.sort(idx)][:, :, 1:22])).to(dev).float())
    rel = m[:, 1:] @ m[:, :-1].transpose(-1, -2); ang = torch.rad2deg(torch.acos(((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
    s = ang.mean(-1); return torch.cat([s[:, :1], s], 1) < 0.1
GATE = np.full(len(rows), 3, np.int64)
if a.still_gate:
    for i in range(0, len(rows), 256):
        ix = np.arange(i, min(i + 256, len(rows))); GATE[ix] = np.digitize(still_mask(ix).float().mean(1).cpu().numpy(), [0.1, 0.3])
    print("still gate classes:", np.bincount(GATE[tr_idx], minlength=3).tolist(), flush=True)
def coarse_of(f):  # (B,T,NF) -> the part below a.coarse Hz along time, the posture and slow turns the backbone makes; the detail is what is left
    F_ = torch.fft.rfft(f, dim=1); F_[:, int(a.coarse * T / 30) + 1:] = 0; return torch.fft.irfft(F_, n=T, dim=1)
@torch.no_grad()
def plan_of(idx):  # the clip's own moves as the vocabularies say them: head (B,T,12), then the body parts with a plan
    f = feats_of(idx); mv = lambda c: f[..., c] - f[..., c].mean(1, keepdim=True); return torch.cat([PVQ.decode(PVQ.ids_of(mv(HC)))] + [v.decode(v.ids_of(mv(c))) for _, c, v, _ in BODY], -1)
def conds_of(idx, drop, noise=0.0):
    idx = np.sort(idx); c = [torch.from_numpy(af[k][idx]).to(dev)[:, None, :] if af is not None else torch.zeros(len(idx), 1, 256, device=dev) for k in ("con", "emo", "sty")]
    c.append(torch.tensor([PERSON.get(rows[i]["participant"], 0) for i in idx], device=dev))
    c.append(CLIPZ[idx] if a.dial_source == "clip" else torch.from_numpy(np.stack([DIALS.get(rows[i]["participant"], np.zeros(6, np.float32)) for i in idx])).to(dev))
    c.append(torch.from_numpy(np.ascontiguousarray(FA[idx])).to(dev).float() if a.frame_audio else torch.from_numpy(FA[idx].astype(np.float32).reshape(len(idx), NT, HOP, 768).mean(2)).to(dev) if a.head_plan and PLAN_AUD and drop == 0 else torch.zeros(len(idx), 1, 1, device=dev))  # with --head-plan, when sampling: the speaker audio at the token rate, for the head generator
    c.append(TXZ[idx] if a.dial_text else torch.from_numpy(TX[idx]).to(dev) if a.text else torch.zeros(len(idx), 1, device=dev))
    c.append(torch.from_numpy(GATE[idx]).to(dev))
    c.append(coarse_of(feats_of(idx)) if a.coarse else plan_of(idx) if a.head_plan else torch.zeros(len(idx), 1, 1, device=dev))  # never dropped
    c.append(den.encode(feats_of(idx)) * (0.0 if a.code_zero else 1.0) if a.style_code else torch.zeros(len(idx), 1, device=dev))  # the clip's own style code
    if a.no_audio: c[:3] = [torch.zeros_like(x) for x in c[:3]]
    if noise > 0: c[4] = c[4] + noise * torch.randn_like(c[4]) * (c[4].abs().sum(1, keepdim=True) > 0)  # people without dials stay at zero
    if drop > 0:
        if a.dial_drop: c[4] = c[4] * (torch.rand_like(c[4]) >= a.dial_drop)
        keep = lambda shape: (torch.rand(shape, device=dev) >= drop).float()
        c = [x * keep((len(idx), 1, 1)) for x in c[:3]] + [c[3] * keep((len(idx),)).long(), c[4] * keep((len(idx), 1)), c[5] * keep((len(idx), 1, 1)), c[6] * keep((len(idx), 1)),
             torch.where(keep((len(idx),)) > 0, c[7], torch.full_like(c[7], 3)), c[8], c[9] * (torch.rand((len(idx), 1), device=dev) >= a.code_drop).float()]
    return c
def less_plan(f, c):  # --plan-add: what the head plan leaves out, the model's own target
    if not a.plan_add: return f
    f = f.clone(); f[..., PALL] -= c[8]; return f
def kw(c): return dict(person=c[3], dials=c[4], frame_audio=c[5], text=c[6], gate=c[7], coarse=c[8], code=c[9]) if a.arch == "wide" else {}
def fk_of(m):  # rotation matrices (B,T,21,3,3) of joints 1 to 21 -> the global rotations G (list of (B,T,3,3)) and positions P (B,T,22,3), the body in its own frame
    B, T_ = m.shape[:2]; R = torch.cat([torch.eye(3, device=m.device).expand(B, T_, 1, 3, 3), m], 2); G = [R[:, :, 0]]; P = [torch.zeros(B, T_, 3, device=m.device)]
    for j in range(1, 22): G.append(G[FK_PAR[j]] @ R[:, :, j]); P.append(P[FK_PAR[j]] + G[FK_PAR[j]] @ FK_OFF[j])
    return G, torch.stack(P, 2)
def pen_of(x):  # (B,T,NF) normalized features -> penetration, meters a wrist sits closer than 8 cm in front of the spine line while inside the trunk's outline (hips to neck, shoulder half-width plus 3 cm, not behind the back), mean over wrists and frames
    f = x * SD + MU; B = f.shape[0]; _, P = fk_of(p3d.rotation_6d_to_matrix(f[..., :6 * len(JOINTS)].reshape(B, T, len(JOINTS), 6))[:, :, 1:22])
    neck, pelv = P[:, :, 12], P[:, :, 0]; hw = (P[:, :, 16] - P[:, :, 17]).norm(dim=-1) / 2 + 0.03; pen = 0
    for w in (20, 21):
        q = P[:, :, w]; t = (q[..., 1] - pelv[..., 1]) / (neck[..., 1] - pelv[..., 1]).clamp_min(1e-3); dz = q[..., 2] - (pelv + t[..., None] * (neck - pelv))[..., 2]
        inside = ((t > -0.35) & (t < 1.0) & (q[..., 0].abs() < hw) & (dz > -0.12)).float(); pen = pen + (F.relu(0.08 - dz) * inside).mean()
    return pen / 2
def div_of(x):  # rows 2k and 2k+1 are one clip under two noises: mean over four groups of what the eye sees (wrist, elbow and neck positions by forward kinematics, head and neck rotation; time mean removed) of the squared correlation between the pair
    f = x * SD + MU; B = f.shape[0]; r6 = f[..., :6 * len(JOINTS)].reshape(B, T, len(JOINTS), 6); _, P = fk_of(p3d.rotation_6d_to_matrix(r6)[:, :, 1:22]); out = 0
    for g in (P[:, :, [20, 21]], P[:, :, [18, 19]], P[:, :, [12]], r6[:, :, [JOINTS.index(12), JOINTS.index(15)]]):
        g = g.flatten(2); g = (g - g.mean(1, keepdim=True)).flatten(1); out = out + (F.cosine_similarity(g[0::2], g[1::2], dim=1) ** 2).mean()
    return out / 4
ECOLS = [[6 * JOINTS.index(j) + k for j in js if j in JOINTS for k in range(6)] for js in ([12, 15], PARTS["upper"], PARTS["lower"])]
def energy_of(x):  # (B,T,NF) normalized features -> (B,3) motion energy per region: neck and head, torso with arms and hands, legs
    v = F.avg_pool1d(x.transpose(1, 2), 5, 1).diff(dim=2)
    return torch.stack([(v[:, c].pow(2).mean((1, 2)) + 1e-8).sqrt() for c in ECOLS], 1)
def spectrum_of(x):  # (B,T,NF) normalized features -> (B,3,60) log Fourier amplitude per region at 0.1 to 6 Hz (300 frames at 30 fps, bins 1 to 60)
    X = torch.fft.rfft((x - x.mean(1, keepdim=True)).float(), dim=1, norm="ortho").abs().pow(2)[:, 1:61]
    return torch.stack([(X[..., c].mean(-1) + 1e-6).sqrt().log() for c in ECOLS], 1)
def bursts_of(x):  # (B,T,NF) normalized features -> (B,3,windows) motion energy of every half-second window per region, sorted from busiest to stillest
    v = F.avg_pool1d(x.transpose(1, 2), 5, 1).diff(dim=2).pow(2)
    return torch.stack([(F.avg_pool1d(v[:, c].mean(1, keepdim=True), 15, 1)[:, 0] + 1e-6).sqrt() for c in ECOLS], 1).sort(-1, descending=True).values
def wob_of(x):  # (B,T,NF) normalized features -> (B,) wobble in cm: how far the wrists, elbows, neck and a point 10 cm in front of the head sit from their own 7-frame average, root mean square over frames and points (the fast part of the movement, above about 2 Hz)
    f = x * SD + MU; B = f.shape[0]; G, P = fk_of(p3d.rotation_6d_to_matrix(f[..., :6 * len(JOINTS)].reshape(B, T, len(JOINTS), 6))[:, :, 1:22])
    g = torch.cat([P[:, :, [18, 19, 20, 21, 12]], (P[:, :, 15] + 0.1 * G[15][..., 2])[:, :, None]], 2).flatten(2).transpose(1, 2)
    return 100 * ((g - F.avg_pool1d(g, 7, 1, 3, count_include_pad=False)).pow(2).sum(1).mean(1) / 6 + 1e-7).sqrt()
def stats_of(x):  # (B,T,NF) normalized features -> (B, 8*parts): per part the speed (deg per frame), then per axis (pitch, yaw, roll summed over the part's joints) the rate (soft count of 1-4 Hz peaks above 1.5 deg) and swing (p99 of the 1-4 Hz motion, deg), then jitter (share of angle-velocity power above 4 Hz); differentiable
    f = x * SD + MU; B = f.shape[0]; m = p3d.rotation_6d_to_matrix(f[..., :6 * len(JOINTS)].reshape(B, T, len(JOINTS), 6))
    eul = torch.rad2deg(p3d.matrix_to_euler_angles(m, "XYZ"))  # (B,T,J,3)
    k = torch.arange(T // 2 + 1, device=dev) * 30 / T; kv = torch.arange((T - 1) // 2 + 1, device=dev) * 30 / (T - 1); out = []
    gsp = lambda j: torch.rad2deg(2 * torch.asin(((m[:, 1:, j] - m[:, :-1, j]).flatten(-2).norm(dim=-1) / (2 * 2 ** 0.5)).clamp(max=1 - 1e-6)))  # (B,T-1) geodesic angle per frame of joint j, safe at 0
    for _, js in STAT_PARTS:
        sp = sum(gsp(j) for j in js).mean(1)
        e = eul[:, :, js].sum(2); E = torch.fft.rfft(e, dim=1)  # (B,T,3) the part's angles per axis
        band = torch.fft.irfft(E * ((k >= 1) & (k <= 4))[None, :, None], n=T, dim=1).abs()  # (B,T,3) rhythmic motion size per axis
        act = torch.sigmoid((band - 1.5) / 0.3); up = torch.sigmoid((band[:, 1:-1] - band[:, :-2]) / 0.2); dn = torch.sigmoid((band[:, 1:-1] - band[:, 2:]) / 0.2)
        rate = (act[:, 1:-1] * up * dn).sum(1); swing = torch.quantile(band, 0.99, dim=1)  # (B,3) each
        V = torch.fft.rfft(e[:, 1:] - e[:, :-1], dim=1).abs().pow(2).sum(-1); jit = V[:, kv > 4].sum(1) / (V.sum(1) + 1e-9)
        out += [sp, rate[:, 0], swing[:, 0], rate[:, 1], swing[:, 1], rate[:, 2], swing[:, 2], jit]
    if a.trait_stats and len(BODY_J) > 2: out.append(torch.sigmoid((0.1 - torch.stack([gsp(j) for j in BODY_J], -1).mean(-1)) / 0.02).mean(1))  # soft share of frames with body speed under 0.1 deg per frame
    if a.trait_stats and 15 in JOINTS:  # peakiness of the head pitch spectrum in the nod band: evenly spaced nods give one sharp line, bursts a flat band
        hp = eul[:, :, [JOINTS.index(12), JOINTS.index(15)], 0].sum(2); mag = torch.fft.rfft(hp, dim=1).abs()[:, (k >= 1) & (k <= 4)]
        out.append(mag.max(1).values / (mag.mean(1) + 1e-9))
    if a.pose_stats:  # posture and contact from joint positions, the body in its own frame
        G, P = fk_of(m[:, :, 1:22]); d = lambda i, j: (P[:, :, i] - P[:, :, j]).norm(dim=-1)
        out.append(torch.sigmoid((0.15 - d(20, 21)) / 0.02).mean(1))  # share of frames with the wrists within 15 cm
        out.append((d(18, 19) / d(16, 17)).mean(1))  # elbow spread over shoulder width
        out.append(((P[:, :, 20, 1] + P[:, :, 21, 1]) / 2 - P[:, :, 9, 1]).mean(1))  # wrist height over the chest joint, m
        v = P[:, :, 12] - P[:, :, 0]; out.append(torch.rad2deg(torch.atan2(v[..., 2], v[..., 1])).mean(1))  # pelvis-to-neck lean, deg forward
        f = G[15][..., :, 2]; out.append(torch.rad2deg(torch.atan2(-f[..., 1], f[..., 2])).mean(1))  # the head's forward axis in the body frame, deg looking down
        out.append(sum((P[:, :, w] - P[:, :, w].mean(1, keepdim=True)).norm(dim=-1).mean(1) for w in (20, 21)) / 2)  # mean wrist distance from its clip mean, m
        if a.event_stats:  # complete hand movements: soft count of entries into a state, the positive steps of a 9-frame-smoothed gate
            entries = lambda g: F.avg_pool1d(g[:, None], 9, 1, 4)[:, 0].diff(dim=1).clamp_min(0).sum(1)
            out.append(entries(torch.sigmoid((0.15 - d(20, 21)) / 0.02)))  # touches: the wrists come within 15 cm
            out.append(sum(entries(torch.sigmoid(((P[:, :, w] - P[:, :, w].mean(1, keepdim=True)).norm(dim=-1) - 0.08) / 0.01)) for w in (20, 21)))  # excursions: a wrist leaves its resting spot by over 8 cm
        if a.side_stats: out.append(((P[:, :, 20, 0] + P[:, :, 21, 0]) / 2 - P[:, :, 0, 0]).mean(1))  # wrist midpoint to the person's left of the pelvis, m
    return torch.stack(out, 1)
LEVELS = ("very low", "low", "average", "high", "very high")
def sentence_of(z):  # z-scored statistics (one row) -> one plain sentence, five levels per statistic (cuts at -1.5, -0.5, 0.5, 1.5 std)
    lv = lambda v: LEVELS[int(np.digitize(v, [-1.5, -0.5, 0.5, 1.5]))]; parts = []
    for (name, _), zz in zip(STAT_PARTS, np.asarray(z)[:8 * len(STAT_PARTS)].reshape(len(STAT_PARTS), 8)):
        ax = ("nods", "side-to-side turns", "tilts") if name == "head" else ("forward-and-back rocking", "side-to-side swaying", "twisting")
        parts.append(f"The {name} speed is {lv(zz[0])}. " + " ".join(f"The {name} {n} are {lv(zz[1 + 2 * k])} in number and {lv(zz[2 + 2 * k])} in size." for k, n in enumerate(ax)) + f" The {name} jitter is {lv(zz[7])}.")
    return " ".join(parts)
if a.dial_text:
    from transformers import AutoModel, AutoTokenizer
    MLM = "sentence-transformers/all-MiniLM-L6-v2"; mlm_tok, mlm = AutoTokenizer.from_pretrained(MLM), AutoModel.from_pretrained(MLM).eval().to(dev)
    for p_ in mlm.parameters(): p_.requires_grad = False
    @torch.no_grad()
    def embed(sents):  # list of sentences -> (N, 384) unit-length MiniLM mean-pooled embeddings, as amuse_text_feats.py makes them
        out = []
        for i in range(0, len(sents), 256):
            b = mlm_tok(sents[i:i + 256], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
            h = mlm(**b).last_hidden_state; m = b["attention_mask"][..., None].float(); out.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1))
        return torch.cat(out)
dec = nn.Sequential(nn.Linear(len(STAT_NAMES), 256), nn.SiLU(), nn.Linear(256, 384)).to(dev) if a.dec_loss else None  # statistics -> sentence embedding
def dec_loss_of(z, e): return 1 - F.cosine_similarity(dec(z), e).mean()
TXZ = torch.zeros((len(rows), 384), device=dev)  # per chunk: the embedding of its statistics sentence (--dial-text)
TGT = torch.full((len(rows), len(DIAL_NAMES)), float("nan"), device=dev)  # per chunk: the dial-loss target, z-scored; person = the person's mean over their listen chunks, clip = the chunk's own
CLIPZ = torch.zeros((len(rows), ND), device=dev)
EMO = np.full((len(rows), 2), np.nan, np.float32)  # per chunk: mean face-model valence and arousal over the tracker-valid frames (--emotion)
if a.emotion:
    mv = ft / "movement"; cache = {}
    for i, r in enumerate(rows):
        fid = r["file_id"]
        if fid not in cache:
            cache[fid] = tuple(np.load(mv / k / f"{fid}.npy").ravel() for k in ("is_valid", "emotion_valence", "emotion_arousal")) if (mv / "is_valid" / f"{fid}.npy").exists() else None
        if cache[fid] is None: continue
        v, va, ar = cache[fid]; s0 = int(round(float(r["start_s"]) * 30)); ok_ = v[s0:s0 + T] > 0.5
        if ok_.sum() >= T // 2: EMO[i] = [va[s0:s0 + T][ok_].mean(), ar[s0:s0 + T][ok_].mean()]
    del cache
    print(f"emotion: {np.isfinite(EMO[:, 0]).sum()} of {len(rows)} chunks have face-model valence and arousal", flush=True)
EMU, ESD, EW, EB = np.zeros(2, np.float32), np.ones(2, np.float32), None, None
if a.dial_loss or a.dial_source == "clip":
    assert a.arch == "wide" and a.pred == "x0" and (a.persona or a.dial_text)
    per = {}; st_all = torch.zeros((len(rows), len(STAT_NAMES)))
    with torch.no_grad():
        allidx = np.concatenate([tr_idx, te_idx])
        for i in range(0, len(allidx), 200):
            b = np.sort(allidx[i:i + 200]); st = stats_of(feats_of(b)).cpu(); st_all[b] = st
            for j, v in zip(b, st.numpy()): per.setdefault(rows[j]["participant"], []).append(v)
    if a.dial_source == "clip":
        S_ = st_all[allidx].numpy(); base = allidx < (a.stats_rows or len(rows)); TMU, TSD = S_[base].mean(0), S_[base].std(0) + 1e-9
        Z_ = (S_ - TMU) / TSD
        if a.emotion:
            E_ = EMO[allidx]; has = np.isfinite(E_[:, 0]); EMU, ESD = E_[has & base].mean(0), E_[has & base].std(0) + 1e-9; EZ = (E_ - EMU) / ESD
            TGT[allidx] = torch.from_numpy(np.concatenate([Z_, EZ], 1)).to(dev).float(); Z_ = np.concatenate([Z_, np.nan_to_num(EZ)], 1)  # unknown emotion: dial 0, no target
            tr_has = has & base & np.isin(allidx, tr_idx); X_ = np.concatenate([Z_[tr_has, :NS], np.ones((tr_has.sum(), 1))], 1)
            W_ = np.linalg.solve(X_.T @ X_ + 1.0 * np.eye(NS + 1), X_.T @ EZ[tr_has]); EW, EB = W_[:-1], W_[-1]  # ridge: motion statistics -> emotion z
            te_has = has & np.isin(allidx, te_idx); pr = Z_[te_has, :NS] @ EW + EB; r2 = 1 - ((pr - EZ[te_has]) ** 2).mean(0) / EZ[te_has].var(0)
            print("emotion dials: valence %.3f +- %.3f, arousal %.3f +- %.3f; ridge from the motion statistics, held-out R^2 valence %.3f arousal %.3f" % (EMU[0], ESD[0], EMU[1], ESD[1], r2[0], r2[1]), flush=True)
        else: TGT[allidx] = torch.from_numpy(Z_).to(dev).float()
        CLIPZ[allidx] = torch.from_numpy(Z_).to(dev).float()
        print("clip dials:", ", ".join("%s %.3f +- %.3f" % (n, TMU[i], TSD[i]) for i, n in enumerate(STAT_NAMES)), flush=True)
        if a.dial_text:
            sents = [sentence_of(z) for z in CLIPZ[allidx].cpu().numpy()]; TXZ[allidx] = embed(sents)
            print(f"text dials: {len(set(sents))} distinct sentences over {len(sents)} chunks, e.g. {sents[0]!r}", flush=True)
    else:
        per = {p: np.mean(v, 0) for p, v in per.items()}; P_ = np.stack(list(per.values())); TMU, TSD = P_.mean(0), P_.std(0)
        for i, r in enumerate(rows):
            if r["participant"] in per: TGT[i] = torch.from_numpy((per[r["participant"]] - TMU) / TSD).to(dev).float()
        print("dial loss targets: %d people, " % len(per) + ", ".join("%s %.3f +- %.3f" % (n, TMU[i], TSD[i]) for i, n in enumerate(STAT_NAMES)), flush=True)
def dial_loss_of(x0, b, c, given=None, pairs=False):  # z-scored stat error of the clean prediction, on clips whose dials were given (not dropped) and whose person has targets
    tgt = TGT[np.sort(b)]; ok = (c[CK].abs().sum(1) > 0) & ~torch.isnan(tgt[:, :NS]).any(1)
    if pairs: zp = ((stats_of(x0) - torch.from_numpy(TMU).to(dev).float()) / torch.from_numpy(TSD).to(dev).float()).view(-1, 2, NS).mean(1); tgt = tgt[0::2]; ok = ok[0::2]  # rows 2k and 2k+1 are one clip under two noises
    if ok.sum() == 0: return x0.sum() * 0
    z = zp[ok] if pairs else (stats_of(x0[ok]) - torch.from_numpy(TMU).to(dev).float()) / torch.from_numpy(TSD).to(dev).float()
    e = (z - tgt[ok, :NS])[:, :a.dial_nstats or None] ** 2
    if a.pose_weight != 1: e = e * torch.tensor([a.pose_weight if n in POSE_NAMES + ["hand_side"] else 1.0 for n in STAT_NAMES], device=dev)[:e.shape[1]]
    loss = e.mean() if given is None else (e * given[ok, :e.shape[1]]).sum() / given[ok, :e.shape[1]].sum().clamp_min(1)  # only the dials the sample was given
    if a.emo_loss:  # the generated motion read as emotion through the ridge, against the clip's own valence and arousal where known
        te = tgt[ok, NS:]; has = ~torch.isnan(te).any(1)
        if has.sum() > 0: loss = loss + a.emo_loss * ((z[has] @ torch.from_numpy(EW).to(dev).float() + torch.from_numpy(EB).to(dev).float() - te[has]) ** 2).mean()
    return loss
ID6 = torch.tensor([1.0, 0, 0, 0, 1, 0], device=dev)  # identity rotation in 6D
def to_aa(f, fill=None):  # (B,300,NF) -> (B,300,55,3) axis-angle numpy; joints the model does not cover come from fill (B,300,55,3 axis-angle) or stay at identity
    f = f * SD + MU; B = f.shape[0]
    full = ID6.expand(B, T, 55, 6).clone(); full[:, :, JOINTS] = f[..., :6 * len(JOINTS)].reshape(B, T, len(JOINTS), 6)
    aa = p3d.matrix_to_axis_angle(p3d.rotation_6d_to_matrix(full)).cpu().numpy()
    if fill is not None:
        others = [j for j in range(55) if j not in JOINTS]; aa[:, :, others] = fill[:, :, others]
    return aa
def decode(z, B):
    r = vae.decode(z=z, lengths=[T] * B)
    return r if r.shape[0] == B else r.permute(1, 0, 2)

EARLY = {}
def den_at(t):  # the denoiser for this sampling timestep: with --early, a second checkpoint's denoiser takes the steps at --early-t and above (loaded on first use, dials it does not know get zero columns as on resume; the conditions are still encoded by the loaded model)
    if not a.early: return den
    if not EARLY:
        ck2 = torch.load(a.early, map_location=dev); d2 = copy.deepcopy(den); cur = den.state_dict(); sd2 = {k: v for k, v in ck2["denoiser"].items() if k != "pe"}
        if "dials.weight" in sd2 and sd2["dials.weight"].shape != cur["dials.weight"].shape:
            old = [n for n in DIAL_NAMES if not any(n in names and not ck2["args"].get(flag) for flag, names in NEW_BY_FLAG.items())]
            w = torch.zeros_like(cur["dials.weight"]); w[:, [DIAL_NAMES.index(n) for n in old]] = sd2["dials.weight"].to(w); sd2["dials.weight"] = w
        print("early model:", a.early, "from timestep", a.early_t, "missing", d2.load_state_dict(sd2, strict=False).missing_keys, flush=True); EARLY["m"] = d2.eval()
    return EARLY["m"] if float(t) >= a.early_t else den
@torch.no_grad()
def sample(conds, B, guidance):
    sched = ddim; sched.set_timesteps(a.steps or model.num_inference_timesteps)
    z = torch.randn((B, T, NF) if a.raw else (B, S, D), device=dev) * sched.init_noise_sigma
    if a.head_plan and not a.plan_real: conds = list(conds); au = conds[5] if PLAN_AUD else torch.zeros(B, NT, 768, device=dev); hp = PVQ.decode(gen_tokens(PGEN, au, conds[4])); conds[8] = torch.cat([hp] + [v.decode(gen_tokens(g, au, conds[4] * a.body_dials, w=a.body_w or None, env=env_of(hp) * a.head_link)) for _, _, v, g in BODY], -1)  # head first: the head generator draws this clip's head moves from the audio and the dials
    if a.torso_gain != 1 and a.head_plan and not a.plan_real and a.torso_plan: conds[8] = torch.cat([conds[8][..., :12], conds[8][..., 12:78] * a.torso_gain, conds[8][..., 78:]], -1)
    if (a.plan_smooth or a.head_smooth) and a.head_plan and not a.plan_real:
        def blur(x, sg):  # Gaussian along time, edges repeated
            if not sg or not x.shape[-1]: return x
            r = int(3 * sg + 1); k = torch.exp(-torch.arange(-r, r + 1, device=dev).float() ** 2 / (2 * sg ** 2))
            return F.conv1d(F.pad(x.transpose(1, 2), (r, r), mode="replicate").reshape(-1, 1, T + 2 * r), (k / k.sum())[None, None]).reshape(B, -1, T).transpose(1, 2)
        conds[8] = torch.cat([blur(conds[8][..., :12], a.head_smooth), blur(conds[8][..., 12:], a.plan_smooth)], -1)
    zero = [torch.zeros_like(c) for c in conds]; zero[7] = torch.full_like(conds[7], 3); zero[8] = conds[8]  # the unconditioned gate is "unknown", not the busiest class
    if a.audio_guidance: zero = [torch.zeros_like(c) if i in (0, 1, 2, 5) else c for i, c in enumerate(conds)]; guidance = a.audio_guidance
    ts = sched.timesteps.to(dev)
    if a.flow: ts = torch.linspace(999, 0, len(ts) + 1, device=dev)[:-1]
    for i, t in enumerate(ts):
        dn = den_at(t)
        e_c = dn(sample=z, timestep=t, con_hidden=conds[0], emo_hidden=conds[1], sty_hidden=conds[2], lengths=[T] * B, **kw(conds))[0]
        e_u = dn(sample=z, timestep=t, con_hidden=zero[0], emo_hidden=zero[1], sty_hidden=zero[2], lengths=[T] * B, **kw(zero))[0]
        if a.flow: x0f = e_u + guidance * (e_c - e_u); z = x0f + (ts[i + 1] / t if i + 1 < len(ts) else 0) * (z - x0f)  # an Euler step along the straight line: the noise share shrinks from this timestep's to the next one's
        else: out = sched.step(e_u + guidance * (e_c - e_u), t, z, eta=model.eta if a.eta < 0 else a.eta); z = out.prev_sample; x0f = out.pred_original_sample
        if a.dial_guide and float(t) < a.dial_guide_t:  # dial guidance: each sample's own clean prediction is moved down the gradient of its own dial error (the z-scored statistics against the dials it was given), a Polyak step of size --dial-guide capped in size; nothing is trained, so every sample keeps the path its noise gave it
            with torch.enable_grad():
                x0 = x0f.detach().requires_grad_(True); xr = x0
                if a.plan_add: pp = torch.zeros_like(x0); pp[..., PALL] = conds[8]; x0 = x0 + pp  # the pose the statistics and the penalty read: the model's columns plus the token plans
                e = ((stats_of(x0) - torch.from_numpy(TMU).to(dev).float()) / torch.from_numpy(TSD).to(dev).float() - conds[4][:, :NS]) ** 2
                if a.dial_guide_pose: e = e * torch.tensor([1.0 if n in POSE_NAMES + ["hand_side"] else 0.0 for n in STAT_NAMES], device=dev)  # posture only: the movement dials' gradients are fast shaking, the posture dials' are a shift of the whole clip
                elif a.pose_weight != 1: e = e * torch.tensor([a.pose_weight if n in POSE_NAMES + ["hand_side"] else 1.0 for n in STAT_NAMES], device=dev)
                L = e.sum(1)
                if a.dial_guide_pen: L = L + a.dial_guide_pen * torch.stack([pen_of(x0[k:k + 1]) for k in range(B)])  # the penetration measure of the training penalty, per sample, so a posture is not reached through the trunk
                g = torch.autograd.grad(L.sum(), xr)[0]
            d = a.dial_guide * (L / g.flatten(1).pow(2).sum(1).clamp_min(1e-12))[:, None, None] * g; d = torch.nan_to_num(d * (a.dial_guide_cap / d.flatten(1).pow(2).mean(1).sqrt().clamp_min(a.dial_guide_cap))[:, None, None])
            x0f = x0f - d
            if i + 1 < len(ts): z = z - ((1 - ts[i + 1] / 1000) if a.flow else sched.alphas_cumprod.to(dev)[ts[i + 1]].sqrt()) * d
        if a.early and a.early_smooth and float(t) >= a.early_t and i + 1 < len(ts) and float(ts[i + 1]) < a.early_t:  # the hand-over: the second model's clean prediction is low-passed inside the sample it passes on, so its fast shaking is gone before the loaded model's steps add their own detail
            x0 = out.pred_original_sample; X = torch.fft.rfft(x0, dim=1); X[:, int(a.early_smooth * T / 30) + 1:] = 0; z = z + sched.alphas_cumprod.to(dev)[ts[i + 1]].sqrt() * (torch.fft.irfft(X, n=T, dim=1) - x0)
    if a.pred == "x0" and a.final == "x0": z = x0f  # the clean prediction, not the last step's sample with its residual noise
    if a.smooth and a.raw: Z = torch.fft.rfft(z, dim=1); Z[:, int(a.smooth * T / 30) + 1:] = 0; z = torch.fft.irfft(Z, n=T, dim=1)
    if a.plan_add: z = z.clone(); z[..., PALL] += conds[8]  # the planned head moves at full size, on the posture and detail the model drew
    return z if a.raw else decode(z.permute(1, 0, 2), B)

def short_sample(conds, B, steps):  # a few DDIM steps from noise with gradients kept, the clean prediction of the last step, like sample() with --final x0
    sched = ddim; sched.set_timesteps(steps); z = torch.randn((B, T, NF), device=dev) * sched.init_noise_sigma
    if a.dial_pairs: den.eval()  # dropout off, as when sampling: the starting noise has to be the only thing that makes a pair differ
    for i, t in enumerate(sched.timesteps.to(dev)):
        with torch.set_grad_enabled(not a.dial_last or i >= steps - a.dial_last):  # with --dial-last the noisy first steps run without gradient, so the losses on the sample only teach the last steps
            e = den(sample=z, timestep=t, con_hidden=conds[0], emo_hidden=conds[1], sty_hidden=conds[2], lengths=[T] * B, **kw(conds))[0]
            out = sched.step(e, t, z, eta=model.eta if a.eta < 0 else a.eta); z = out.prev_sample
    if a.dial_pairs: den.train()
    return out.pred_original_sample

def head_metrics(g, r):  # per-chunk numpy (300,55,3): body joint error, head speed correlation
    err = np.degrees((R.from_rotvec(g[:, :22].reshape(-1, 3)) * R.from_rotvec(r[:, :22].reshape(-1, 3)).inv()).magnitude()).mean()
    sp = lambda x: np.degrees((R.from_rotvec(x[1:]) * R.from_rotvec(x[:-1]).inv()).magnitude())
    hg, hr = sp(g[:, 15]) + sp(g[:, 12]), sp(r[:, 15]) + sp(r[:, 12])
    return float(err), float(np.corrcoef(hg, hr)[0, 1]), float(hr.mean() / max(hg.mean(), 1e-6))

@torch.no_grad()
def evaluate(n=256):
    vae.eval(); den.eval(); idx = te_idx[:n]; m = dict(rec=0.0, diff=0.0, diff_shuf=0.0, dial=0.0, dial_shuf=0.0, joint_err=[], head_corr=[], head_ratio=[])
    for i in range(0, len(idx), a.batch):
        b = idx[i:i + a.batch]; f = feats_of(b); B = len(b)
        if a.raw:  # no VAE: diffusion loss on the poses, and generated samples against the real chunk for the first batches
            noise = torch.randn_like(f); t = draw_t(B); c = conds_of(b, 0.0); fr = f; f = less_plan(f, c)
            pred = den(sample=noised(f, noise, t), timestep=t, con_hidden=c[0], emo_hidden=c[1], sty_hidden=c[2], lengths=[T] * B, **kw(c))[0]
            m["diff"] += F.mse_loss(pred, target_of(f, noise)).item() * B
            if a.persona or a.dial_text:  # the same loss with every clip given another clip's dials (or sentence): equal to diff means they are ignored
                c2 = list(c); c2[CK] = c[CK].roll(1, 0)
                pred2 = den(sample=noised(f, noise, t), timestep=t, con_hidden=c[0], emo_hidden=c[1], sty_hidden=c[2], lengths=[T] * B, **kw(c2))[0]
                m["diff_shuf"] += F.mse_loss(pred2, target_of(f, noise)).item() * B
                if a.dial_loss: m["dial"] += dial_loss_of(pred, b, c).item() * B; m["dial_shuf"] += dial_loss_of(pred2, b, c).item() * B
            if i < 2 * a.batch:
                for g, r in zip(to_aa(fr), to_aa(sample(c, B, a.guidance))):
                    e, hc, hr = head_metrics(g, r); m["joint_err"].append(e); m["head_corr"].append(hc); m["head_ratio"].append(hr)
            continue
        z, dist = vae.encode(features=f, lengths=[T] * B); rst = decode(dist.loc, B)
        m["rec"] += F.mse_loss(rst, f, reduction="sum").item() / f.numel() * B
        zl = dist.loc.permute(1, 0, 2); noise = torch.randn_like(zl); t = torch.randint(0, nsc["num_train_timesteps"], (B,), device=dev)
        c = conds_of(b, 0.0)
        pred = den(sample=train_sched.add_noise(zl, noise, t), timestep=t, con_hidden=c[0], emo_hidden=c[1], sty_hidden=c[2], lengths=[T] * B)[0]
        m["diff"] += F.mse_loss(pred, noise).item() * B
        for g, r in zip(to_aa(f), to_aa(rst)):
            e, hc, hr = head_metrics(g, r); m["joint_err"].append(e); m["head_corr"].append(hc); m["head_ratio"].append(hr)
    vae.train(); den.train()
    return dict(rec=m["rec"] / len(idx), diff=m["diff"] / len(idx), diff_shuf=m["diff_shuf"] / len(idx), dial=m["dial"] / len(idx), dial_shuf=m["dial_shuf"] / len(idx), joint_err=float(np.mean(m["joint_err"])), head_corr=float(np.nanmean(m["head_corr"])), head_ratio=float(np.mean(m["head_ratio"])))

def save(path, epoch):
    torch.save(dict(vae=vae.state_dict(), denoiser=(ema if a.ema else den).state_dict(), dec=dec.state_dict() if dec else None, latent_tokens=S, raw=a.raw, epoch=epoch, args=vars(a), mu=MU.cpu(), sd=SD.cpu(), person=PERSON), path)

# ---- demo ----
if a.demo:
    torch.set_grad_enabled(False)
    ck = torch.load(a.demo); vae.load_state_dict(ck["vae"]); den.load_state_dict(ck["denoiser"]); vae.eval(); den.eval()
    idx = te_idx[::max(1, len(te_idx) // a.demo_n)][:a.demo_n]; f = feats_of(idx); B = len(idx)  # spread over held-out people
    gen = sample(conds_of(idx, 0.0), B, a.guidance); rec = f if a.raw else decode(vae.encode(features=f, lengths=[T] * B)[1].loc, B)
    full = poses[np.sort(idx)].astype(np.float32)  # the real clip, every joint
    for name, arr in (("gt", full), ("rec", to_aa(rec, full)), ("gen", to_aa(gen, full))):
        for k, i in enumerate(np.sort(idx)):
            r = rows[i]
            np.savez(out / f"{r['file_id']}_{int(float(r['start_s'])):04d}_{name}.npz", betas=np.zeros(300, np.float32), poses=arr[k].reshape(T, 165).astype(np.float32),
                     expressions=np.zeros((T, 100), np.float32), trans=np.tile([0, 1.28, 0], (T, 1)).astype(np.float32), model="smplx2020", gender="neutral", mocap_frame_rate=30)
    ms = [head_metrics(g, r) for g, r in zip(to_aa(f), to_aa(gen))]
    print("gen vs gt: joint_err %.1f deg, head_corr %.2f, head_ratio %.2f" % tuple(np.nanmean(ms, 0)), "DEMO_DONE", flush=True)
    sys.exit()

# ---- train ----
opt = torch.optim.AdamW((list(den.parameters()) if a.raw else list(vae.parameters()) + list(den.parameters())) + (list(dec.parameters()) if dec else []), lr=a.lr)
start = 0
if a.resume:
    ck = torch.load(a.resume); vae.load_state_dict(ck["vae"]); start = ck["epoch"] + 1
    sd_ = {k: v for k, v in ck["denoiser"].items() if k != "pe"}
    cur = den.state_dict(); sd_ = {k: v for k, v in sd_.items() if k not in cur or cur[k].shape == v.shape}  # a parts model resumed from the full body drops its in/out layers
    if a.cross_attn and not ck["args"].get("cross_attn"): sd_ = {k.replace(".norm2.", ".norm3."): v for k, v in sd_.items()}  # encoder FFN norm is the decoder's norm3; cross-attention starts fresh
    old = [n for n in DIAL_NAMES if not any(n in names and not ck["args"].get(flag) for flag, names in NEW_BY_FLAG.items())]
    if "dials.weight" in ck["denoiser"] and "dials.weight" not in sd_ and ck["denoiser"]["dials.weight"].shape[1] == len(old) and a.dial_source == "clip":  # dials were added: keep the columns of the ones the checkpoint knows, the new ones start at zero
        w = torch.zeros_like(cur["dials.weight"]); w[:, [DIAL_NAMES.index(n) for n in old]] = ck["denoiser"]["dials.weight"].to(w); sd_["dials.weight"] = w; sd_["dials.bias"] = ck["denoiser"]["dials.bias"]
        print("resume: dial columns kept for", len(old), "dials, new:", [n for n in DIAL_NAMES if n not in old], flush=True)
    if a.streams and not any(k.startswith("st.") for k in sd_):  # a whole-body checkpoint: every stream starts as a copy of it, the layers that touch the pose features cut to the stream's own columns; the link layers start at zero
        sd_ = {f"st.{i}.{k}": v[:, c] if k in ("inp.weight", "cenc.0.weight", "crs.weight") else v[c] if k in ("outp.weight", "outp.bias") else v for i, c in enumerate(COLS) for k, v in sd_.items()}
        print("resume: three streams copied from a whole-body checkpoint", flush=True)
    miss = den.load_state_dict(sd_, strict=False).missing_keys
    if miss: print("resume: new modules", sorted({k.split(".")[0] for k in miss}), flush=True)
ema = copy.deepcopy(den) if a.ema else None
log = open(out / "log.jsonl", "a")
print("before:", json.dumps(evaluate()), flush=True)
step = 0
for epoch in range(start, a.epochs):
    t0 = time.time(); perm = np.random.permutation(tr_idx); agg = dict(rec=0.0, kl=0.0, diff=0.0, dial=0.0, pen=0.0, pen_real=0.0, div=0.0, wob=0.0, wob_real=0.0, energy=0.0, burst=0.0, spec=0.0, gn=0.0, gn_max=0.0, n=0)
    for i in range(0, len(perm) - a.batch + 1, a.batch):
        b = perm[i:i + a.batch]; f = feats_of(b); B = len(b)
        if a.raw:
            noise = torch.randn_like(f); t = draw_t(B); c = conds_of(b, a.cond_drop, a.dial_noise); f = less_plan(f, c)
            pred = den(sample=noised(f, noise, t), timestep=t, con_hidden=c[0], emo_hidden=c[1], sty_hidden=c[2], lengths=[T] * B, **kw(c))[0]
            assert pred.shape == f.shape, pred.shape
            if a.streams and a.max_steps and step == 0:  # smoke run: a loss on the head columns alone must reach no weight of the torso and legs streams
                gs = torch.autograd.grad(pred[..., COLS[0]].pow(2).sum(), [q for st in den.st[1:] for q in st.parameters()], retain_graph=True, allow_unused=True)
                assert all(g is None or not g.any() for g in gs); print("streams: head loss reaches no torso or legs weight", flush=True)
            tgt = target_of(f, noise); diff = F.mse_loss(pred, tgt)
            if a.min_snr > 0 or a.still_weight != 1 or PART:
                e = (F.mse_loss(pred, tgt, reduction="none") * PW).mean(-1)  # (B,T), per-feature part weights
                if a.still_weight != 1: e = e * (1 + (a.still_weight - 1) * still_mask(b).float())
                e = e.mean(1)
                if a.min_snr > 0:
                    snr = snr_of(t); e = e * snr.clamp(a.snr_floor or None, a.min_snr) / (snr if a.pred == "eps" else 1)
                diff = e.mean()
            if a.vel_weight: diff = diff + a.vel_weight * F.mse_loss(pred[:, 1:] - pred[:, :-1], tgt[:, 1:] - tgt[:, :-1])
            loss = diff
            if a.energy_loss:
                assert a.pred == "x0" and a.parts == "all"; er, eg = energy_of(f), energy_of(pred)
                en = ((F.relu(0.9 * er - eg) + (F.relu(eg - a.energy_cap * er) if a.energy_cap else 0)).sum(1) * (snr_of(t).clamp(max=a.energy_snr) / a.energy_snr if a.energy_snr else 1)).mean(); loss = loss + a.energy_loss * en; agg["energy"] += en.item()
                if step == 0: print("energy per region (head, torso, legs): real", [round(v, 4) for v in er.mean(0).tolist()], "predicted", [round(v, 4) for v in eg.mean(0).tolist()], "loss", round(en.item(), 4), "diff", round(diff.item(), 4), flush=True)
            if a.burst_loss:
                assert a.pred == "x0" and a.parts == "all"; bl = (bursts_of(pred) - bursts_of(f)).abs().mean(-1).sum(1).mean(); loss = loss + a.burst_loss * bl; agg["burst"] += bl.item()
                if step == 0: print("burst loss", round(bl.item(), 4), "diff", round(diff.item(), 4), flush=True)
            if a.spec_loss:
                assert a.pred == "x0" and a.parts == "all" and f.shape[1] == 300; sr, sg = spectrum_of(f), spectrum_of(pred); sl = (sg - sr).abs().mean(-1).sum(1).mean(); loss = loss + a.spec_loss * sl; agg["spec"] += sl.item()
                if step == 0: print("spectrum, head log amplitude at 0.5, 1, 2, 4 Hz: real", [round(v, 2) for v in sr[:, 0, [4, 9, 19, 39]].mean(0).tolist()], "predicted", [round(v, 2) for v in sg[:, 0, [4, 9, 19, 39]].mean(0).tolist()], "loss", round(sl.item(), 4), "diff", round(diff.item(), 4), flush=True)
            if a.dial_loss:
                if a.dial_steps:
                    b8 = np.sort(b)[:a.dial_batch]
                    if a.dial_pairs: b8 = np.repeat(b8[:a.dial_batch // 2], 2)
                    c8 = conds_of(b8, 0.0, a.dial_noise); given = None
                    if a.dial_pairs and a.style_code: c8[9] = c8[9] * (torch.rand((len(b8) // 2, 1), device=dev) >= a.code_drop).float().repeat_interleave(2, 0)  # half the pairs without the style code, as the personas are sampled
                    if a.dial_drop: given = (torch.rand_like(c8[4]) >= a.dial_drop).float(); given[:, 0] = 1; c8[4] = c8[4] * given  # one dial always stays so the clip counts as given
                    x8 = short_sample(c8, len(b8), a.dial_steps); dl = dial_loss_of(x8, b8, c8, given, a.dial_pairs)
                    if a.div_loss:
                        dv = div_of(x8)
                        loss = loss + a.div_loss * dv; agg["div"] += dv.item()
                    if a.wob_loss:
                        with torch.no_grad(): wr = wob_of(feats_of(b8))
                        wg = wob_of(x8); loss = loss + a.wob_loss * F.relu(wg - wr).mean(); agg["wob"] += wg.mean().item(); agg["wob_real"] += wr.mean().item()
                    if a.pen_loss:
                        pl = pen_of(x8); loss = loss + a.pen_loss * pl; agg["pen"] += pl.item()
                        with torch.no_grad(): agg["pen_real"] += pen_of(feats_of(b8)).item()
                    if dec:  # the real clips' statistics decode to their sentence; the generated clips' statistics decode to the sentence they were given
                        zg = (stats_of(x8) - torch.from_numpy(TMU).to(dev).float()) / torch.from_numpy(TSD).to(dev).float()
                        loss = loss + a.dec_loss * (dec_loss_of(TGT[b8], c8[6]) + dec_loss_of(zg, c8[6]))
                else: dl = dial_loss_of(pred, b, c)
                loss = loss + a.dial_loss * dl; agg["dial"] += dl.item()
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(den.parameters(), a.clip or float("inf")); agg["gn"] += min(gn.item(), 1e6); agg["gn_max"] = max(agg["gn_max"], gn.item())
            if not torch.isfinite(gn):  # a non-finite gradient is dropped and counted, the weights stay finite
                agg["skip"] = agg.get("skip", 0) + 1; opt.zero_grad(set_to_none=True); print(f"ep {epoch} step {step}: non-finite gradient, step skipped ({agg['skip']} this epoch)", flush=True); continue
            opt.step()
            if a.ema:
                with torch.no_grad():
                    for e, p in zip(ema.parameters(), den.parameters()): e.lerp_(p, 1 - a.ema)
            agg["diff"] += diff.item(); agg["n"] += 1; step += 1
            if step % 100 == 0: print(f"ep {epoch} step {step} diff {diff.item():.4f} gn {gn.item():.2f} max {agg['gn_max']:.1f} {time.time() - t0:.0f}s", flush=True)
            if a.max_steps and step >= a.max_steps: print(f"{a.max_steps} steps in {time.time() - t0:.1f}s, gradient norm mean {agg['gn'] / agg['n']:.2f} max {agg['gn_max']:.1f}", flush=True); sys.exit()
            continue
        z, dist = vae.encode(features=f, lengths=[T] * B)
        rst = decode(z, B)
        rec = (F.mse_loss(rst, f, reduction="none") * FW).mean()
        if a.vel_weight: rec = rec + a.vel_weight * (F.mse_loss(rst[:, 1:] - rst[:, :-1], f[:, 1:] - f[:, :-1], reduction="none") * FW).mean()
        kl = torch.distributions.kl_divergence(dist, torch.distributions.Normal(torch.zeros_like(dist.loc), torch.ones_like(dist.scale))).mean()
        zl = z.detach().permute(1, 0, 2); noise = torch.randn_like(zl); t = torch.randint(0, nsc["num_train_timesteps"], (B,), device=dev)
        c = conds_of(b, a.cond_drop)
        pred = den(sample=train_sched.add_noise(zl, noise, t), timestep=t, con_hidden=c[0], emo_hidden=c[1], sty_hidden=c[2], lengths=[T] * B)[0]
        diff = F.mse_loss(pred, noise)
        loss = rec + LAM_KL * kl + diff
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        agg["rec"] += rec.item(); agg["kl"] += kl.item(); agg["diff"] += diff.item(); agg["n"] += 1; step += 1
        if step % 100 == 0: print(f"ep {epoch} step {step} rec {rec.item():.5f} kl {kl.item():.3f} diff {diff.item():.4f} {time.time() - t0:.0f}s", flush=True)
        if a.max_steps and step >= a.max_steps: print(f"{a.max_steps} steps in {time.time() - t0:.1f}s, {len(tr_idx) // a.batch} steps per epoch", flush=True); sys.exit()
    ev = evaluate(); rec_ = {k: agg[k] / max(agg["n"], 1) for k in ("rec", "kl", "diff", "dial", "pen", "pen_real", "div", "wob", "wob_real", "energy", "burst", "spec", "gn")}; rec_["gn_max"] = agg["gn_max"]
    line = dict(epoch=epoch, time_s=round(time.time() - t0), train=rec_, test=ev); log.write(json.dumps(line) + "\n"); log.flush()
    print(json.dumps(line), flush=True)
    save(out / "last.pt", epoch)
    if epoch % a.save_every == a.save_every - 1: save(out / f"epoch{epoch:03d}.pt", epoch)
print("TRAIN_DONE", flush=True)
