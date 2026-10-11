# Scripts

This folder is a uv project (`uv init --app` once; `uv add <dep>`; run with `uv run`). Small one-offs may use PEP 723 inline metadata instead. Exploration lives in `notebooks/`; anything cited is promoted to `analyses/` with arguments before `/report` runs it.

| Script | Purpose | Run |
|---|---|---|
| `lib/` | shared loaders, metrics, plotting style (`style.mplstyle`) | imported |
| `analyses/behavior_vocab.py` | rank and group the body behaviors in Seamless's 3P-V annotations into family / group / subgroup | `uv run analyses/behavior_vocab.py --extracted ~/Documents/research/backbone_data/seamless_3pv_extracted --out ../docs/reports/<date>-behavior-vocabulary/` |
| `analyses/skeleton_check.py` | pose one Seamless recording's SMPL-H angles into joint positions and plot fingertip-to-face distance against its 3P-V moments | `uv run analyses/skeleton_check.py --pose-dir <seamless_pose/file_id> --annotations <3P-V/file_id.json> --model <SMPLX_NEUTRAL.npz> --moment <start_ts> --out <dir>` |
| `analyses/face_touch_alignment.py` | every annotated face touch vs the skeleton: closest fingertip-to-face distance in the window, onset timing, random-window control | `uv run analyses/face_touch_alignment.py --out ../docs/reports/<date>-skeleton-alignment/` (`--smoke`: 10 recordings) |
| `analyses/head_alignment.py` | every annotated nod and head turn vs the skeleton: head pitch and yaw range relative to the torso in the window, peak-speed timing, random-window control | `uv run analyses/head_alignment.py --out ../docs/reports/<date>-head-alignment/` (`--smoke`: 10 recordings) |
| `analyses/build_windows.py` | the pose-window dataset: every annotated moment plus still and masked negatives, 366 float16 per frame (angles + 70 joint positions), labels, geometric side and target, split by participant; caches posed joints under seamless_joints/ | `uv run analyses/build_windows.py --out ~/Documents/research/backbone_data/seamless_windows/` (`--smoke`: 3 recordings) |
| `analyses/render_strips.py` | draw pose windows from the labeling dataset as 8-frame stick-figure strips (front and side) or 10 fps GIFs | `uv run analyses/render_strips.py --ids <window_id ...> [--gif] --out <dir>` |
| `analyses/mask_check.py` | blind check of the nothing-notable mask: sample masked and annotated windows, render GIFs under neutral names with a local checklist page and key.csv; score the exported marks | `uv run analyses/mask_check.py --make --out ../docs/reports/<date>-mask-check/`; `--score <marks.csv>` |
| `analyses/train_labeler.py` | the small motion labeler: length-invariant window features, one gradient-boosted classifier per category, 5-fold CV by participant plus the held-out test people, per-category precision/recall/AP, models to seamless data folder | `uv run analyses/train_labeler.py --out ../docs/reports/<date>-labeler/` (`--smoke`: 500 windows, 3 categories) |
