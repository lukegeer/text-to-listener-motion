# Scripts

This folder is a uv project (`uv init --app` once; `uv add <dep>`; run with `uv run`). Small one-offs may use PEP 723 inline metadata instead. Exploration lives in `notebooks/`; anything cited is promoted to `analyses/` with arguments before `/report` runs it.

| Script | Purpose | Run |
|---|---|---|
| `lib/` | shared loaders, metrics, plotting style (`style.mplstyle`) | imported |
| `analyses/behavior_vocab.py` | rank and group the body behaviors in Seamless's 3P-V annotations into family / group / subgroup | `uv run analyses/behavior_vocab.py --extracted ~/Documents/research/backbone_data/seamless_3pv_extracted --out ../docs/reports/<date>-behavior-vocabulary/` |
| `analyses/skeleton_check.py` | pose one Seamless recording's SMPL-H angles into joint positions and plot fingertip-to-face distance against its 3P-V moments | `uv run analyses/skeleton_check.py --pose-dir <seamless_pose/file_id> --annotations <3P-V/file_id.json> --model <SMPLX_NEUTRAL.npz> --moment <start_ts> --out <dir>` |
| `analyses/face_touch_alignment.py` | every annotated face touch vs the skeleton: closest fingertip-to-face distance in the window, onset timing, random-window control | `uv run analyses/face_touch_alignment.py --out ../docs/reports/<date>-skeleton-alignment/` (`--smoke`: 10 recordings) |
| `analyses/head_alignment.py` | every annotated nod and head turn vs the skeleton: head pitch and yaw range relative to the torso in the window, peak-speed timing, random-window control | `uv run analyses/head_alignment.py --out ../docs/reports/<date>-head-alignment/` (`--smoke`: 10 recordings) |
