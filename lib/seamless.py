"""Shared bits for the Seamless Interaction alignment analyses."""
import json, math
from pathlib import Path

import numpy as np

D = Path("~/Documents/research/backbone_data").expanduser()
FPS = 30
PAD = 5  # s searched either side of an annotated window


def wilson(k, n, z=1.96):
    if n == 0:
        return [math.nan, math.nan]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def windows(ms, ann_path, n, rng, kind):
    """Annotated windows [(kind, start, end, variants)] in whole seconds, end exclusive, plus one
    random control window of the same length per moment, at least PAD s from any moment."""
    ends = {}
    for l in open(ann_path):
        x = json.loads(l)
        ends.setdefault(x["start_ts"], x["end_ts"])
    busy = np.zeros(n, bool)  # frames within PAD of any annotated moment of this kind
    for s, _ in ms:
        busy[max(0, (s - PAD) * FPS):(ends[s] + 1 + PAD) * FPS] = True
    wins = []
    for s, v in ms:
        e = ends[s] + 1
        wins.append((kind, s, e, v))
        L = (e - s) * FPS
        ok = [i for i in range(PAD * FPS, n - L - PAD * FPS, FPS) if not busy[i:i + L].any()]
        if ok:
            c = int(rng.choice(ok)) // FPS
            wins.append(("control", c, c + e - s, v))
    return wins


def participant(file_id):
    """P#### without the A/B suffix."""
    return file_id.split("_")[-1].rstrip("AB")


def partner_id(file_id, poses=D / "seamless_pose"):
    """The other recording of the same interaction (same V_S_I prefix), if fetched."""
    pre = file_id.rsplit("_", 1)[0]
    others = [d.name for d in poses.glob(f"{pre}_*") if d.name != file_id]
    return others[0] if len(others) == 1 else None


def words(pose_dir):
    """Timed words of transcript.jsonl, sorted by start; untimed words dropped."""
    ws = [w for l in open(pose_dir / "transcript.jsonl") for w in json.loads(l)["words"] if w.get("start") is not None]
    return sorted(ws, key=lambda w: w["start"])


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def _frame(x, f):
    """Right-handed frame (n, 3, 3), columns x (lateral), y, z (forward), from a lateral and a forward-ish vector."""
    x = _unit(x)
    z = _unit(f - (f * x).sum(-1, keepdims=True) * x)
    return np.stack([x, np.cross(z, x), z], -1)


def head_pose(J):
    """Head rotation relative to the shoulders, per frame. J (n, 70, 3) joint positions.
    Shoulder frame: lateral = right shoulder (17) minus left (16), forward = cross(shoulder mid minus
    pelvis, lateral). Head frame: lateral = right ear (58) minus left (59), forward = nose (55) minus the
    ear midpoint. Returns euler (n, 3) in radians (pitch about the shoulder line, yaw about the torso axis,
    roll about the forward axis, Rz Ry Rx order), the shoulder frame Rs (n, 3, 3) and the shoulder midpoint
    (n, 3). Checked on three recordings: medians within 6 degrees of zero."""
    mid = (J[:, 16] + J[:, 17]) / 2
    xs = J[:, 17] - J[:, 16]
    Rs = _frame(xs, np.cross(mid - J[:, 0], xs))
    Rh = _frame(J[:, 58] - J[:, 59], J[:, 55] - (J[:, 58] + J[:, 59]) / 2)
    R = np.einsum("nji,njk->nik", Rs, Rh)  # Rs^T Rh
    eul = np.stack([np.arctan2(R[:, 2, 1], R[:, 2, 2]), np.arcsin(np.clip(-R[:, 2, 0], -1, 1)), np.arctan2(R[:, 1, 0], R[:, 0, 0])], 1)
    return np.nan_to_num(eul), Rs, mid
