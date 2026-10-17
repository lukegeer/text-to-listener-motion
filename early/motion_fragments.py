# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Geometry fragments per movement unit, the first half of the Semantic Motion Anchors recipe (NeurIPS 2026):
deterministic text fragments about what each hand, the torso and the head do, from the cached joints, later
composed into an annotator-style sentence by a language model (compose_anchors.py on the GPU machine).

Per unit of --units-dir (body stream by default), in a body frame (x toward the person's right, y up, z toward the
partner, lengths in shoulder widths): per hand the wrist level (above head, shoulder, chest, torso, waist, below
waist), lateral place (crossed inward, body center, torso side, extended outward), depth (behind, at torso, in
front), elbow bend, reach, at the start and the end of the unit; the net direction of travel, the path shape
(still, straight, back and forth with the number of reversals, circular with the number of loops), peak speed;
palm facing (up, down, partner, self, inward, outward) and hand shape (index pointing, open flat, open relaxed,
curled, fist) from the finger joints; fingertip contact with face, head, neck, chest, hip, the other hand;
whether the hands move together or come together; shoulder rise; torso lean and turn; head motion from the face
tracker when the recording has it, else the skeleton head angles (nod, shake, tilt, turn, up, down). Also the
words spoken during the unit and 3 s around it, and a deterministic multi-label guess among the human categories
from the same facts, scored against the human moments (anchoring as cluster_codebook.anchor) in
tables/rules_vs_human.csv (precision, recall per category) and results.json. Writes fragments.jsonl under
~/Documents/research/backbone_data/anchors/<segments>/ (data, 15 MB; one record per
unit: ids, times, human labels, words, the fragment fields, the fragment text, the rule labels).

    uv run analyses/motion_fragments.py --out ../docs/reports/2026-10-18-motion-fragments/           # anchored units + the 1,000 sample
    uv run analyses/motion_fragments.py --all --out <dir>                                            # every unit
    uv run analyses/motion_fragments.py --segments moments --out <dir>/moments/                      # one record per human moment, over its own span
    uv run analyses/motion_fragments.py --smoke --out <scratch>                                       # 20 recordings
"""
import argparse, collections, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.seamless import D, FPS, _unit, head_pose, words  # noqa: E402
from cluster_codebook import anchor  # noqa: E402

PELVIS, SPINE1, SPINE2, SPINE3, NECK, HEAD, NOSE = 0, 3, 6, 9, 12, 15, 55
LSHO, RSHO, LELB, RELB, LWRI, RWRI, LCOL, RCOL = 16, 17, 18, 19, 20, 21, 13, 14
HANDS = {"left": dict(sho=LSHO, elb=LELB, wri=LWRI, j=list(range(25, 40)), tips=[60, 61, 62, 63, 64], sign=-1),
         "right": dict(sho=RSHO, elb=RELB, wri=RWRI, j=list(range(40, 55)), tips=[65, 66, 67, 68, 69], sign=1)}  # sign: +x is the person's right, so own side = x * sign
# hand joints per hand: index 0-2, middle 3-5, pinky 6-8, ring 9-11, thumb 12-14; tips: thumb, index, middle, ring, pinky
FINGERS = {"index": (0, 1), "middle": (3, 2), "ring": (9, 3), "pinky": (6, 4)}  # (first joint offset, tip offset)
REGION = {"face": [55, 56, 57, 22], "head": [15, 58, 59], "neck": [12], "chest": [9, 13, 14], "hip": [1, 2], "lap": [4, 5]}
CONTACT_CM = 10.0
LEVELS = ["below waist", "waist level", "torso level", "chest level", "shoulder level", "above head"]
HEAD_CATS = {"NOD", "HEAD_SHAKE", "HEAD_TILT", "HEAD_TURN", "HEAD_DOWN", "HEAD_UP"}


def body_frame(J):
    """Per frame rotation (n, 3, 3) whose rows are right, up, forward unit vectors, the shoulder midpoint and the
    shoulder width (median, m). Forward is signed by the nose direction."""
    right = _unit(J[:, RSHO] - J[:, LSHO])
    mid = (J[:, LSHO] + J[:, RSHO]) / 2
    up = J[:, NECK] - J[:, PELVIS]; up = _unit(up - (up * right).sum(-1, keepdims=True) * right)
    fwd = np.cross(up, right)
    nose = J[:, NOSE] - (J[:, 58] + J[:, 59]) / 2
    if np.nanmedian((fwd * nose).sum(-1)) < 0:
        fwd = -fwd
    sw = float(np.nanmedian(np.linalg.norm(J[:, RSHO] - J[:, LSHO], axis=1)))
    return np.stack([right, up, fwd], 1), mid, max(sw, 0.2)


def level_of(y, lm):
    """y: wrist height (sw units above the shoulder midpoint); lm: landmark heights dict."""
    if y > lm["nose"]: return 5
    if y > lm["shoulder"]: return 4
    if y > lm["chest"]: return 3
    if y > lm["torso"]: return 2
    if y > lm["waist"]: return 1
    return 0


def path_shape(P, sw):
    """P (m, 3) wrist path in the body frame (sw units). Returns dict(kind, reversals, loops, length, net)."""
    from scipy.signal import find_peaks
    d = np.linalg.norm(P[-1] - P[0]); L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    if L < 0.35:
        return dict(kind="still", reversals=0, loops=0.0, length=L, net=float(d))
    X = P - P.mean(0)
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    p1 = X @ vt[0]
    pk, _ = find_peaks(p1, prominence=0.12); tr, _ = find_peaks(-p1, prominence=0.12)
    rev = int(len(pk) + len(tr)) - 1 if len(pk) + len(tr) else 0
    Q = X @ vt[:2].T; ang = np.arctan2(Q[:, 1], Q[:, 0]); loops = float(abs(np.unwrap(ang)[-1] - np.unwrap(ang)[0]) / (2 * np.pi))
    round_ = s[1] / max(s[0], 1e-6)
    if loops >= 0.8 and round_ > 0.45 and L > 1.0:
        return dict(kind="circular", reversals=rev, loops=round(loops, 1), length=L, net=float(d))
    if rev >= 2 and L > 2.0 * d:
        return dict(kind="back and forth", reversals=rev, loops=0.0, length=L, net=float(d))
    return dict(kind="straight", reversals=rev, loops=0.0, length=L, net=float(d))


def hand_state(Jb, lm, h, k):
    """State labels for hand h at frame set k (indices) of Jb (body-frame joints, sw units, origin shoulder mid)."""
    H = HANDS[h]; w = Jb[k, H["wri"]].mean(0); sho = Jb[k, H["sho"]].mean(0); elb = Jb[k, H["elb"]].mean(0)
    lvl = level_of(w[1], lm)
    lat = w[0] * H["sign"]  # positive = toward the hand's own side
    if lat < -0.1: horiz = "crossed inward"
    elif lat > abs(sho[0]) + 0.4: horiz = "extended outward"
    elif lat > abs(sho[0]) - 0.25: horiz = "torso side"
    else: horiz = "body center"
    depth = "in front of torso" if w[2] > 0.5 else "at torso" if w[2] > 0.15 else "beside or behind torso"
    a = np.degrees(np.arccos(np.clip(np.dot(_unit(sho - elb), _unit(w - elb)), -1, 1)))
    elbow = "sharply bent" if a < 45 else "bent" if a < 90 else "slightly bent" if a < 135 else "straight"
    reach = np.linalg.norm(w - sho) / max(np.linalg.norm(elb - sho) + np.linalg.norm(w - elb), 1e-6)
    reach = "near body" if reach < 0.4 else "mid reach" if reach <= 0.7 else "extended"
    # palm normal: cross of index base and pinky base from the wrist; sign so a hanging hand faces inward
    idx, pky = Jb[k, H["j"][0]].mean(0) - w, Jb[k, H["j"][6]].mean(0) - w
    n = -_unit(np.cross(idx, pky)) * H["sign"]  # sign checked on hanging hands: palm faces the thigh (inward)
    ax = int(np.argmax(np.abs(n)))
    palm = ("inward" if n[0] * H["sign"] < 0 else "outward") if ax == 0 else ("up" if n[1] > 0 else "down") if ax == 1 else ("the partner" if n[2] > 0 else "self")
    curls = {}
    for f, (j0, t) in FINGERS.items():
        j1, j2 = Jb[k, H["j"][j0]].mean(0), Jb[k, H["j"][j0 + 1]].mean(0); j3 = Jb[k, H["j"][j0 + 2]].mean(0); tip = Jb[k, H["tips"][t]].mean(0)
        curls[f] = float(np.degrees(np.arccos(np.clip(np.dot(_unit(j2 - j1), _unit(tip - j3)), -1, 1))))
    others = np.mean([curls[f] for f in ("middle", "ring", "pinky")]); mean = np.mean(list(curls.values()))
    shape = "index pointing" if curls["index"] < 30 and others > 60 else "open flat" if mean < 25 else "open relaxed" if mean < 50 else "curled" if mean < 90 else "fist"
    return dict(level=lvl, horiz=horiz, depth=depth, elbow=elbow, reach=reach, palm=palm, shape=shape, curl_index=round(curls["index"], 0), curl_others=round(float(others), 0), y=float(w[1]), x=float(lat), z=float(w[2]))


def unit_fragments(J, s, e, valid, eul_src):
    """J (n, 70, 3) m; frames s..e; eul_src (angles deg (n, 3), source name). Returns fields, text, rule labels."""
    Ju = J[s:e].astype(np.float32); v = valid[s:e]
    if v.sum() < 4:
        return None
    Ju = Ju[v]; m = len(Ju)
    R, mid, sw = body_frame(Ju)
    Jb = np.einsum("nij,nkj->nki", R, Ju - mid[:, None]) / sw  # (m, 70, 3) body frame, sw units
    k0 = np.arange(max(1, m // 6)); k1 = np.arange(m - max(1, m // 6), m)
    lm = dict(nose=float(Jb[:, NOSE, 1].mean()), shoulder=0.0, chest=float(Jb[:, SPINE3, 1].mean()), torso=float(Jb[:, SPINE1, 1].mean()), waist=float(Jb[:, PELVIS, 1].mean()) - 0.3)  # a hanging hand is waist level
    F = dict(hands={}); labels = set(); text = []
    for h in HANDS:
        H = HANDS[h]; a, b = hand_state(Jb, lm, h, k0), hand_state(Jb, lm, h, k1)
        P = Jb[:, H["wri"]]; ps = path_shape(P, sw)
        speed = np.linalg.norm(np.diff(P, axis=0), axis=1) * FPS
        pk = float(np.percentile(speed, 95)) if len(speed) else 0.0
        dirs = []
        dv = P[k1].mean(0) - P[k0].mean(0)
        if dv[1] > 0.3: dirs.append("rises")
        if dv[1] < -0.3: dirs.append("lowers")
        if dv[0] * H["sign"] > 0.3: dirs.append("moves outward")
        if dv[0] * H["sign"] < -0.3: dirs.append("moves inward")
        if dv[2] > 0.3: dirs.append("moves forward")
        if dv[2] < -0.3: dirs.append("pulls back")
        tips = Jb[:, H["tips"]] * sw * 100
        dist = {r: float(np.linalg.norm(tips[:, :, None] - (Jb[:, REGION[r]] * sw * 100)[:, None], axis=-1).min()) for r in REGION}
        oh = HANDS["right" if h == "left" else "left"]
        dist["other hand"] = float(np.linalg.norm(tips[:, :, None] - (Jb[:, oh["tips"] + [oh["wri"]]] * sw * 100)[:, None], axis=-1).min())
        contact = [r for r in dist if dist[r] < CONTACT_CM]
        maxlvl = int(max(level_of(float(y), lm) for y in Jb[:, H["wri"], 1]))
        F["hands"][h] = dict(start=a, end=b, path=ps, peak_speed=round(pk, 2), dirs=dirs, contact=contact, dist_cm={r: round(d, 1) for r, d in dist.items()}, max_level=maxlvl)
        # text
        sp = "quick" if pk > 3 else "moderate" if pk > 1.2 else "slow"
        if ps["kind"] == "still":
            text.append(f"{h.capitalize()} hand: still, {LEVELS[a['level']]}, {a['horiz']}, {a['depth']}, elbow {a['elbow']}, palm facing {a['palm']}, hand {a['shape']}.")
        else:
            mv = ", ".join(dirs) if dirs else "moves in place"
            shape = {"straight": "straight path", "back and forth": f"back and forth, {ps['reversals']} reversals", "circular": f"circular path, {ps['loops']} loops"}[ps["kind"]]
            text.append(f"{h.capitalize()} hand: starts {LEVELS[a['level']]}, {a['horiz']}, {a['depth']}, elbow {a['elbow']}, {a['reach']}; {mv} ({shape}, {sp}); ends {LEVELS[b['level']]}, {b['horiz']}, {b['depth']}, elbow {b['elbow']}, {b['reach']}; "
                        f"palm facing {a['palm']}" + (f" then {b['palm']}" if b["palm"] != a["palm"] else "") + f"; hand {a['shape']}" + (f" then {b['shape']}" if b["shape"] != a["shape"] else "") + ".")
        if contact:
            text.append(f"{h.capitalize()} fingertips touch the {' and '.join(contact)}.")
    # two hands
    wd = np.linalg.norm(Jb[:, LWRI] - Jb[:, RWRI], axis=1); both_still = all(F["hands"][h]["path"]["kind"] == "still" for h in HANDS)
    dl, dr = np.diff(Jb[:, LWRI], axis=0), np.diff(Jb[:, RWRI], axis=0); dr[:, 0] *= -1
    sym = float(np.corrcoef(dl.ravel(), dr.ravel())[0, 1]) if len(dl) > 3 and dl.std() > 0 and dr.std() > 0 else 0.0
    F["hands_together_frac"] = float((wd < 0.4).mean()); F["symmetry"] = round(sym, 2); F["wrist_dist_start_end"] = [round(float(wd[k0].mean()), 2), round(float(wd[k1].mean()), 2)]
    if not both_still and sym > 0.6: text.append("Both hands move together, mirroring each other.")
    if wd[k0].mean() > 0.6 and wd[k1].mean() < 0.4: text.append("The hands come together.")
    if wd[k0].mean() < 0.4 and wd[k1].mean() > 0.6: text.append("The hands move apart.")
    if F["hands_together_frac"] > 0.6: text.append("The hands stay together in front of the body." if Jb[:, [LWRI, RWRI], 2].mean() > 0.15 else "The hands stay together.")
    # shoulders, torso
    shrug = float((Jb[k1][:, [LCOL, RCOL], 1].mean() - Jb[k0][:, [LCOL, RCOL], 1].mean()))
    sp3 = _unit(Ju[:, SPINE3] - Ju[:, PELVIS]); upw = _unit(np.cross(np.cross(Ju[:, RSHO] - Ju[:, LSHO], Ju[:, NECK] - Ju[:, PELVIS]), Ju[:, RSHO] - Ju[:, LSHO]))
    # lean in world: angle of the spine against its own first frame, split by the body axes of frame 0
    d0 = sp3 - sp3[0]; lean_f = float(np.degrees(np.arcsin(np.clip((d0[k1].mean(0) * R[0, 2]).sum(), -1, 1)))); lean_s = float(np.degrees(np.arcsin(np.clip((d0[k1].mean(0) * R[0, 0]).sum(), -1, 1))))
    yaw = np.degrees(np.unwrap(np.arctan2((R[:, 0] * R[0, 2]).sum(1), (R[:, 0] * R[0, 0]).sum(1)))); turn = float(yaw[k1].mean() - yaw[k0].mean())
    F["torso"] = dict(shrug=round(shrug, 2), lean_forward_deg=round(lean_f, 1), lean_side_deg=round(lean_s, 1), turn_deg=round(turn, 1))
    if shrug > 0.2: text.append("The shoulders rise (shrug).")
    if lean_f > 5.5: text.append(f"The torso leans forward {lean_f:.0f} degrees.")
    if lean_f < -5.5: text.append(f"The torso leans back {abs(lean_f):.0f} degrees.")
    if abs(lean_s) > 6: text.append(f"The torso leans to the {'right' if lean_s > 0 else 'left'} {abs(lean_s):.0f} degrees.")
    if abs(turn) > 14: text.append(f"The upper body turns {abs(turn):.0f} degrees to the {'right' if turn < 0 else 'left'}.")
    # head
    ang, src = eul_src; A = ang[s:e][v]
    from scipy.signal import find_peaks
    hd = dict(source=src)
    for i, nm in enumerate(("pitch", "yaw", "roll")):
        x = A[:, i] - A[:, i].mean(); pk, _ = find_peaks(x, prominence=2.5); tr, _ = find_peaks(-x, prominence=2.5)
        hd[nm] = dict(range=round(float(np.ptp(A[:, i])), 1), net=round(float(A[k1, i].mean() - A[k0, i].mean()), 1), peaks_per_s=round((len(pk) + len(tr)) / 2 / (m / FPS), 2), n_peaks=int(len(pk) + len(tr)))
    F["head"] = hd
    hdt = []
    if hd["pitch"]["n_peaks"] >= 2 and hd["pitch"]["range"] > 6 and hd["pitch"]["peaks_per_s"] >= 0.8: hdt.append(f"nods ({hd['pitch']['n_peaks'] // 2 + 1} bobs)"); labels.add("NOD")
    if hd["yaw"]["n_peaks"] >= 2 and hd["yaw"]["range"] > 6 and hd["yaw"]["peaks_per_s"] >= 0.9: hdt.append(f"shakes ({hd['yaw']['n_peaks'] // 2 + 1} swings)"); labels.add("HEAD_SHAKE")
    if hd["pitch"]["net"] > 9: hdt.append(f"drops down {hd['pitch']['net']:.0f} degrees"); labels.add("HEAD_DOWN")
    if hd["pitch"]["net"] < -9: hdt.append(f"lifts up {abs(hd['pitch']['net']):.0f} degrees"); labels.add("HEAD_UP")
    if abs(hd["yaw"]["net"]) > 14 and "HEAD_SHAKE" not in labels: hdt.append(f"turns {abs(hd['yaw']['net']):.0f} degrees to one side"); labels.add("HEAD_TURN")
    if abs(hd["roll"]["net"]) > 10: hdt.append(f"tilts {abs(hd['roll']['net']):.0f} degrees to one side"); labels.add("HEAD_TILT")
    text.append(("Head: " + ", ".join(hdt) + ".") if hdt else "Head: no clear movement.")
    # rule labels
    for h in HANDS:
        f = F["hands"][h]; c = set(f["contact"]); b = f["end"]
        if "face" in c: labels.add("FACE_TOUCH")
        if "head" in c: labels.add("HEAD_HAIR_TOUCH")
        if "neck" in c: labels.add("NECK_TOUCH")
        if "chest" in c and f["path"]["kind"] != "still": labels.add("BODY_TOUCH")
        if f["max_level"] >= 4 and f["path"]["kind"] != "still": labels.add("HANDS_RAISE")
        if b["shape"] == "index pointing" and b["depth"] == "in front of torso" and b["reach"] != "near body": labels.add("POINT_OUTWARD")
        if b["shape"] == "index pointing" and ("chest" in c or b["depth"] != "in front of torso") and b["level"] >= 2: labels.add("POINT_SELF")
        if b["palm"] in ("up", "the partner") and b["level"] >= 1 and b["depth"] == "in front of torso" and f["path"]["kind"] != "still": labels.add("OPEN_PALMS")
        if f["path"]["kind"] == "back and forth" and f["path"]["reversals"] >= 3 and f["path"]["length"] < 4: labels.add("BEAT")
        if f["path"]["kind"] == "circular" and f["path"]["loops"] >= 1 and f["path"]["length"] > 2: labels.add("DEPICT")
    hc = {h: set(F["hands"][h]["contact"]) for h in HANDS}
    if F["hands_together_frac"] > 0.6 and "other hand" in (hc["left"] | hc["right"]): labels.add("HANDS_CLASPED")
    if F["hands_together_frac"] > 0.6 and not both_still and "other hand" in (hc["left"] | hc["right"]): labels.add("HANDS_RUB_TAP")
    if all(F["hands"][h]["dist_cm"]["hip"] < 14 and F["hands"][h]["end"]["elbow"] in ("bent", "sharply bent") for h in HANDS): labels.add("HANDS_ON_HIPS")
    if all(F["hands"][h]["end"]["horiz"] == "crossed inward" and F["hands"][h]["end"]["level"] >= 2 for h in HANDS): labels.add("ARMS_CROSSED")
    if both_still and all(F["hands"][h]["end"]["level"] <= 1 for h in HANDS): labels.add("HANDS_AT_REST")
    if shrug > 0.2: labels.add("SHRUG")
    if lean_f > 5.5: labels.add("LEAN_FORWARD")
    if lean_f < -5.5: labels.add("LEAN_BACK")
    if abs(lean_s) > 6: labels.add("LEAN_SIDE")
    if abs(turn) > 14: labels.add("BODY_TURN")
    moving = [h for h in HANDS if F["hands"][h]["path"]["kind"] != "still"]
    if moving and not labels & {"FACE_TOUCH", "HEAD_HAIR_TOUCH", "NECK_TOUCH", "BODY_TOUCH", "HANDS_RAISE", "POINT_OUTWARD", "POINT_SELF", "OPEN_PALMS", "BEAT", "DEPICT", "HANDS_CLASPED", "HANDS_RUB_TAP", "HANDS_ON_HIPS", "ARMS_CROSSED"}:
        labels.add("GESTURE_UNSPECIFIED")
    F["moving_hands"] = moving
    return F, " ".join(text), sorted(labels)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--units-dir", type=Path, default=D / "seamless_units_body")
    ap.add_argument("--joints", type=Path, default=D / "seamless_joints")
    ap.add_argument("--poses", type=Path, default=D / "seamless_pose")
    ap.add_argument("--movement", type=Path, default=D / "seamless_movement")
    ap.add_argument("--windows", type=Path, default=D / "seamless_windows" / "windows.csv")
    ap.add_argument("--sample", type=Path, default=D / "vlm_corpus" / "corpus_units.csv", help="extra units to include (unit column)")
    ap.add_argument("--all", action="store_true"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--segments", choices=["units", "moments"], default="units", help="moments: one record per human-labeled moment over its own span")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jsonl", type=Path, help="where fragments.jsonl goes (data, not the report); default ~/Documents/research/backbone_data/anchors/<segments>/fragments.jsonl")
    a = ap.parse_args(); (a.out / "tables").mkdir(parents=True, exist_ok=True); t0 = time.time()
    rows = list(csv.DictReader(open(a.units_dir / "units.csv")))
    moments = [{"file_id": r["file_id"], "split": r["split"], "s": float(r["annot_start_s"]), "e": float(r["annot_end_s"]), "cats": {c for c in r["categories"].split("|") if c}, "text": r["annotation"]}
               for r in csv.DictReader(open(a.windows)) if r["kind"] == "annotated"]
    if a.segments == "moments":
        rows = [dict(file_id=m["file_id"], participant=m["file_id"].split("_")[-1].rstrip("AB"), split=m["split"], start_s=str(m["s"]), end_s=str(m["e"])) for m in moments]
        cats = [set(m["cats"]) for m in moments]; m_of = {i: [i] for i in range(len(rows))}
    else:
        cats, m_units, _ = anchor(rows, moments)
        m_of = collections.defaultdict(list)
        for mi, us in enumerate(m_units):
            for ui in us:
                m_of[ui].append(mi)
    keep = {i for i in range(len(rows)) if cats[i]}
    if a.sample.exists() and a.segments == "units":
        keep |= {int(r["unit"]) for r in csv.DictReader(open(a.sample))}
    if a.all:
        keep = set(range(len(rows)))
    by = collections.defaultdict(list)
    for i in sorted(keep):
        by[rows[i]["file_id"]].append(i)
    files = sorted(by)
    if a.smoke:
        files = files[:20]
    print(f"{sum(len(by[f]) for f in files)} units in {len(files)} recordings, {sum(1 for f in files for i in by[f] if cats[i])} anchored", flush=True)
    jp = a.jsonl or (D / "anchors" / a.segments / "fragments.jsonl"); jp.parent.mkdir(parents=True, exist_ok=True)
    out = open(jp, "w"); n = 0; tp = collections.Counter(); fp = collections.Counter(); fn = collections.Counter(); n_src = collections.Counter()
    for fi, f in enumerate(files):
        J = np.load(a.joints / f"{f}.npy").astype(np.float32)
        valid = ~np.isnan(J[:, 0, 0]) if np.isnan(J).any() else np.ones(len(J), bool)
        Jn = np.nan_to_num(J)
        trk = a.movement / "alignment_head_rotation" / f"{f}.npy"
        if trk.exists():
            T = np.load(trk).astype(np.float32); T = np.degrees(T[:len(J)]); src = "tracker"
            if len(T) < len(J): T = np.concatenate([T, np.repeat(T[-1:], len(J) - len(T), 0)])
            iv = a.movement / "is_valid" / f"{f}.npy"
            if iv.exists():
                ok = np.load(iv).astype(bool).ravel()[:len(T)]; T[~ok] = np.nan
                for k in range(3):
                    s_ = T[:, k]; idx = np.where(~np.isnan(s_), np.arange(len(s_)), 0); np.maximum.accumulate(idx, out=idx); T[:, k] = s_[idx]
            eul = (np.nan_to_num(T), src)
        else:
            e_, _, _ = head_pose(Jn); eul = (np.degrees(e_), "skeleton")
        ws = words(a.poses / f) if (a.poses / f / "transcript.jsonl").exists() else []
        for i in by[f]:
            r = rows[i]; s, e = int(round(float(r["start_s"]) * FPS)), int(round(float(r["end_s"]) * FPS))
            res = unit_fragments(Jn, s, min(e, len(Jn)), valid, eul)
            if res is None:
                continue
            F, text, labs = res; n += 1; n_src[F["head"]["source"]] += 1
            us, ue = float(r["start_s"]), float(r["end_s"])
            said = " ".join(w["word"] for w in ws if w["end"] > us - 0.3 and w["start"] < ue + 0.3)
            ctx = " ".join(w["word"] for w in ws if w["end"] > us - 3 and w["start"] < ue + 3)
            hum = [dict(label="|".join(sorted(moments[mi]["cats"])), text=moments[mi]["text"], s=moments[mi]["s"], e=moments[mi]["e"]) for mi in m_of.get(i, [])]
            rec = dict(unit=i, segment=a.segments, file_id=f, participant=r["participant"], split=r["split"], start_s=us, end_s=ue, human=hum, human_cats=sorted(cats[i]), words=said, context=ctx,
                       fragments=F, text=text, rule_labels=labs)
            out.write(json.dumps(rec) + "\n")
            if cats[i]:
                for c in set(labs) & cats[i]: tp[c] += 1
                for c in set(labs) - cats[i]: fp[c] += 1
                for c in cats[i] - set(labs): fn[c] += 1
        if fi % 100 == 0:
            print(f"{fi}/{len(files)} recordings, {n} units ({time.time() - t0:.0f} s)", flush=True)
    allc = sorted(set(tp) | set(fp) | set(fn))
    with open(a.out / "tables" / "rules_vs_human.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["category", "human_units", "rule_units", "tp", "precision", "recall"])
        for c in allc:
            hu, ru = tp[c] + fn[c], tp[c] + fp[c]
            w.writerow([c, hu, ru, tp[c], round(tp[c] / ru, 3) if ru else "", round(tp[c] / hu, 3) if hu else ""])
    n_anch = sum(tp.values()) + sum(fn.values())
    res = dict(segments=a.segments, units=n, head_source=dict(n_src), anchored_label_instances=n_anch, micro_precision=round(sum(tp.values()) / max(1, sum(tp.values()) + sum(fp.values())), 4),
               micro_recall=round(sum(tp.values()) / max(1, n_anch), 4), seconds=round(time.time() - t0, 1))
    json.dump(res, open(a.out / "results.json", "w"), indent=1)
    json.dump(dict(argv=sys.argv, commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(), start=t0, end=time.time()), open(a.out / "run.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
