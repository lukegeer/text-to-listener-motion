# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib"]
# ///
"""Rank and group the body behaviors named in Seamless Interaction's 3P-V annotations.

Input is the per-moment extraction (one JSON line per annotated moment, behaviors as
actor/action/target/side/direction/repeated/size/phrase). Each behavior is mapped by the
rules in `classify` to family -> category, with the specific variant (action, target, side
or direction) kept underneath. Outputs: categories.csv, variants.csv, unmapped.csv,
--moments (every moment with its categories, written to the data folder), category_counts.png/pdf, results.json,
run.json.

    uv run scripts/analyses/behavior_vocab.py --extracted <dir of *.jsonl> \
        --out docs/reports/2026-10-01-behavior-vocabulary/
"""
import argparse, collections, csv, glob, json, os, subprocess, sys, time
from pathlib import Path

FACE = {"face", "cheek", "nose", "eye", "forehead", "temple", "ear", "mouth", "lips", "chin"}
BODY = {"chest", "stomach", "shoulder", "arm", "thigh", "knee", "lap"}
CONTACT = {"touch", "rub", "scratch", "stroke", "pinch", "cover", "hold", "adjust", "tap"}
MIME = ("mimic", "mime", "mimed", "typing", "pretend", "as if")
HANDS = {"right_hand", "left_hand", "both_hands", "hand", "fingers", "arm"}

# family -> Ekman-style class used by the adaptor-share dial
CLASS = {
    "self_contact": "adaptor", "fidget_grooming": "adaptor",
    "hands_together": "posture", "illustrator": "illustrator", "emblem": "emblem",
    "head": "regulator", "posture": "posture",
    "body_shift": "posture", "stillness": "posture", "lower_body": "posture",
}


def classify(b):
    """(family, category) for one extracted behavior; ('unmapped', '?') if no rule fits."""
    a, act, t = b.get("actor", ""), b.get("action", ""), b.get("target", "")
    d = b.get("direction", "none")
    if act == "still":
        return "stillness", "STILL"
    if act == "akimbo" or (act in CONTACT and t == "hip"):
        return "posture", "HANDS_ON_HIPS"
    if a in HANDS:
        if act in ("rest", "pocket", "lower"):
            return "posture", "HANDS_AT_REST"
        if t in ("head", "hair") and (act in CONTACT or act == "fidget"):
            return "self_contact", "HEAD_HAIR_TOUCH"
        if act in ("fidget",) or t == "object" or (t == "table" and act in ("tap", "rub", "touch")):
            return "fidget_grooming", "FIDGET"
        if act == "adjust" or t in ("clothing", "glasses"):
            return "fidget_grooming", "ADJUST_CLOTHING"
        if act in ("rub_together", "wring", "tap_together") or (t == "other_hand" and act in CONTACT - {"hold"}):
            return "hands_together", "HANDS_RUB_TAP"
        if act in ("clasp", "interlace") or (act == "hold" and t == "other_hand"):
            return "hands_together", "HANDS_CLASPED"
        if act in ("cross", "uncross"):
            return "posture", "ARMS_CROSSED"
        if act == "point":
            return "illustrator", "POINT_SELF" if (t in FACE | BODY | {"head", "neck"}) else "POINT_OUTWARD"
        if act in CONTACT and t in FACE:
            return "self_contact", "FACE_TOUCH"
        if act in CONTACT and t in ("head", "hair"):
            return "self_contact", "HEAD_HAIR_TOUCH"
        if act in CONTACT and t in ("neck", "throat"):
            return "self_contact", "NECK_TOUCH"
        if act in CONTACT and (t in BODY or (t == "none" and act in ("scratch", "rub"))):
            return "self_contact", "BODY_TOUCH"
        if act == "beat":
            return "illustrator", "BEAT"
        if act in ("open_palms", "spread"):
            return "illustrator", "OPEN_PALMS"
        if act in ("shape", "count") or any(w in b.get("phrase", "").lower() for w in MIME):
            return "illustrator", "DEPICT"
        if act in ("thumbs_up", "wave", "emblem"):
            return "emblem", "EMBLEM"
        if act in ("raise", "hold", "other:extend"):
            return "illustrator", "HANDS_RAISE"
        if act in ("gesture", "move", "stretch", "pinch") or act.startswith("other:"):
            return "illustrator", "GESTURE_UNSPECIFIED"
    if a == "shoulders":
        return ("posture", "SLUMP_HUNCH") if act == "drop" else ("emblem", "SHRUG")
    if act == "shrug":
        return "emblem", "SHRUG"
    if a == "head":
        return "head", {"nod": "NOD", "shake": "HEAD_SHAKE", "tilt": "HEAD_TILT", "turn": "HEAD_TURN",
                        "lower": "HEAD_DOWN", "raise": "HEAD_UP"}.get(act, "HEAD_OTHER")
    if a == "gaze":  # faces are out of scope, so gaze is shown as head orientation (decided 2026-10-01)
        if act == "close_eyes":
            return "dropped", "EYES_CLOSED"
        return "head", {"look_down": "HEAD_DOWN", "look_up": "HEAD_UP", "look_away": "HEAD_TURN",
                        "look_around": "HEAD_TURN", "look_at_partner": "FACE_PARTNER"}.get(act, "HEAD_OTHER")
    if a in ("torso", "whole_body"):
        if act in ("lean", "tilt"):
            return "posture", {"forward": "LEAN_FORWARD", "toward_partner": "LEAN_FORWARD", "down": "LEAN_FORWARD",
                               "back": "LEAN_BACK", "away": "LEAN_BACK"}.get(d, "LEAN_SIDE")
        if act in ("slump", "hunch"):
            return "posture", "SLUMP_HUNCH"
        if act == "straighten":
            return "posture", "STRAIGHTEN"
        if act == "turn":
            return "posture", "BODY_TURN"
        return "body_shift", "SHIFT_SWAY"
    if a in ("legs", "feet"):
        if act == "cross":
            return "lower_body", "LEGS_CROSSED"
        if act in ("bounce", "tap"):
            return "fidget_grooming", "LEG_BOUNCE_TAP"
        return "lower_body", "LEG_SHIFT"
    return "unmapped", "?"


def variant(b):
    """The specific version under a category: action, target and side/direction that vary."""
    act = b.get("action", "")
    parts = [act]
    if b.get("target") not in (None, "none", "air", "other_hand", "partner"):
        parts.append(b["target"])
    side = b.get("side") or "unknown"
    if side in ("unknown", "none") and b.get("actor") in ("right_hand", "left_hand"):
        side = b["actor"].split("_")[0]
    d = b.get("direction") or "none"
    if side not in ("unknown", "none"):
        parts.append(side)
    elif d not in ("none", "toward_partner") and d not in act:
        parts.append(d)
    return " · ".join(p for p in parts if p)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--extracted", required=True, help="directory of extracted *.jsonl")
    p.add_argument("--annotations", default=os.path.expanduser("~/Documents/research/backbone_data/seamless_annotations"))
    p.add_argument("--out", required=True)
    p.add_argument("--moments", default=os.path.expanduser("~/Documents/research/backbone_data/seamless_behaviors.jsonl"),
                   help="where the per-moment labels go (data, kept out of the repo)")
    p.add_argument("--smoke", action="store_true", help="first 200 moments only")
    args = p.parse_args()
    t0 = time.time()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    moments = [json.loads(l) for f in sorted(glob.glob(f"{args.extracted}/*.jsonl")) for l in open(f) if l.strip()]
    if args.smoke:
        moments = moments[:200]

    cat_n, cat_people, var_n, var_eg, unmapped = (collections.Counter(), collections.defaultdict(set),
                                                    collections.Counter(), {}, collections.Counter())
    fam_of, n_beh, dropped = {}, 0, collections.Counter()
    with open(args.moments, "w") as mo:
        for m in moments:
            person = m["id"].split("@")[0]
            cats = []
            for b in m["behaviors"]:
                n_beh += 1
                fam, cat = classify(b)
                if fam == "dropped":
                    dropped[cat] += 1
                    continue
                if fam == "unmapped":
                    unmapped[(b.get("actor"), b.get("action"), b.get("target"))] += 1
                    continue
                fam_of[cat] = fam
                cat_n[cat] += 1; cat_people[cat].add(person)
                v = variant(b); var_n[(cat, v)] += 1; var_eg.setdefault((cat, v), b.get("phrase", ""))
                cats.append({"family": fam, "category": cat, "variant": v,
                             "repeated": b.get("repeated", False), "size": b.get("size", "unspecified")})
            mo.write(json.dumps({"id": m["id"], "behaviors": cats}) + "\n")

    with open(out / "categories.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["class", "family", "category", "count", "people", "share_of_moments", "top_variants"])
        for cat, n in sorted(cat_n.items(), key=lambda kv: (fam_of[kv[0]], -kv[1])):
            top = [f"{v} ({c})" for (cc, v), c in var_n.most_common() if cc == cat][:4]
            w.writerow([CLASS[fam_of[cat]], fam_of[cat], cat, n, len(cat_people[cat]),
                        round(n / len(moments), 4), "; ".join(top)])
    with open(out / "variants.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["family", "category", "variant", "count", "example"])
        for (cat, v), n in sorted(var_n.items(), key=lambda kv: (fam_of[kv[0][0]], kv[0][0], -kv[1])):
            w.writerow([fam_of[cat], cat, v, n, var_eg[(cat, v)]])
    with open(out / "unmapped.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["actor", "action", "target", "count"])
        for k, n in unmapped.most_common():
            w.writerow([*k, n])

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    style = Path(__file__).resolve().parents[1] / "lib" / "style.mplstyle"
    if style.exists():
        plt.style.use(str(style))
    fams = sorted(set(fam_of.values()))
    colors = {f: plt.cm.tab20(i % 20) for i, f in enumerate(fams)}
    order = sorted(cat_n, key=cat_n.get)
    fig, ax = plt.subplots(figsize=(7.0, 0.2 * len(order) + 1))
    ax.barh(order, [cat_n[c] for c in order], color=[colors[fam_of[c]] for c in order])
    ax.set_xlabel("mentions in 3P-V annotations")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colors[f]) for f in fams], labels=fams, fontsize=6, loc="lower right")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"category_counts.{ext}")

    cls_n = collections.Counter()
    for cat, n in cat_n.items():
        cls_n[CLASS[fam_of[cat]]] += n
    results = {"moments": len(moments), "people": len({m["id"].split("@")[0] for m in moments}),
               "behaviors": n_beh, "mapped": sum(cat_n.values()), "unmapped": sum(unmapped.values()), "dropped": dict(dropped),
               "moments_with_no_body_behavior": sum(1 for m in moments if not m["behaviors"]),
               "categories": len(cat_n), "variants": len(var_n), "by_class": dict(cls_n),
               "by_category": dict(cat_n.most_common())}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    (out / "run.json").write_text(json.dumps({"argv": sys.argv, "commit": git("rev-parse", "HEAD"),
                                              "extracted": args.extracted, "annotations": args.annotations, "moments": args.moments,
                                              "seconds": round(time.time() - t0, 1)}, indent=1))
    print(json.dumps({k: v for k, v in results.items() if k != "by_category"}, indent=1))


if __name__ == "__main__":
    main()
