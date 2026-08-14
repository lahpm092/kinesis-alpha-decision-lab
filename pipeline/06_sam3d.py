#!/usr/bin/env python3
"""STUDIO stage — SAM 3D Body poses for the protagonists of each moment.

Runs on luis@mac-studio with cwd=~/kinesis (models in ./models/sam-3d-body,
source checkout in ./models/sam-3d-body-src). No repo dependency: relative
paths under --root only.

Per window: the 3 tracks nearest the ball-carrier zone at the kick frame
(zone = SAM 3 ball position from work/ball/<id>.json when present, else the
centroid of the largest box — pass --tids to override the choice entirely)
get per-frame SAM 3D Body (MHR-70) over the middle 6 s of the window.

Small broadcast players need the family crop recipe: crop the box padded
0.9·w on each side horizontally, 0.45·h up / 0.35·h down, minimum crop
height 70 px, contrast boost cv2.convertScaleAbs(alpha=1.5, beta=14), box
passed in crop coordinates.

Cleaning gates DROP, never guess (skelclean): a frame is discarded when the
estimator returns nothing/NaNs, when the skeleton's scale (median joint
distance from the hip root) or the hip-to-hip bone strays > 40 % from the
track's own median, or when the mean joint jump from the previously kept
frame exceeds 0.5 m per frame step. Dropped frames stay in the output as
null joints with ok: false — honest holes, no interpolation.

Output: work/poses/<id>.json
    [{"tid", "t0" (window-relative s of the first pose frame), "fps",
      "joints": [ [[x,y,z] mm ints × 70] | null per frame ],
      "ok": [bool per frame]}]
Joints are camera-space, root-centred (root = mean of hips, indices 9, 10),
millimetre integers.

Usage (on the studio):
    cd ~/kinesis && ./venv/bin/python 06_sam3d.py [--root .]
        [--moment ID ...] [--tids 3,7,12] [--force]
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np      # noqa: E402

HALF_SPAN = 37          # frames each side of the kick: 75 ≈ 6 s at 12.5 fps
N_TRACKS = 3
N_JOINTS = 70
HIP_IDX = (9, 10)
SCALE_TOL = 0.40
JUMP_M = 0.5            # per frame step
MIN_CROP_H = 70


def list_moments(root, wanted):
    metas = sorted((root / "work" / "frames").glob("*/meta.json"))
    ids = [p.parent.name for p in metas]
    if wanted:
        missing = [m for m in wanted if m not in ids]
        if missing:
            sys.exit(f"unknown moment id(s): {missing}\n  known: {ids}")
        ids = wanted
    if not ids:
        sys.exit(f"no windows under {root}/work/frames — rsync from the mini")
    return ids


def load_estimator(root):
    src = root / "models" / "sam-3d-body-src"
    ckpt = root / "models" / "sam-3d-body" / "model.ckpt"
    mhr = root / "models" / "sam-3d-body" / "assets" / "mhr_model.pt"
    for p in (src, ckpt, mhr):
        if not p.exists():
            sys.exit(f"MISSING {p}")
    sys.path.insert(0, str(src))
    from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
    model, cfg = load_sam_3d_body(str(ckpt), device="mps", mhr_path=str(mhr))
    # the estimator hard-codes cuda moves internally; reroute them to mps
    import sam_3d_body.sam_3d_body_estimator as est_mod
    orig = est_mod.recursive_to
    est_mod.recursive_to = lambda x, d: orig(x, "mps" if d == "cuda" else d)
    return SAM3DBodyEstimator(model, cfg)


def pick_tids(root, wid, meta, by_f):
    """The 3 tracks nearest the ball-carrier zone at the kick frame."""
    kf = meta["kickFrame"]
    boxes, ids = [], []
    for d in range(0, 4):
        for cand in ((kf,) if d == 0 else (kf - d, kf + d)):
            if cand in by_f:
                kf, (boxes, ids) = cand, by_f[cand]
                break
        if boxes:
            break
    if not boxes:
        return [], kf, "no boxes near kick frame"

    zone, how = None, ""
    ball_p = root / "work" / "ball" / f"{wid}.json"
    if ball_p.exists():
        ball = json.loads(ball_p.read_text())
        best = None
        for fr in ball.get("frames", []):
            if fr.get("xy") and abs(fr["f"] - kf) <= 6:
                if best is None or abs(fr["f"] - kf) < abs(best["f"] - kf):
                    best = fr
        if best:
            zone, how = np.array(best["xy"], dtype=float), "SAM 3 ball"
    if zone is None:
        i = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
        zone = np.array([(boxes[i][0] + boxes[i][2]) / 2, boxes[i][3]])
        how = f"largest box centroid (tid {ids[i]}; no ball track)"

    feet = np.array([[(b[0] + b[2]) / 2, b[3]] for b in boxes])
    order = np.argsort(np.linalg.norm(feet - zone, axis=1))
    return [ids[int(i)] for i in order[:N_TRACKS]], kf, how


def crop_for(img, box):
    """Family crop recipe for small broadcast players. Returns
    (boosted crop BGR, box in crop coords) or None."""
    import cv2
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx1, cx2 = x1 - 0.9 * w, x2 + 0.9 * w
    cy1, cy2 = y1 - 0.45 * h, y2 + 0.35 * h
    if cy2 - cy1 < MIN_CROP_H:
        pad = (MIN_CROP_H - (cy2 - cy1)) / 2
        cy1, cy2 = cy1 - pad, cy2 + pad
    cx1, cy1 = int(max(0, cx1)), int(max(0, cy1))
    cx2, cy2 = int(min(W, cx2)), int(min(H, cy2))
    if cx2 - cx1 < 8 or cy2 - cy1 < 16:
        return None
    crop = cv2.convertScaleAbs(img[cy1:cy2, cx1:cx2], alpha=1.5, beta=14)
    return crop, [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]


def estimate_track(est, frames_dir, by_f, tid, f_lo, f_hi):
    """Raw per-frame 70-joint arrays (metres, camera space) for one track."""
    import cv2
    raw = {}
    for f in range(f_lo, f_hi + 1):
        if f not in by_f:
            continue
        boxes, ids = by_f[f]
        if tid not in ids:
            continue
        box = boxes[ids.index(tid)]
        img = cv2.imread(str(frames_dir / f"f{f + 1:04d}.jpg"))
        if img is None:
            continue
        got = crop_for(img, box)
        if got is None:
            continue
        crop, cbox = got
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        try:
            outs = est.process_one_image(
                rgb, bboxes=np.float32([cbox]), inference_type="body")
        except Exception as e:
            print(f"    f{f}: estimator error {type(e).__name__}: {e}")
            continue
        if not outs:
            continue
        kp3 = outs[0].get("pred_keypoints_3d") if hasattr(outs[0], "get") \
            else getattr(outs[0], "pred_keypoints_3d", None)
        if kp3 is None:
            continue
        kp = np.asarray(kp3, dtype=np.float64)
        if kp.ndim != 2 or kp.shape[0] < N_JOINTS:
            continue
        kp = kp[:N_JOINTS, :3].astype(np.float64)
        if not np.all(np.isfinite(kp)):
            continue
        raw[f] = kp
    return raw


def clean_track(raw):
    """skelclean gates: scale, hip bone, jump. Returns {f: joints_mm} kept."""
    if not raw:
        return {}, 0
    scales, hips = {}, {}
    for f, kp in raw.items():
        root = kp[list(HIP_IDX)].mean(axis=0)
        scales[f] = np.median(np.linalg.norm(kp - root, axis=1))
        hips[f] = np.linalg.norm(kp[HIP_IDX[0]] - kp[HIP_IDX[1]])
    med_s = np.median(list(scales.values()))
    med_h = np.median(list(hips.values()))
    kept, dropped, prev_f, prev_kp = {}, 0, None, None
    for f in sorted(raw):
        kp = raw[f]
        ok = (abs(scales[f] - med_s) <= SCALE_TOL * max(med_s, 1e-6) and
              abs(hips[f] - med_h) <= SCALE_TOL * max(med_h, 1e-6))
        if ok and prev_kp is not None:
            jump = np.mean(np.linalg.norm(kp - prev_kp, axis=1))
            ok = jump <= JUMP_M * (f - prev_f)
        if not ok:
            dropped += 1
            continue
        prev_f, prev_kp = f, kp
        root = kp[list(HIP_IDX)].mean(axis=0)
        kept[f] = np.rint((kp - root) * 1000.0).astype(int)
    return kept, dropped


def run_window(wid, root, est, override_tids, force):
    frames_dir = root / "work" / "frames" / wid
    out_path = root / "work" / "poses" / f"{wid}.json"
    print(f"{wid}:")
    if out_path.exists() and not force:
        print("  poses: exist, skip (--force to redo)")
        return True
    meta = json.loads((frames_dir / "meta.json").read_text())
    tracks_p = root / "work" / "tracks" / f"{wid}.json"
    if not tracks_p.exists():
        print(f"  MISSING {tracks_p} — rsync tracks from the mini")
        return False
    by_f = {fr["f"]: (fr["boxes"], fr["ids"])
            for fr in json.loads(tracks_p.read_text())["frames"]}

    if override_tids:
        tids, kf, how = override_tids, meta["kickFrame"], "--tids override"
    else:
        tids, kf, how = pick_tids(root, wid, meta, by_f)
    if not tids:
        print(f"  no tracks to pose ({how}) — failing this window")
        return False
    f_lo = max(0, meta["kickFrame"] - HALF_SPAN)
    f_hi = min(meta["n"] - 1, meta["kickFrame"] + HALF_SPAN)
    print(f"  tids {tids} ({how}), frames {f_lo}..{f_hi}")

    entries = []
    for tid in tids:
        raw = estimate_track(est, frames_dir, by_f, tid, f_lo, f_hi)
        kept, dropped = clean_track(raw)
        if not kept:
            print(f"  tid {tid}: nothing survived the gates "
                  f"({len(raw)} raw frames) — omitted")
            continue
        fs = sorted(kept)
        f0, f1 = fs[0], fs[-1]
        joints, ok = [], []
        for f in range(f0, f1 + 1):
            if f in kept:
                joints.append(kept[f].tolist())
                ok.append(True)
            else:
                joints.append(None)
                ok.append(False)
        entries.append({"tid": tid, "t0": round(f0 / meta["fps"], 3),
                        "fps": meta["fps"], "joints": joints, "ok": ok})
        print(f"  tid {tid}: {len(fs)} kept / {dropped} dropped / "
              f"{f1 - f0 + 1} span")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, separators=(",", ":")))
    print(f"  {len(entries)} pose tracks -> {out_path}")
    return bool(entries)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."),
                    help="directory holding work/ and models/ (default: cwd)")
    ap.add_argument("--moment", action="append", default=[])
    ap.add_argument("--tids", default=None,
                    help="comma-separated track ids to pose (single --moment "
                         "only); overrides the ball-carrier-zone pick")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    override = None
    if args.tids:
        if len(args.moment) != 1:
            sys.exit("--tids requires exactly one --moment")
        override = [int(t) for t in args.tids.split(",")]

    ids = list_moments(args.root, args.moment)
    est = load_estimator(args.root)
    ok = sum(run_window(w, args.root, est, override, args.force) for w in ids)
    print(f"sam3d: {ok}/{len(ids)} windows ready")
    return 0 if ok == len(ids) else 1


if __name__ == "__main__":
    sys.exit(main())
