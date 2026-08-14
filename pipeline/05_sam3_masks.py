#!/usr/bin/env python3
"""STUDIO stage — SAM 3 box-prompted masks: team split + viewer media.

Runs on luis@mac-studio with cwd=~/kinesis (torch/MPS venv, models in
./models/sam3-hf). No repo dependency: relative paths under --root only.
Inputs are the rsynced work/frames/<id>/ and work/tracks/<id>.json; see
pipeline/README.md for the push/pull commands.

Per window:
  * every tracked box is mask-prompted through Sam3TrackerModel at 960 px
    width (bfloat16 on MPS, mask k belongs to prompted box k);
  * TEAM SPLIT — per track, the median torso colour (upper 40 % of the mask)
    in Lab space, averaged over the window, 2-means clustered; the brighter
    cluster (higher L) is team 'B' (Real Madrid white), the darker is 'A'
    (Barcelona). A third cluster is attempted for the keepers: if it
    separates cleanly its members get gk: true; otherwise gk stays null —
    the nearest-to-goal heuristic is deliberately NOT guessed here.
  * KICKER PORTRAIT — at the kick frame (meta.kickFrame, the annotated
    event), the largest tracked box is cut out at native resolution and
    composited on coal #14100A -> work/media/<id>/portrait.webp (<=512 px
    tall).
  * SILHOUETTE STRIP — every 8th frame, all player masks filled amber on
    coal, 640 px wide -> work/media/<id>/strip_%02d.webp.

NO raw broadcast frames are written — only mask-derived cutouts/silhouettes.

Output: work/teams/<id>.json
    {"id", "kickFrame", "portrait_tid",
     "tids": {tid: {"team": "A"|"B", "confidence": 0..1, "gk": bool|null}}}

Usage (on the studio):
    cd ~/kinesis && ./venv/bin/python 05_sam3_masks.py [--root .]
        [--moment ID ...] [--force]
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np      # noqa: E402

MODEL_SUBDIR = "models/sam3-hf"
PROMPT_W = 960
STRIP_W = 640
STRIP_EVERY = 8
PORTRAIT_MAX_H = 512
COAL_BGR = (10, 16, 20)         # #14100A
AMBER_BGR = (84, 180, 255)      # rgb(255, 180, 84)


def list_moments(root, wanted):
    metas = sorted((root / "work" / "frames").glob("*/meta.json"))
    ids = [p.parent.name for p in metas]
    if wanted:
        missing = [m for m in wanted if m not in ids]
        if missing:
            sys.exit(f"unknown moment id(s) under {root}/work/frames: "
                     f"{missing}\n  known: {ids}")
        ids = wanted
    if not ids:
        sys.exit(f"no windows under {root}/work/frames — rsync frames/tracks "
                 f"from the mini first (see pipeline/README.md)")
    return ids


def load_models(root):
    import torch
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor
    mdir = str(root / MODEL_SUBDIR)
    if not (root / MODEL_SUBDIR).exists():
        sys.exit(f"MISSING model dir {mdir}")
    model = Sam3TrackerModel.from_pretrained(
        mdir, dtype=torch.bfloat16).to("mps").eval()
    proc = Sam3TrackerProcessor.from_pretrained(mdir)
    return model, proc


def sam_masks(model, proc, rgb, boxes):
    """Box-prompted masks; mask k belongs to prompted box k (xyxy pixels
    in `rgb`). Returns bool array (N, H, W)."""
    import torch
    inp = proc(images=rgb,
               input_boxes=[[list(map(float, b)) for b in boxes]],
               return_tensors="pt").to("mps")
    for k, v in list(inp.items()):
        if isinstance(v, torch.Tensor) and v.dtype == torch.float32:
            inp[k] = v.to(torch.bfloat16)
    with torch.inference_mode():
        out = model(**inp, multimask_output=False)
    masks = proc.post_process_masks(
        out.pred_masks.float().cpu(),
        inp["original_sizes"].cpu())[0][:, 0].numpy() > 0
    return masks


def torso_median_lab(lab_img, mask, box):
    """Median Lab of the mask restricted to the upper 40 % of the box."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    y2t = y1 + max(1, int(round(0.4 * (y2 - y1))))
    sub_m = mask[max(0, y1):y2t, max(0, x1):x2]
    sub_c = lab_img[max(0, y1):y2t, max(0, x1):x2]
    if sub_m.sum() < 20:
        return None
    return np.median(sub_c[sub_m].reshape(-1, 3).astype(np.float32), axis=0)


def kmeans(X, k, seed=0, iters=60):
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    while len(C) < k:                     # k-means++ seeding
        d2 = np.min([np.sum((X - c) ** 2, axis=1) for c in C], axis=0)
        p = d2 / max(d2.sum(), 1e-9)
        C.append(X[rng.choice(len(X), p=p)])
    C = np.array(C, dtype=np.float64)
    for _ in range(iters):
        a = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), axis=1)
        newC = np.array([X[a == j].mean(0) if np.any(a == j) else C[j]
                         for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return a, C


def split_teams(track_lab):
    """{tid: mean Lab} -> {tid: {team, confidence, gk}}."""
    tids = sorted(track_lab)
    X = np.array([track_lab[t] for t in tids], dtype=np.float64)
    a2, C2 = kmeans(X, 2)
    bright = int(np.argmax(C2[:, 0]))          # higher L = Real Madrid white
    team_of_cluster = {bright: "B", 1 - bright: "A"}

    gk_members = set()
    if len(tids) >= 6:
        a3, C3 = kmeans(X, 3, seed=1)
        sizes = np.bincount(a3, minlength=3)
        small = int(np.argmin(sizes))
        others = [j for j in range(3) if j != small]
        d_small = min(np.linalg.norm(C3[small] - C3[j]) for j in others)
        d_big = np.linalg.norm(C3[others[0]] - C3[others[1]])
        # intra-cluster spread of the two big (team) clusters
        spread = [np.linalg.norm(X[a3 == j] - C3[j], axis=1).mean()
                  for j in others if np.any(a3 == j)]
        spread = float(np.mean(spread)) if spread else 1e9
        separable = (0 < sizes[small] <= max(2, len(tids) // 6)
                     and all(sizes[j] >= 3 for j in others)
                     and d_small > 20.0
                     and d_small > 3.0 * spread
                     and d_small > 0.3 * d_big)
        if separable:
            gk_members = {tids[i] for i in range(len(tids)) if a3[i] == small}

    out = {}
    for i, tid in enumerate(tids):
        d = [np.linalg.norm(X[i] - C2[j]) for j in range(2)]
        own, other = d[a2[i]], d[1 - a2[i]]
        conf = max(0.0, min(1.0, (other / max(own + other, 1e-9) - 0.5) * 2))
        gk = tid in gk_members
        out[str(tid)] = {
            "team": team_of_cluster[int(a2[i])],
            "confidence": round(0.3 if gk else conf, 3),
            # gk kit matches neither team's — separable third cluster only;
            # otherwise honestly null (no nearest-to-goal guessing here)
            "gk": True if gk else (None if not gk_members else False),
        }
    return out


def save_webp(path, img):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img, [cv2.IMWRITE_WEBP_QUALITY, 90]):
        sys.exit(f"cv2.imwrite failed for {path} (WebP support missing?)")


def run_window(wid, root, model, proc, force):
    import cv2
    frames_dir = root / "work" / "frames" / wid
    out_teams = root / "work" / "teams" / f"{wid}.json"
    media_dir = root / "work" / "media" / wid
    print(f"{wid}:")
    if out_teams.exists() and (media_dir / "portrait.webp").exists() \
            and not force:
        print("  teams+media: exist, skip (--force to redo)")
        return True
    meta = json.loads((frames_dir / "meta.json").read_text())
    tracks_p = root / "work" / "tracks" / f"{wid}.json"
    if not tracks_p.exists():
        print(f"  MISSING {tracks_p} — rsync tracks from the mini")
        return False
    tracks = json.loads(tracks_p.read_text())
    by_f = {fr["f"]: (fr["boxes"], fr["ids"]) for fr in tracks["frames"]}

    track_lab_frames = {}
    strip_i = 0
    for f in range(meta["n"]):
        boxes, ids = by_f.get(f, ([], []))
        if not boxes:
            continue
        img = cv2.imread(str(frames_dir / f"f{f + 1:04d}.jpg"))
        if img is None:
            print(f"  unreadable frame f{f + 1:04d}.jpg — skipping frame")
            continue
        s = PROMPT_W / img.shape[1]
        small = cv2.resize(img, (PROMPT_W, int(round(img.shape[0] * s))))
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        sboxes = [[b[0] * s, b[1] * s, b[2] * s, b[3] * s] for b in boxes]
        masks = sam_masks(model, proc, rgb, sboxes)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2Lab)
        for m, box, tid in zip(masks, sboxes, ids):
            med = torso_median_lab(lab, m, box)
            if med is not None:
                track_lab_frames.setdefault(tid, []).append(med)
        if f % STRIP_EVERY == 0:
            union = np.zeros(small.shape[:2], dtype=bool)
            for m in masks:
                union |= m
            canvas = np.full_like(small, COAL_BGR, dtype=np.uint8)
            canvas[union] = AMBER_BGR
            sw = STRIP_W / canvas.shape[1]
            strip = cv2.resize(canvas,
                               (STRIP_W, int(round(canvas.shape[0] * sw))),
                               interpolation=cv2.INTER_AREA)
            save_webp(media_dir / f"strip_{strip_i:02d}.webp", strip)
            strip_i += 1
        if (f + 1) % 25 == 0:
            print(f"  frame {f + 1}/{meta['n']}")

    if not track_lab_frames:
        print("  no usable masks — nothing to split; failing this window")
        return False
    track_lab = {t: np.median(np.array(v), axis=0)
                 for t, v in track_lab_frames.items()}
    tids = split_teams(track_lab)

    # ------- kicker portrait at the kick frame, native resolution
    kf = meta["kickFrame"]
    portrait_tid = None
    boxes, ids = by_f.get(kf, ([], []))
    if not boxes:       # nearest frame that has boxes
        for d in range(1, 13):
            for cand in (kf - d, kf + d):
                if cand in by_f:
                    kf, (boxes, ids) = cand, by_f[cand]
                    break
            if boxes:
                break
    if boxes:
        img = cv2.imread(str(frames_dir / f"f{kf + 1:04d}.jpg"))
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        i = int(np.argmax(areas))
        portrait_tid = ids[i]
        box = boxes[i]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = sam_masks(model, proc, rgb, [box])[0]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        px, py = int(0.15 * (x2 - x1)) + 4, int(0.15 * (y2 - y1)) + 4
        x1, y1 = max(0, x1 - px), max(0, y1 - py)
        x2 = min(img.shape[1], x2 + px)
        y2 = min(img.shape[0], y2 + py)
        cut = np.full_like(img[y1:y2, x1:x2], COAL_BGR, dtype=np.uint8)
        m = mask[y1:y2, x1:x2]
        cut[m] = img[y1:y2, x1:x2][m]
        if cut.shape[0] > PORTRAIT_MAX_H:
            sc = PORTRAIT_MAX_H / cut.shape[0]
            cut = cv2.resize(cut, (max(1, int(round(cut.shape[1] * sc))),
                                   PORTRAIT_MAX_H),
                             interpolation=cv2.INTER_AREA)
        save_webp(media_dir / "portrait.webp", cut)
    else:
        print("  no boxes near the kick frame — no portrait")

    out_teams.parent.mkdir(parents=True, exist_ok=True)
    out_teams.write_text(json.dumps({
        "id": wid, "kickFrame": meta["kickFrame"],
        "portrait_tid": portrait_tid, "tids": tids,
    }, indent=1))
    na, nb = (sum(1 for v in tids.values() if v["team"] == t)
              for t in ("A", "B"))
    print(f"  teams: {na} A / {nb} B "
          f"({sum(1 for v in tids.values() if v['gk'] is True)} gk), "
          f"{strip_i} strips, portrait tid {portrait_tid} -> {out_teams}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."),
                    help="directory holding work/ and models/ (default: cwd)")
    ap.add_argument("--moment", action="append", default=[])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ids = list_moments(args.root, args.moment)
    model, proc = load_models(args.root)
    ok = sum(run_window(w, args.root, model, proc, args.force) for w in ids)
    print(f"sam3 masks: {ok}/{len(ids)} windows ready")
    return 0 if ok == len(ids) else 1


if __name__ == "__main__":
    sys.exit(main())
