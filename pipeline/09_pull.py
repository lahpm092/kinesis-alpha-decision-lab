#!/usr/bin/env python3
"""Move work between the mini and the studio, then optionally export.

The Mac mini orchestrates; luis@mac-studio (M3 Ultra) runs the heavy SAM
stages 05/06/07 against ~/kinesis. This stage is the courier:

    --push   rsync the studio's INPUTS up:   work/windows.json,
             work/frames/, work/tracks/  ->  studio:~/kinesis/work/
             (plus the studio copies of 05/06/07 themselves, so the studio
             never needs the repo)
    (default) rsync the studio's OUTPUTS back: work/{teams,poses,ball,media}
             -> local work/
    --export then run pipeline/08_export.py locally

All transfers use the dedicated key ~/.ssh/id_ed25519_mac_studio_simulations.
rsync is incremental, so re-running is cheap and idempotent by nature.

Usage:
    pipeline/.venv/bin/python pipeline/09_pull.py [--push] [--export]
        [--moment ID ...]
"""
import argparse
import subprocess
import sys

from common import REPO, WORK, STUDIO_HOST, STUDIO_KEY, STUDIO_ROOT

PULL_DIRS = ["teams", "poses", "ball", "media"]
PUSH_DIRS = ["frames", "tracks"]
STUDIO_STAGES = ["05_sam3_masks.py", "06_sam3d.py", "07_ball.py"]


def ssh_base():
    if not STUDIO_KEY.exists():
        sys.exit(f"MISSING ssh key {STUDIO_KEY}")
    return f"ssh -i {STUDIO_KEY}"


def remote_exists(path):
    r = subprocess.run(["ssh", "-i", str(STUDIO_KEY), STUDIO_HOST,
                        f"test -e {path}"], capture_output=True)
    return r.returncode == 0


def rsync(src, dst, moment_filter=None):
    cmd = ["rsync", "-a", "--info=stats1", "-e", ssh_base()]
    if moment_filter:
        for m in moment_filter:
            cmd += ["--include", f"/{m}", "--include", f"/{m}/**",
                    "--include", f"/{m}.json"]
        cmd += ["--include", "/meta.json", "--exclude", "/*"]
    cmd += [src, dst]
    print(f"  {src} -> {dst}")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        print(f"  rsync failed (exit {r.returncode})")
        return False
    return True


def push(moments):
    ok = True
    subprocess.run(["ssh", "-i", str(STUDIO_KEY), STUDIO_HOST,
                    f"mkdir -p {STUDIO_ROOT}/work"], check=True)
    if (WORK / "windows.json").exists():
        ok &= rsync(str(WORK / "windows.json"),
                    f"{STUDIO_HOST}:{STUDIO_ROOT}/work/")
    for d in PUSH_DIRS:
        src = WORK / d
        if not src.exists():
            print(f"  {src} missing locally — run stages 02/03 first")
            ok = False
            continue
        ok &= rsync(str(src) + "/",
                    f"{STUDIO_HOST}:{STUDIO_ROOT}/work/{d}/", moments)
    for s in STUDIO_STAGES:
        ok &= rsync(str(REPO / "pipeline" / s),
                    f"{STUDIO_HOST}:{STUDIO_ROOT}/")
    return ok


def pull(moments):
    ok = True
    for d in PULL_DIRS:
        remote = f"{STUDIO_ROOT}/work/{d}"
        if not remote_exists(remote):
            print(f"  studio has no work/{d} yet — "
                  f"run the studio stages first")
            continue
        (WORK / d).mkdir(parents=True, exist_ok=True)
        ok &= rsync(f"{STUDIO_HOST}:{remote}/", str(WORK / d) + "/", moments)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true",
                    help="send inputs (frames/tracks/windows + studio "
                         "stages) up instead of pulling outputs")
    ap.add_argument("--export", action="store_true",
                    help="run 08_export.py after pulling")
    ap.add_argument("--moment", action="append", default=[],
                    help="restrict transfer to these window ids")
    args = ap.parse_args()

    if args.push:
        ok = push(args.moment)
        print("push:", "done" if ok else "INCOMPLETE")
        return 0 if ok else 1

    ok = pull(args.moment)
    print("pull:", "done" if ok else "INCOMPLETE")
    if args.export:
        cmd = [sys.executable, str(REPO / "pipeline" / "08_export.py")]
        for m in args.moment:
            cmd += ["--moment", m]
        print(f"export: {' '.join(cmd)}")
        return subprocess.run(cmd).returncode
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
