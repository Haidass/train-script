#!/usr/bin/env python3
"""
Setup load directory for annealing training — resume from iter 685000.

Usage:
    python3 setup_anneal_load.py          # check status and setup if ready
    python3 setup_anneal_load.py --force  # force setup (skip existence check)

Prerequisites:
    1. The 400B training (0724) must have saved iter_0685000
    2. The 400B training must be STOPPED before launching annealing
"""
import os
import sys

ORIGINAL_CKPT_DIR = "/mnt/models/0724"
TARGET_ITER = "685000"
LOAD_DIR = "/mnt/models/0724-anneal-load-iter685k"
SAVE_DIR = "/mnt/models/0724-anneal"

def main():
    force = "--force" in sys.argv

    # Step 1: Check if iter_0685000 exists in original checkpoint dir
    iter_dir = os.path.join(ORIGINAL_CKPT_DIR, f"iter_0{TARGET_ITER}")
    print(f"Step 1: Checking for {iter_dir}")
    if os.path.isdir(iter_dir):
        print(f"  [OK] Found checkpoint iter_{TARGET_ITER}")
    elif force:
        print(f"  [WARN] Not found, but --force specified. Creating symlink anyway.")
        print(f"  [WARN] The checkpoint MUST exist before training starts!")
    else:
        # Check current latest
        latest_file = os.path.join(ORIGINAL_CKPT_DIR, "latest_checkpointed_iteration.txt")
        if os.path.exists(latest_file):
            with open(latest_file) as f:
                latest = f.read().strip()
            print(f"  [WAIT] iter_{TARGET_ITER} not saved yet. Current latest: iter_{latest}")
            remaining = int(TARGET_ITER) - int(latest)
            print(f"  Remaining: {remaining} iters ≈ {remaining * 524288 / 1e9:.1f}B tokens")
            print(f"  Estimated time: {remaining * 0.35 / 3600:.1f} hours at ~350ms/iter")
        else:
            print(f"  [ERROR] Cannot find latest_checkpointed_iteration.txt")
        print(f"\n  Re-run this script after iter_{TARGET_ITER} is saved:")
        print(f"  python3 {os.path.abspath(__file__)}")
        return 1

    # Step 2: Create load directory with symlink
    print(f"\nStep 2: Creating load directory: {LOAD_DIR}")
    os.makedirs(LOAD_DIR, exist_ok=True)

    symlink_name = f"iter_0{TARGET_ITER}"
    symlink_path = os.path.join(LOAD_DIR, symlink_name)

    # Remove existing symlink if present
    if os.path.islink(symlink_path) or os.path.exists(symlink_path):
        os.remove(symlink_path)

    os.symlink(iter_dir, symlink_path)
    print(f"  [OK] Symlink: {symlink_path} -> {iter_dir}")

    # Create latest_checkpointed_iteration.txt
    latest_file = os.path.join(LOAD_DIR, "latest_checkpointed_iteration.txt")
    with open(latest_file, "w") as f:
        f.write(TARGET_ITER)
    print(f"  [OK] {latest_file} = {TARGET_ITER}")

    # Step 3: Create save directory
    print(f"\nStep 3: Creating save directory: {SAVE_DIR}")
    os.makedirs(SAVE_DIR, exist_ok=True)
    print(f"  [OK] {SAVE_DIR}")

    # Step 4: Summary
    print(f"\n{'='*60}")
    print(f"  Setup complete!")
    print(f"{'='*60}")
    print(f"  Load dir:  {LOAD_DIR}")
    print(f"  Save dir:  {SAVE_DIR}")
    print(f"  Resume from iter: {TARGET_ITER}")
    print(f"\n  Config: /mnt/models/CODE/train_script/configs/20260727_anneal_0724_iter685k.yaml")
    print(f"\n  To launch:")
    print(f"    cd /mnt/models/CODE/train_script")
    print(f"    python3 train_script.py --config configs/20260727_anneal_0724_iter685k.yaml --resume --no-confirm")
    return 0

if __name__ == "__main__":
    sys.exit(main())
