#!/bin/bash
# ============================================================
# 3-Stage Fresh Pretraining: 358.2B total
# Stage 1: 150B, 70/1/29, warmup 4B, no decay
# Stage 2: 150B, 60/5/35, no decay
# Stage 3: 58.2B, 80/4.1/15.9, 20B decay
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CONFIGS_DIR="configs"
CKPT_DIR="/mnt/models/00_TRAIN_RES/0809-fresh-386b-lr1.5e-3"

# ---- Stage 1: fresh 150B ----
echo "============================================================"
echo "  STAGE 1/3: Fresh 150B (0 → 286102), 70/1/29, no decay"
echo "============================================================"
python3 train_script.py --config "$CONFIGS_DIR/20260813_qwen3-143M_fresh_386b-stage1.yaml" --fresh --no-confirm

echo ""
echo "Stage 1 complete. Checking checkpoint..."
if [ ! -d "$CKPT_DIR/iter_0286102" ] && [ ! -d "$CKPT_DIR/iter_0286100" ]; then
    echo "WARNING: Expected checkpoint not found in $CKPT_DIR"
    echo "Available checkpoints:"
    ls -d "$CKPT_DIR"/iter_* 2>/dev/null || echo "  (none)"
    echo "Please verify before starting Stage 2."
    exit 1
fi

# ---- Stage 2: resume 150B ----
echo ""
echo "============================================================"
echo "  STAGE 2/3: Resume 150B (286102 → 572204), 60/5/35, no decay"
echo "============================================================"
python3 train_script.py --config "$CONFIGS_DIR/20260813_qwen3-143M_fresh_386b-stage2.yaml" --resume --no-confirm

echo ""
echo "Stage 2 complete. Checking checkpoint..."
if [ ! -d "$CKPT_DIR/iter_0572204" ] && [ ! -d "$CKPT_DIR/iter_0572200" ]; then
    echo "WARNING: Expected checkpoint not found in $CKPT_DIR"
    echo "Available checkpoints:"
    ls -d "$CKPT_DIR"/iter_* 2>/dev/null || echo "  (none)"
    echo "Please verify before starting Stage 3."
    exit 1
fi

# ---- Stage 3: resume 58.2B with 20B decay ----
echo ""
echo "============================================================"
echo "  STAGE 3/3: Resume 58.2B (572204 → 683307), 80/4.1/15.9, 20B decay"
echo "============================================================"
python3 train_script.py --config "$CONFIGS_DIR/20260813_qwen3-143M_fresh_386b-stage3.yaml" --resume --no-confirm

echo ""
echo "============================================================"
echo "  ALL 3 STAGES COMPLETE!"
echo "  Total: 358.2B tokens, 683307 iters"
echo "  Checkpoint: $CKPT_DIR"
echo "============================================================"
