#!/bin/bash
# ============================================================
# train_script — One-Click Multi-Node Training Launcher
# ============================================================
# Wrapper script for train_script.py
#
# Usage:
#   bash train.sh                      # full interactive
#   bash train.sh 16 22                # direct: use machines .16 and .22
#   bash train.sh 16 22 --fresh        # fresh training
#   bash train.sh 16 22 --dry-run      # generate scripts only
#   bash train.sh --list               # list machines
#   bash train.sh --kill 16 22         # kill training on .16 and .22
#   bash train.sh --monitor <log>      # monitor a log file
#   bash train.sh --npu 16 22          # NPU monitoring only
#   bash train.sh --help
#
# All args are passed through to train_script.py (or kill_all.py / monitor.py)
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="python3"

# Check Python
if ! command -v $PYTHON &>/dev/null; then
    echo "[ERROR] python3 not found"
    exit 1
fi

# Route to subcommands
case "${1:-}" in
    --kill)
        shift
        exec $PYTHON "$SCRIPT_DIR/kill_all.py" "$@"
        ;;
    --monitor)
        shift
        exec $PYTHON "$SCRIPT_DIR/monitor.py" "$@"
        ;;
    --npu)
        shift
        exec $PYTHON "$SCRIPT_DIR/monitor.py" --npu-only "$@"
        ;;
    --list)
        exec $PYTHON "$SCRIPT_DIR/train_script.py" --list
        ;;
    --help|-h)
        echo "train_script — Multi-Node MindSpeed-LLM Training Orchestrator"
        echo ""
        echo "Usage:"
        echo "  bash train.sh                      # full interactive mode"
        echo "  bash train.sh 16 22                # direct: machines .16 + .22"
        echo "  bash train.sh 16 22 --fresh        # fresh training (no --load)"
        echo "  bash train.sh 16 22 --resume       # force resume (--load)"
        echo "  bash train.sh 16 22 --dry-run      # generate scripts, don't launch"
        echo "  bash train.sh 16 22 --no-confirm   # skip confirmation (automation)"
        echo "  bash train.sh --list               # list all machines"
        echo "  bash train.sh --kill [machine_ids] # kill all training processes"
        echo "  bash train.sh --monitor <log_file> # monitor a training run"
        echo "  bash train.sh --npu [machine_ids]  # NPU monitoring only"
        echo ""
        echo "Machine IDs: 5  7  12  14  16  18  20  22"
        echo ""
        echo "The first machine in the list becomes the master (NODE_RANK=0)."
        echo "All machines share /mnt via NFS, so rank_table and checkpoints"
        echo "are accessible from all nodes."
        echo ""
        echo "For full documentation, see README.md"
        exit 0
        ;;
    *)
        exec $PYTHON "$SCRIPT_DIR/train_script.py" "$@"
        ;;
esac
