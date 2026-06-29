#!/usr/bin/env python3
"""
LR Scheduler Templates
========================
Named templates for learning rate schedulers. Each template defines the
scheduler type and its parameters.

Megatron/MindSpeed-LLM supports several lr_decay_style values:
  - cosine:  standard cosine annealing
  - WSD:     Warmup-Stable-Decay (stable LR, then rapid cosine decay at end)
  - linear:  linear decay
  - constant: no decay

The calculator.py module can auto-compute warmup iters and decay schedule
based on total train_iters.
"""

# ============================================================
# LR Scheduler Templates
# ============================================================

LR_SCHEDULERS = {
    # ----------------------------------------------------------
    "cosine-default": {
        "description": "Cosine annealing — smooth decay from lr to min_lr",
        "lr_decay_style": "cosine",
        "warmup_ratio": 0.01,         # 1% of train_iters for warmup
        "warmup_min_iters": 500,      # at least 500 iters
        "warmup_max_iters": 10000,    # cap at 10000
        "decay_ratio": None,          # None = decay over remaining iters after warmup
        "notes": "Standard cosine schedule. Good for pretraining from scratch.",
        "supported_by_megatron": True,
    },
    # ----------------------------------------------------------
    "cosine-long-warmup": {
        "description": "Cosine with longer warmup — for large batch sizes",
        "lr_decay_style": "cosine",
        "warmup_ratio": 0.02,         # 2% warmup
        "warmup_min_iters": 2000,
        "warmup_max_iters": 20000,
        "decay_ratio": None,
        "notes": "More warmup for large-batch training stability.",
        "supported_by_megatron": True,
    },
    # ----------------------------------------------------------
    "wsd-default": {
        "description": "WSD — Warmup-Stable-Decay, stable then rapid decay",
        "lr_decay_style": "WSD",
        "warmup_ratio": 0.01,
        "warmup_min_iters": 500,
        "warmup_max_iters": 10000,
        "decay_ratio": 0.2,           # last 20% of training decays
        "notes": "Stable LR for most of training, then 20% rapid cosine decay. "
                 "Good for continued pretraining and when train_iters may change.",
        "supported_by_megatron": True,
    },
    # ----------------------------------------------------------
    "wsd-short-decay": {
        "description": "WSD with short decay — only last 10% decays",
        "lr_decay_style": "WSD",
        "warmup_ratio": 0.01,
        "warmup_min_iters": 500,
        "warmup_max_iters": 10000,
        "decay_ratio": 0.1,           # last 10%
        "notes": "Very stable training with short cooldown at end.",
        "supported_by_megatron": True,
    },
    # ----------------------------------------------------------
    "linear-decay": {
        "description": "Linear decay — simple, predictable",
        "lr_decay_style": "linear",
        "warmup_ratio": 0.01,
        "warmup_min_iters": 500,
        "warmup_max_iters": 10000,
        "decay_ratio": None,
        "notes": "Linear LR decay from lr to min_lr.",
        "supported_by_megatron": True,
    },
    # ----------------------------------------------------------
    "constant": {
        "description": "Constant LR — no decay, for fine-tuning",
        "lr_decay_style": "constant",
        "warmup_ratio": 0.001,        # minimal warmup
        "warmup_min_iters": 50,
        "warmup_max_iters": 500,
        "decay_ratio": None,
        "notes": "No LR decay. Good for short fine-tuning runs.",
        "supported_by_megatron": True,
    },
}


def list_templates():
    """Print all available LR scheduler templates."""
    print("\nLR Scheduler Templates:")
    print("=" * 100)
    for name, s in LR_SCHEDULERS.items():
        meg = "YES" if s["supported_by_megatron"] else "NO"
        print(f"  {name:<24} {s['description']}")
        print(f"  {'':24} style={s['lr_decay_style']}  warmup_ratio={s['warmup_ratio']}  decay_ratio={s['decay_ratio']}  megatron={meg}")
        print(f"  {'':24} {s['notes']}")
        print()
    return list(LR_SCHEDULERS.keys())


def get_template(name):
    """Get an LR scheduler template by name. Returns dict or None."""
    return LR_SCHEDULERS.get(name)
