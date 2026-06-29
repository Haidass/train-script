#!/usr/bin/env python3
"""
Training Parameter Templates
=============================
Named templates for training hyperparameters. Each template bundles a set
of training defaults (batch size, LR, optimizer, etc.) that work well
together for a specific use case.

Templates are starting points — users can override any field interactively
or via YAML config. The calculator.py module can auto-compute derived values
like train_iters from token targets.
"""

# ============================================================
# Training Parameter Templates
# ============================================================

TRAINING_TEMPLATES = {
    # ----------------------------------------------------------
    "pretrain-default": {
        "description": "Standard pretraining — cosine LR, moderate batch size",
        "source_ref": "Based on MindSpeed-LLM Qwen3 pretrain scripts",
        "tp": 1,
        "pp": 1,
        "mbs": 13,
        "gbs": 1664,
        "lr": "5e-4",
        "min_lr": "5e-5",
        "lr_decay_style": "cosine",
        "lr_warmup_iters": 3000,
        "weight_decay": "1e-4",
        "clip_grad": "1.0",
        "adam_beta1": "0.9",
        "adam_beta2": "0.95",
        "initial_loss_scale": "4096",
        "seed": "42",
        "bf16": True,
        "use_distributed_optimizer": True,
        "overlap_grad_reduce": True,
    },
    # ----------------------------------------------------------
    "pretrain-large-batch": {
        "description": "Large batch pretraining — higher LR, more warmup",
        "source_ref": "Scaled-up batch size for multi-node (8+ nodes)",
        "tp": 1,
        "pp": 1,
        "mbs": 13,
        "gbs": 6656,           # 4x default
        "lr": "8e-4",
        "min_lr": "8e-5",
        "lr_decay_style": "cosine",
        "lr_warmup_iters": 5000,
        "weight_decay": "1e-4",
        "clip_grad": "1.0",
        "adam_beta1": "0.9",
        "adam_beta2": "0.95",
        "initial_loss_scale": "4096",
        "seed": "42",
        "bf16": True,
        "use_distributed_optimizer": True,
        "overlap_grad_reduce": True,
    },
    # ----------------------------------------------------------
    "pretrain-small-model": {
        "description": "Small model (<500M) — lower LR, smaller batch",
        "source_ref": "Optimized for 100M-500M param models",
        "tp": 1,
        "pp": 1,
        "mbs": 13,
        "gbs": 832,            # smaller batch for small models
        "lr": "3e-4",
        "min_lr": "3e-5",
        "lr_decay_style": "cosine",
        "lr_warmup_iters": 2000,
        "weight_decay": "1e-4",
        "clip_grad": "1.0",
        "adam_beta1": "0.9",
        "adam_beta2": "0.95",
        "initial_loss_scale": "4096",
        "seed": "42",
        "bf16": True,
        "use_distributed_optimizer": True,
        "overlap_grad_reduce": True,
    },
    # ----------------------------------------------------------
    "pretrain-wsd": {
        "description": "WSD scheduler — warmup-stable-deay, good for continued pretraining",
        "source_ref": "WSD: stable LR then rapid decay at end",
        "tp": 1,
        "pp": 1,
        "mbs": 13,
        "gbs": 1664,
        "lr": "6e-4",
        "min_lr": "6e-5",
        "lr_decay_style": "WSD",
        "lr_warmup_iters": 3000,
        "weight_decay": "1e-4",
        "clip_grad": "1.0",
        "adam_beta1": "0.9",
        "adam_beta2": "0.95",
        "initial_loss_scale": "4096",
        "seed": "42",
        "bf16": True,
        "use_distributed_optimizer": True,
        "overlap_grad_reduce": True,
    },
    # ----------------------------------------------------------
    "finetune-full": {
        "description": "Full fine-tuning — lower LR, cosine decay",
        "source_ref": "For fine-tuning a pretrained checkpoint",
        "tp": 1,
        "pp": 1,
        "mbs": 8,
        "gbs": 256,
        "lr": "1e-5",
        "min_lr": "1e-6",
        "lr_decay_style": "cosine",
        "lr_warmup_iters": 100,
        "weight_decay": "1e-2",
        "clip_grad": "1.0",
        "adam_beta1": "0.9",
        "adam_beta2": "0.999",
        "initial_loss_scale": "4096",
        "seed": "42",
        "bf16": True,
        "use_distributed_optimizer": True,
        "overlap_grad_reduce": True,
    },
}


def list_templates():
    """Print all available training templates."""
    print("\nTraining Parameter Templates:")
    print("=" * 100)
    for name, t in TRAINING_TEMPLATES.items():
        print(f"  {name:<24} {t['description']}")
        print(f"  {'':24} mbs={t['mbs']} gbs={t['gbs']} lr={t['lr']} decay={t['lr_decay_style']} warmup={t['lr_warmup_iters']}")
        print(f"  {'':24} source: {t['source_ref']}")
        print()
    return list(TRAINING_TEMPLATES.keys())


def get_template(name):
    """Get a training template by name. Returns dict or None."""
    return TRAINING_TEMPLATES.get(name)
