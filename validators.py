#!/usr/bin/env python3
"""
Validation Rules
=================
All training configuration validation logic lives here.

Design goal: each rule is a standalone function that returns
(severity, message). This makes it easy to add new rules without
touching the main orchestrator code.

Severity levels:
  - "error":   blocks launch — must fix before proceeding
  - "warning": alerts user but allows launch
  - "info":    informational note

To add a new rule:
  1. Write a function: def validate_xxx(params, model, context) -> list[(severity, msg)]
  2. Add it to ALL_RULES list at the bottom
  3. That's it — run_all() will pick it up automatically

Params dict contains: tp, pp, mbs, gbs, train_iters, lr, etc.
Model dict comes from templates/models.py (num_layers, hidden_size, etc.)
Context dict contains: n_nodes, npus_per_node, world_size, data_info, etc.
"""

from typing import Dict, List, Tuple

# ============================================================
# Rule type: (severity, category, message)
# ============================================================
Rule = Tuple[str, str, str]  # (severity, category, message)


# ============================================================
# Batch Size Rules
# ============================================================

def validate_batch_arithmetic(params, model, ctx) -> List[Rule]:
    """Verify GBS = MBS * DP * TP * PP, where DP = world_size / (TP * PP)."""
    rules = []
    tp = int(params.get("tp", 1))
    pp = int(params.get("pp", 1))
    mbs = int(params.get("mbs", 1))
    gbs = int(params.get("gbs", 1))
    world_size = ctx.get("world_size", 1)

    dp = world_size // (tp * pp)

    if tp * pp > world_size:
        rules.append(("error", "batch",
            f"TP*PP ({tp}*{pp}={tp*pp}) > world_size ({world_size}). "
            f"Need world_size >= TP*PP."))
        return rules

    if world_size % (tp * pp) != 0:
        rules.append(("error", "batch",
            f"world_size ({world_size}) not divisible by TP*PP ({tp*pp}). "
            f"DP = {world_size}/{tp*pp} = {world_size/(tp*pp):.1f} (not integer)."))

    # GBS must be divisible by MBS * DP (num_micro_batches = GBS / (MBS * DP) must be integer)
    micro_batch_per_rank = mbs * dp
    if gbs % micro_batch_per_rank != 0:
        rules.append(("error", "batch",
            f"GBS ({gbs}) not divisible by MBS * DP ({mbs} * {dp} = {micro_batch_per_rank}). "
            f"num_micro_batches = GBS / (MBS*DP) = {gbs/micro_batch_per_rank:.1f} (must be integer). "
            f"Either set GBS to a multiple of {micro_batch_per_rank}, or adjust MBS/TP/PP/world_size."))
    else:
        num_micro_batches = gbs // micro_batch_per_rank
        if num_micro_batches > 32:
            rules.append(("warning", "batch",
                f"num_micro_batches = GBS / (MBS*DP) = {num_micro_batches} (large). "
                f"Each rank processes {num_micro_batches} micro-batches per iteration."))

    # Warn if DP is very large
    if dp > 64:
        rules.append(("warning", "batch",
            f"Data parallelism is very large (DP={dp}). "
            f"Consider increasing TP or PP for better communication/computation ratio."))

    # Warn if GBS is very small
    if gbs < 32:
        rules.append(("warning", "batch",
            f"GBS={gbs} is very small. "
            f"Small batch size leads to noisy gradients and slow convergence."))

    return rules


def validate_mbs_memory(params, model, ctx) -> List[Rule]:
    """Warn if MBS might cause OOM based on model size and seq_length."""
    rules = []
    mbs = int(params.get("mbs", 1))
    seq_length = int(params.get("seq_length", 4096))
    hidden = model.get("hidden_size", 768)
    num_layers = model.get("num_layers", 28)

    # Rough HBM estimate: activations + model + optimizer
    # Activation memory per layer ≈ mbs * seq_length * hidden * 34 bytes (bf16 + grad)
    act_per_layer = mbs * seq_length * hidden * 34
    total_act = act_per_layer * num_layers
    # Model + optimizer ≈ 16 bytes per param (bf16 + fp32 + grad + optimizer state)
    param_count = estimate_params(model)
    model_mem = param_count * 16

    total_mem_gb = (total_act + model_mem) / 1e9
    hbm_per_npu = 64  # 910B3 has 64GB HBM

    # With distributed optimizer, model/optimizer is sharded across DP
    tp = int(params.get("tp", 1))
    pp = int(params.get("pp", 1))
    world_size = ctx.get("world_size", 1)
    dp = world_size // (tp * pp)
    per_npu_mem = (total_act / tp + model_mem / dp / pp) / 1e9

    if per_npu_mem > hbm_per_npu * 0.9:
        rules.append(("warning", "memory",
            f"Estimated HBM usage: {per_npu_mem:.1f}GB per NPU (limit: {hbm_per_npu}GB). "
            f"May cause OOM. Consider reducing MBS ({mbs}) or increasing TP ({tp})."))

    return rules


# ============================================================
# Model Architecture Rules
# ============================================================

def validate_model_structure(params, model, ctx) -> List[Rule]:
    """Verify model architecture parameters are internally consistent."""
    rules = []

    H = model.get("hidden_size", 768)
    L = model.get("num_layers", 28)
    A = model.get("num_attention_heads", 12)
    F = model.get("ffn_hidden_size", 1536)
    G = model.get("num_query_groups", 4)
    KV = model.get("kv_channels", 64)
    V = model.get("padded_vocab_size", 73440)
    max_pos = model.get("max_position_embeddings", 4096)
    seq_len = int(params.get("seq_length", 4096))

    # Rule: hidden_size divisible by num_attention_heads
    if H % A != 0:
        rules.append(("error", "model",
            f"hidden_size ({H}) not divisible by num_attention_heads ({A}). "
            f"head_dim = {H}/{A} = {H/A:.1f} (must be integer)."))

    # Rule: num_query_groups must divide num_attention_heads (GQA)
    if A % G != 0:
        rules.append(("error", "model",
            f"num_attention_heads ({A}) not divisible by num_query_groups ({G}). "
            f"GQA requires heads to be a multiple of KV groups."))

    # Rule: kv_channels * num_attention_heads should equal hidden_size
    if KV * A != H:
        rules.append(("warning", "model",
            f"kv_channels * num_attention_heads ({KV} * {A} = {KV*A}) != hidden_size ({H}). "
            f"This is unusual — verify this is intentional."))

    # Rule: seq_length should not exceed max_position_embeddings
    if seq_len > max_pos:
        rules.append(("error", "model",
            f"seq_length ({seq_len}) > max_position_embeddings ({max_pos}). "
            f"Model cannot attend to sequences longer than its position embedding range."))

    # Rule: ffn_hidden_size should be reasonable multiple of hidden_size
    if F < H:
        rules.append(("warning", "model",
            f"ffn_hidden_size ({F}) < hidden_size ({H}). "
            f"Usually FFN is 2x-4x hidden size."))
    ratio = F / H
    if ratio > 8:
        rules.append(("warning", "model",
            f"ffn_hidden_size/hidden_size ratio = {ratio:.1f} (very large). "
            f"Typical range is 2x-4x."))

    # Rule: vocab size should be reasonable
    if V < 1000:
        rules.append(("warning", "model",
            f"padded_vocab_size ({V}) seems very small. Typical LLM vocab is 30K-200K."))

    return rules


def validate_model_size(params, model, ctx) -> List[Rule]:
    """Check if model size makes sense for the given hardware."""
    rules = []
    param_m = estimate_params(model)
    world_size = ctx.get("world_size", 8)

    # Rough guidance: each NPU (64GB) can handle ~3B params with distributed optimizer
    max_params_per_npu = 3e9
    total_capacity = max_params_per_npu * world_size

    if param_m * 1e6 > total_capacity:
        rules.append(("warning", "model_size",
            f"Model has ~{param_m:.0f}M params, total cluster capacity ~{total_capacity/1e6:.0f}M. "
            f"May not fit in memory with current parallelism config."))

    return rules


# ============================================================
# LR / Scheduler Rules
# ============================================================

def validate_lr(params, model, ctx) -> List[Rule]:
    """Check learning rate and scheduler parameters."""
    rules = []
    lr = float(params.get("lr", "5e-4"))
    min_lr = float(params.get("min_lr", "5e-5"))
    warmup = int(params.get("lr_warmup_iters", 3000))
    train_iters = int(params.get("train_iters", 300000))
    decay_style = params.get("lr_decay_style", "cosine")

    # Rule: min_lr < lr
    if min_lr >= lr:
        rules.append(("error", "lr",
            f"min_lr ({min_lr}) >= lr ({lr}). "
            f"min_lr must be less than lr for decay schedules."))

    # Rule: warmup should be < 20% of train_iters
    if warmup >= train_iters * 0.2:
        rules.append(("warning", "lr",
            f"lr_warmup_iters ({warmup}) >= 20% of train_iters ({train_iters}). "
            f"Warmup is too long relative to total training."))

    # Rule: warmup should be > 0
    if warmup <= 0:
        rules.append(("error", "lr",
            f"lr_warmup_iters ({warmup}) <= 0. "
            f"Warmup is needed to avoid training instability at the start."))

    # Rule: LR range check based on model size
    param_m = estimate_params(model)
    if param_m < 500 and lr > 1e-3:
        rules.append(("warning", "lr",
            f"LR={lr} is high for a {param_m:.0f}M param model. "
            f"Small models typically use LR < 1e-3."))
    if param_m > 3000 and lr > 5e-4:
        rules.append(("warning", "lr",
            f"LR={lr} is high for a {param_m:.0f}M param model. "
            f"Large models typically use LR < 5e-4."))

    return rules


# ============================================================
# Data Rules
# ============================================================

def validate_data_config(params, model, ctx) -> List[Rule]:
    """Check data directory and weight configuration."""
    rules = []
    data_dirs = params.get("data_dirs", [])
    dir_weights = params.get("dir_weights", [])

    if len(data_dirs) == 0:
        rules.append(("error", "data",
            "No data directories specified. Training needs at least one dataset."))
        return rules

    # dir_weights is optional — if not provided, pure mixing (equal probability per file)
    if len(dir_weights) > 0:
        if len(data_dirs) != len(dir_weights):
            rules.append(("error", "data",
                f"Number of data_dirs ({len(data_dirs)}) != dir_weights ({len(dir_weights)}). "
                f"Each data directory must have a corresponding weight, or omit dir_weights for pure mixing."))

        # Check weights sum to ~1.0
        try:
            total_weight = sum(float(w) for w in dir_weights)
            if abs(total_weight - 1.0) > 0.05:
                rules.append(("warning", "data",
                    f"Weights sum to {total_weight:.3f} (expected ~1.0). "
                    f"Megatron will still work but data ratio will be off."))
        except ValueError:
            rules.append(("error", "data",
                f"Invalid weight values: {dir_weights}. All weights must be numeric."))

    # Check data_info from inspector if available
    data_info = ctx.get("data_info", {})
    if data_info:
        total_tokens = data_info.get("total_tokens_b", 0)
        target_tokens = ctx.get("target_tokens_b", 0)
        if target_tokens > 0 and total_tokens > 0:
            epochs = target_tokens / total_tokens if total_tokens > 0 else 0
            if epochs > 10:
                rules.append(("warning", "data",
                    f"Target {target_tokens}B tokens but data only has ~{total_tokens:.1f}B. "
                    f"Will train for {epochs:.1f} epochs — may overfit."))
            if total_tokens < target_tokens:
                rules.append(("info", "data",
                    f"Data has {total_tokens:.1f}B tokens, target is {target_tokens}B. "
                    f"Will repeat data {epochs:.1f}x."))

    return rules


# ============================================================
# Checkpoint Rules
# ============================================================

def validate_checkpoint(params, model, ctx) -> List[Rule]:
    """Check checkpoint save/load configuration."""
    rules = []
    save_dir = params.get("ckpt_save_dir", "")
    load_dir = params.get("ckpt_load_dir", "")
    save_interval = int(params.get("save_interval", 5000))
    train_iters = int(params.get("train_iters", 300000))

    if not save_dir:
        rules.append(("error", "checkpoint",
            "ckpt_save_dir is empty. Training results will not be saved."))

    if save_dir == load_dir and ctx.get("training_mode") == "resume":
        rules.append(("info", "checkpoint",
            f"Save and load dir are the same ({save_dir}). "
            f"This is normal for resume training — new checkpoints overwrite old ones."))

    # save_interval should not be too large (might lose progress on crash)
    if save_interval > train_iters * 0.1:
        rules.append(("warning", "checkpoint",
            f"save_interval ({save_interval}) > 10% of train_iters ({train_iters}). "
            f"On crash you could lose up to {save_interval} iters of progress. "
            f"Consider saving more frequently."))

    return rules


# ============================================================
# Parallelism Rules
# ============================================================

def validate_parallelism(params, model, ctx) -> List[Rule]:
    """Check tensor/pipeline parallelism configuration."""
    rules = []
    tp = int(params.get("tp", 1))
    pp = int(params.get("pp", 1))
    world_size = ctx.get("world_size", 8)
    num_layers = model.get("num_layers", 28)

    # PP must divide num_layers
    if pp > 1 and num_layers % pp != 0:
        rules.append(("warning", "parallelism",
            f"num_layers ({num_layers}) not divisible by PP ({pp}). "
            f"Pipeline will have unequal layer distribution across stages."))

    # TP > 1 on small models is wasteful
    param_m = estimate_params(model)
    if tp > 1 and param_m < 500:
        rules.append(("warning", "parallelism",
            f"TP={tp} for a {param_m:.0f}M param model. "
            f"Small models usually don't benefit from tensor parallelism — "
            f"the communication overhead outweighs the memory savings."))

    # PP > 1 with few layers is wasteful
    if pp > 1 and num_layers // pp < 4:
        rules.append(("warning", "parallelism",
            f"PP={pp} with {num_layers} layers = {num_layers//pp} layers per stage. "
            f"Very few layers per pipeline stage — pipeline bubble overhead will be high."))

    return rules


# ============================================================
# Helper
# ============================================================

def estimate_params(model) -> float:
    """Estimate parameter count in millions."""
    H = model.get("hidden_size", 768)
    L = model.get("num_layers", 28)
    F = model.get("ffn_hidden_size", 1536)
    V = model.get("padded_vocab_size", 73440)
    A = model.get("num_attention_heads", 12)
    G = model.get("num_query_groups", 4)
    KV = model.get("kv_channels", 64)

    embed = 2 * V * H
    gqa_ratio = G / A if A > 0 else 1
    attn = L * (H * H * (1 + gqa_ratio) + 2 * H * KV * G)
    ffn = L * 3 * H * F
    total = embed + attn + ffn
    return total / 1e6


# ============================================================
# Run All Rules
# ============================================================

# List of all validation rules — add new rules here
ALL_RULES = [
    validate_batch_arithmetic,
    validate_mbs_memory,
    validate_model_structure,
    validate_model_size,
    validate_lr,
    validate_data_config,
    validate_checkpoint,
    validate_parallelism,
]


def run_all(params: dict, model: dict, ctx: dict) -> dict:
    """Run all validation rules.
    Returns dict with 'errors', 'warnings', 'infos' lists."""
    errors = []
    warnings = []
    infos = []

    for rule_fn in ALL_RULES:
        try:
            results = rule_fn(params, model, ctx)
            for severity, category, message in results:
                entry = {"category": category, "message": message}
                if severity == "error":
                    errors.append(entry)
                elif severity == "warning":
                    warnings.append(entry)
                else:
                    infos.append(entry)
        except Exception as e:
            errors.append({
                "category": "validator",
                "message": f"Validation rule {rule_fn.__name__} crashed: {e}"
            })

    return {
        "errors": errors,
        "warnings": warnings,
        "infos": infos,
        "passed": len(errors) == 0,
    }


def format_results(results: dict) -> str:
    """Format validation results for display."""
    lines = []

    if results["errors"]:
        lines.append(f"\n  ERRORS ({len(results['errors'])}):")
        for e in results["errors"]:
            lines.append(f"    [{e['category']}] {e['message']}")

    if results["warnings"]:
        lines.append(f"\n  WARNINGS ({len(results['warnings'])}):")
        for w in results["warnings"]:
            lines.append(f"    [{w['category']}] {w['message']}")

    if results["infos"]:
        lines.append(f"\n  INFO ({len(results['infos'])}):")
        for i in results["infos"]:
            lines.append(f"    [{i['category']}] {i['message']}")

    if results["passed"] and not results["warnings"]:
        lines.append("\n  All validation checks passed.")

    return "\n".join(lines)
