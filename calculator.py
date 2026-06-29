#!/usr/bin/env python3
"""
Training Calculator
====================
Auto-computes derived training parameters from high-level goals.

Conversions:
  - Target tokens (B) → train_iters
  - train_iters → lr_warmup_iters (based on scheduler template)
  - Save interval (every X B tokens) → save_interval (iters)
  - Eval interval (every X B tokens) → eval_interval (iters)

Key formula:
  tokens_per_iter = GBS * seq_length
  train_iters = target_tokens_B * 1e9 / tokens_per_iter
  warmup_iters = clamp(train_iters * warmup_ratio, warmup_min, warmup_max)
  save_interval = save_every_B * 1e9 / tokens_per_iter
"""

import math

C = {
    "reset": "\033[0m", "bold": "\033[1m",
    "red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m",
    "cyan": "\033[36m", "dim": "\033[2m",
}


def tokens_per_iter(params):
    """Calculate tokens processed per training iteration.
    tokens_per_iter = GBS * seq_length"""
    gbs = int(params.get("gbs", 1664))
    seq_length = int(params.get("seq_length", 4096))
    return gbs * seq_length


def target_tokens_to_iters(target_tokens_b, params):
    """Convert target tokens (in billions) to train_iters.
    train_iters = target_tokens_B * 1e9 / (GBS * seq_length)"""
    tpi = tokens_per_iter(params)
    if tpi == 0:
        return 0
    iters = int(target_tokens_b * 1e9 / tpi)
    return max(iters, 1)


def iters_to_tokens(train_iters, params):
    """Convert train_iters to total tokens (in billions)."""
    tpi = tokens_per_iter(params)
    return train_iters * tpi / 1e9


def calc_warmup(train_iters, scheduler_template=None):
    """Calculate warmup iterations based on scheduler template.
    scheduler_template comes from templates/lr_schedulers.py."""
    if scheduler_template is None:
        # Default: 1% of train_iters, min 500, max 10000
        ratio = 0.01
        min_iters = 500
        max_iters = 10000
    else:
        ratio = scheduler_template.get("warmup_ratio", 0.01)
        min_iters = scheduler_template.get("warmup_min_iters", 500)
        max_iters = scheduler_template.get("warmup_max_iters", 10000)

    warmup = int(train_iters * ratio)
    warmup = max(warmup, min_iters)
    warmup = min(warmup, max_iters)
    return warmup


def calc_save_interval(save_every_b, params):
    """Convert 'save every X B tokens' to save_interval (iters).
    save_interval = save_every_B * 1e9 / tokens_per_iter"""
    if save_every_b <= 0:
        return 5000  # default
    tpi = tokens_per_iter(params)
    if tpi == 0:
        return 5000
    interval = int(save_every_b * 1e9 / tpi)
    return max(interval, 100)  # at least 100 iters


def calc_eval_interval(eval_every_b, params):
    """Convert 'eval every X B tokens' to eval_interval (iters)."""
    if eval_every_b <= 0:
        return 10000  # default
    tpi = tokens_per_iter(params)
    if tpi == 0:
        return 10000
    interval = int(eval_every_b * 1e9 / tpi)
    return max(interval, 100)


def calc_wsd_decay_iters(train_iters, warmup_iters, scheduler_template):
    """For WSD scheduler: calculate when decay phase starts.
    decay_iters = train_iters * decay_ratio (e.g., last 20%)."""
    decay_ratio = scheduler_template.get("decay_ratio", 0.2)
    if decay_ratio is None:
        return train_iters - warmup_iters  # decay over all remaining
    decay_iters = int(train_iters * decay_ratio)
    return max(decay_iters, 1)


def calc_estimated_time(train_iters, params, model=None, tflops_per_npu=150):
    """Estimate training time.
    tflops_per_npu: estimated TFLOPS per NPU (910B3 ~150 TFLOPS for bf16 training)
    Returns estimated hours."""
    gbs = int(params.get("gbs", 1664))
    seq_length = int(params.get("seq_length", 4096))
    world_size = int(params.get("world_size", 8))

    if model:
        from validators import estimate_params
        param_m = estimate_params(model)
        # FLOPs per iter ≈ 6 * params * tokens_per_iter (forward+backward)
        flops_per_iter = 6 * param_m * 1e6 * gbs * seq_length
    else:
        # Rough estimate without model info
        flops_per_iter = 6 * 300e6 * gbs * seq_length  # assume 300M

    total_flops = flops_per_iter * train_iters
    total_tflops = tflops_per_npu * world_size
    if total_tflops == 0:
        return 0

    seconds = total_flops / (total_tflops * 1e12)
    hours = seconds / 3600
    return hours


def display_calculations(params, model, target_tokens_b=None, scheduler_template=None,
                          save_every_b=None, eval_every_b=None, world_size=8):
    """Display all auto-calculated values."""
    tpi = tokens_per_iter(params)
    train_iters = int(params.get("train_iters", 0))
    warmup = int(params.get("lr_warmup_iters", 0))
    save_interval = int(params.get("save_interval", 0))

    # If target tokens specified, show the calculation
    if target_tokens_b:
        calc_iters = target_tokens_to_iters(target_tokens_b, params)
        calc_warmup = calc_warmup_iters = calc_warmup(calc_iters, scheduler_template)
        calc_save = calc_save_interval(save_every_b or 5, params) if save_every_b else save_interval

        print(f"\n  {C['cyan']}[Auto-calculation from target]{C['reset']}")
        print(f"    Target tokens:     {target_tokens_b}B")
        print(f"    Tokens per iter:   {tpi:,} = GBS({params['gbs']}) * seq({params['seq_length']})")
        print(f"    train_iters:       {calc_iters:,}")
        print(f"    lr_warmup_iters:   {calc_warmup:,} ({scheduler_template['warmup_ratio']*100:.0f}% of train_iters)" if scheduler_template else f"    lr_warmup_iters:   {calc_warmup:,}")
        if save_every_b:
            print(f"    save_interval:     {calc_save:,} (every {save_every_b}B tokens)")
        print(f"    Total tokens:      {iters_to_tokens(calc_iters, params):.1f}B")

        # Time estimate
        est_hours = calc_estimated_time(calc_iters, params, model, world_size=world_size)
        if est_hours > 0:
            est_days = est_hours / 24
            if est_days > 1:
                print(f"    Est. time:         {est_hours:.0f}h ({est_days:.1f}d)")
            else:
                print(f"    Est. time:         {est_hours:.1f}h")

    # Show current values
    print(f"\n  {C['cyan']}[Current parameters]{C['reset']}")
    print(f"    train_iters:       {train_iters:,}")
    print(f"    lr_warmup_iters:   {warmup:,}")
    print(f"    save_interval:     {save_interval:,}")
    print(f"    Tokens/iter:       {tpi:,}")
    print(f"    Total tokens:      {iters_to_tokens(train_iters, params):.1f}B")

    est_hours = calc_estimated_time(train_iters, params, model, world_size=world_size)
    if est_hours > 0:
        est_days = est_hours / 24
        if est_days > 1:
            print(f"    Est. time:         {est_hours:.0f}h ({est_days:.1f}d)")
        else:
            print(f"    Est. time:         {est_hours:.1f}h")

    return {
        "tokens_per_iter": tpi,
        "train_iters": train_iters,
        "total_tokens_b": iters_to_tokens(train_iters, params),
        "estimated_hours": est_hours,
    }


def apply_target_tokens(params, target_tokens_b, scheduler_template=None,
                         save_every_b=None, eval_every_b=None):
    """Apply target tokens calculation to params dict.
    Modifies: train_iters, lr_warmup_iters, save_interval, eval_interval."""
    params["train_iters"] = target_tokens_to_iters(target_tokens_b, params)
    params["lr_warmup_iters"] = calc_warmup(params["train_iters"], scheduler_template)
    if save_every_b:
        params["save_interval"] = calc_save_interval(save_every_b, params)
    if eval_every_b:
        params["eval_interval"] = calc_eval_interval(eval_every_b, params)
    return params
