#!/usr/bin/env python3
"""
train_script — Configuration Module
====================================
Machine registry, paths, and default parameter assembly.

This module is the bridge between templates/ (model/training/LR presets)
and the main orchestrator. It assembles a complete DEFAULTS dict by
combining a model template + training template + LR scheduler template.

Machine registry and paths stay here (they're environment-specific).
Templates live in templates/ (they're reusable across environments).
"""

import os, sys

# Import templates
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from templates.models import MODEL_TEMPLATES
from templates.training import TRAINING_TEMPLATES
from templates.lr_schedulers import LR_SCHEDULERS

# ============================================================
# Machine Registry
# ============================================================
MACHINES = [
    {"id": 5,  "ip": "110.129.0.5",  "name": "gpu-server-05", "board": "IT21HMDA6_N0",  "password": None, "npu_ips": [f"192.168.10.{50+i}" for i in range(8)],  "iface": "enp189s0f0"},
    {"id": 7,  "ip": "110.129.0.7",  "name": "gpu-server-06", "board": "IT21HMDA6_N0",  "password": None, "npu_ips": [f"192.168.10.{60+i}" for i in range(8)],  "iface": "enp189s0f0"},
    {"id": 12, "ip": "110.129.0.12", "name": "gpu-server-07", "board": "IT21HMDA6_N0",  "password": None, "npu_ips": [f"192.168.10.{70+i}" for i in range(8)],  "iface": "enp189s0f0"},
    {"id": 14, "ip": "110.129.0.14", "name": "gpu-server-08", "board": "IT21HMDA6_N0",  "password": None, "npu_ips": [f"192.168.10.{80+i}" for i in range(8)],  "iface": "enp189s0f0"},
    {"id": 16, "ip": "110.129.0.16", "name": "gpu-server-02", "board": "IT21HMDC_Bin1", "password": None, "npu_ips": [f"192.168.10.{116+i}" for i in range(8)], "iface": "enp189s0f0"},
    {"id": 18, "ip": "110.129.0.18", "name": "gpu-server-03", "board": "IT21HMDC_Bin1", "password": None, "npu_ips": [f"192.168.10.{124+i}" for i in range(8)], "iface": "enp189s0f0"},
    {"id": 20, "ip": "110.129.0.20", "name": "gpu-server-00", "board": "IT21HMDC_Bin6", "password": None, "npu_ips": [f"192.168.10.{100+i}" for i in range(8)], "iface": "enp189s0f0"},
    {"id": 22, "ip": "110.129.0.22", "name": "gpu-server-01", "board": "IT21HMDC_Bin6", "password": None, "npu_ips": [f"192.168.10.{108+i}" for i in range(8)], "iface": "enp189s0f0"},
]

# ============================================================
# Docker / Paths
# ============================================================
DOCKER_CONTAINER = "verl"
MINDSPEED_ROOT = "/mnt/models/CODE/MindSpeed-LLM-v2.3.0"
TRAIN_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOGS_DIR = os.path.join(MINDSPEED_ROOT, "logs")
GENERATED_DIR = os.path.join(TRAIN_SCRIPT_DIR, "generated")
RANK_TABLE_DIR = "/mnt/models"
CONFIGS_DIR = os.path.join(TRAIN_SCRIPT_DIR, "configs")
SSH_OPTS = "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10"

# ============================================================
# Default Template Selection
# ============================================================
DEFAULT_MODEL_TEMPLATE = "qwen3-150M"
DEFAULT_TRAINING_TEMPLATE = "pretrain-default"
DEFAULT_LR_SCHEDULER = "cosine-default"

# ============================================================
# Assemble DEFAULTS from templates
# ============================================================
# This is the single source of truth for default parameters.
# Changing a template automatically changes the defaults.

def build_defaults():
    """Build DEFAULTS dict by combining model + training + LR templates."""
    model = MODEL_TEMPLATES[DEFAULT_MODEL_TEMPLATE]
    training = TRAINING_TEMPLATES[DEFAULT_TRAINING_TEMPLATE]
    scheduler = LR_SCHEDULERS[DEFAULT_LR_SCHEDULER]

    defaults = {}

    # Model template
    defaults["model_preset"] = DEFAULT_MODEL_TEMPLATE
    defaults["model_source_file"] = model.get("source_file", "")
    defaults["tokenizer_path"] = "/mnt/models/MiniCPM"
    defaults["seq_length"] = 4096

    # Training template
    defaults["training_template"] = DEFAULT_TRAINING_TEMPLATE
    defaults["tp"] = training["tp"]
    defaults["pp"] = training["pp"]
    defaults["mbs"] = training["mbs"]
    defaults["gbs"] = training["gbs"]
    defaults["lr"] = training["lr"]
    defaults["min_lr"] = training["min_lr"]
    defaults["lr_decay_style"] = scheduler["lr_decay_style"]
    defaults["lr_warmup_iters"] = training["lr_warmup_iters"]
    defaults["lr_scheduler"] = DEFAULT_LR_SCHEDULER
    defaults["weight_decay"] = training["weight_decay"]
    defaults["clip_grad"] = training["clip_grad"]
    defaults["adam_beta1"] = training["adam_beta1"]
    defaults["adam_beta2"] = training["adam_beta2"]
    defaults["initial_loss_scale"] = training["initial_loss_scale"]
    defaults["seed"] = training["seed"]

    # Iters (used when --target-tokens is NOT specified)
    defaults["train_iters"] = 300000

    # Checkpoint
    defaults["ckpt_save_dir"] = "/mnt/models/0627"
    defaults["ckpt_load_dir"] = "/mnt/models/0627"

    # Data
    defaults["base_data_dir"] = "/mnt/models/DATA_BIN"
    defaults["data_dirs"] = [
        "CPM/Fineweb-Edu-Chinese",
        "CPM/Ultra-FineWeb-L3",
        "CPM/fineweb-edu-merged",
        "CPM/dclm-edu",
    ]
    defaults["dir_weights"] = ["0.30", "0.20", "0.20", "0.30"]
    defaults["data_cache_path"] = "/mnt/models/dataset_cache_final"

    # Output
    defaults["log_interval"] = 10
    defaults["save_interval"] = 5000
    defaults["eval_interval"] = 10000
    defaults["eval_iters"] = 0

    # Wandb
    defaults["wandb_project"] = "0521"
    defaults["wandb_experiment"] = "cpm-mini-150M-cleaned_data"

    # Distributed
    defaults["master_port"] = 26011
    defaults["npus_per_node"] = 8

    # Data split
    defaults["data_split"] = "100,0,0"
    defaults["num_dataset_builder_threads"] = 32
    defaults["num_workers"] = 16

    # Target tokens (0 = not specified, use train_iters directly)
    defaults["target_tokens_b"] = 0

    return defaults


# Backward compatibility: MODEL_PRESETS = MODEL_TEMPLATES
MODEL_PRESETS = MODEL_TEMPLATES

# Build the defaults
DEFAULTS = build_defaults()


# ============================================================
# Machine lookup helpers
# ============================================================

def get_machine_by_id(mid):
    for m in MACHINES:
        if m["id"] == mid:
            return m
    return None

def get_machine_by_ip(ip):
    for m in MACHINES:
        if m["ip"] == ip:
            return m
    return None

def get_current_machine():
    import subprocess
    try:
        r = subprocess.run("hostname -I", shell=True, capture_output=True, text=True, timeout=5)
        for ip in r.stdout.strip().split():
            m = get_machine_by_ip(ip)
            if m:
                return m
    except Exception:
        pass
    return None
