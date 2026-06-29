#!/usr/bin/env python3
"""
train_script — Configuration Module
====================================
Machine registry, model presets, and default training parameters.

This is the single source of truth for:
  - All known NPU machines (IP, name, board type, NPU IPs, SSH password)
  - Docker container name
  - Model architecture presets (Qwen3-150M, Qwen3-0.6B, etc.)
  - Default training hyperparameters
  - Data directory layout
  - Paths (MindSpeed-LLM root, log dir, etc.)

Update MACHINES list if cluster topology changes.
Update MODEL_PRESETS if new model architectures are added.
"""

import os

# ============================================================
# Machine Registry
# ============================================================
# Each machine has 8x Ascend 910B3 NPUs.
# NPU IPs are the RoCE network IPs used in rank_table.
# password=None means SSH key-based auth (no password needed).
# password="xxx" means sshpass is required.

MACHINES = [
    {
        "id": 5,
        "ip": "110.129.0.5",
        "name": "gpu-server-05",
        "board": "IT21HMDA6_N0",
        "password": None,  # SSH key auth
        "npu_ips": [f"192.168.10.{50+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 7,
        "ip": "110.129.0.7",
        "name": "gpu-server-06",
        "board": "IT21HMDA6_N0",
        "password": None,  # SSH key auth
        "npu_ips": [f"192.168.10.{60+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 12,
        "ip": "110.129.0.12",
        "name": "gpu-server-07",
        "board": "IT21HMDA6_N0",
        "password": None,  # SSH key auth
        "npu_ips": [f"192.168.10.{70+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 14,
        "ip": "110.129.0.14",
        "name": "gpu-server-08",
        "board": "IT21HMDA6_N0",
        "password": None,  # SSH key auth
        "npu_ips": [f"192.168.10.{80+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 16,
        "ip": "110.129.0.16",
        "name": "gpu-server-02",
        "board": "IT21HMDC_Bin1",
        "password": None,  # SSH key auth
        "npu_ips": [f"192.168.10.{116+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 18,
        "ip": "110.129.0.18",
        "name": "gpu-server-03",
        "board": "IT21HMDC_Bin1",
        "password": None,
        "npu_ips": [f"192.168.10.{124+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 20,
        "ip": "110.129.0.20",
        "name": "gpu-server-00",
        "board": "IT21HMDC_Bin6",
        "password": None,
        "npu_ips": [f"192.168.10.{100+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
    {
        "id": 22,
        "ip": "110.129.0.22",
        "name": "gpu-server-01",
        "board": "IT21HMDC_Bin6",
        "password": None,
        "npu_ips": [f"192.168.10.{108+i}" for i in range(8)],
        "iface": "enp189s0f0",
    },
]

# ============================================================
# Docker / Paths
# ============================================================
DOCKER_CONTAINER = "verl"  # Container name on all machines
MINDSPEED_ROOT = "/mnt/models/CODE/MindSpeed-LLM-v2.3.0"
TRAIN_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOGS_DIR = os.path.join(MINDSPEED_ROOT, "logs")
GENERATED_DIR = os.path.join(TRAIN_SCRIPT_DIR, "generated")
RANK_TABLE_DIR = "/mnt/models"
SSH_OPTS = "-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10"

# ============================================================
# Model Architecture Presets
# ============================================================
# Each preset defines the GPT_ARGS (model architecture) for Megatron.
# Add new presets here when training different architectures.

MODEL_PRESETS = {
    "qwen3-150M": {
        "description": "Qwen3 150M (28 layers, 768 hidden, 12 heads, 4 KV groups)",
        "num_layers": 28,
        "hidden_size": 768,
        "num_attention_heads": 12,
        "ffn_hidden_size": 1536,
        "kv_channels": 64,
        "num_query_groups": 4,
        "max_position_embeddings": 4096,
        "padded_vocab_size": 73440,
        "rotary_base": 1000000,
        "make_vocab_size_divisible_by": 1,
        "spec": "mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec",
        "norm_epsilon": "1e-6",
    },
    "qwen3-0.6B": {
        "description": "Qwen3 0.6B (28 layers, 1024 hidden, 16 heads, 8 KV groups)",
        "num_layers": 28,
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "ffn_hidden_size": 3072,
        "kv_channels": 64,
        "num_query_groups": 8,
        "max_position_embeddings": 4096,
        "padded_vocab_size": 151936,
        "rotary_base": 1000000,
        "make_vocab_size_divisible_by": 1,
        "spec": "mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec",
        "norm_epsilon": "1e-6",
    },
}

# ============================================================
# Default Training Parameters
# ============================================================
DEFAULTS = {
    # Model
    "model_preset": "qwen3-150M",
    "tokenizer_path": "/mnt/models/MiniCPM",  # HuggingFace tokenizer path
    "seq_length": 4096,

    # Training
    "tp": 1,              # tensor-model-parallel-size
    "pp": 1,              # pipeline-model-parallel-size
    "mbs": 13,            # micro-batch-size
    "gbs": 1664,          # global-batch-size
    "train_iters": 300000,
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

    # Checkpoint
    "ckpt_save_dir": "/mnt/models/0627",
    "ckpt_load_dir": "/mnt/models/0627",

    # Data
    "base_data_dir": "/mnt/models/DATA_BIN",
    "data_dirs": [
        "CPM/Fineweb-Edu-Chinese",
        "CPM/Ultra-FineWeb-L3",
        "CPM/fineweb-edu-merged",
        "CPM/dclm-edu",
    ],
    "dir_weights": ["0.30", "0.20", "0.20", "0.30"],
    "data_cache_path": "/mnt/models/dataset_cache_final",

    # Output
    "log_interval": 10,
    "save_interval": 5000,
    "eval_interval": 10000,
    "eval_iters": 0,

    # Wandb
    "wandb_project": "0521",
    "wandb_experiment": "cpm-mini-150M-cleaned_data",

    # Distributed
    "master_port": 26011,
    "npus_per_node": 8,

    # Data split
    "data_split": "100,0,0",
    "num_dataset_builder_threads": 32,
    "num_workers": 16,
}


def get_machine_by_id(mid):
    """Look up a machine dict by its numeric id."""
    for m in MACHINES:
        if m["id"] == mid:
            return m
    return None


def get_machine_by_ip(ip):
    """Look up a machine dict by its IP address."""
    for m in MACHINES:
        if m["ip"] == ip:
            return m
    return None


def get_current_machine():
    """Return the machine dict for the current host, or None."""
    import subprocess
    try:
        r = subprocess.run("hostname -I", shell=True, capture_output=True, text=True, timeout=5)
        ips = r.stdout.strip().split()
        for ip in ips:
            m = get_machine_by_ip(ip)
            if m:
                return m
    except Exception:
        pass
    return None
