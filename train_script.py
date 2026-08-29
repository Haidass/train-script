#!/usr/bin/env python3
"""
train_script — Multi-Node MindSpeed-LLM Training Orchestrator
================================================================
One-click launch of distributed NPU training across multiple machines.

Features:
  1. Interactive machine selection (or CLI args)
  2. Dynamic rank_table.json generation
  3. Full parameter customization (training, data, save paths)
  4. Auto-detect --load (checkpoint resume) vs fresh training
  5. Pre-launch confirmation with full parameter display
  6. Parallel launch on all nodes via SSH + docker exec
  7. Error detection with auto-kill on all machines
  8. Real-time log + NPU monitoring after launch

Usage:
    python3 train_script.py                          # full interactive
    python3 train_script.py 16 22                    # direct: use machines .16 and .22
    python3 train_script.py 16 22 --fresh            # fresh training (no --load)
    python3 train_script.py 16 22 --resume           # force resume (use --load)
    python3 train_script.py --list                   # list machines & exit
    python3 train_script.py --config configs/my.yaml # load config from YAML
    python3 train_script.py 16 22 --monitor-only     # just monitor existing run
    python3 train_script.py 16 22 --dry-run          # generate scripts, don't launch

Run on: HOST (not inside container), on any machine with SSH access to all nodes.
"""

import os, sys, json, time, subprocess, base64, signal, argparse, re
from datetime import datetime
from pathlib import Path

# Add our own dir to path for imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import config
from config import MACHINES, DOCKER_CONTAINER, MINDSPEED_ROOT, LOGS_DIR, \
    GENERATED_DIR, RANK_TABLE_DIR, SSH_OPTS, MODEL_PRESETS, DEFAULTS, CONFIGS_DIR

from templates.models import MODEL_TEMPLATES, list_templates as list_model_templates
from templates.training import TRAINING_TEMPLATES, list_templates as list_training_templates
from templates.lr_schedulers import LR_SCHEDULERS, list_templates as list_lr_templates
from validators import run_all as run_validations, format_results as format_validation
from calculator import apply_target_tokens, display_calculations, tokens_per_iter, iters_to_tokens, calc_wsd_decay_iters
from data_inspector import inspect_data_dirs, display_inspection, check_data_sufficiency

# ANSI colors
C = {
    "reset": "\033[0m", "bold": "\033[1m",
    "red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m",
    "blue": "\033[34m", "magenta": "\033[35m", "cyan": "\033[36m",
    "white": "\033[37m",
    "bg_red": "\033[41;30m", "bg_grn": "\033[42;30m",
    "bg_ylw": "\033[43;30m", "bg_blu": "\033[44;37m", "bg_mag": "\033[45;30m",
}

# ============================================================
# SSH Helpers
# ============================================================

def ssh_prefix(machine):
    """Build SSH command prefix (with or without sshpass)."""
    if machine["password"]:
        return f"sshpass -p '{machine['password']}' ssh {SSH_OPTS} root@{machine['ip']}"
    return f"ssh {SSH_OPTS} root@{machine['ip']}"


def ssh_run(machine, cmd, timeout=30):
    """Run a command on a remote machine via SSH. Returns stdout string."""
    prefix = ssh_prefix(machine)
    b64 = base64.b64encode(cmd.encode()).decode()
    full = f'{prefix} "echo {b64} | base64 -d | bash"'
    try:
        r = subprocess.run(full, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except subprocess.TimeoutExpired:
        return "[TIMEOUT]"
    except Exception as e:
        return f"[ERROR] {e}"


def ssh_check(machine, timeout=10):
    """Quick SSH connectivity check. Returns True/False."""
    try:
        r = subprocess.run(
            f"{ssh_prefix(machine)} 'echo ok' 2>/dev/null",
            shell=True, capture_output=True, text=True, timeout=timeout
        )
        return r.stdout.strip() == "ok"
    except Exception:
        return False


def docker_exec(machine, cmd, background=True, timeout=60):
    """Run a command inside the docker container on a machine.
    If background=True, uses -d (detached). Returns stdout."""
    flag = "-d" if background else ""
    full_cmd = f"docker exec {flag} {DOCKER_CONTAINER} bash -c {base64_encode(cmd)}"
    return ssh_run(machine, full_cmd, timeout=timeout)


def base64_encode(cmd):
    """Base64-encode a shell command for safe transmission."""
    b64 = base64.b64encode(cmd.encode()).decode()
    return f"'echo {b64} | base64 -d | bash'"


# ============================================================
# Machine Selection
# ============================================================

def list_machines():
    """Print all available machines with their status."""
    current = config.get_current_machine()
    print(f"\n{C['bold']}Available NPU Machines{C['reset']}")
    print("=" * 90)
    print(f"  {'#':>3}  {'ID':>4}  {'IP':<16}  {'Name':<16}  {'Board':<18}  {'Auth':<8}  {'Status'}")
    print("-" * 90)
    for i, m in enumerate(MACHINES):
        is_current = current and m["id"] == current["id"]
        auth = "password" if m["password"] else "key"
        marker = f"{C['green']}(local){C['reset']}" if is_current else ""
        print(f"  {i:>3}  .{m['id']:<3}  {m['ip']:<16}  {m['name']:<16}  {m['board']:<18}  {auth:<8}  {marker}")
    print("=" * 90)


def select_machines_interactive():
    """Interactive machine selection. Returns list of machine dicts."""
    list_machines()

    # Check SSH connectivity
    print(f"\n{C['cyan']}Checking SSH connectivity...{C['reset']}")
    reachable = []
    for m in MACHINES:
        ok = ssh_check(m, timeout=8)
        status = f"{C['green']}OK{C['reset']}" if ok else f"{C['red']}FAIL{C['reset']}"
        print(f"  .{m['id']}  {m['ip']:<16}  {status}")
        if ok:
            reachable.append(m)

    if not reachable:
        print(f"\n{C['red']}ERROR: No machines are reachable via SSH.{C['reset']}")
        sys.exit(1)

    print(f"\n{C['bold']}Select machines to use for training:{C['reset']}")
    print(f"  Enter machine IDs separated by commas (e.g., 16,22)")
    print(f"  Enter 'all' for all {len(reachable)} reachable machines")
    print(f"  The first selected machine becomes the master (NODE_RANK=0)")
    print(f"  You can also use index numbers (0-{len(MACHINES)-1})")

    selection = input(f"{C['cyan']}Selection: {C['reset']}").strip()

    if selection.lower() == "all":
        return reachable

    # Parse selection — support both IDs (.16) and indices (4)
    selected = []
    for part in selection.split(","):
        part = part.strip().lstrip(".")
        machine = None
        # Try as machine ID first
        if part.isdigit():
            mid = int(part)
            machine = config.get_machine_by_id(mid)
            if not machine:
                # Try as index
                idx = mid
                if 0 <= idx < len(MACHINES):
                    machine = MACHINES[idx]
        if machine:
            if machine not in selected:
                selected.append(machine)
        else:
            print(f"  {C['red']}Invalid: '{part}'{C['reset']}")

    if not selected:
        print(f"{C['red']}No valid machines selected.{C['reset']}")
        sys.exit(1)

    # Filter to reachable
    selected_ips = {m["ip"] for m in selected}
    unreachable = [m for m in selected if m not in reachable]
    if unreachable:
        print(f"\n{C['yellow']}WARNING: {len(unreachable)} selected machines are not reachable:{C['reset']}")
        for m in unreachable:
            print(f"  .{m['id']} {m['ip']}")
        resp = input("Continue without them? (y/N): ").strip().lower()
        if resp != "y":
            sys.exit(0)
        selected = [m for m in selected if m in reachable]

    if not selected:
        print(f"{C['red']}No reachable machines selected.{C['reset']}")
        sys.exit(1)

    return selected


def select_machines_cli(args_machines):
    """Select machines from CLI args (list of IDs). Returns list of machine dicts."""
    selected = []
    for mid_str in args_machines:
        mid_str = mid_str.strip().lstrip(".")
        if not mid_str.isdigit():
            print(f"{C['red']}Invalid machine ID: {mid_str}{C['reset']}")
            sys.exit(1)
        mid = int(mid_str)
        machine = config.get_machine_by_id(mid)
        if not machine:
            print(f"{C['red']}Unknown machine ID: .{mid}{C['reset']}")
            sys.exit(1)
        if machine not in selected:
            selected.append(machine)

    if not selected:
        print(f"{C['red']}No machines specified.{C['reset']}")
        sys.exit(1)

    return selected


# ============================================================
# Rank Table Generation
# ============================================================

def generate_rank_table(selected_machines, output_path=None):
    """Generate a rank_table.json for the selected machines.
    Omits 'version' field for CANN 8.3.RC1 compatibility."""
    if output_path is None:
        output_path = os.path.join(RANK_TABLE_DIR, "rank_table_generated.json")

    new_server_list = []
    global_rank = 0

    for machine in selected_machines:
        new_devices = []
        for i, npu_ip in enumerate(machine["npu_ips"]):
            new_devices.append({
                "device_id": str(i),
                "device_ip": npu_ip,
                "rank_id": str(global_rank),
            })
            global_rank += 1
        new_server_list.append({
            "server_id": machine["ip"],
            "device": new_devices,
        })

    rank_table = {
        "status": "completed",
        "server_count": str(len(new_server_list)),
        "server_list": new_server_list,
    }

    with open(output_path, "w") as f:
        json.dump(rank_table, f, indent=4)

    total_ranks = global_rank
    print(f"  {C['green']}Generated: {output_path}{C['reset']}")
    print(f"  Servers: {len(new_server_list)}, Total ranks: {total_ranks}")
    print(f"  (version field omitted for CANN 8.3.RC1 compatibility)")
    return output_path, total_ranks


# ============================================================
# Checkpoint Detection — auto-determine --load
# ============================================================

def check_checkpoint_exists(ckpt_dir, machines):
    """Check if a valid checkpoint exists in ckpt_dir across all machines.
    Returns (has_checkpoint, latest_iter, details_string)."""

    # Check on the master machine (first selected)
    master = machines[0]

    # Check if the directory exists and contains checkpoint files
    check_cmd = f"""
    if [ -d "{ckpt_dir}" ]; then
        # Look for iter_* directories (Megatron checkpoint format)
        iters=$(find -L "{ckpt_dir}" -maxdepth 1 -name 'iter_*' -type d 2>/dev/null | sort -t_ -k2 -n)
        if [ -n "$iters" ]; then
            latest=$(echo "$iters" | tail -1)
            iter_num=$(basename "$latest" | sed 's/iter_//')
            # Check for actual model files
            file_count=$(find -L "$latest" -name '*.pt' -o -name '*.bin' 2>/dev/null | wc -l)
            echo "FOUND:$iter_num:$file_count"
        else
            # Maybe it's a flat directory with .pt files
            pt_count=$(find "{ckpt_dir}" -maxdepth 1 -name '*.pt' 2>/dev/null | wc -l)
            echo "NO_ITER_DIRS:pt_count=$pt_count"
        fi
    else
        echo "DIR_NOT_EXISTS"
    fi
    """

    result = ssh_run(master, check_cmd, timeout=30)
    if not master["password"]:
        # For local machine, check directly
        result_local = subprocess.run(check_cmd, shell=True, capture_output=True, text=True, timeout=30)
        result = result_local.stdout.strip()

    if "FOUND:" in result:
        parts = result.split(":")
        iter_num = parts[1]
        file_count = parts[2] if len(parts) > 2 else "?"
        return True, iter_num, f"iter_{iter_num} ({file_count} files)"
    elif "DIR_NOT_EXISTS" in result:
        return False, None, "checkpoint directory does not exist"
    elif "NO_ITER_DIRS" in result:
        return False, None, "directory exists but no iter_* checkpoints found"
    else:
        return False, None, f"unknown state: {result}"


# ============================================================
# Parameter Display & Editing
# ============================================================

def display_params(params, selected_machines, rank_table_path, world_size, training_mode):
    """Display all parameters in a formatted table."""
    current = config.get_current_machine()
    master_ip = selected_machines[0]["ip"]
    is_local_master = current and current["ip"] == master_ip

    model = MODEL_PRESETS.get(params["model_preset"], {})
    if params.get("model_overrides"):
        model = {**model, **params["model_overrides"]}
    npus_per_node = params["npus_per_node"]
    n_nodes = len(selected_machines)

    print(f"\n{C['bold']}{C['bg_blu']}  Training Parameters  {C['reset']}")
    print(f"\n  {C['cyan']}[Cluster]{C['reset']}")
    print(f"    NNODES         = {n_nodes}")
    print(f"    NPUS_PER_NODE  = {npus_per_node}")
    print(f"    WORLD_SIZE     = {world_size}")
    print(f"    MASTER_ADDR    = {master_ip}" + (f" {C['green']}(local){C['reset']}" if is_local_master else ""))
    print(f"    MASTER_PORT    = {params['master_port']}")
    print(f"    RANK_TABLE     = {rank_table_path}")
    nodes_str = ' + '.join('.' + str(m['id']) for m in selected_machines)
    print(f"    Nodes: {nodes_str}")

    print(f"\n  {C['cyan']}[Model]{C['reset']}")
    print(f"    Preset         = {params['model_preset']}")
    if model:
        print(f"    Description    = {model.get('description', 'N/A')}")
        print(f"    Source file    = {model.get('source_file', 'N/A')}")
    print(f"    TOKENIZER_PATH = {params['tokenizer_path']}")
    print(f"    TP / PP        = {params['tp']} / {params['pp']}")
    print(f"    SEQ_LENGTH     = {params['seq_length']}")
    if model:
        print(f"    num_layers     = {model['num_layers']}")
        print(f"    hidden_size    = {model['hidden_size']}")
        print(f"    num_heads      = {model['num_attention_heads']}")
        print(f"    ffn_hidden     = {model['ffn_hidden_size']}")
        print(f"    vocab_size     = {model['padded_vocab_size']}")

    print(f"\n  {C['cyan']}[Training]{C['reset']}")
    print(f"    Template       = {params.get('training_template', 'N/A')}")
    print(f"    LR Scheduler   = {params.get('lr_scheduler', 'N/A')} ({params.get('lr_decay_style', 'cosine')})")
    print(f"    MBS            = {params['mbs']}")
    print(f"    GBS            = {params['gbs']}")
    train_iters_val = int(params.get('train_iters', 300000))
    print(f"    TRAIN_ITERS    = {train_iters_val:,}")
    tpi = tokens_per_iter(params)
    print(f"    TOKENS/ITER    = {tpi:,} (GBS*seq)")
    print(f"    TOTAL TOKENS   = {iters_to_tokens(train_iters_val, params):.1f}B")
    print(f"    LR             = {params['lr']}")
    print(f"    MIN_LR         = {params['min_lr']}")
    print(f"    LR_WARMUP_ITERS= {params.get('lr_warmup_iters', 3000):,}")
    print(f"    WEIGHT_DECAY   = {params['weight_decay']}")
    print(f"    CLIP_GRAD      = {params['clip_grad']}")
    print(f"    SEED           = {params['seed']}")

    print(f"\n  {C['cyan']}[Checkpoint]{C['reset']}")
    print(f"    Mode           = {training_mode}")
    print(f"    CKPT_SAVE_DIR  = {params['ckpt_save_dir']}")
    print(f"    CKPT_LOAD_DIR  = {params['ckpt_load_dir']}")
    print(f"    SAVE_INTERVAL  = {params['save_interval']}")

    print(f"\n  {C['cyan']}[Data]{C['reset']}")
    print(f"    BASE_DATA_DIR  = {params['base_data_dir']}")
    for i, (d, w) in enumerate(zip(params["data_dirs"], params["dir_weights"])):
        print(f"    [{i}] {d:<45} weight={w}")
    print(f"    DATA_CACHE     = {params['data_cache_path']}")

    print(f"\n  {C['cyan']}[Output]{C['reset']}")
    print(f"    LOG_INTERVAL   = {params['log_interval']}")
    print(f"    EVAL_INTERVAL  = {params['eval_interval']}")
    print(f"    WANDB_PROJECT  = {params['wandb_project']}")
    print(f"    WANDB_EXPERIMENT= {params['wandb_experiment']}")

    print(f"\n  {C['cyan']}[Docker]{C['reset']}")
    print(f"    Container      = {DOCKER_CONTAINER}")
    print(f"    MindSpeed_ROOT = {MINDSPEED_ROOT}")

    print()


def edit_params_interactive(params, selected_machines, world_size, args):
    """Full interactive setup wizard — step-by-step template/target/data/review.
    Replaces the old simple prompt-based editor."""

    print(f"\n{C['bold']}{C['bg_blu']}  Interactive Setup Wizard  {C['reset']}")
    print(f"  Follow each step to configure training. Press Enter to keep current value.\n")

    # ---- Step 1: Model template ----
    print(f"{C['bold']}── Step 1: Model Architecture ──{C['reset']}\n")
    model_names = list(MODEL_TEMPLATES.keys())
    for i, name in enumerate(model_names):
        t = MODEL_TEMPLATES[name]
        params_str = f"{t['num_layers']}L/{t['hidden_size']}H/{t['num_attention_heads']}H/{t['num_query_groups']}GQA"
        marker = f" {C['green']}<- current{C['reset']}" if name == params.get("model_preset") else ""
        from templates.models import estimate_param_count
        pm = estimate_param_count(t)
        print(f"  [{i}] {name:<16} {t['description']}")
        print(f"      {params_str}  vocab={t['padded_vocab_size']}  ffn={t['ffn_hidden_size']}  ~{pm:.0f}M params{marker}")
        print(f"      source: {t.get('source_file', 'N/A')}")
    print()
    v = input(f"  Select model [{params.get('model_preset', model_names[0])}]: ").strip()
    if v:
        if v.isdigit() and int(v) < len(model_names):
            params["model_preset"] = model_names[int(v)]
        elif v in MODEL_TEMPLATES:
            params["model_preset"] = v
        else:
            print(f"  {C['yellow']}Unknown model, keeping {params['model_preset']}{C['reset']}")
    t = MODEL_TEMPLATES[params["model_preset"]]
    print(f"  {C['green']}Selected: {params['model_preset']} — {t['description']}{C['reset']}")
    # Show source file for reference
    print(f"  Source: {t.get('source_file', 'N/A')}")

    # Tokenizer path
    v = input(f"  Tokenizer path [{params.get('tokenizer_path', '')}]: ").strip()
    if v:
        params["tokenizer_path"] = v

    # Seq length
    v = input(f"  Seq length [{params.get('seq_length', 4096)}]: ").strip()
    if v:
        params["seq_length"] = int(v)

    # TP / PP
    v = input(f"  TP (tensor parallel) [{params.get('tp', 1)}]: ").strip()
    if v:
        params["tp"] = int(v)
    v = input(f"  PP (pipeline parallel) [{params.get('pp', 1)}]: ").strip()
    if v:
        params["pp"] = int(v)

    # ---- Step 2: Training template ----
    print(f"\n{C['bold']}── Step 2: Training Parameters ──{C['reset']}\n")
    train_names = list(TRAINING_TEMPLATES.keys())
    for i, name in enumerate(train_names):
        t = TRAINING_TEMPLATES[name]
        marker = f" {C['green']}<- current{C['reset']}" if name == params.get("training_template") else ""
        print(f"  [{i}] {name:<24} {t['description']}")
        print(f"      mbs={t['mbs']} gbs={t['gbs']} lr={t['lr']} decay={t['lr_decay_style']} warmup={t['lr_warmup_iters']}{marker}")
        print(f"      source: {t.get('source_ref', 'N/A')}")
    print()
    v = input(f"  Select training template [{params.get('training_template', train_names[0])}]: ").strip()
    if v:
        if v.isdigit() and int(v) < len(train_names):
            chosen = train_names[int(v)]
        elif v in TRAINING_TEMPLATES:
            chosen = v
        else:
            chosen = None
            print(f"  {C['yellow']}Unknown template, keeping current{C['reset']}")
        if chosen:
            params["training_template"] = chosen
            t = TRAINING_TEMPLATES[chosen]
            for k, val in t.items():
                if k not in ("description", "source_ref"):
                    params[k] = val
            print(f"  {C['green']}Selected: {chosen} — {t['description']}{C['reset']}")

    # ---- Step 3: LR scheduler ----
    print(f"\n{C['bold']}── Step 3: LR Scheduler ──{C['reset']}\n")
    lr_names = list(LR_SCHEDULERS.keys())
    for i, name in enumerate(lr_names):
        s = LR_SCHEDULERS[name]
        marker = f" {C['green']}<- current{C['reset']}" if name == params.get("lr_scheduler") else ""
        print(f"  [{i}] {name:<24} {s['description']}")
        print(f"      style={s['lr_decay_style']}  warmup_ratio={s['warmup_ratio']}  decay_ratio={s['decay_ratio']}{marker}")
        print(f"      {s['notes']}")
    print()
    v = input(f"  Select LR scheduler [{params.get('lr_scheduler', lr_names[0])}]: ").strip()
    if v:
        if v.isdigit() and int(v) < len(lr_names):
            chosen = lr_names[int(v)]
        elif v in LR_SCHEDULERS:
            chosen = v
        else:
            chosen = None
            print(f"  {C['yellow']}Unknown scheduler, keeping current{C['reset']}")
        if chosen:
            params["lr_scheduler"] = chosen
            s = LR_SCHEDULERS[chosen]
            params["lr_decay_style"] = s["lr_decay_style"]
            print(f"  {C['green']}Selected: {chosen} — {s['description']}{C['reset']}")

    # LR / min_lr override
    v = input(f"  Learning rate [{params.get('lr', '5e-4')}]: ").strip()
    if v:
        params["lr"] = v
    v = input(f"  Min learning rate [{params.get('min_lr', '5e-5')}]: ").strip()
    if v:
        params["min_lr"] = v

    # MBS / GBS
    v = input(f"  Micro batch size (MBS) [{params.get('mbs', 13)}]: ").strip()
    if v:
        params["mbs"] = int(v)
    v = input(f"  Global batch size (GBS) [{params.get('gbs', 1664)}]: ").strip()
    if v:
        params["gbs"] = int(v)
    # Show DP calculation
    tp = int(params.get("tp", 1))
    pp = int(params.get("pp", 1))
    dp = world_size // (tp * pp)
    print(f"  {C['cyan']}  -> DP = world_size({world_size}) / TP*PP({tp}*{pp}) = {dp}{C['reset']}")
    print(f"  {C['cyan']}  -> Expected GBS = MBS * DP = {int(params.get('mbs', 13))} * {dp} = {int(params.get('mbs', 13)) * dp}{C['reset']}")
    if int(params.get("gbs", 0)) != int(params.get("mbs", 13)) * dp:
        fix = input(f"  {C['yellow']}  GBS mismatch! Set GBS={int(params.get('mbs', 13)) * dp}? (Y/n): {C['reset']}").strip().lower()
        if fix != "n":
            params["gbs"] = int(params.get("mbs", 13)) * dp
            print(f"  {C['green']}  GBS updated to {params['gbs']}{C['reset']}")

    # ---- Step 4: Training target ----
    print(f"\n{C['bold']}── Step 4: Training Target ──{C['reset']}\n")
    tpi = tokens_per_iter(params)
    print(f"  tokens_per_iter = GBS({params['gbs']}) * seq({params['seq_length']}) = {tpi:,}")
    print(f"  Current train_iters = {params.get('train_iters', 300000):,} = {iters_to_tokens(params.get('train_iters', 300000), params):.1f}B tokens")
    print()
    v = input(f"  Target tokens in B (e.g. 30 for 30B, Enter for manual iters): ").strip()
    if v:
        target_tokens_b = float(v)
        params["target_tokens_b"] = target_tokens_b
        sched = LR_SCHEDULERS.get(params.get("lr_scheduler", "cosine-default"), {})
        from calculator import calc_warmup, calc_save_interval, calc_eval_interval
        params["train_iters"] = int(target_tokens_b * 1e9 / tpi)
        params["lr_warmup_iters"] = calc_warmup(params["train_iters"], sched)
        print(f"  {C['green']}  train_iters = {target_tokens_b}B / {tpi/1e9:.4f}B = {params['train_iters']:,}{C['reset']}")
        print(f"  {C['green']}  lr_warmup_iters = {params['lr_warmup_iters']:,} ({sched.get('warmup_ratio', 0.01)*100:.0f}% of train_iters){C['reset']}")
        print(f"  {C['green']}  Total tokens = {iters_to_tokens(params['train_iters'], params):.1f}B{C['reset']}")
        # Save interval
        v2 = input(f"  Save checkpoint every X B tokens (e.g. 5, Enter for default {params.get('save_interval', 5000)}): ").strip()
        if v2:
            params["save_interval"] = calc_save_interval(float(v2), params)
            print(f"  {C['green']}  save_interval = {params['save_interval']:,} (every {v2}B tokens){C['reset']}")
        # Eval interval
        v2 = input(f"  Evaluate every X B tokens (Enter for default {params.get('eval_interval', 10000)}): ").strip()
        if v2:
            params["eval_interval"] = calc_eval_interval(float(v2), params)
    else:
        v2 = input(f"  train_iters [{params.get('train_iters', 300000)}]: ").strip()
        if v2:
            params["train_iters"] = int(v2)
        v2 = input(f"  lr_warmup_iters [{params.get('lr_warmup_iters', 3000)}]: ").strip()
        if v2:
            params["lr_warmup_iters"] = int(v2)
        v2 = input(f"  save_interval [{params.get('save_interval', 5000)}]: ").strip()
        if v2:
            params["save_interval"] = int(v2)

    # ---- Step 5: Data configuration ----
    print(f"\n{C['bold']}── Step 5: Data Configuration ──{C['reset']}\n")
    data_info = inspect_data_dirs(params)
    display_inspection(data_info)

    if data_info["total_tokens_b"] > 0:
        target = params.get("train_iters", 300000) * tpi / 1e9
        ok, epochs, msg = check_data_sufficiency(data_info, target)
        color = C["green"] if ok else C["yellow"]
        print(f"\n  {color}{msg}{C['reset']}")

    v = input(f"\n  Base data dir [{params.get('base_data_dir', '')}]: ").strip()
    if v:
        params["base_data_dir"] = v
        # Re-inspect with new base dir
        data_info = inspect_data_dirs(params)
        display_inspection(data_info)

    dirs_str = " ".join(params.get("data_dirs", []))
    v = input(f"  Data dirs (space-separated) [{dirs_str}]: ").strip()
    if v:
        params["data_dirs"] = v.split()
        weights_str = " ".join(params.get("dir_weights", []))
        v2 = input(f"  Dir weights (space-separated) [{weights_str}]: ").strip()
        if v2:
            params["dir_weights"] = v2.split()
        elif len(params.get("dir_weights", [])) != len(params["data_dirs"]):
            n = len(params["data_dirs"])
            params["dir_weights"] = [str(round(1.0/n, 2))] * n
        # Re-inspect
        data_info = inspect_data_dirs(params)
        display_inspection(data_info)

    # ---- Step 6: Checkpoint ----
    print(f"\n{C['bold']}── Step 6: Checkpoint ──{C['reset']}\n")
    v = input(f"  Checkpoint save dir [{params.get('ckpt_save_dir', '')}]: ").strip()
    if v:
        params["ckpt_save_dir"] = v
    v = input(f"  Checkpoint load dir [{params.get('ckpt_load_dir', '')}]: ").strip()
    if v:
        params["ckpt_load_dir"] = v

    # ---- Step 7: Wandb / experiment ----
    print(f"\n{C['bold']}── Step 7: Experiment ──{C['reset']}\n")
    v = input(f"  Wandb project [{params.get('wandb_project', '')}]: ").strip()
    if v:
        params["wandb_project"] = v
    v = input(f"  Wandb experiment name [{params.get('wandb_experiment', '')}]: ").strip()
    if v:
        params["wandb_experiment"] = v
    v = input(f"  Master port [{params.get('master_port', 26011)}]: ").strip()
    if v:
        params["master_port"] = int(v)

    print(f"\n  {C['green']}Configuration complete. Review below.{C['reset']}\n")


# ============================================================
# Training Script Generator
# ============================================================

def generate_node_script(node_rank, machine, params, selected_machines,
                          rank_table_path, training_mode, log_file):
    """Generate a per-node training shell script."""

    model = MODEL_PRESETS.get(params["model_preset"], {})
    if params.get("model_overrides"):
        model = {**model, **params["model_overrides"]}
    master_ip = selected_machines[0]["ip"]
    n_nodes = len(selected_machines)
    npus_per_node = params["npus_per_node"]
    world_size = npus_per_node * n_nodes

    # WSD decay iters
    wsd_decay_line = ""
    if params.get('lr_decay_style') == 'WSD':
        sched = LR_SCHEDULERS.get(params.get('lr_scheduler', 'wsd-default'), {})
        # Allow YAML to override wsd_decay_iters directly (for resume experiments)
        # Use "is not None" instead of truthy check, so wsd_decay_iters=0 works correctly
        if params.get('wsd_decay_iters') is not None:
            wsd_decay_iters = int(params['wsd_decay_iters'])
        else:
            wsd_decay_iters = calc_wsd_decay_iters(params['train_iters'], params['lr_warmup_iters'], sched)
        wsd_decay_line = "\n    --lr-wsd-decay-iters " + str(wsd_decay_iters) + " \\"
        # WSD decay style (exponential/linear/cosine), default is exponential
        wsd_style = params.get('lr_wsd_decay_style')
        if wsd_style:
            wsd_decay_line += "\n    --lr-wsd-decay-style " + str(wsd_style) + " \\\\"

    # Build data path scanning logic
    # If dir_weights is empty/missing or doesn't match data_dirs length, use pure mixing
    dir_weights = params.get("dir_weights") or []
    use_weights = len(dir_weights) == len(params["data_dirs"]) and len(dir_weights) > 0
    data_scan_lines = []
    for i, d in enumerate(params["data_dirs"]):
        w = dir_weights[i] if use_weights and i < len(dir_weights) else None
        if use_weights:
            # Size-proportional: each file's weight = dir_weight * (file_size / total_size)
            data_scan_lines.append(f'''
# Data dir: {d} (weight={w}, size-proportional)
SUB_DIR="${{BASE_DATA_DIR}}/{d}"
if [ -d "$SUB_DIR" ]; then
    count=0
    prefixes=()
    file_sizes=()
    total_size=0
    while read -r prefix; do
        if [ -f "${{prefix}}.idx" ]; then
            prefixes+=("$prefix")
            fsize=$(stat -L -c%s "${{prefix}}.bin")
            file_sizes+=("$fsize")
            total_size=$((total_size + fsize))
            count=$((count+1))
        fi
    done < <(find "$SUB_DIR" -name "*.bin" | sed 's/\\.bin$//' | sort)
    if [ $count -gt 0 ]; then
        for idx in "${{!prefixes[@]}}"; do
            prefix="${{prefixes[$idx]}}"
            fsize="${{file_sizes[$idx]}}"
            per_file_weight=$(echo "scale=6; {w} * $fsize / $total_size" | bc)
            echo "  [found] weight=${{per_file_weight}} $(basename $prefix) (${{fsize}} bytes)"
            DATA_PATH="${{DATA_PATH}} ${{per_file_weight}} ${{prefix}}"
        done
    else
        echo "  [warn] {d}: no bin/idx pairs found"
    fi
else
    echo "  [skip] {d}: directory not found"
fi
''')
        else:
            data_scan_lines.append(f'''
# Data dir: {d}
SUB_DIR="${{BASE_DATA_DIR}}/{d}"
if [ -d "$SUB_DIR" ]; then
    count=0
    prefixes=()
    while read -r prefix; do
        [ -f "${{prefix}}.idx" ] && prefixes+=("$prefix") && count=$((count+1))
    done < <(find "$SUB_DIR" -name "*.bin" | sed 's/\\.bin$//' | sort)
    if [ $count -gt 0 ]; then
        for prefix in "${{prefixes[@]}}"; do
            echo "  [found] $(basename $prefix)"
            DATA_PATH="${{DATA_PATH}} ${{prefix}}"
        done
    else
        echo "  [warn] {d}: no bin/idx pairs found"
    fi
else
    echo "  [skip] {d}: directory not found"
fi
''')

    data_scan_block = "\n".join(data_scan_lines)

    # Build GPT_ARGS from model preset
    gpt_args = f"""    --use-mcore-models \\
    --sequence-parallel \\
    --reset-attention-mask \\
    --reset-position-ids \\
    --spec {model.get('spec', 'mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec')} \\
    --kv-channels {model.get('kv_channels', 64)} \\
    --qk-layernorm \\
    --num-layers {model.get('num_layers', 28)} \\
    --hidden-size {model.get('hidden_size', 768)} \\
    --num-attention-heads {model.get('num_attention_heads', 12)} \\
    --ffn-hidden-size {model.get('ffn_hidden_size', 1536)} \\
    --max-position-embeddings {model.get('max_position_embeddings', 4096)} \\
    --make-vocab-size-divisible-by {model.get('make_vocab_size_divisible_by', 1)} \\
    --padded-vocab-size {model.get('padded_vocab_size', 73440)} \\
    --rotary-base {model.get('rotary_base', 1000000)} \\
    --disable-bias-linear \\
    --swiglu \\
    --tokenizer-type PretrainedFromHF \\
    --tokenizer-name-or-path $TOKENIZER_PATH \\
    --normalization RMSNorm \\
    --position-embedding-type rope \\
    --norm-epsilon {model.get('norm_epsilon', '1e-6')} \\
    --attention-softmax-in-fp32 \\
    --group-query-attention \\
    --num-query-groups {model.get('num_query_groups', 4)} \\
    --override-opt_param-scheduler \\
    --seed {params['seed']} \\
    --bf16 \\
"""

    # Build load args
    if training_mode == "resume":
        load_args = "    --load ${CKPT_LOAD_DIR} --exit-on-missing-checkpoint \\"
    else:
        load_args = ""

    script = f"""#!/bin/bash
# ============================================================
# Auto-generated training script — Node {node_rank}
# Machine: {machine['ip']} ({machine['name']})
# Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
# Mode: {training_mode}
# ============================================================
set -o pipefail

# ===== Environment Setup =====
source /root/miniconda3/etc/profile.d/conda.sh
conda activate ms

source /usr/local/Ascend/cann/ascend-toolkit/set_env.sh 2>/dev/null
source /usr/local/Ascend/driver/bin/setenv.bash 2>/dev/null
# Source ATB (Ascend Transformer Boost) set_env for fused ops (npu_matmul_add, etc.)
for f in /usr/local/Ascend/cann/nnal/atb/*/atb/set_env.sh; do source "$f" 2>/dev/null; done
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver/:$LD_LIBRARY_PATH

# Unset proxy
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY

# NPU training environment
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_EXEC_TIMEOUT=0
export HCCL_CONNECT_TIMEOUT=7200
export DISTRIBUTED_BACKEND_TIMEOUT=7200
export RANK_TABLE_FILE={rank_table_path}
export GLOO_SOCKET_IFNAME=enp189s0f0
ulimit -n 65536

NPUS_PER_NODE={npus_per_node}
MASTER_ADDR={master_ip}
MASTER_PORT={params['master_port']}
NNODES={n_nodes}
NODE_RANK={node_rank}
WORLD_SIZE=$(($NPUS_PER_NODE * $NNODES))

CKPT_SAVE_DIR="{params['ckpt_save_dir']}"
CKPT_LOAD_DIR="{params['ckpt_load_dir']}"
TOKENIZER_PATH="{params['tokenizer_path']}"
WANDB_PROJECT="{params['wandb_project']}"
WANDB_EXPERIMENT="{params['wandb_experiment']}"

TP={params['tp']}
PP={params['pp']}
MBS={params['mbs']}
GBS={params['gbs']}
SEQ_LENGTH={params['seq_length']}
TRAIN_ITERS={params['train_iters']}
LR_WARMUP_ITERS={params['lr_warmup_iters']}
LR="{params['lr']}"
MIN_LR="{params['min_lr']}"
WEIGHT_DECAY="{params['weight_decay']}"

# ===== Scan data directories =====
BASE_DATA_DIR="{params['base_data_dir']}"
DATA_PATH=""
{data_scan_block}

echo "============================================"
echo " Node {node_rank} / {machine['ip']} ({machine['name']})"
echo " NNODES=$NNODES NODE_RANK=$NODE_RANK WORLD_SIZE=$WORLD_SIZE"
echo " Mode: {training_mode}"
echo " Start: $(date)"
echo "============================================"

cd {MINDSPEED_ROOT}

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \\
    --nnodes $NNODES \\
    --node_rank $NODE_RANK \\
    --master_addr $MASTER_ADDR \\
    --master_port $MASTER_PORT
"

OPTIMIZE_ARGS="
    --use-flash-attn \\
    --use-fused-rotary-pos-emb \\
    --use-rotary-position-embeddings \\
    --use-fused-swiglu \\
    --use-fused-rmsnorm \\
    --no-masked-softmax-fusion \\
    --use-distributed-optimizer \\
    --overlap-grad-reduce \\
"

MODEL_PARALLEL_ARGS="
    --tensor-model-parallel-size $TP \\
    --pipeline-model-parallel-size $PP \\
"

TRAIN_ARGS="
    --micro-batch-size $MBS \\
    --global-batch-size $GBS \\
    --lr {params['lr']} \\
    --min-lr {params['min_lr']} \\
    --lr-decay-style {params['lr_decay_style']} \\{wsd_decay_line}
    --lr-warmup-iters $LR_WARMUP_ITERS \\
    --weight-decay {params['weight_decay']} \\
    --attention-dropout 0.0 \\
    --hidden-dropout 0.0 \\
    --clip-grad {params['clip_grad']} \\
    --adam-beta1 {params['adam_beta1']} \\
    --adam-beta2 {params['adam_beta2']} \\
    --initial-loss-scale {params['initial_loss_scale']} \\
    --seed {params['seed']} \\
    --bf16 \\
    --train-iters $TRAIN_ITERS \\
    --seq-length $SEQ_LENGTH \\
"

GPT_ARGS="
{gpt_args}"

DATA_ARGS="
    --data-path $DATA_PATH \\
    --split {params['data_split']} \\
    --num-dataset-builder-threads {params['num_dataset_builder_threads']} \\
    --num-workers {params['num_workers']} \\
    --data-cache-path {params['data_cache_path']} \\
"

OUTPUT_ARGS="
    --log-interval {params['log_interval']} \\
    --save-interval {params['save_interval']} \\
    --eval-interval {params['eval_interval']} \\
    --eval-iters {params['eval_iters']} \\
"

WANDB_ARGS="
    --use-wandb \\
    --wandb-project $WANDB_PROJECT \\
    --wandb-exp-name $WANDB_EXPERIMENT \\
    --wandb-save-dir wandb_logs \\
    --tensorboard-dir tensorboard_logs \\
"

EXTRA_ARGS="
    --distributed-backend nccl \\
    --log-throughput \\
    --save ${{CKPT_SAVE_DIR}} \\
"""

    if training_mode == "resume":
        script += '    --load ${CKPT_LOAD_DIR} \\\n'
        script += '    --exit-on-missing-checkpoint \\\n'

    script += '"\n\n'
    machine_ip = machine['ip']
    script += f'echo "[$(date)] Starting training on node {node_rank} ({machine_ip})..."\n'
    script += f'echo "Log: {log_file}"\n\n'
    script += f'''torchrun $DISTRIBUTED_ARGS pretrain_gpt.py \\
    $GPT_ARGS \\
    $DATA_ARGS \\
    $OUTPUT_ARGS \\
    $OPTIMIZE_ARGS \\
    $TRAIN_ARGS \\
    $WANDB_ARGS \\
    $MODEL_PARALLEL_ARGS \\
    $EXTRA_ARGS \\
    > {log_file} 2>&1

EXIT_CODE=$?
echo "[$(date)] Training finished on node {node_rank}, exit code=$EXIT_CODE"
exit $EXIT_CODE
'''

    return script


# ============================================================
# Launch Training
# ============================================================

def launch_training(selected_machines, params, scripts_dir, log_files, training_mode):
    """Launch training on all nodes in parallel.
    Returns (success_list, fail_list)."""

    current = config.get_current_machine()
    success = []
    failed = []

    print(f"\n{C['bold']}Launching training on {len(selected_machines)} nodes...{C['reset']}\n")

    for node_rank, machine in enumerate(selected_machines):
        ip = machine["ip"]
        script_file = os.path.join(scripts_dir, f"train_node{node_rank}.sh")
        log_file = log_files[node_rank]

        is_local = current and current["ip"] == ip

        print(f"  {C['cyan']}[Node {node_rank}] {ip} ({machine['name']})...{C['reset']}", end=" ", flush=True)

        if is_local:
            # Local launch via docker exec
            launch_cmd = (
                f"docker exec -d {DOCKER_CONTAINER} bash -c "
                f"'cd {MINDSPEED_ROOT} && bash {script_file}'"
            )
            try:
                r = subprocess.run(launch_cmd, shell=True, capture_output=True, text=True, timeout=30)
                if r.returncode == 0:
                    print(f"{C['green']}OK (local){C['reset']}")
                    success.append((node_rank, machine))
                else:
                    print(f"{C['red']}FAILED ({r.stderr.strip()}){C['reset']}")
                    failed.append((node_rank, machine, r.stderr.strip()))
            except Exception as e:
                print(f"{C['red']}FAILED ({e}){C['reset']}")
                failed.append((node_rank, machine, str(e)))
        else:
            # Remote launch via SSH + docker exec
            # Auto-detect container name on remote
            # Use base64 encoding to avoid shell quoting issues (same pattern as ssh_run)
            remote_cmd = (
                f"CONTAINER=$(docker ps --format '{{{{.Names}}}}' | "
                f"grep -E '^({DOCKER_CONTAINER}|ms_verl|verl)$' | head -1); "
                f"docker exec -d ${{CONTAINER:-{DOCKER_CONTAINER}}} bash -c "
                f"'cd {MINDSPEED_ROOT} && bash {script_file}'"
            )
            b64 = base64.b64encode(remote_cmd.encode()).decode()
            try:
                r = subprocess.run(
                    f'{ssh_prefix(machine)} "echo {b64} | base64 -d | bash" 2>&1',
                    shell=True, capture_output=True, text=True, timeout=30
                )
                if r.returncode == 0:
                    print(f"{C['green']}OK (remote){C['reset']}")
                    success.append((node_rank, machine))
                else:
                    err = r.stdout.strip() or r.stderr.strip()
                    print(f"{C['red']}FAILED ({err[:80]}){C['reset']}")
                    failed.append((node_rank, machine, err))
            except Exception as e:
                print(f"{C['red']}FAILED ({e}){C['reset']}")
                failed.append((node_rank, machine, str(e)))

    return success, failed


# ============================================================
# Kill All (emergency)
# ============================================================

def kill_all_processes(selected_machines):
    """Kill training processes on all machines."""
    from kill_all import kill_on_machine
    print(f"\n{C['bg_red']}  EMERGENCY KILL — cleaning up all nodes  {C['reset']}\n")
    for i, machine in enumerate(selected_machines):
        ip = machine["ip"]
        print(f"  [{i}] {ip}...", end=" ", flush=True)
        kill_on_machine(machine)
        print(f"{C['green']}done{C['reset']}")
    print()


# ============================================================
# Config Archival — save YAML with date/model/data info
# ============================================================

def save_config_archive(params, selected_machines, target_tokens_b, data_info, training_mode):
    """Save the current configuration as a YAML file in configs/.
    Filename includes date, model name, data summary, and target tokens."""
    date_str = datetime.now().strftime("%Y%m%d")
    model_name = params.get("model_preset", "unknown").replace("/", "-")
    
    # Summarize data dirs for filename
    data_summary = "_".join(os.path.basename(d) for d in params.get("data_dirs", ["unknown"])[:2])
    data_summary = data_summary.replace("/", "-").replace(" ", "")[:30]
    
    target_str = f"{int(target_tokens_b)}B" if target_tokens_b > 0 else f"{params.get('train_iters', 0)}it"
    
    filename = f"{date_str}_{model_name}_{data_summary}_{target_str}.yaml"
    filepath = os.path.join(CONFIGS_DIR, filename)
    os.makedirs(CONFIGS_DIR, exist_ok=True)

    # Build the archive dict
    archive = {}
    # Metadata
    archive["_meta"] = {
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "training_mode": training_mode,
        "nodes": [m["ip"] for m in selected_machines],
        "world_size": len(selected_machines) * params.get("npus_per_node", 8),
        "target_tokens_b": target_tokens_b,
        "total_data_tokens_b": round(data_info.get("total_tokens_b", 0), 2),
        "total_data_size_gb": round(data_info.get("total_size_gb", 0), 2),
    }
    
    # Templates
    archive["model_preset"] = params.get("model_preset")
    archive["model_source_file"] = params.get("model_source_file", "")
    archive["training_template"] = params.get("training_template", "")
    archive["lr_scheduler"] = params.get("lr_scheduler", "")
    
    # All training params
    for k, v in params.items():
        if k.startswith("_"):
            continue
        archive[k] = v

    # Write YAML
    try:
        import yaml
        with open(filepath, "w") as f:
            yaml.dump(archive, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
    except ImportError:
        # Fallback: write as simple key-value
        with open(filepath, "w") as f:
            for k, v in archive.items():
                f.write(f"{k}: {v}\n")

    return filepath


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Multi-Node MindSpeed-LLM Training Orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("machines", nargs="*", help="Machine IDs (e.g., 16 22)")
    parser.add_argument("--list", action="store_true", help="List machines and exit")
    parser.add_argument("--list-templates", action="store_true", help="List all templates (model/training/LR) and exit")
    parser.add_argument("--fresh", action="store_true", help="Force fresh training (no --load)")
    parser.add_argument("--resume", action="store_true", help="Force resume training (--load)")
    parser.add_argument("--monitor-only", action="store_true", help="Only monitor an existing run")
    parser.add_argument("--dry-run", action="store_true", help="Generate scripts but don't launch")
    parser.add_argument("--no-confirm", action="store_true", help="Skip confirmation (for automation)")
    parser.add_argument("--config", type=str, help="Load config from YAML file")
    parser.add_argument("--kill", action="store_true", help="Kill all training processes and exit")
    parser.add_argument("--model-preset", type=str, help=f"Model template (default: {config.DEFAULT_MODEL_TEMPLATE})")
    parser.add_argument("--training-template", type=str, help=f"Training template (default: {config.DEFAULT_TRAINING_TEMPLATE})")
    parser.add_argument("--lr-scheduler", type=str, help=f"LR scheduler template (default: {config.DEFAULT_LR_SCHEDULER})")
    parser.add_argument("--target-tokens", type=float, help="Target training tokens in billions (e.g., 30 for 30B). Auto-calculates train_iters, warmup, save_interval")
    parser.add_argument("--save-every", type=float, help="Save checkpoint every X billion tokens (e.g., 5 for every 5B)")
    parser.add_argument("--eval-every", type=float, help="Evaluate every X billion tokens")
    args = parser.parse_args()

    # --list
    if args.list:
        list_machines()
        return

    # --list-templates
    if args.list_templates:
        list_model_templates()
        list_training_templates()
        list_lr_templates()
        return

    # --kill
    if args.kill:
        if args.machines:
            selected = select_machines_cli(args.machines)
        else:
            selected = [m for m in MACHINES if ssh_check(m, timeout=8)]
        kill_all_processes(selected)
        return

    # Load params from defaults (or YAML if specified)
    params = dict(DEFAULTS)
    if args.config and os.path.exists(args.config):
        import yaml
        with open(args.config) as f:
            overrides = yaml.safe_load(f)
        params.update(overrides)
        # If YAML overrides data_dirs but not dir_weights, clear stale dir_weights from DEFAULTS
        if "data_dirs" in overrides and "dir_weights" not in overrides:
            params["dir_weights"] = []

    # Apply template overrides from CLI args
    if args.model_preset:
        if args.model_preset in MODEL_TEMPLATES:
            params["model_preset"] = args.model_preset
        else:
            print(f"{C['red']}Unknown model template: {args.model_preset}{C['reset']}")
            print(f"Available: {', '.join(MODEL_TEMPLATES.keys())}")
            sys.exit(1)
    if args.training_template:
        t = TRAINING_TEMPLATES.get(args.training_template)
        if t:
            for k, v in t.items():
                if k not in ("description", "source_ref"):
                    params[k] = v
            params["training_template"] = args.training_template
        else:
            print(f"{C['red']}Unknown training template: {args.training_template}{C['reset']}")
            print(f"Available: {', '.join(TRAINING_TEMPLATES.keys())}")
            sys.exit(1)
    if args.lr_scheduler:
        s = LR_SCHEDULERS.get(args.lr_scheduler)
        if s:
            params["lr_decay_style"] = s["lr_decay_style"]
            params["lr_scheduler"] = args.lr_scheduler
        else:
            print(f"{C['red']}Unknown LR scheduler: {args.lr_scheduler}{C['reset']}")
            print(f"Available: {', '.join(LR_SCHEDULERS.keys())}")
            sys.exit(1)

    # Machine selection
    if args.machines:
        selected_machines = select_machines_cli(args.machines)
    else:
        selected_machines = select_machines_interactive()

    n_nodes = len(selected_machines)
    npus_per_node = params["npus_per_node"]
    world_size = npus_per_node * n_nodes
    master_ip = selected_machines[0]["ip"]

    # Generate rank_table
    print(f"\n{C['bold']}Step 1: Generating rank_table{C['reset']}")
    rank_table_path, total_ranks = generate_rank_table(selected_machines)

    # Verify rank_table file exists on all machines (shared NFS)
    print(f"\n{C['bold']}Step 2: Verifying shared filesystem{C['reset']}")
    master = selected_machines[0]
    check_cmd = f"[ -f '{rank_table_path}' ] && echo OK || echo MISSING"
    r = ssh_run(master, check_cmd, timeout=10)
    if r != "OK":
        print(f"  {C['red']}ERROR: rank_table not found on master ({master['ip']}): {rank_table_path}{C['reset']}")
        print(f"  The file must be on shared NFS storage accessible by all nodes.")
        sys.exit(1)
    print(f"  {C['green']}rank_table accessible on all nodes (NFS){C['reset']}")

    # Determine training mode (fresh vs resume)
    print(f"\n{C['bold']}Step 3: Checking checkpoint status{C['reset']}")
    if args.fresh:
        training_mode = "fresh"
        print(f"  --fresh specified: will NOT use --load")
    elif args.resume:
        training_mode = "resume"
        print(f"  --resume specified: will use --load {params['ckpt_load_dir']}")
    else:
        # Auto-detect
        has_ckpt, iter_num, details = check_checkpoint_exists(params["ckpt_load_dir"], selected_machines)
        if has_ckpt:
            training_mode = "resume"
            print(f"  {C['green']}Checkpoint found: {details}{C['reset']}")
            print(f"  -> Will use --load {params['ckpt_load_dir']} (resume training)")
        else:
            training_mode = "fresh"
            print(f"  {C['yellow']}No checkpoint found: {details}{C['reset']}")
            print(f"  -> Fresh training (no --load)")
            if not args.no_confirm:
                resp = input("  Override to resume mode? (y/N): ").strip().lower()
                if resp == "y":
                    training_mode = "resume"
                    print(f"  -> Using --load {params['ckpt_load_dir']} (forced resume)")

    # ============================================================
    # Interactive wizard (skip if --config, --no-confirm, or --dry-run)
    # --config means user already specified all settings in YAML
    # ============================================================
    skip_wizard = args.no_confirm or args.dry_run or (args.config is not None)
    if not skip_wizard:
        edit_params_interactive(params, selected_machines, world_size, args)

    # ============================================================
    # Step 4: Data inspection (final, with params from wizard/CLI)
    # ============================================================
    print(f"\n{C['bold']}Step 4: Inspecting data directories{C['reset']}")
    data_info = inspect_data_dirs(params)
    display_inspection(data_info)

    # ============================================================
    # Step 5: Auto-calculate from target tokens
    # ============================================================
    target_tokens_b = float(args.target_tokens) if args.target_tokens else float(params.get("target_tokens_b", 0))
    save_every_b = float(args.save_every) if args.save_every else 0.0
    eval_every_b = float(args.eval_every) if args.eval_every else 0.0

    if target_tokens_b > 0:
        print(f"\n{C['bold']}Step 5: Auto-calculating from target {target_tokens_b}B tokens{C['reset']}")
        sched_template = LR_SCHEDULERS.get(params.get("lr_scheduler", config.DEFAULT_LR_SCHEDULER))
        apply_target_tokens(params, target_tokens_b, sched_template, save_every_b, eval_every_b)
        print(f"  tokens_per_iter = GBS({params['gbs']}) * seq({params['seq_length']}) = {tokens_per_iter(params):,}")
        print(f"  train_iters     = {target_tokens_b}B / {tokens_per_iter(params)/1e9:.4f}B = {params['train_iters']:,}")
        print(f"  lr_warmup_iters = {params['lr_warmup_iters']:,} ({sched_template['warmup_ratio']*100:.0f}% of train_iters)")
        if save_every_b:
            print(f"  save_interval   = every {save_every_b}B = {params['save_interval']:,} iters")
        if eval_every_b:
            print(f"  eval_interval   = every {eval_every_b}B = {params['eval_interval']:,} iters")
        total = iters_to_tokens(params["train_iters"], params)
        print(f"  Total tokens    = {total:.1f}B")

        # Check data sufficiency
        ok, epochs, msg = check_data_sufficiency(data_info, target_tokens_b)
        if ok:
            print(f"  {C['green']}{msg}{C['reset']}")
        else:
            print(f"  {C['yellow']}{msg}{C['reset']}")
    else:
        train_iters_val = params.get("train_iters", 300000)
        print(f"\n{C['bold']}Step 5: Using train_iters={train_iters_val:,} ({iters_to_tokens(train_iters_val, params):.1f}B tokens){C['reset']}")

    # ============================================================
    # Step 6: Validation
    # ============================================================
    print(f"\n{C['bold']}Step 6: Validating configuration{C['reset']}")
    model_template = MODEL_TEMPLATES.get(params["model_preset"], {})
    if params.get("model_overrides"):
        model_template = {**model_template, **params["model_overrides"]}
    ctx = {
        "world_size": world_size,
        "n_nodes": n_nodes,
        "npus_per_node": params["npus_per_node"],
        "training_mode": training_mode,
        "target_tokens_b": target_tokens_b,
        "data_info": {
            "total_tokens_b": data_info["total_tokens_b"],
            "total_size_gb": data_info["total_size_gb"],
        },
    }
    val_results = run_validations(params, model_template, ctx)
    print(format_validation(val_results))

    if not val_results["passed"]:
        print(f"\n  {C['red']}{C['bold']}Validation FAILED — {len(val_results['errors'])} error(s).{C['reset']}")
        print(f"  Fix the errors above before launching training.")
        if args.dry_run:
            print(f"  {C['yellow']}--dry-run: continuing to generate scripts despite errors.{C['reset']}")
        elif not args.no_confirm:
            resp = input(f"  {C['yellow']}Force launch anyway? (y/N): {C['reset']}").strip().lower()
            if resp != "y":
                sys.exit(1)
        else:
            sys.exit(1)

    # ============================================================
    # Step 7: Config archival — save YAML
    # ============================================================
    print(f"\n{C['bold']}Step 7: Saving config archive{C['reset']}")
    archive_path = save_config_archive(params, selected_machines, target_tokens_b, data_info, training_mode)
    print(f"  {C['green']}Saved: {archive_path}{C['reset']}")

    # Display parameters (final review)
    display_params(params, selected_machines, rank_table_path, world_size, training_mode)

    # Generate scripts
    print(f"\n{C['bold']}Step 8: Generating per-node training scripts{C['reset']}")
    os.makedirs(GENERATED_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    experiment_tag = params["wandb_experiment"].replace(" ", "_").replace("/", "-")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    scripts = []
    log_files = {}
    for node_rank, machine in enumerate(selected_machines):
        log_file = os.path.join(LOGS_DIR, f"{experiment_tag}_node{node_rank}_{timestamp}.log")
        log_files[node_rank] = log_file
        script_content = generate_node_script(
            node_rank, machine, params, selected_machines, rank_table_path, training_mode, log_file
        )
        script_file = os.path.join(GENERATED_DIR, f"train_node{node_rank}.sh")
        with open(script_file, "w") as f:
            f.write(script_content)
        os.chmod(script_file, 0o755)
        scripts.append(script_file)
        print(f"  {C['green']}[Node {node_rank}] {machine['ip']:<16} -> {script_file}{C['reset']}")
        print(f"           {'':16}    log -> {log_file}")

    # Final confirmation
    print(f"\n{C['bold']}{C['bg_ylw']}  Launch Summary  {C['reset']}\n")
    print(f"  Mode:       {training_mode}")
    print(f"  Nodes:      {n_nodes} ({' + '.join(str(m['id']) for m in selected_machines)})")
    print(f"  World Size: {world_size}")
    print(f"  Master:     {master_ip}:{params['master_port']}")
    print(f"  Experiment: {params['wandb_experiment']}")
    print(f"  Save:       {params['ckpt_save_dir']}")
    if training_mode == "resume":
        print(f"  Load from:  {params['ckpt_load_dir']}")
    print(f"  Scripts:    {GENERATED_DIR}/train_node*.sh")
    print(f"  Logs:       {LOGS_DIR}/{experiment_tag}_node*_*.log")
    print()

    if args.dry_run:
        print(f"{C['yellow']}--dry-run: scripts generated, not launching.{C['reset']}")
        print(f"Inspect: {GENERATED_DIR}/")
        return

    if not args.no_confirm:
        resp = input(f"{C['cyan']}{C['bold']}Launch training now? (y/N): {C['reset']}").strip().lower()
        if resp != "y":
            print(f"{C['yellow']}Aborted. Scripts are at {GENERATED_DIR}/{C['reset']}")
            return

    # Launch
    print(f"\n{C['bold']}Step 9: Launching training{C['reset']}")
    success, failed = launch_training(selected_machines, params, GENERATED_DIR, log_files, training_mode)

    # Report
    print(f"\n{C['bold']}Launch Results{C['reset']}")
    print(f"  {C['green']}Successful: {len(success)}/{n_nodes}{C['reset']}")
    for nr, m in success:
        print(f"    {C['green']}[OK] Node {nr} ({m['ip']}){C['reset']}")
    if failed:
        print(f"  {C['red']}Failed: {len(failed)}{C['reset']}")
        for nr, m, err in failed:
            print(f"    {C['red']}[FAIL] Node {nr} ({m['ip']}): {err}{C['reset']}")

        # Auto-kill on failure
        if len(failed) > 0 and len(success) > 0:
            print(f"\n{C['red']}Some nodes launched but others failed — killing all to prevent hang.{C['reset']}")
            kill_all_processes(selected_machines)
        elif len(success) == 0:
            print(f"\n{C['red']}All nodes failed. No processes to kill.{C['reset']}")

        print(f"\n{C['red']}Launch failed. Check errors above.{C['reset']}")
        return

    # Verify master is running
    print(f"\n{C['bold']}Step 10: Verifying training process{C['reset']}")
    time.sleep(5)
    master = selected_machines[0]
    current = config.get_current_machine()
    is_local_master = current and current["ip"] == master["ip"]

    if is_local_master:
        check = subprocess.run(
            f"docker exec {DOCKER_CONTAINER} ps aux 2>/dev/null | grep -c '[t]orchrun'",
            shell=True, capture_output=True, text=True, timeout=10
        )
        count = check.stdout.strip()
    else:
        check_result = ssh_run(
            master,
            f"docker exec {DOCKER_CONTAINER} ps aux 2>/dev/null | grep -c '[t]orchrun'",
            timeout=15
        )
        count = check_result.strip()

    if count and count != "0":
        print(f"  {C['green']}Master node (rank 0) training process is running.{C['reset']}")
    else:
        print(f"  {C['yellow']}WARNING: Training process not detected on master.{C['reset']}")
        print(f"  Check logs: tail -f {log_files[0]}")

    # Offer monitoring (auto-start when --no-confirm, prompt otherwise)
    print(f"\n{C['bold']}Step 11: Monitoring{C['reset']}")
    print(f"  Training launched successfully on {n_nodes} nodes.")
    print(f"  Log files:")
    for nr in range(n_nodes):
        print(f"    Node {nr}: {log_files[nr]}")

    if not args.no_confirm:
        resp = input(f"\n{C['cyan']}Start real-time monitoring? (Y/n): {C['reset']}").strip().lower()
        if resp != "n":
            # Import and run monitor
            from monitor import TrainingMonitor
            monitor = TrainingMonitor(selected_machines, log_files, params)
            try:
                monitor.run()
            except KeyboardInterrupt:
                print(f"\n{C['yellow']}Monitoring stopped. Training continues in background.{C['reset']}")
                print(f"  Resume monitoring: python3 {os.path.join(SCRIPT_DIR, 'monitor.py')} {log_files[0]}")
    else:
        # --no-confirm: auto-start monitoring
        print(f"\n  {C['cyan']}Auto-starting real-time monitoring (--no-confirm)...{C['reset']}")
        from monitor import TrainingMonitor
        monitor = TrainingMonitor(selected_machines, log_files, params)
        try:
            monitor.run()
        except KeyboardInterrupt:
            print(f"\n{C['yellow']}Monitoring stopped. Training continues in background.{C['reset']}")
            print(f"  Resume monitoring: python3 {os.path.join(SCRIPT_DIR, 'monitor.py')} {log_files[0]}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{C['yellow']}Interrupted.{C['reset']}")
        sys.exit(1)
