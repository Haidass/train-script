#!/usr/bin/env python3
"""
train_script — Emergency Kill All
===================================
Kills all training-related processes on all (or specified) machines.

Targets:
  - torchrun processes inside docker containers
  - pretrain_gpt.py processes
  - Python processes with torch_npu/mindspeed
  - Stuck HCCL processes
  - Any process using NPU devices

Usage:
    python3 kill_all.py                    # kill on all reachable machines
    python3 kill_all.py 16 22              # kill on specific machines
    python3 kill_all.py --list             # list machines & exit
    python3 kill_all.py --force            # skip confirmation

Run on: HOST (not inside container).
"""

import os, sys, subprocess, base64, time, argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import config
from config import MACHINES, DOCKER_CONTAINER, SSH_OPTS

C = {
    "reset": "\033[0m", "bold": "\033[1m",
    "red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m",
    "cyan": "\033[36m", "dim": "\033[2m",
    "bg_red": "\033[41m",
}

# ============================================================
# SSH Helpers (same pattern as other modules)
# ============================================================

def ssh_prefix(machine):
    if machine["password"]:
        return f"sshpass -p '{machine['password']}' ssh {SSH_OPTS} root@{machine['ip']}"
    return f"ssh {SSH_OPTS} root@{machine['ip']}"

def ssh_run(machine, cmd, timeout=30):
    prefix = ssh_prefix(machine)
    b64 = base64.b64encode(cmd.encode()).decode()
    full = f'{prefix} "echo {b64} | base64 -d | bash"'
    try:
        r = subprocess.run(full, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception as e:
        return f"[ERROR] {e}"

def ssh_check(machine, timeout=10):
    try:
        r = subprocess.run(
            f"{ssh_prefix(machine)} 'echo ok' 2>/dev/null",
            shell=True, capture_output=True, text=True, timeout=timeout
        )
        return r.stdout.strip() == "ok"
    except Exception:
        return False


# ============================================================
# Kill Logic
# ============================================================

def get_training_pids(machine):
    """Find all training-related PIDs on a machine (inside docker)."""
    # Check inside docker container
    cmd = f"""docker exec {DOCKER_CONTAINER} bash -c '
        # Find torchrun processes
        ps aux | grep -E "[t]orchrun|[p]retrain_gpt" | awk "{{print \\$2}}"
        # Find python processes using NPU
        ps aux | grep "[p]ython" | grep -E "torch_npu|mindspeed|pretrain" | awk "{{print \\$2}}"
    ' 2>/dev/null"""
    result = ssh_run(machine, cmd, timeout=15)
    pids = [p.strip() for p in result.split("\n") if p.strip().isdigit()]
    return pids


def kill_on_machine(machine, verbose=True):
    """Kill all training processes on a single machine.
    Returns dict with killed_pids and status."""

    ip = machine["ip"]
    result = {"machine": ip, "killed_pids": [], "status": "unknown"}

    # Step 1: Find training PIDs inside docker
    pids = get_training_pids(machine)
    if not pids:
        if verbose:
            print(f"{C['dim']}no training process found{C['reset']}", end="")
        result["status"] = "no_process"
        # Still check for orphaned processes
    else:
        if verbose:
            print(f"{C['yellow']}found {len(pids)} PIDs: {','.join(pids)}{C['reset']}")

        # Step 2: Kill them with SIGTERM first (graceful)
        pids_str = ' '.join(pids)
        kill_cmd = f"docker exec {DOCKER_CONTAINER} bash -c 'kill -TERM {pids_str} 2>/dev/null'"
        ssh_run(machine, kill_cmd, timeout=10)
        time.sleep(2)

        # Check if they're still alive
        still_alive = get_training_pids(machine)
        if still_alive:
            # Force kill with SIGKILL
            if verbose:
                print(f" {C['red']}SIGKILL...{C['reset']}", end="")
            pids_str = ' '.join(still_alive)
            kill_cmd = f"docker exec {DOCKER_CONTAINER} bash -c 'kill -9 {pids_str} 2>/dev/null'"
            ssh_run(machine, kill_cmd, timeout=10)
            time.sleep(1)

        result["killed_pids"] = pids
        result["status"] = "killed"

    # Step 3: Clean up any stuck NPU processes (outside docker too)
    cleanup_cmd = f"""
    # Kill any processes directly using NPU (outside docker)
    for pid in $(lsof /dev/davinci* 2>/dev/null | awk 'NR>1 {{print $2}}' | sort -u); do
        if [ -n "$pid" ] && [ "$pid" != "$$" ]; then
            kill -9 $pid 2>/dev/null
            echo "killed_host_pid:$pid"
        fi
    done
    # Reset NPU state
    for i in $(seq 0 7); do
        npu-smi set -lms -i $i -l 0 2>/dev/null || true
    done
    """
    cleanup_result = ssh_run(machine, cleanup_cmd, timeout=15)

    # Step 4: Verify clean
    remaining = get_training_pids(machine)
    if remaining:
        result["status"] = "partial"
        if verbose:
            print(f" {C['red']}WARN: {len(remaining)} still alive{C['reset']}")
    else:
        if result["status"] != "no_process":
            if verbose:
                print(f" {C['green']}clean{C['reset']}")

    return result


def kill_all(machines, confirm=True):
    """Kill training on all machines."""
    print(f"\n{C['bg_red']}  EMERGENCY KILL ALL  {C['reset']}")
    print(f"  Target machines: {', '.join(m['ip'] for m in machines)}\n")

    if confirm:
        print(f"  {C['red']}This will kill all training processes on {len(machines)} machines.{C['reset']}")
        resp = input(f"  {C['yellow']}Proceed? (y/N): {C['reset']}").strip().lower()
        if resp != "y":
            print(f"  {C['green']}Aborted.{C['reset']}")
            return

    print()
    results = []
    for i, machine in enumerate(machines):
        ip = machine["ip"]
        print(f"  [{i+1}/{len(machines)}] {ip} ({machine['name']})... ", end="", flush=True)

        # Check SSH
        if not ssh_check(machine, timeout=8):
            print(f"{C['red']}SSH unreachable{C['reset']}")
            results.append({"machine": ip, "status": "unreachable"})
            continue

        r = kill_on_machine(machine, verbose=True)
        results.append(r)

    # Summary
    print(f"\n{C['bold']}Kill Summary{C['reset']}")
    print(f"  {'Machine':<20} {'Status':<15} {'PIDs Killed'}")
    print(f"  {'-'*60}")
    for r in results:
        ip = r["machine"]
        status = r["status"]
        pids = ",".join(r.get("killed_pids", [])) or "-"
        status_color = C["green"] if status in ("killed", "no_process") else C["red"]
        print(f"  {ip:<20} {status_color}{status:<15}{C['reset']} {pids}")

    killed = sum(len(r.get("killed_pids", [])) for r in results)
    print(f"\n  Total processes killed: {killed}")
    unreachable = [r for r in results if r["status"] == "unreachable"]
    if unreachable:
        print(f"  {C['red']}Unreachable: {', '.join(r['machine'] for r in unreachable)}{C['reset']}")
        print(f"  Kill manually on those machines:")
        for r in unreachable:
            print(f"    ssh root@{r['machine']} 'docker exec {DOCKER_CONTAINER} pkill -9 -f torchrun'")


def main():
    parser = argparse.ArgumentParser(description="Emergency Kill All Training")
    parser.add_argument("machines", nargs="*", help="Machine IDs (e.g., 16 22)")
    parser.add_argument("--list", action="store_true", help="List machines and exit")
    parser.add_argument("--force", action="store_true", help="Skip confirmation")
    args = parser.parse_args()

    if args.list:
        from train_script import list_machines
        list_machines()
        return

    # Select machines
    if args.machines:
        selected = []
        for mid_str in args.machines:
            mid_str = mid_str.strip().lstrip(".")
            m = config.get_machine_by_id(int(mid_str))
            if m:
                selected.append(m)
            else:
                print(f"{C['red']}Unknown machine: .{mid_str}{C['reset']}")
        if not selected:
            return
    else:
        # All reachable machines
        print(f"{C['cyan']}Finding reachable machines...{C['reset']}")
        selected = []
        for m in MACHINES:
            if ssh_check(m, timeout=8):
                selected.append(m)
                print(f"  {C['green']}.{m['id']} {m['ip']}{C['reset']}")
            else:
                print(f"  {C['dim']}.{m['id']} {m['ip']} (unreachable){C['reset']}")
        if not selected:
            print(f"{C['red']}No reachable machines.{C['reset']}")
            return

    kill_all(selected, confirm=not args.force)


if __name__ == "__main__":
    main()
