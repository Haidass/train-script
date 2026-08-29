#!/usr/bin/env python3
"""
train_script — Real-time Monitor
=================================
Monitors training logs and NPU utilization across all nodes.

Features:
  - Real-time tail of all node logs (color-coded by node)
  - Parse and display training metrics (iter, loss, lr, throughput, tflops)
  - NPU utilization monitoring (AICore%, HBM usage, power, temp)
  - Error detection with automatic kill on critical errors
  - Progress bar showing training completion
  - Auto-recovery: detects hung nodes and alerts

Usage:
    python3 monitor.py <log_file_node0>                   # monitor a single run
    python3 monitor.py <log0> <log1> ...                  # monitor multiple nodes
    python3 monitor.py --npu-only 16 22                   # just NPU monitoring
    python3 monitor.py --list                             # list all running training

Run on: HOST (not inside container).
"""

import os, sys, time, subprocess, threading, re, signal, argparse, base64
from datetime import datetime
from collections import deque

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import config
from config import MACHINES, DOCKER_CONTAINER, SSH_OPTS

C = {
    "reset": "\033[0m", "bold": "\033[1m",
    "red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m",
    "blue": "\033[34m", "magenta": "\033[35m", "cyan": "\033[36m",
    "white": "\033[37m", "dim": "\033[2m",
    "bg_red": "\033[41;30m", "bg_grn": "\033[42;30m",
    "bg_ylw": "\033[43;30m", "bg_blu": "\033[44;37m", "bg_mag": "\033[45;30m",
}

# Node colors for log lines
NODE_COLORS = [C["bg_blu"], C["bg_grn"], C["bg_ylw"], C["bg_mag"], C["bg_red"],
               C["blue"], C["green"], C["yellow"], C["magenta"], C["cyan"]]

# ============================================================
# Error patterns that trigger auto-kill
# ============================================================
CRITICAL_ERRORS = [
    (r"RuntimeError", "RuntimeError"),
    (r"CUDA out of memory|OOM|OutOfMemoryError", "Out of Memory"),
    (r"HCCL error|hccl.*error|EI0004|EI0005", "HCCL Error"),
    (r"Connection.*refused|Connection.*reset", "Network Connection Error"),
    (r"checkpoint.*not found|No checkpoint", "Checkpoint Not Found"),
    (r"Address already in use", "Port Already in Use"),
    (r"core dumped|Segmentation fault", "Segfault/Core Dump"),
    (r"Traceback \(most recent call last\)", "Python Traceback"),
    (r"Killed|SIGKILL|signal 9", "Process Killed (OOM Killer?)"),
    (r"world_size.*mismatch|rank.*mismatch", "World Size Mismatch"),
    (r"Timeout.*waiting|timeout.*collective", "HCCL Timeout"),
]

WARNING_PATTERNS = [
    (r"WARNING|Warning", "Warning"),
    (r"deprecated", "Deprecation"),
    (r"falling back|fallback", "Fallback"),
]


def ssh_prefix(machine):
    if machine["password"]:
        return f"sshpass -p '{machine['password']}' ssh {SSH_OPTS} root@{machine['ip']}"
    return f"ssh {SSH_OPTS} root@{machine['ip']}"


def ssh_run(machine, cmd, timeout=15):
    prefix = ssh_prefix(machine)
    b64 = base64.b64encode(cmd.encode()).decode()
    full = f'{prefix} "echo {b64} | base64 -d | bash"'
    try:
        r = subprocess.run(full, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception as e:
        return f"[ERROR] {e}"


# ============================================================
# Training Metrics Parser
# ============================================================

class TrainingMetrics:
    """Parses Megatron/MindSpeed-LLM log lines for training metrics."""

    # Pattern: " iteration    10/ 300000 | ... loss  10.234 | ... lr 5.000e-04 | ... tflops 123.4 | ..."
    # MindSpeed-LLM actual format: " iteration   10/ 200000 | ... learning rate: 1.500E-06 | ... throughput per GPU (TFLOP/s/GPU): 118.8 | ... lm loss: 1.133E+01 | grad norm: 10.049"
    ITER_PATTERN = re.compile(
        r'iteration\s+(\d+)\s*/\s*(\d+)\s*\|.*?'
        r'(?:consumed\s+samples|lm loss|loss)\s*[:\s]+([\d.eE+-]+).*?'
        r'(?:lr|learning\s+rate)[:\s]+([\d.eE+-]+).*?'
        r'(?:tflops|throughput)\s+([\d.eE+-]+)?',
        re.DOTALL
    )

    # Simpler pattern for loss line
    LOSS_PATTERN = re.compile(
        r'iteration\s+(\d+)\s*/\s*(\d+).*?lm loss[:\s]+([\d.eE+-]+)'
    )

    # MindSpeed-LLM uses "learning rate:" not "lr:"
    LR_PATTERN = re.compile(r'(?:lr|learning\s+rate)[:\s]+([\d.eE+-]+)')
    # MindSpeed-LLM: "throughput per GPU (TFLOP/s/GPU): 118.8"
    TFLOPS_PATTERN = re.compile(r'throughput per GPU.*?:\s*([\d.]+)', re.IGNORECASE)
    GRADNORM_PATTERN = re.compile(r'grad norm[:\s]+([\d.eE+-]+)')
    MEM_PATTERN = re.compile(r'mem\s+alloc:\s+([\d.]+)\s*GB|memory[:\s]+([\d.]+)\s*GB')

    # Checkpoint save pattern
    SAVE_PATTERN = re.compile(r'saving checkpoint.*iter\s*(\d+)', re.IGNORECASE)

    def __init__(self):
        self.current_iter = 0
        self.total_iters = 0
        self.loss = None
        self.lr = None
        self.tflops = None
        self.grad_norm = None
        self.last_update_time = None
        self.last_log_line = None
        self.errors = []
        self.warnings = []
        self.checkpoints_saved = []

    def parse_line(self, line):
        """Parse a single log line. Returns (event_type, message) or None."""
        self.last_log_line = line

        # Check for critical errors
        for pattern, name in CRITICAL_ERRORS:
            if re.search(pattern, line):
                self.errors.append((datetime.now(), name, line.strip()))
                return ("ERROR", f"{name}: {line.strip()[:200]}")

        # Check for warnings
        for pattern, name in WARNING_PATTERNS:
            if re.search(pattern, line):
                self.warnings.append((datetime.now(), name, line.strip()))
                return ("WARNING", None)

        # Parse iteration/loss
        m = self.LOSS_PATTERN.search(line)
        if m:
            self.current_iter = int(m.group(1))
            self.total_iters = int(m.group(2))
            self.loss = float(m.group(3))
            self.last_update_time = datetime.now()

            # Try to extract more metrics from the same line
            lr_m = self.LR_PATTERN.search(line)
            if lr_m:
                self.lr = float(lr_m.group(1))

            tflops_m = self.TFLOPS_PATTERN.search(line)
            if tflops_m:
                self.tflops = float(tflops_m.group(1))

            gn_m = self.GRADNORM_PATTERN.search(line)
            if gn_m:
                self.grad_norm = float(gn_m.group(1))

            lr_str = f"{self.lr:.2e}" if self.lr is not None else "N/A"
            gn_str = f"{self.grad_norm:.2f}" if self.grad_norm is not None else "N/A"
            tp_str = f"{self.tflops:.1f}" if self.tflops is not None else "N/A"
            return ("METRIC", f"iter {self.current_iter}/{self.total_iters} | loss {self.loss:.4f} | lr {lr_str} | gn {gn_str} | {tp_str} TF/s")

        # Checkpoint save
        save_m = self.SAVE_PATTERN.search(line)
        if save_m:
            self.checkpoints_saved.append(int(save_m.group(1)))
            return ("SAVE", f"Checkpoint saved at iter {save_m.group(1)}")

        return None


# ============================================================
# NPU Monitor
# ============================================================

class NPUMonitor:
    """Monitors NPU utilization on a single machine."""

    def __init__(self, machine):
        self.machine = machine
        self.last_check = None
        self.data = {}

    def query(self):
        """Query NPU status. Returns dict with per-NPU stats."""
        cmd = "npu-smi info 2>/dev/null"
        output = ssh_run(self.machine, cmd, timeout=15)

        npus = []
        current_npu = {}
        for line in output.split("\n"):
            # NPU line: "| 0     910B3               | OK            | 94.2        47 ..."
            npu_match = re.match(r'\|\s+(\d+)\s+(\S+)\s+\|\s+(\S+)\s+\|\s+([\d.]+)\s+([\d.]+)', line)
            if npu_match:
                if current_npu:
                    npus.append(current_npu)
                current_npu = {
                    "id": int(npu_match.group(1)),
                    "name": npu_match.group(2),
                    "health": npu_match.group(3),
                    "power_w": float(npu_match.group(4)),
                    "temp_c": int(float(npu_match.group(5))),
                }
            # AICore/Memory line: "| 0                         | 0000:C1:00.0  | 0           0    / 0          3401 / 65536         |"
            util_match = re.match(r'\|\s+\d+\s+\|\s+([0-9A-Fa-f:.]+)\s+\|\s+(\d+)\s+(\d+)\s*/\s*(\d+)\s+([\d]+)\s*/\s*(\d+)', line)
            if util_match and current_npu:
                current_npu["aicore_pct"] = int(util_match.group(2))
                current_npu["mem_mb"] = int(util_match.group(5))
                current_npu["mem_total_mb"] = int(util_match.group(6))
                current_npu["hbm_pct"] = round(int(util_match.group(5)) / int(util_match.group(6)) * 100, 1) if int(util_match.group(6)) > 0 else 0

        if current_npu:
            npus.append(current_npu)

        self.data = npus
        self.last_check = datetime.now()
        return npus


# ============================================================
# Training Monitor (main class)
# ============================================================

class TrainingMonitor:
    """Monitors training across all nodes: logs + NPU + error detection."""

    def __init__(self, machines, log_files, params=None):
        self.machines = machines
        self.log_files = log_files  # dict: node_rank -> log_file_path
        self.params = params or {}
        self.metrics = {i: TrainingMetrics() for i in range(len(machines))}
        self.npu_monitors = {i: NPUMonitor(m) for i, m in enumerate(machines)}
        self.running = True
        self.auto_kill_triggered = False
        self.log_positions = {i: 0 for i in range(len(machines))}  # byte offset for tailing
        self.error_check_interval = 5  # seconds
        self.npu_check_interval = 30  # seconds
        self.log_check_interval = 2   # seconds
        self.last_npu_check = 0
        self.last_error_check = 0
        self.max_errors_before_kill = 3
        self.silence_timeout = 300    # 5 min of no log output = potential hang

    def tail_logs(self):
        """Tail all log files and process new lines."""
        for node_rank in range(len(self.machines)):
            log_file = self.log_files.get(node_rank)
            if not log_file or not os.path.exists(log_file):
                continue

            try:
                with open(log_file, "r") as f:
                    f.seek(self.log_positions[node_rank])
                    new_lines = f.readlines()
                    self.log_positions[node_rank] = f.tell()
            except Exception:
                continue

            for line in new_lines:
                line = line.rstrip("\n")
                if not line.strip():
                    continue

                # Color-code by node
                color = NODE_COLORS[node_rank % len(NODE_COLORS)]
                node_tag = f"{color} N{node_rank} {C['reset']}"

                # Parse metrics
                result = self.metrics[node_rank].parse_line(line)

                if result and result[0] == "ERROR":
                    print(f"{node_tag} {C['red']}{C['bold']}[ERROR] {result[1]}{C['reset']}")
                elif result and result[0] == "METRIC":
                    # Only print metric lines (not every log line)
                    print(f"{node_tag} {C['green']}{result[1]}{C['reset']}")
                elif result and result[0] == "SAVE":
                    print(f"{node_tag} {C['yellow']}{C['bold']}{result[1]}{C['reset']}")
                elif result and result[0] == "WARNING":
                    pass  # Suppress warnings to reduce noise
                else:
                    # Print other log lines dimmed
                    if self._is_interesting_line(line):
                        print(f"{node_tag} {C['dim']}{line[:200]}{C['reset']}")

    def _is_interesting_line(self, line):
        """Filter out boring log lines."""
        boring = [">>>", "===", "warning", "UserWarning", "deprecat"]
        line_lower = line.lower()
        return not any(b in line_lower for b in boring)

    def check_errors(self):
        """Check for errors across all nodes. Trigger auto-kill if needed."""
        total_errors = 0
        for node_rank, metrics in self.metrics.items():
            total_errors += len(metrics.errors)

        if total_errors >= self.max_errors_before_kill and not self.auto_kill_triggered:
            self.auto_kill_triggered = True
            print(f"\n{C['bg_red']}  AUTO-KILL TRIGGERED: {total_errors} errors detected across nodes  {C['reset']}")
            print(f"{C['red']}Error summary:{C['reset']}")
            for node_rank, metrics in self.metrics.items():
                for ts, name, line in metrics.errors[-5:]:
                    print(f"  {C['red']}[N{node_rank}] {ts.strftime('%H:%M:%S')} {name}: {line[:150]}{C['reset']}")

            print(f"\n{C['yellow']}Killing all training processes...{C['reset']}")
            try:
                from kill_all import kill_on_machine
                for i, machine in enumerate(self.machines):
                    print(f"  [{i}] {machine['ip']}...", end=" ", flush=True)
                    kill_on_machine(machine)
                    print(f"{C['green']}done{C['reset']}")
            except Exception as e:
                print(f"  {C['red']}Kill failed: {e}{C['reset']}")
                print(f"  Manual kill: python3 {os.path.join(SCRIPT_DIR, 'kill_all.py')}")

            self.running = False
            return True
        return False

    def check_silence(self):
        """Check if any node has been silent too long (potential hang)."""
        now = datetime.now()
        for node_rank, metrics in self.metrics.items():
            if metrics.last_update_time:
                elapsed = (now - metrics.last_update_time).total_seconds()
                if elapsed > self.silence_timeout:
                    print(f"\n{C['yellow']}WARNING: Node {node_rank} ({self.machines[node_rank]['ip']}) "
                          f"has been silent for {int(elapsed)}s.{C['reset']}")
                    print(f"  Last log: {metrics.last_log_line[:200] if metrics.last_log_line else 'N/A'}")
                    print(f"  This may indicate a hang. Consider running kill_all.py if needed.")

    def display_npu_status(self):
        """Query and display NPU utilization across all nodes."""
        print(f"\n{C['bold']}{'='*120}{C['reset']}")
        print(f"{C['bold']}  NPU Status — {datetime.now().strftime('%H:%M:%S')}{C['reset']}")
        print(f"{C['bold']}{'='*120}{C['reset']}")

        for node_rank, machine in enumerate(self.machines):
            try:
                npus = self.npu_monitors[node_rank].query()
            except Exception as e:
                print(f"  {C['red']}[N{node_rank}] {machine['ip']}: query failed ({e}){C['reset']}")
                continue

            if not npus:
                print(f"  {C['yellow']}[N{node_rank}] {machine['ip']}: no NPU data{C['reset']}")
                continue

            # Build compact display
            aicore_vals = [n.get("aicore_pct", 0) for n in npus]
            hbm_vals = [n.get("hbm_pct", 0) for n in npus]
            temp_vals = [n.get("temp_c", 0) for n in npus]
            power_vals = [n.get("power_w", 0) for n in npus]

            avg_aicore = sum(aicore_vals) / len(aicore_vals) if aicore_vals else 0
            avg_hbm = sum(hbm_vals) / len(hbm_vals) if hbm_vals else 0
            avg_temp = sum(temp_vals) / len(temp_vals) if temp_vals else 0
            avg_power = sum(power_vals) / len(power_vals) if power_vals else 0

            # Color based on utilization
            if avg_aicore > 80:
                aicore_color = C["green"]
            elif avg_aicore > 30:
                aicore_color = C["yellow"]
            elif avg_aicore > 0:
                aicore_color = C["red"]
            else:
                aicore_color = C["dim"]

            # Per-NPU bar
            bar_parts = []
            for n in npus:
                pct = n.get("aicore_pct", 0)
                if pct > 80:
                    bar_parts.append(f"{C['green']}█{C['reset']}")
                elif pct > 30:
                    bar_parts.append(f"{C['yellow']}█{C['reset']}")
                elif pct > 0:
                    bar_parts.append(f"{C['red']}▌{C['reset']}")
                else:
                    bar_parts.append(f"{C['dim']}·{C['reset']}")

            bar = "".join(bar_parts)

            print(f"  [N{node_rank}] {machine['ip']:<16} "
                  f"AICore: {aicore_color}{avg_aicore:5.1f}%{C['reset']} "
                  f"HBM: {avg_hbm:5.1f}%  "
                  f"Temp: {avg_temp:4.0f}°C  "
                  f"Power: {avg_power:5.1f}W  "
                  f"[{bar}]")

    def display_summary(self):
        """Display training metrics summary."""
        print(f"\n{C['bold']}  Training Summary{C['reset']}")
        print(f"  {'Node':<6} {'IP':<16} {'Iter':<20} {'Loss':<12} {'LR':<14} {'GN':<10} {'TFLOPS':<10} {'Errors':<8}")
        print(f"  {'-'*100}")

        for node_rank, metrics in self.metrics.items():
            ip = self.machines[node_rank]["ip"]
            if metrics.current_iter > 0:
                iter_str = f"{metrics.current_iter}/{metrics.total_iters}"
                loss_str = f"{metrics.loss:.4f}" if metrics.loss else "N/A"
                lr_str = f"{metrics.lr:.2e}" if metrics.lr else "N/A"
                gn_str = f"{metrics.grad_norm:.2f}" if metrics.grad_norm else "N/A"
                tflops_str = f"{metrics.tflops:.1f}" if metrics.tflops else "N/A"
            else:
                iter_str = "waiting..."
                loss_str = "-"
                lr_str = "-"
                gn_str = "-"
                tflops_str = "-"

            err_count = len(metrics.errors)
            err_str = f"{C['red']}{err_count}{C['reset']}" if err_count > 0 else "0"

            print(f"  N{node_rank:<5} {ip:<16} {iter_str:<20} {loss_str:<12} {lr_str:<14} {gn_str:<10} {tflops_str:<10} {err_str:<8}")

    def run(self):
        """Main monitoring loop."""
        print(f"\n{C['bold']}{C['bg_blu']}  Training Monitor — Real-time  {C['reset']}")
        ip_list = ', '.join(m['ip'] for m in self.machines)
        print(f"  Nodes: {len(self.machines)} ({ip_list})")
        print(f"  Log interval check: {self.log_check_interval}s | NPU check: {self.npu_check_interval}s")
        print(f"  Auto-kill after {self.max_errors_before_kill} errors | Silence alert: {self.silence_timeout}s")
        print(f"  Press Ctrl+C to stop monitoring (training continues).\n")

        last_display = 0
        display_interval = 60  # Full summary every 60s

        while self.running:
            try:
                now = time.time()

                # Tail logs
                self.tail_logs()

                # Check for errors
                if now - self.last_error_check > self.error_check_interval:
                    self.last_error_check = now
                    if self.check_errors():
                        break

                # Check for silence (potential hang)
                self.check_silence()

                # NPU monitoring
                if now - self.last_npu_check > self.npu_check_interval:
                    self.last_npu_check = now
                    self.display_npu_status()
                    self.display_summary()
                    last_display = now

                # Periodic summary
                if now - last_display > display_interval:
                    last_display = now
                    self.display_summary()

                time.sleep(self.log_check_interval)

            except KeyboardInterrupt:
                print(f"\n{C['yellow']}Monitoring stopped. Training continues in background.{C['reset']}")
                break
            except Exception as e:
                print(f"\n{C['red']}Monitor error: {e}{C['reset']}")
                time.sleep(5)

        if self.auto_kill_triggered:
            print(f"\n{C['red']}{C['bold']}Training was auto-killed due to errors.{C['reset']}")
            print(f"Check logs for details:")
            for nr, lf in self.log_files.items():
                print(f"  Node {nr}: {lf}")


# ============================================================
# Standalone monitoring
# ============================================================

def find_machines_from_logs(log_files):
    """Try to determine which machines are involved from log file names."""
    # Log format: experiment_tag_nodeN_timestamp.log
    # We can't determine machines from this alone, so we need machine IDs
    machines = []
    for i, lf in enumerate(log_files):
        # Try to match by reading the log for "Node N / IP" pattern
        try:
            with open(lf, "r") as f:
                content = f.read(5000)  # Read first 5KB
            ip_match = re.search(r'Node\s+\d+\s*/\s+(\d+\.\d+\.\d+\.\d+)', content)
            if ip_match:
                ip = ip_match.group(1)
                m = config.get_machine_by_ip(ip)
                if m:
                    machines.append(m)
                    continue
        except Exception:
            pass
        # Fallback: create a dummy machine entry
        machines.append({"ip": f"unknown-{i}", "name": f"node-{i}", "password": None, "id": i})
    return machines


def main():
    parser = argparse.ArgumentParser(description="Training Monitor")
    parser.add_argument("logs", nargs="*", help="Log file paths (node 0, 1, ...)")
    parser.add_argument("--npu-only", nargs="*", help="Machine IDs for NPU monitoring only")
    parser.add_argument("--list", action="store_true", help="List running training processes")
    parser.add_argument("--interval", type=int, default=2, help="Log check interval (seconds)")
    parser.add_argument("--npu-interval", type=int, default=30, help="NPU check interval (seconds)")
    args = parser.parse_args()

    if args.list:
        # Find all running torchrun processes across machines
        print(f"\n{C['bold']}Running training processes:{C['reset']}\n")
        for m in MACHINES:
            result = ssh_run(m, f"docker exec {DOCKER_CONTAINER} ps aux 2>/dev/null | grep '[t]orchrun'", timeout=10)
            if result and not result.startswith("[ERROR"):
                print(f"  {C['green']}.{m['id']} {m['ip']}{C['reset']}:")
                for line in result.split("\n"):
                    print(f"    {line[:150]}")
            else:
                print(f"  {C['dim']}.{m['id']} {m['ip']}: no training process{C['reset']}")
        return

    if args.npu_only is not None:
        # NPU-only monitoring
        machine_ids = args.npu_only if args.npu_only else [m["id"] for m in MACHINES]
        machines = []
        for mid_str in machine_ids:
            m = config.get_machine_by_id(int(mid_str))
            if m:
                machines.append(m)
        if not machines:
            print(f"{C['red']}No valid machines.{C['reset']}")
            return

        monitor = TrainingMonitor(machines, {}, {})
        monitor.log_check_interval = 999999  # Disable log tailing
        monitor.npu_check_interval = args.npu_interval or 10
        monitor.error_check_interval = 999999
        monitor.silence_timeout = 999999
        monitor.run()
        return

    if not args.logs:
        # Try to find recent log files
        from config import LOGS_DIR
        if os.path.isdir(LOGS_DIR):
            logs = sorted(
                [os.path.join(LOGS_DIR, f) for f in os.listdir(LOGS_DIR)
                 if f.endswith(".log")],
                key=os.path.getmtime,
                reverse=True
            )
            if logs:
                print(f"{C['cyan']}Found recent log files:{C['reset']}")
                for i, lf in enumerate(logs[:10]):
                    size = os.path.getsize(lf) / 1024
                    mtime = datetime.fromtimestamp(os.path.getmtime(lf))
                    print(f"  [{i}] {lf} ({size:.0f}KB, {mtime.strftime('%Y-%m-%d %H:%M')})")

                sel = input(f"\nSelect log file index [0]: ").strip()
                sel = int(sel) if sel else 0
                if 0 <= sel < len(logs):
                    args.logs = [logs[sel]]
                else:
                    print(f"{C['red']}Invalid selection.{C['reset']}")
                    return
            else:
                print(f"{C['red']}No log files found in {LOGS_DIR}{C['reset']}")
                return
        else:
            print(f"Usage: python3 monitor.py <log_file> [log_file2 ...]")
            return

    # Validate log files exist
    log_files = {}
    for i, lf in enumerate(args.logs):
        if not os.path.exists(lf):
            print(f"{C['red']}Log file not found: {lf}{C['reset']}")
            return
        log_files[i] = lf

    # Find machines
    machines = find_machines_from_logs(args.logs)

    # Adjust check intervals
    monitor = TrainingMonitor(machines, log_files, {})
    monitor.log_check_interval = args.interval
    monitor.npu_check_interval = args.npu_interval

    monitor.run()


if __name__ == "__main__":
    main()
