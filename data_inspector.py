#!/usr/bin/env python3
"""
Data Inspector
================
Inspects training data directories before launch.

Checks:
  - Directory existence
  - .bin/.idx file pairs (Megatron binary format)
  - Total size in bytes and estimated tokens
  - Per-dataset breakdown

Token estimation:
  Megatron binary format stores tokens as int16 or int32.
  Default assumption: int16 (2 bytes per token).
  Actual token count = file_size_bytes / bytes_per_token.

Usage:
  from data_inspector import inspect_data_dirs
  result = inspect_data_dirs(params, base_data_dir)
"""

import os, subprocess

C = {
    "reset": "\033[0m", "bold": "\033[1m",
    "red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m",
    "cyan": "\033[36m", "dim": "\033[2m",
}

# Megatron binary format: token dtype varies (int16, int32, etc.)
# Read actual dtype from the .idx file header instead of guessing.
# idx header: b"MMIDIDX\0\0" (9 bytes) + version(uint64, 8 bytes) + dtype_code(uint8, 1 byte)
_DTYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 8, 7: 4, 8: 2}
_IDX_HEADER_SIZE = 9 + 8 + 1  # header + version + dtype_code

def _read_bytes_per_token(idx_path):
    """Read the dtype from an .idx file header and return bytes per token.
    Returns 2 (int16 default) if the file can't be read."""
    try:
        import struct
        with open(idx_path, 'rb') as fp:
            header = fp.read(9)
            if header != b'MMIDIDX\x00\x00':
                return 2  # fallback
            fp.read(8)  # skip version (uint64)
            dtype_code = struct.unpack('<B', fp.read(1))[0]
            return _DTYPE_SIZES.get(dtype_code, 2)
    except Exception:
        return 2


def inspect_single_dir(base_dir, sub_dir):
    """Inspect a single data directory for .bin/.idx pairs.
    Returns dict with: exists, file_count, total_bytes, est_tokens_b, files list."""
    full_path = os.path.join(base_dir, sub_dir)
    result = {
        "dir": sub_dir,
        "full_path": full_path,
        "exists": os.path.isdir(full_path),
        "file_count": 0,
        "total_bytes": 0,
        "est_tokens_b": 0.0,
        "files": [],
    }

    if not result["exists"]:
        return result

    # Find all .bin files and check for matching .idx
    try:
        find_cmd = f'find "{full_path}" -name "*.bin" -type f 2>/dev/null | sort'
        r = subprocess.run(find_cmd, shell=True, capture_output=True, text=True, timeout=30)
        bin_files = [f.strip() for f in r.stdout.split("\n") if f.strip()]
    except Exception:
        bin_files = []

    total_bytes = 0
    valid_pairs = 0

    for bin_file in bin_files:
        idx_file = bin_file.replace(".bin", ".idx")
        has_idx = os.path.exists(idx_file)

        try:
            fsize = os.path.getsize(bin_file)
        except Exception:
            fsize = 0

        total_bytes += fsize
        if has_idx:
            valid_pairs += 1

        result["files"].append({
            "name": os.path.basename(bin_file),
            "size_mb": fsize / 1e6,
            "has_idx": has_idx,
        })

    result["file_count"] = valid_pairs
    result["total_bytes"] = total_bytes
    # Determine bytes per token from idx file (int16=2, int32=4, etc.)
    bytes_per_token = 2  # default: int16
    for bin_file in bin_files:
        idx_file = bin_file.replace(".bin", ".idx")
        if os.path.exists(idx_file):
            bytes_per_token = _read_bytes_per_token(idx_file)
            break
    result["est_tokens_b"] = total_bytes / bytes_per_token / 1e9

    return result


def inspect_data_dirs(params, base_data_dir=None):
    """Inspect all data directories specified in params.
    Returns dict with per-dir info and totals."""
    base_dir = base_data_dir or params.get("base_data_dir", "/mnt/models/DATA_BIN")
    data_dirs = params.get("data_dirs", [])
    dir_weights = params.get("dir_weights", ["1.0"] * len(data_dirs))

    results = {
        "base_dir": base_dir,
        "datasets": [],
        "total_bytes": 0,
        "total_tokens_b": 0.0,
        "total_size_gb": 0.0,
        "all_exist": True,
        "any_files": False,
    }

    for i, (d, w) in enumerate(zip(data_dirs, dir_weights)):
        info = inspect_single_dir(base_dir, d)
        info["weight"] = w
        info["weighted_tokens_b"] = info["est_tokens_b"] * float(w)

        results["datasets"].append(info)
        results["total_bytes"] += info["total_bytes"]
        results["total_tokens_b"] += info["est_tokens_b"]
        results["total_size_gb"] += info["total_bytes"] / 1e9

        if not info["exists"]:
            results["all_exist"] = False
        if info["file_count"] > 0:
            results["any_files"] = True

    return results


def display_inspection(inspection):
    """Print data inspection results in a formatted table."""
    print(f"\n  {C['cyan']}[Data Inspection]{C['reset']}")
    print(f"  Base dir: {inspection['base_dir']}")
    print()

    if not inspection["datasets"]:
        print(f"  {C['red']}No data directories configured.{C['reset']}")
        return

    print(f"  {'Directory':<45} {'Status':<10} {'Files':<8} {'Size':<12} {'Tokens':<12} {'Weight'}")
    print(f"  {'-'*100}")

    for ds in inspection["datasets"]:
        if ds["exists"]:
            if ds["file_count"] > 0:
                status = f"{C['green']}OK{C['reset']}"
            else:
                status = f"{C['yellow']}empty{C['reset']}"
            size_str = f"{ds['total_bytes']/1e9:.2f}GB"
            tokens_str = f"{ds['est_tokens_b']:.2f}B"
        else:
            status = f"{C['red']}MISSING{C['reset']}"
            size_str = "-"
            tokens_str = "-"

        print(f"  {ds['dir']:<45} {status:<23} {ds['file_count']:<8} {size_str:<12} {tokens_str:<12} {ds['weight']}")

    print(f"  {'-'*100}")
    print(f"  {'TOTAL':<45} {'':23} {'':8} {inspection['total_size_gb']:.2f}GB    {inspection['total_tokens_b']:.2f}B")

    if not inspection["all_exist"]:
        print(f"\n  {C['red']}Some data directories are missing!{C['reset']}")

    if not inspection["any_files"]:
        print(f"\n  {C['red']}No .bin/.idx file pairs found in any directory!{C['reset']}")

    # Per-file detail for small datasets
    for ds in inspection["datasets"]:
        if ds["exists"] and ds["file_count"] > 0 and ds["file_count"] <= 20:
            print(f"\n  {C['dim']}Files in {ds['dir']}:{C['reset']}")
            for f in ds["files"][:20]:
                idx_mark = "OK" if f["has_idx"] else "MISSING_IDX"
                print(f"    {C['dim']}{f['name']:<50} {f['size_mb']:>8.1f}MB  {idx_mark}{C['reset']}")
            if len(ds["files"]) > 20:
                print(f"    {C['dim']}... and {len(ds['files'])-20} more{C['reset']}")


def check_data_sufficiency(inspection, target_tokens_b):
    """Check if data is sufficient for the target token count.
    Returns (is_sufficient, epochs, message)."""
    total = inspection["total_tokens_b"]
    if total <= 0:
        return False, 0, "No data available — cannot estimate tokens."

    if target_tokens_b <= 0:
        return True, 0, "No target specified."

    epochs = target_tokens_b / total
    if epochs <= 1.0:
        return True, epochs, f"Data sufficient: {target_tokens_b}B target / {total:.2f}B data = {epochs:.2f}x (no repetition)."
    elif epochs <= 5.0:
        return True, epochs, f"Data will repeat {epochs:.1f}x to reach {target_tokens_b}B target."
    else:
        return False, epochs, f"WARNING: Data will repeat {epochs:.1f}x — risk of overfitting. Consider adding more data."
