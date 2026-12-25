#!/usr/bin/env python3
"""PTX symbol-parity gate for a veloGB10 release tree (CPU-only, no GPU needed).

Added 2026-12-13 after v0.8.5 shipped a boot-crashing binary: its sync step copied only
`kernels/*.cu` and silently skipped `kernels/*/*.cuh`, so nvcc compiled stale PTX missing
29 gpu_batch + 4 gpu_dsv41 + 6+ gpu_minicpm5 kernels. Every unit test passed and the build
was green; the binary then died at boot on `prompt_logprobs_fp64_b` with
DriverError(CUDA_ERROR_NOT_FOUND, "named symbol not found").

Usage:  python3 scripts/check_ptx_symbol_parity.py
Exit 0 = parity OK. Non-zero = missing symbols or missing spot-check symbols.
"""
import glob
import os
import re
import sys

MODULES = ["gpu_batch", "gpu_dsv41", "gpu_minicpm5"]

# Symbols whose absence has actually shipped broken releases (keep these).
SPOT_CHECKS = [
    "prompt_logprobs_fp64_b",   # v0.8.5 crash: missing from stale gpu_batch PTX
    "conv1d_prefill_k4_tile",
    "gdn_chunk_tc_v2_b",
    "tfq5_moe_gu_swiglu_wide_fp8_b",
    "hc_down_silu_mx8_b",
    "d41x_xc_collect_bf16_io_lag",
    "mc5_tfq5_down_wide_fp8",
]

GLOBAL_RE = re.compile(
    r"__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+([A-Za-z0-9_]+)"
)
ENTRY_RE = re.compile(r"\.visible\s+\.entry\s+([A-Za-z0-9_]+)")


def main() -> int:
    if not os.path.isdir("kernels") or not os.path.isdir("src/ptx"):
        print("error: run this from the public release tree root", file=sys.stderr)
        return 1

    bad = 0
    for cu in MODULES:
        ptx_path = f"src/ptx/{cu}.ptx"
        if not os.path.exists(ptx_path):
            print(f"{cu}: MISSING PTX at {ptx_path}")
            bad += 1
            continue
        with open(ptx_path, errors="ignore") as fh:
            entries = set(ENTRY_RE.findall(fh.read()))

        sources = [f"kernels/{cu}.cu"] + sorted(glob.glob(f"kernels/{cu}/*.cuh"))
        wanted = set()
        for src_path in sources:
            with open(src_path, errors="ignore") as fh:
                for name in GLOBAL_RE.findall(fh.read()):
                    if not name.startswith("__"):
                        wanted.add(name)

        missing = sorted(wanted - entries)
        print(
            f"{cu}: {len(wanted)} __global__, {len(entries)} PTX .entry, "
            f"missing={len(missing)} ({len(sources)} source files)"
        )
        if missing:
            print("  MISSING:", missing)
            bad += len(missing)

    all_ptx = glob.glob("src/ptx/*.ptx")
    for sym in SPOT_CHECKS:
        found = False
        for p in all_ptx:
            with open(p, errors="ignore") as fh:
                if sym in fh.read():
                    found = True
                    break
        if not found:
            print(f"MISSING SPOT-CHECK SYMBOL: {sym}")
            bad += 1

    cuh = glob.glob("kernels/*/*.cuh")
    print(f"kernels/*/*.cuh: {len(cuh)} file(s)")

    if bad:
        print(f"PTX_SYMBOL_PARITY_FAILED ({bad} problem(s))")
        return 1
    print("PTX_SYMBOL_PARITY_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
