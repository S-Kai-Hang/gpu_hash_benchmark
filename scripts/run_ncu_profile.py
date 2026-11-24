#!/usr/bin/env python3
import argparse
import itertools
import subprocess
from pathlib import Path
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--out_dir", default="results/ncu_reports")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    metrics = [
        line.strip()
        for line in Path(args.metrics).read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    metrics_csv = ",".join(metrics)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Profile representative seed to bound replay time while preserving full sweep coverage
    seed = cfg["seeds"][0]
    grid = itertools.product(
        cfg["tables"],
        cfg["load_factors"],
        cfg["zipf_alphas"],
        cfg["workloads"],
        cfg["key_orders"],
        cfg["cache_modes"],
    )

    for table, lf, alpha, wl, order, cache in grid:
        stem = f"{table}_{wl['name']}_lf{lf:.2f}_a{alpha:.2f}_{order}_{cache}_s{seed}"
        rep_path = out_dir / stem

        cmd = [
            "ncu",
            "--nvtx",
            "--nvtx-include", "gpu_hash_skew_bench@bench_kernel/",
            "--cache-control", "none",       # Respect our explicit L2CacheFlusher
            "--clock-control", "none",       # Respect clocks locked by env_setup.sh
            "--metrics", metrics_csv,
            "--force-overwrite",
            "-o", str(rep_path),
            cfg["binary"],
            "--table", table,
            "--op", wl["op"],
            "--n_build", str(cfg["num_build_keys"]),
            "--n_ops", str(cfg["num_ops"]),
            "--lf", f"{lf:.2f}",
            "--alpha", f"{alpha:.2f}",
            "--hit_rate", f"{wl['hit_rate']:.2f}",
            "--order", order,
            "--cache", cache,
            "--seed", str(seed),
            "--profile_single",
        ]
        print(f"[NCU] Profiling {stem} ...")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()