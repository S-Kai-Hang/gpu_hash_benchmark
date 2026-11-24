#!/usr/bin/env python3
import argparse
import itertools
import json
import subprocess
from pathlib import Path
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default="results/raw_throughput/throughput_sweep.jsonl")
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    completed = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            completed.add((r["table"], r["workload_name"], round(r["lf"], 2),
                           round(r["alpha"], 2), r["order"], r["cache"], r["seed"]))

    grid = itertools.product(
        cfg["tables"],
        cfg["load_factors"],
        cfg["zipf_alphas"],
        cfg["workloads"],
        cfg["key_orders"],
        cfg["cache_modes"],
        cfg["seeds"],
    )

    with out_path.open("a") as fout:
        for table, lf, alpha, wl, order, cache, seed in grid:
            key = (table, wl["name"], round(lf, 2), round(alpha, 2), order, cache, seed)
            if key in completed:
                continue

            cmd = [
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
                "--warmup", str(cfg["warmup_iters"]),
                "--iters", str(cfg["measure_iters"]),
            ]

            for attempt in range(2):
                try:
                    res = subprocess.run(
                        cmd, check=True, capture_output=True, text=True, timeout=args.timeout
                    )
                    break
                except subprocess.TimeoutExpired:
                    print(f"[WARN] Timeout on {key} (attempt {attempt + 1}/2), retrying...")
            else:
                print(f"[SKIP] Persistent timeout on {key}")
                continue

            record = json.loads(res.stdout.strip().splitlines()[-1])
            record["workload_name"] = wl["name"]
            fout.write(json.dumps(record) + "\n")
            fout.flush()
            print(f"[OK] {table} {wl['name']} lf={lf} alpha={alpha} {order}/{cache} seed={seed} -> {record.get('mops', 0):.1f} MOPS")


if __name__ == "__main__":
    main()