#!/usr/bin/env python3
import argparse
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import StringIO
from pathlib import Path
import pandas as pd

FNAME_RE = re.compile(
    r"^(?P<table>bcht|iht|slab)_(?P<workload>.+)_lf(?P<lf>[0-9.]+)_a(?P<alpha>[0-9.]+)_"
    r"(?P<order>random|clustered)_(?P<cache>cold|warm)_s(?P<seed>\d+)$"
)


def _attach_ncu_python_path() -> bool:
    ncu_bin = shutil.which("ncu")
    candidates = []
    if ncu_bin:
        resolved = Path(ncu_bin).resolve()
        candidates.extend([
            resolved.parent / "extras" / "python",
            resolved.parent.parent / "extras" / "python",
        ])
    candidates.extend(sorted(Path("/opt/nvidia/nsight-compute").glob("*/extras/python"), reverse=True))
    candidates.extend(sorted(Path("/usr/local").glob("cuda*/nsight-compute*/extras/python"), reverse=True))

    for p in candidates:
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
            break
    try:
        import ncu_report  # noqa: F401
        return True
    except ImportError:
        return False


HAS_NCU_API = _attach_ncu_python_path()


def parse_with_ncu_api(rep_file: Path) -> list[dict]:
    import ncu_report

    ctx = ncu_report.load_report(str(rep_file))
    rows = []
    for r_idx in range(ctx.num_ranges()):
        rng = ctx.range_by_idx(r_idx)
        for a_idx in range(rng.num_actions()):
            act = rng.action_by_idx(a_idx)
            row = {"kernel_name": act.name()}
            for m_name in act.metric_names():
                row[m_name] = act.metric_by_name(m_name).value()
            rows.append(row)
    return rows


def parse_with_cli_csv(rep_file: Path) -> list[dict]:
    res = subprocess.run(
        ["ncu", "--import", str(rep_file), "--csv", "--page", "raw"],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = [ln for ln in res.stdout.splitlines() if ln and not ln.startswith("==")]
    df = pd.read_csv(StringIO("\n".join(lines)))
    if len(df) > 1 and pd.isna(df.iloc[0].get("ID", None)):
        df = df.iloc[1:].copy()  # Drop unit row
    if "Kernel Name" in df.columns and "kernel_name" not in df.columns:
        df = df.rename(columns={"Kernel Name": "kernel_name"})
    for col in df.columns:
        if col not in {"kernel_name", "Process Name", "Host Name", "Context", "Stream", "Device", "CC", "Section Name"}:
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().any():
                df[col] = converted
    return df.to_dict(orient="records")


def _parse_one(item: tuple[Path, dict]) -> list[dict]:
    rep, meta = item
    kernel_rows = parse_with_ncu_api(rep) if HAS_NCU_API else parse_with_cli_csv(rep)
    for r in kernel_rows:
        r.update(meta)
    return kernel_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    args = parser.parse_args()

    in_dir = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tasks = []
    for rep in sorted(in_dir.glob("*.ncu-rep")):
        m = FNAME_RE.match(rep.stem)
        if not m:
            continue
        meta = m.groupdict()
        meta["lf"] = float(meta["lf"])
        meta["alpha"] = float(meta["alpha"])
        meta["seed"] = int(meta["seed"])
        tasks.append((rep, meta))

    backend = "ncu_report API" if HAS_NCU_API else "ncu --import CLI"
    print(f"Parsing {len(tasks)} reports using {backend} across {args.workers} workers...")

    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_parse_one, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futures), 1):
            all_rows.extend(fut.result())
            if idx % 100 == 0 or idx == len(tasks):
                print(f"  [{idx}/{len(tasks)}] parsed ({len(all_rows)} kernel rows)")

    df = pd.DataFrame(all_rows)
    if out_path.suffix == ".parquet":
        df.to_parquet(out_path, index=False)
    else:
        df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} profiled kernel rows to {out_path}")


if __name__ == "__main__":
    main()