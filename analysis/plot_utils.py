from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd

TABLE_PALETTE = {
    "bcht": "#1f77b4",
    "iht": "#ff7f0e",
    "slab": "#2ca02c",
}
TABLE_LABELS = {
    "bcht": "Bucketed Cuckoo (BCHT)",
    "iht": "Iceberg Hashing (IHT)",
    "slab": "Slab Hashing",
}


def set_paper_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })


def load_throughput(path: str = "../results/raw_throughput/throughput_sweep.jsonl") -> pd.DataFrame:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)


def load_ncu(path: str = "../results/processed/ncu_summary.parquet") -> pd.DataFrame:
    p = Path(path)
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def save_fig(fig: plt.Figure, name: str, out_dir: str = "../results/figures") -> None:
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(dest / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(dest / f"{name}.svg", bbox_inches="tight")