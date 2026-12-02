"""Download and load Hog et al.'s (2026) scaling-law runs (Figshare v2).

Run directly to download and cache the compact table:
    python data.py
"""
from __future__ import annotations

import hashlib
import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://ndownloader.figshare.com/files/71926273"
MD5 = "379d844036f94b5850bc6917695d5768"
CACHE = Path("data/hog-v2-compact.csv.gz")

SETTINGS = ("lr", "width", "layers", "features", "rows", "heads", "batch")
SPLIT = 1.05e15  # fit on C <= 1e15, hold out 1e15 < C <= 1e17

COLUMNS = {
    "total_flops_rounded": "C",
    "val/val_loss": "loss",
    "config/lr": "lr",
    "config/weight_decay": "wd",
    "config/effective_batch_size": "batch",
    "config/model_config.embedding_size": "width",
    "config/model_config.num_layers": "layers",
    "config/model_config.num_attention_heads": "heads",
    "config/max_features": "features",
    "config/num_datapoints_max": "rows",
}


def download(force: bool = False) -> Path:
    """Download the CSV (MD5-verified) and save a compact gzipped cache."""
    if CACHE.exists() and not force:
        return CACHE
    print(f"Downloading CSV from {URL} ...", flush=True)
    raw = urllib.request.urlopen(URL).read()
    if hashlib.md5(raw).hexdigest() != MD5:
        raise RuntimeError("MD5 mismatch on downloaded CSV.")
    df = pd.read_csv(io.BytesIO(raw), index_col=[0, 1])
    df.index = df.index.set_names(["run", "point"])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df[list(COLUMNS)].rename(columns=COLUMNS).reset_index().to_csv(CACHE, index=False, compression="gzip")
    print(f"Saved {CACHE} ({CACHE.stat().st_size / 1e6:.2f} MB).", flush=True)
    return CACHE


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return deduplicated (all_df, fit_df [C <= 1e15], held_df [1e15 < C <= 1e17])."""
    df = pd.read_csv(download()).rename(columns=COLUMNS).dropna(subset=["loss"]).sort_values(["run", "C"])
    key = df.groupby("run")["loss"].apply(lambda s: tuple(np.round(s.values, 6)))
    df = df[df["run"].isin(key[~key.duplicated()].index)]  # dropping duplicates
    if "wd" not in SETTINGS:
        df = df[df["wd"] == 0.0]  # hold weight decay fixed at 0 when not fitted
    return df, df[df["C"] <= SPLIT], df[(df["C"] > SPLIT) & (df["C"] < 1.05e17)]


if __name__ == "__main__":
    for name, d in zip(("all", "fit", "held"), load_data()):
        print(f"{name:4s}: {len(d):6d} rows, {d['C'].nunique():2d} budgets [{d['C'].min():.2e} .. {d['C'].max():.2e}]")
