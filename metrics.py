"""Held-out evaluation metrics for hyperparameter prescriptions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import SETTINGS
from methods import Prescription


def log2_distance(df: pd.DataFrame, model: Prescription) -> np.ndarray:
    """Euclidean distance in log2 hyperparameter space from each run in `df` to `model.prescribe(C)`."""
    obs = np.log2(df[list(SETTINGS)].to_numpy(float))
    pred = np.log2(model.prescribe(df["C"].to_numpy(float)))
    return np.sqrt(((obs - pred) ** 2).sum(axis=1))


def top_k_regret(df: pd.DataFrame, model: Prescription, k: int = 5) -> tuple[dict[float, float], dict[float, int]]:
    """For each budget, take the `k` closest runs to `model.prescribe(C)` and return
    (mean excess loss over the budget's best run, sum of their 1-based loss ranks)."""
    c_arr, loss_arr = df["C"].to_numpy(float), df["loss"].to_numpy(float)
    dist = log2_distance(df, model)
    regrets, rank_sums = {}, {}
    for C in np.sort(df["C"].unique()):
        m = c_arr == C
        loss, d = loss_arr[m], dist[m]
        top_k = np.argsort(d)[:k]
        loss_ranks = 1 + np.argsort(np.argsort(loss))
        regrets[float(C)] = float(loss[top_k].mean() - loss.min())
        rank_sums[float(C)] = int(loss_ranks[top_k].sum())
    return regrets, rank_sums


def evaluate(held_df: pd.DataFrame, methods: dict[str, Prescription], k: int = 5) -> dict:
    """Evaluate each prescription in `methods` across all held-out budgets."""
    budgets = [float(C) for C in np.sort(held_df["C"].unique())]
    regrets, rank_sums = {}, {}
    for name, model in methods.items():
        regrets[name], rank_sums[name] = top_k_regret(held_df, model, k=k)
    return dict(
        k=k,
        budgets=budgets,
        regret=regrets,
        rank_sum=rank_sums,
        mean_regret={name: float(np.mean(list(r.values()))) for name, r in regrets.items()},
        total_rank_sum={name: int(sum(r.values())) for name, r in rank_sums.items()},
    )
