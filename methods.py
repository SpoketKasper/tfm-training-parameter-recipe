"""Hyperparameter prescription methods: lower-envelope baseline (Approach 1)
and TabPFN-distilled power-law lines via the Prior Labs API."""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv

from data import SETTINGS

CACHE_PATH = Path("data/tabpfn_grid_cache.npz")


def lower_envelope(df: pd.DataFrame) -> pd.DataFrame:
    """Compute-optimal Pareto frontier of `df` (best run per budget, strictly improving)."""
    best = df.sort_values(["C", "loss"]).drop_duplicates("C")
    return best[best["loss"] < best["loss"].cummin().shift(fill_value=np.inf)]


class Prescription:
    """Base class for log-linear hyperparameter prescriptions h*(C) = exp(m * c_norm + b)."""
    m: np.ndarray
    b: np.ndarray
    c_mean: float
    c_std: float

    def fit(self, df: pd.DataFrame) -> Prescription:
        raise NotImplementedError

    def prescribe(self, C: float | np.ndarray) -> np.ndarray:
        out = np.exp(self._transform_c(C)[:, None] * self.m[None, :] + self.b[None, :])
        return out[0] if np.ndim(C) == 0 else out

    def _fit_transform_c(self, C: np.ndarray) -> np.ndarray:
        log_c = np.log(np.asarray(C, dtype=float))
        self.c_mean, self.c_std = float(log_c.mean()), float(log_c.std())
        c_norm = (log_c - self.c_mean) / self.c_std  # standardized log(C)
        return c_norm

    def _transform_c(self, C: float | np.ndarray) -> np.ndarray:
        return (np.log(np.atleast_1d(np.asarray(C, dtype=float))) - self.c_mean) / self.c_std


@dataclass
class EnvelopeLines(Prescription):
    """Approach 1 (Hoffmann et al., 2022): log-linear fits to the lower envelope."""

    def fit(self, df: pd.DataFrame) -> EnvelopeLines:
        self._fit_transform_c(np.sort(df["C"].unique()))
        f = lower_envelope(df)
        lines = np.array([np.polyfit(self._transform_c(f["C"]), np.log(f[h]), 1) for h in SETTINGS])
        self.m, self.b = lines[:, 0], lines[:, 1]
        return self


@dataclass
class TabPFNDistilledLines(Prescription):
    """Power-law lines distilled directly from TabPFN on-grid medians."""
    sigma: float = 0.2  # smoothing for discrete TabPFN predictions (in units of std(log h))
    n_mc: int = 128  # number of fixed MC perturbations per budget (antithetic ± pairs)
    steps: int = 100  # optimizer steps
    lr: float = 0.05  # optimizer learning rate
    seed: int = 0
    model_path: str = "v3.5_default"
    cache_path: Path = CACHE_PATH

    def fit(self, df: pd.DataFrame) -> TabPFNDistilledLines:
        _, h_std = self._init_grid(df)
        n_budgets, n_settings = len(self.budgets), len(SETTINGS)
        c_norm = torch.tensor(self._fit_transform_c(self.budgets), dtype=torch.float64)

        # Sample Gaussian perturbations for Monte-Carlo integral over loss surface
        gen = torch.Generator().manual_seed(self.seed)
        half_noise = self.sigma * h_std * torch.randn(
            (n_budgets, self.n_mc // 2, n_settings), 
            generator=gen, 
            dtype=torch.float64
        )
        noise = torch.cat([half_noise, -half_noise], dim=1)  # antithetic so no bias

        # Initialize fit from the lower-envelope lines
        init = EnvelopeLines().fit(df)
        m = torch.tensor(init.m, dtype=torch.float64, requires_grad=True)
        b = torch.tensor(init.b, dtype=torch.float64, requires_grad=True)

        # Fit with cosine-annealed Adam
        opt = torch.optim.Adam([m, b], lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.steps - 1, 1), eta_min=0.05 * self.lr)
        best_loss, best_params = np.inf, (m.detach().numpy().copy(), b.detach().numpy().copy())

        for step in range(1, self.steps + 1):
            opt.zero_grad()
            current_line = (c_norm.unsqueeze(1) * m + b).unsqueeze(1)
            sample_points = current_line + noise
            clamped = sample_points.clamp(min=self._grid_min, max=self._grid_max)
            samples = self._smoothed_surface(clamped)
            box_penalty = 0.5 * (sample_points - clamped).pow(2).sum(-1)  # make sure line stays within tried parameter values
            loss = 0.5 * (samples + box_penalty).clamp_min(0.0).pow(2).mean()  # integral
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_params = (m.detach().numpy().copy(), b.detach().numpy().copy())
            if step == 1 or step % 20 == 0 or step == self.steps:
                print(f"  step {step:3d}/{self.steps} | loss={loss.item():.6f} | cached={int(np.sum(~np.isnan(self._cache))):,}", flush=True)
            loss.backward()
            opt.step()
            sched.step()

        self.m, self.b = best_params
        self.slices = self._compute_slices()  # for plotting sensitivity bands
        return self

    def interval(self, eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Outer span [min, max] where 1D TabPFN excess loss <= eps (strictly nested for all eps)."""
        n_budgets, n_settings = len(self.budgets), len(SETTINGS)
        lo, hi = np.empty((n_budgets, n_settings)), np.empty((n_budgets, n_settings))
        for k, (g, vals) in enumerate(self.slices):
            dense = np.linspace(g[0], g[-1], 401)
            for i in range(n_budgets):
                dv = np.interp(dense, g, vals[i])
                ok = np.flatnonzero(dv - dv.min() <= eps)
                lo[i, k], hi[i, k] = dense[ok[0]], dense[ok[-1]]
        return self.budgets, np.exp(lo), np.exp(hi)

    def _init_grid(self, df: pd.DataFrame) -> tuple[np.ndarray, torch.Tensor]:
        """Grid of TabPFN predictions of the detrended loss"""
        H_np = np.log(df[list(SETTINGS)].to_numpy(np.float64))
        c_np = np.log(df["C"].to_numpy(np.float64))

        # Detrend loss against the log-linear lower envelope across the fit range
        f = lower_envelope(df)
        trend = np.exp(np.polyval(np.polyfit(np.log(f["C"]), np.log(f["loss"]), 1), c_np))
        self._X_train = np.c_[H_np, c_np]
        self._resid = df["loss"].to_numpy(np.float64) - trend

        self.budgets = np.sort(df["C"].unique())
        self._grid = [torch.tensor(np.sort(np.unique(H_np[:, k])), dtype=torch.float64) for k in range(len(SETTINGS))]
        self._grid_min = torch.stack([g[0] for g in self._grid])
        self._grid_max = torch.stack([g[-1] for g in self._grid])

        # Cache array indexed directly by [budget_idx, g_0, ..., g_{K-1}]
        self._cache = np.full((len(self.budgets), *(len(g) for g in self._grid)), np.nan, dtype=np.float64)
        if self.cache_path.exists():
            z = np.load(self.cache_path)
            self._cache.ravel()[z["idx"]] = z["val"]
            print(f"Loaded {len(z['idx']):,} cached TabPFN grid points from {self.cache_path}", flush=True)

        self._pfn = None
        return np.log(self.budgets), torch.tensor(H_np.std(0), dtype=torch.float64)

    def _query_tabpfn(self, coords: np.ndarray) -> np.ndarray:
        """Helper for predicting with TabPFN through the Prior Labs API"""
        if self._pfn is None:
            load_dotenv()
            token = os.getenv("TABPFN_TOKEN", "").strip()
            if not token or token == "your-prior-labs-api-key-here":
                raise RuntimeError("Missing TABPFN_TOKEN in .env (see .env.example).")
            import tabpfn_client
            tabpfn_client.set_access_token(token)
            print(f"Fitting TabPFNRegressor ({self.model_path}) on {len(self._X_train):,} runs via Prior Labs API ...", flush=True)
            self._pfn = tabpfn_client.TabPFNRegressor(
                model_path=self.model_path,
                fit_mode="fit_with_cache",
                ignore_pretraining_limits=True,
                random_state=self.seed,
            ).fit(self._X_train, self._resid)

        log_budgets = np.log(self.budgets)
        X_q = np.column_stack(
            [self._grid[k].numpy()[coords[:, k + 1]] for k in range(len(SETTINGS))] + [log_budgets[coords[:, 0]]]
        )
        while True:
            try:
                return np.asarray(self._pfn.predict(X_q, output_type="median"), dtype=np.float64)
            except RuntimeError as e:
                if "429" not in str(e):
                    raise
                m_wait = re.search(r"Retry in (\d+)s", str(e))
                wait = (int(m_wait.group(1)) if m_wait else 30) + 2
                print(f"  Rate-limited (429), waiting {wait}s ...", flush=True)
                time.sleep(wait)

    def _smoothed_surface(self, points: torch.Tensor) -> torch.Tensor:
        """Evaluate TabPFN's multilinear excess-loss surface on (n_budgets, n_pts, K) -> (n_budgets, n_pts)."""
        hc = points.clamp(min=self._grid_min, max=self._grid_max)
        idx_lo, alpha = self._locate_cell(hc)
        corner_vals = self._tabpfn_grid_medians(idx_lo)
        return self._interpolate(alpha, corner_vals)

    def _locate_cell(self, hc: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
        """Find each point's enclosing grid cell index `idx_lo` and fractional offset `alpha` in [0, 1]^K."""
        idx_lo, g_lo, g_hi = [], [], []
        for k, g in enumerate(self._grid):
            ix = (torch.searchsorted(g, hc[..., k].detach().contiguous(), right=True) - 1).clamp(0, len(g) - 2)
            idx_lo.append(ix.numpy())
            g_lo.append(g[ix])
            g_hi.append(g[ix + 1])
        lo, hi = torch.stack(g_lo, -1), torch.stack(g_hi, -1)
        return np.stack(idx_lo, -1), (hc - lo) / (hi - lo)

    def _tabpfn_grid_medians(self, idx_lo: np.ndarray) -> torch.Tensor:
        """Sample and cache TabPFN posterior medians at all 2^K corners surrounding each `idx_lo`."""
        n_budgets, n_pts, K = idx_lo.shape
        offsets = np.array(list(product((0, 1), repeat=K)))  # all 2^K binary corner offsets
        coords = (np.arange(n_budgets)[:, None, None], *(idx_lo[..., None, k] + offsets[:, k] for k in range(K)))
        vals = self._cache[coords]
        if np.isnan(vals).any():
            # Query API only for unseen grid corners and persist updated cache to disk
            mask = np.isnan(vals)
            miss = np.unique(np.column_stack([np.broadcast_to(c, vals.shape)[mask] for c in coords]), axis=0)
            self._cache[tuple(miss.T)] = self._query_tabpfn(miss)
            flat = self._cache.ravel()
            known = np.flatnonzero(~np.isnan(flat))
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.cache_path, idx=known, val=flat[known])
            vals = self._cache[coords]
        return torch.from_numpy(vals).reshape(n_budgets, n_pts, *(2,) * K)

    def _interpolate(self, alpha: torch.Tensor, corner_vals: torch.Tensor) -> torch.Tensor:
        """Differentiable multilinear interpolation via sequential 1D lerps along each axis."""
        vals = corner_vals  # (n_budgets, n_pts, 2, 2, ..., 2)
        for k in range(alpha.shape[-1]):
            a = alpha[..., k].reshape(*alpha.shape[:-1], *([1] * (vals.ndim - 3)))
            vals = torch.lerp(vals[:, :, 0], vals[:, :, 1], a)
        return vals

    def _compute_slices(self) -> list[tuple[np.ndarray, np.ndarray]]:
        H_star = torch.tensor(np.log(self.prescribe(self.budgets)), dtype=torch.float64)
        slices = []
        with torch.no_grad():
            for k, g in enumerate(self._grid):
                pts = H_star.unsqueeze(1).repeat(1, len(g), 1)
                pts[:, :, k] = g
                slices.append((g.numpy(), self._smoothed_surface(pts).numpy()))
        return slices
