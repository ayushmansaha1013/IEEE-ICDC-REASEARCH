from __future__ import annotations

from typing import Literal, Tuple

import numpy as np
import pandas as pd

Mechanism = Literal["none", "mcar", "mar", "mnar"]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _calibrated_probs(score: np.ndarray, target_rate: float) -> np.ndarray:
    """Binary-search intercept so mean(sigmoid(score + b)) ~= target_rate."""
    lo, hi = -20.0, 20.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _sigmoid(score + mid).mean() < target_rate:
            lo = mid
        else:
            hi = mid
    return _sigmoid(score + 0.5 * (lo + hi))


def inject_stress(
    X: pd.DataFrame,
    mechanism: Mechanism = "none",
    m_rate: float = 0.0,
    noise_sigma: float = 0.0,
    seed: int = 42,
    drift_bias: float = 0.0,
    ref_std: pd.Series | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply deterministic Gaussian noise/drift + MCAR/MAR/MNAR missingness.
    Pass `ref_std` fitted on TRAIN to avoid test leakage.
    Returns (X_corrupted, missing_mask).
    """
    rng = np.random.default_rng(seed)
    Xc = X.copy()
    num_cols = Xc.select_dtypes(include=[np.number]).columns.tolist()

    # 1. Additive Gaussian noise + optional mean drift on numeric features
    if num_cols and (noise_sigma > 0.0 or drift_bias != 0.0):
        stds = ref_std[num_cols] if ref_std is not None else Xc[num_cols].std(ddof=0)
        stds = stds.replace(0.0, 1.0).fillna(1.0)
        for col in num_cols:
            s = float(stds[col])
            vals = Xc[col].to_numpy(dtype=float)
            vals = vals + rng.normal(0.0, noise_sigma * s, size=len(vals)) + drift_bias * s
            Xc[col] = vals

    # 2. Missingness mask injection across numeric features
    mask = pd.DataFrame(False, index=Xc.index, columns=Xc.columns)
    if mechanism == "none" or m_rate <= 0.0 or not num_cols:
        return Xc, mask

    if mechanism == "mcar":
        for col in num_cols:
            m = rng.random(len(Xc)) < m_rate
            mask[col] = m
            Xc.loc[m, col] = np.nan

    elif mechanism == "mar":
        aux = Xc[num_cols].fillna(Xc[num_cols].median())
        z_aux = (aux - aux.mean()) / aux.std(ddof=0).replace(0.0, 1.0)
        driver = z_aux.iloc[:, 0].to_numpy()
        for j, col in enumerate(num_cols):
            # Use a different observed column as MAR driver when possible
            d_col = z_aux.iloc[:, (j + 1) % len(num_cols)].to_numpy() if len(num_cols) > 1 else driver
            probs = _calibrated_probs(1.5 * d_col, m_rate)
            m = rng.random(len(Xc)) < probs
            mask[col] = m
            Xc.loc[m, col] = np.nan

    elif mechanism == "mnar":
        for col in num_cols:
            v = Xc[col].to_numpy(dtype=float)
            med = np.nanmedian(v)
            v_fill = np.where(np.isnan(v), med, v)
            std = np.std(v_fill) if np.std(v_fill) > 0 else 1.0
            z = (v_fill - np.mean(v_fill)) / std
            probs = _calibrated_probs(1.5 * z, m_rate)  # self-masking extremes
            m = rng.random(len(Xc)) < probs
            mask[col] = m
            Xc.loc[m, col] = np.nan
    else:
        raise ValueError(f"Unknown mechanism: {mechanism}")

    return Xc, mask


if __name__ == "__main__":
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(1000, 4)), columns=list("ABCD"))
    for mech in ("mcar", "mar", "mnar"):
        xc, mask = inject_stress(df, mechanism=mech, m_rate=0.25, noise_sigma=0.5, seed=42)
        print(f"{mech.upper():4s} | realized missing={mask.values.mean():.3f} | NaNs={xc.isna().sum().sum()}")