from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (conf >= bins[i]) & (conf <= bins[i + 1])
        else:
            mask = (conf >= bins[i]) & (conf < bins[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def compute_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    n_classes = probs.shape[1]
    y_oh = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))


def split_conformal_lac(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    alpha: float = 0.10,
) -> tuple[float, float, float]:
    """Finite-sample split conformal (LAC score = 1 - p_true), matching MAPIE."""
    n_cal = len(y_cal)
    scores_cal = 1.0 - p_cal[np.arange(n_cal), y_cal]
    q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q_hat = float(np.quantile(scores_cal, q_level, method="higher"))

    # Prediction set: {k : 1 - p_test[k] <= q_hat}
    pred_sets = (1.0 - p_test) <= q_hat
    covered = pred_sets[np.arange(len(y_test)), y_test]
    return float(covered.mean()), float(pred_sets.sum(axis=1).mean()), q_hat


def get_prob_cols(df: pd.DataFrame) -> list[str]:
    return sorted(
        [c for c in df.columns if c.startswith("p_") and c[2:].isdigit()],
        key=lambda c: int(c[2:]),
    )


def main() -> None:
    pred_dir = Path("results/preds")
    test_files = sorted(pred_dir.glob("*__test__*.parquet"))
    print(f"Found {len(test_files)} test parquet files.")

    rows = []
    skipped = []

    for test_path in test_files:
        cal_path = pred_dir / test_path.name.replace("__test__", "__cal__")
        if not cal_path.exists():
            skipped.append((test_path.name, "missing cal file"))
            continue

        df_te = pd.read_parquet(test_path)
        df_ca = pd.read_parquet(cal_path)

        p_cols = get_prob_cols(df_te)
        p_te = df_te[p_cols].to_numpy(dtype=np.float64)
        p_ca = df_ca[p_cols].to_numpy(dtype=np.float64)
        y_te = df_te["y_true"].to_numpy(dtype=int)
        y_ca = df_ca["y_true"].to_numpy(dtype=int)

        if not np.isfinite(p_te).all() or not np.isfinite(p_ca).all():
            skipped.append((test_path.name, "non-finite probs (NaN/inf)"))
            p_te = np.nan_to_num(p_te, nan=1.0 / len(p_cols), posinf=1.0, neginf=0.0)
            p_ca = np.nan_to_num(p_ca, nan=1.0 / len(p_cols), posinf=1.0, neginf=0.0)

        # Clip & renormalize safely for calibration / AUROC
        p_te = np.clip(p_te, 1e-12, 1.0)
        p_te = p_te / p_te.sum(axis=1, keepdims=True)
        p_ca = np.clip(p_ca, 1e-12, 1.0)
        p_ca = p_ca / p_ca.sum(axis=1, keepdims=True)

        y_pred = p_te.argmax(axis=1)
        acc = float(accuracy_score(y_te, y_pred))
        f1_macro = float(f1_score(y_te, y_pred, average="macro", zero_division=0))

        try:
            if len(p_cols) == 2:
                auroc = float(roc_auc_score(y_te, p_te[:, 1]))
            else:
                auroc = float(roc_auc_score(y_te, p_te, multi_class="ovr", average="macro"))
        except ValueError:
            auroc = np.nan

        ece = compute_ece(y_te, p_te, n_bins=15)
        brier = compute_brier(y_te, p_te)
        cov, set_size, q_hat = split_conformal_lac(y_ca, p_ca, y_te, p_te, alpha=0.10)

        meta = df_te.iloc[0]
        rows.append({
            "dataset_id": str(meta["dataset_id"]),
            "model": str(meta["model"]),
            "mechanism": str(meta["mechanism"]),
            "m_rate": float(meta["m_rate"]),
            "sigma": float(meta["sigma"]),
            "imputer": str(meta["imputer"]),
            "seed": int(meta["seed"]),
            "n_classes": len(p_cols),
            "n_test": len(y_te),
            "accuracy": acc,
            "f1_macro": f1_macro,
            "auroc": auroc,
            "ece": ece,
            "brier": brier,
            "conformal_cov_90": cov,
            "conformal_set_size_90": set_size,
            "conformal_q_hat": q_hat,
        })

    out_dir = Path("results")
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "metrics_all.csv", index=False)

    summary = (
        res.groupby(["model", "mechanism", "m_rate", "sigma"], as_index=False)[
            ["accuracy", "f1_macro", "auroc", "ece", "brier", "conformal_cov_90", "conformal_set_size_90"]
        ]
        .agg(["mean", "std"])
    )
    summary.columns = ["_".join(col).rstrip("_") for col in summary.columns.to_flat_index()]
    summary.to_csv(out_dir / "metrics_summary.csv", index=False)

    overall = (
        res.groupby("model")[
            ["accuracy", "f1_macro", "auroc", "ece", "brier", "conformal_cov_90", "conformal_set_size_90"]
        ]
        .mean()
        .round(4)
        .sort_values("auroc", ascending=False)
    )

    print("\n=== OVERALL MEAN ACROSS ALL 21 DATASETS x 5 SEEDS x 11 CONDITIONS ===")
    print(overall.to_string())
    print(f"\nSaved: results/metrics_all.csv ({len(res)} rows)")
    print(f"Saved: results/metrics_summary.csv ({len(summary)} rows)")
    if skipped:
        print(f"\nWarnings ({len(skipped)} files):")
        for name, reason in skipped[:10]:
            print(f"  - {name}: {reason}")


if __name__ == "__main__":
    main()
