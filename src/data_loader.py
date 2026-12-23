from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import openml
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from ucimlrepo import fetch_ucirepo

AI4I_LEAK_COLS = {"UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"}


def _sanitize_columns(columns: pd.Index) -> list[str]:
    used: set[str] = set()
    out: list[str] = []
    for raw in columns:
        base = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw)).strip("_") or "col"
        name = base
        i = 1
        while name in used:
            i += 1
            name = f"{base}_{i}"
        used.add(name)
        out.append(name)
    return out


def list_cc18_filtered(
    max_rows: int = 10_000,
    max_features: int = 500,
    max_classes: int = 10,
    limit: int = 20,
) -> List[int]:
    """Return filtered OpenML-CC18 (suite 99) dataset IDs in a single API call."""
    suite = openml.study.get_suite(99)
    suite_data = list(suite.data or [])
    meta = openml.datasets.list_datasets(data_id=suite_data, output_format="dataframe")
    assert isinstance(meta, pd.DataFrame)
    mask = (
        meta["NumberOfInstances"].le(max_rows)
        & (meta["NumberOfFeatures"] - 1).le(max_features)
        & meta["NumberOfClasses"].between(2, max_classes)
    )
    valid = set(meta.loc[mask, "did"].astype(int).tolist())
    return [did for did in suite_data if did in valid][:limit]


def load_openml_dataset(dataset_id: int) -> Tuple[pd.DataFrame, np.ndarray, str]:
    ds = openml.datasets.get_dataset(dataset_id, download_data=True)
    X, y, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
    assert isinstance(X, pd.DataFrame) and y is not None
    y_enc = np.asarray(LabelEncoder().fit_transform(y.astype(str)), dtype=int)
    X = X.dropna(axis=1, how="all")
    X.columns = pd.Index(_sanitize_columns(X.columns))
    return X.reset_index(drop=True), y_enc, str(ds.name)


def load_ai4i2020() -> Tuple[pd.DataFrame, np.ndarray, str]:
    """Load UCI AI4I 2020 (ID 601) with leakage columns removed."""
    repo = fetch_ucirepo(id=601)
    X = repo.data.features.copy()
    drop_cols = [c for c in X.columns if c in AI4I_LEAK_COLS]
    X = X.drop(columns=drop_cols, errors="ignore")
    y_df = repo.data.targets
    y = y_df["Machine failure"].to_numpy(dtype=int) if "Machine failure" in y_df.columns else y_df.iloc[:, 0].to_numpy(dtype=int)
    X.columns = pd.Index(_sanitize_columns(X.columns))
    return X.reset_index(drop=True), y, "ai4i2020"


def make_4way_splits(
    y: np.ndarray,
    seed: int,
    test_size: float = 0.20,
    cal_size: float = 0.10,
    val_size: float = 0.10,
) -> Dict[str, List[int]]:
    """Leak-free stratified 60/10/10/20 split (train / val / cal / test)."""
    idx = np.arange(len(y))
    s1 = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    rem_idx, test_idx = next(s1.split(idx, y))

    cal_rel = cal_size / (1.0 - test_size)
    s2 = StratifiedShuffleSplit(n_splits=1, test_size=cal_rel, random_state=seed + 1)
    trval_pos, cal_pos = next(s2.split(rem_idx, y[rem_idx]))
    trval_idx, cal_idx = rem_idx[trval_pos], rem_idx[cal_pos]

    val_rel = val_size / (1.0 - test_size - cal_size)
    s3 = StratifiedShuffleSplit(n_splits=1, test_size=val_rel, random_state=seed + 2)
    train_pos, val_pos = next(s3.split(trval_idx, y[trval_idx]))
    return {
        "train": trval_idx[train_pos].tolist(),
        "val": trval_idx[val_pos].tolist(),
        "cal": cal_idx.tolist(),
        "test": test_idx.tolist(),
    }


def save_manifest(splits: Dict[str, List[int]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ids = list_cc18_filtered(limit=20)
    print(f"Filtered CC18 ({len(ids)}): {ids}")
    X, y, name = load_ai4i2020()
    splits = make_4way_splits(y, seed=42)
    manifest_path = Path(__file__).resolve().parents[1] / "data" / "manifests" / "ai4i2020_seed42.json"
    save_manifest(splits, manifest_path)
    split_sizes = {k: len(v) for k, v in splits.items()}
    print(f"{name}: X={X.shape}, pos_rate={y.mean():.4f}, splits={split_sizes}")