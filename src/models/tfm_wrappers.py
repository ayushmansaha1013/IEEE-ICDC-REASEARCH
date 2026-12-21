from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def _align_proba(probs: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    if probs.shape[1] == n_classes and np.array_equal(classes, np.arange(n_classes)):
        return np.asarray(probs, dtype=float)
    out = np.zeros((probs.shape[0], n_classes), dtype=float)
    for idx, cls in enumerate(classes):
        out[:, int(cls)] = probs[:, idx]
    return out


def _prep_for_tfm(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].astype("object").where(out[c].notna(), np.nan)
    return out


def fit_predict_many_tfm(
    model_name: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    eval_sets: dict[str, pd.DataFrame],
    n_classes: int,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    if not eval_sets:
        return {}

    name = model_name.lower()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X_tr_p = _prep_for_tfm(X_tr)

    if name == "tabpfn":
        from tabpfn import TabPFNClassifier
        try:
            from tabpfn.constants import ModelVersion
            clf = TabPFNClassifier.create_default_for_version(
                ModelVersion.V2, device=device, random_state=seed
            )
        except Exception:
            clf = TabPFNClassifier(device=device, random_state=seed)
        clf.fit(X_tr_p, y_tr)
        classes = np.asarray(clf.classes_)

    elif name == "tabicl":
        from tabicl import TabICLClassifier
        clf = TabICLClassifier(device=device, random_state=seed)
        clf.fit(X_tr_p, y_tr)
        classes = np.asarray(clf.classes_)

    else:
        raise ValueError(f"Unknown TFM model: {model_name!r}")

    return {
        key: _align_proba(np.asarray(clf.predict_proba(_prep_for_tfm(X_ev)), dtype=float), classes, n_classes)
        for key, X_ev in eval_sets.items()
    }