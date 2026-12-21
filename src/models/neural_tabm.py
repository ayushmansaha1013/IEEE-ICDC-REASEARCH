from __future__ import annotations

import copy
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def _align_proba(probs: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    if probs.shape[1] == n_classes and np.array_equal(classes, np.arange(n_classes)):
        return np.asarray(probs, dtype=float)
    out = np.zeros((probs.shape[0], n_classes), dtype=float)
    for idx, cls in enumerate(classes):
        out[:, int(cls)] = probs[:, idx]
    return out


def _make_preprocessor(X_tr: pd.DataFrame) -> ColumnTransformer:
    num_cols = X_tr.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_tr.columns if c not in num_cols]
    transformers = []
    if num_cols:
        transformers.append((
            "num",
            Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
            num_cols,
        ))
    if cat_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_cols,
        ))
    return ColumnTransformer(transformers)


def _to_clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].astype("object").where(out[c].notna(), np.nan)
    return out


def fit_predict_many_tabm(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    eval_sets: dict[str, pd.DataFrame],
    n_classes: int,
    seed: int = 42,
    k: int = 16,
    d_block: int = 256,
    n_blocks: int = 2,
    dropout: float = 0.1,
    epochs: int = 100,
    patience: int = 15,
    batch_size: int = 256,
    lr: float = 2e-3,
) -> dict[str, np.ndarray]:
    if not eval_sets:
        return {}

    from tabm import TabM

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    classes = np.unique(y_tr)
    cls_to_idx = {int(c): i for i, c in enumerate(classes)}
    y_tr_i = np.array([cls_to_idx[int(c)] for c in y_tr], dtype=np.int64)
    y_va_i = np.array([cls_to_idx.get(int(c), 0) for c in y_va], dtype=np.int64)
    n_out = len(classes)

    pre = _make_preprocessor(X_tr)
    x_tr = np.asarray(pre.fit_transform(_to_clean_df(X_tr)), dtype=np.float32)
    x_va = np.asarray(pre.transform(_to_clean_df(X_va)), dtype=np.float32)

    model = TabM.make(
        n_num_features=x_tr.shape[1],
        d_out=n_out,
        k=k,
        n_blocks=n_blocks,
        d_block=d_block,
        dropout=dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr_i)),
        batch_size=min(batch_size, len(x_tr)),
        shuffle=True,
    )
    x_va_t = torch.from_numpy(x_va).to(device)
    y_va_t = torch.from_numpy(y_va_i).to(device)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    bad = 0

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)  # (B, k, C)
            loss = F.cross_entropy(
                logits.reshape(-1, n_out),
                yb.unsqueeze(1).expand(-1, k).reshape(-1),
            )
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_probs = F.softmax(model(x_va_t), dim=-1).mean(dim=1)
            va_loss = F.nll_loss(torch.log(va_probs.clamp_min(1e-7)), y_va_t).item()

        if va_loss < best_loss - 1e-5:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    preds: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for key, X_ev in eval_sets.items():
            x_ev = np.asarray(pre.transform(_to_clean_df(X_ev)), dtype=np.float32)
            chunks = []
            for start in range(0, len(x_ev), 1024):
                xb = torch.from_numpy(x_ev[start : start + 1024]).to(device)
                chunks.append(F.softmax(model(xb), dim=-1).mean(dim=1).cpu().numpy())
            probs = np.vstack(chunks)
            preds[key] = _align_proba(probs, classes, n_classes)
    return preds