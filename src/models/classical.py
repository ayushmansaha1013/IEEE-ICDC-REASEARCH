from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _split_cols(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return num_cols, cat_cols


def _build_cat_map(X_tr: pd.DataFrame, cat_cols: list[str]) -> dict[str, pd.Index]:
    return {c: pd.Index(X_tr[c].dropna().astype(str).unique()) for c in cat_cols}


def _apply_cats(
    df: pd.DataFrame,
    cat_cols: list[str],
    cat_map: dict[str, pd.Index] | None = None,
    fill_missing: bool = False,
) -> pd.DataFrame:
    out = df.copy()
    for c in cat_cols:
        if fill_missing:
            out[c] = out[c].astype("object").fillna("__missing__").astype(str)
        else:
            s = out[c].astype("object").where(out[c].notna(), np.nan)
            s = s.map(lambda v: str(v) if pd.notna(v) else np.nan)
            out[c] = pd.Categorical(s, categories=cat_map[c]) if cat_map is not None else s
    return out


def _align_proba(probs: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    if probs.shape[1] == n_classes and np.array_equal(classes, np.arange(n_classes)):
        return np.asarray(probs, dtype=float)
    out = np.zeros((probs.shape[0], n_classes), dtype=float)
    for col_idx, cls in enumerate(classes):
        out[:, int(cls)] = probs[:, col_idx]
    return out


def fit_predict_many_classical(
    model_name: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    eval_sets: dict[str, pd.DataFrame],
    n_classes: int,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Fit once on (X_tr, y_tr) and return probabilities for every DataFrame in eval_sets."""
    if not eval_sets:
        return {}

    name = model_name.lower()
    num_cols, cat_cols = _split_cols(X_tr)

    if name == "lr":
        transformers = []
        if num_cols:
            transformers.append((
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ))
        if cat_cols:
            transformers.append((
                "cat",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]),
                cat_cols,
            ))
        pipe = Pipeline([
            ("pre", ColumnTransformer(transformers)),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ])
        pipe.fit(_apply_cats(X_tr, cat_cols, fill_missing=False), y_tr)
        classes = np.asarray(pipe.named_steps["clf"].classes_)
        return {
            key: _align_proba(
                np.asarray(pipe.predict_proba(_apply_cats(X_ev, cat_cols, fill_missing=False)), dtype=float),
                classes,
                n_classes,
            )
            for key, X_ev in eval_sets.items()
        }

    if name == "lgbm":
        import lightgbm as lgb

        cat_map = _build_cat_map(X_tr, cat_cols)
        X_tr_p = _apply_cats(X_tr, cat_cols, cat_map=cat_map)
        X_va_p = _apply_cats(X_va, cat_cols, cat_map=cat_map)
        params: dict[str, Any] = dict(
            n_estimators=500, learning_rate=0.05, num_leaves=31,
            random_state=seed, n_jobs=-1, verbose=-1,
        )
        clf = (
            lgb.LGBMClassifier(objective="binary", **params)
            if n_classes == 2
            else lgb.LGBMClassifier(objective="multiclass", num_class=n_classes, **params)
        )
        clf.fit(
            X_tr_p, y_tr,
            eval_set=[(X_va_p, y_va)],
            categorical_feature=cat_cols or "auto",
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        classes = np.asarray(clf.classes_)
        return {
            key: _align_proba(
                np.asarray(clf.predict_proba(_apply_cats(X_ev, cat_cols, cat_map=cat_map)), dtype=float),
                classes,
                n_classes,
            )
            for key, X_ev in eval_sets.items()
        }

    if name == "xgb":
        import xgboost as xgb

        cat_map = _build_cat_map(X_tr, cat_cols)
        X_tr_p = _apply_cats(X_tr, cat_cols, cat_map=cat_map)
        X_va_p = _apply_cats(X_va, cat_cols, cat_map=cat_map)
        params = dict(
            n_estimators=500, learning_rate=0.05, max_depth=6,
            random_state=seed, n_jobs=-1, enable_categorical=True,
            tree_method="hist", early_stopping_rounds=50,
            eval_metric="logloss" if n_classes == 2 else "mlogloss",
        )
        if n_classes > 2:
            params["num_class"] = n_classes
            params["objective"] = "multi:softprob"
        clf = xgb.XGBClassifier(**params)
        clf.fit(X_tr_p, y_tr, eval_set=[(X_va_p, y_va)], verbose=False)
        classes = np.asarray(clf.classes_)
        return {
            key: _align_proba(
                np.asarray(clf.predict_proba(_apply_cats(X_ev, cat_cols, cat_map=cat_map)), dtype=float),
                classes,
                n_classes,
            )
            for key, X_ev in eval_sets.items()
        }

    if name == "catboost":
        from catboost import CatBoostClassifier

        X_tr_p = _apply_cats(X_tr, cat_cols, fill_missing=True)
        X_va_p = _apply_cats(X_va, cat_cols, fill_missing=True)
        clf = CatBoostClassifier(
            iterations=500, learning_rate=0.05, depth=6, random_seed=seed,
            loss_function="Logloss" if n_classes == 2 else "MultiClass",
            verbose=False,
        )
        clf.fit(
            X_tr_p, y_tr, cat_features=cat_cols or None,
            eval_set=(X_va_p, y_va), early_stopping_rounds=50, verbose=False,
        )
        classes = np.asarray(clf.classes_)
        return {
            key: _align_proba(
                np.asarray(clf.predict_proba(_apply_cats(X_ev, cat_cols, fill_missing=True)), dtype=float),
                classes,
                n_classes,
            )
            for key, X_ev in eval_sets.items()
        }

    raise ValueError(f"Unknown classical model: {model_name!r}")


def fit_predict_classical(
    model_name: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    X_te: pd.DataFrame,
    n_classes: int,
    seed: int = 42,
) -> np.ndarray:
    return fit_predict_many_classical(
        model_name, X_tr, y_tr, X_va, y_va, {"test": X_te}, n_classes, seed=seed
    )["test"]
