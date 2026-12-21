from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import load_ai4i2020, load_openml_dataset, make_4way_splits, save_manifest
from models.classical import fit_predict_many_classical
from stress_inject import inject_stress


def out_file(
    out_dir: Path,
    ds_id: str,
    model: str,
    split: str,
    mech: str,
    m_rate: float,
    sigma: float,
    imputer: str,
    seed: int,
) -> Path:
    return out_dir / f"{ds_id}__{model}__{split}__{mech}_m{m_rate:.2f}_s{sigma:.2f}__{imputer}__seed{seed}.parquet"


def _unique_conditions(stress_grid: list[dict]) -> list[tuple[str, float, float]]:
    conds: list[tuple[str, float, float]] = [("none", 0.0, 0.0)]
    for st in stress_grid:
        item = (str(st["mechanism"]), float(st["m_rate"]), float(st["sigma"]))
        if item not in conds:
            conds.append(item)
    return conds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "datasets.yaml"))
    ap.add_argument("--models", nargs="+", default=["lr", "lgbm", "xgb", "catboost"])
    ap.add_argument("--datasets", nargs="*", default=None, help="Optional subset: e.g. ai4i2020 3 11")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--imputer", default="native")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "preds"))
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seeds = args.seeds or cfg["seeds"]
    conditions = _unique_conditions(cfg["stress_grid"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    man_dir = ROOT / "data" / "manifests"

    ds_list: list[str] = [str(i) for i in cfg["openml_cc18_ids"]]
    if cfg.get("ai4i2020", {}).get("enabled", True):
        ds_list.append("ai4i2020")
    if args.datasets:
        target = set(args.datasets)
        ds_list = [d for d in ds_list if d in target]

    for ds_id in ds_list:
        X, y, _ = load_ai4i2020() if ds_id == "ai4i2020" else load_openml_dataset(int(ds_id))
        if X.columns.duplicated().any():
            raise ValueError(f"Duplicate column names remain in dataset {ds_id}: {X.columns[X.columns.duplicated()].tolist()}")
        n_classes = int(len(np.unique(y)))

        for seed in seeds:
            man_path = man_dir / f"{ds_id}_seed{seed}.json"
            if man_path.exists():
                splits = json.loads(man_path.read_text(encoding="utf-8"))
            else:
                splits = make_4way_splits(y, seed=seed)
                save_manifest(splits, man_path)

            X_tr_raw, y_tr = X.iloc[splits["train"]], y[splits["train"]]
            X_va_raw, y_va = X.iloc[splits["val"]], y[splits["val"]]
            X_cal_raw, y_cal = X.iloc[splits["cal"]], y[splits["cal"]]
            X_te_raw, y_te = X.iloc[splits["test"]], y[splits["test"]]
            ref_std = X_tr_raw.select_dtypes(include=[np.number]).std(ddof=0)

            split_meta = {
                "val": (splits["val"], y_va),
                "cal": (splits["cal"], y_cal),
                "test": (splits["test"], y_te),
            }
            stress_cache: dict[tuple[str, str, float, float], pd.DataFrame] = {}

            def get_eval_df(split: str, mech: str, m_rate: float, sigma: float) -> pd.DataFrame:
                cache_key = (split, mech, m_rate, sigma)
                if cache_key in stress_cache:
                    return stress_cache[cache_key]
                is_clean = mech == "none" and m_rate == 0.0 and sigma == 0.0
                if split == "val":
                    df_out = X_va_raw
                elif split == "cal":
                    df_out = X_cal_raw if is_clean else inject_stress(
                        X_cal_raw, mechanism=mech, m_rate=m_rate,
                        noise_sigma=sigma, seed=seed + 2000, ref_std=ref_std,
                    )[0]
                else:
                    df_out = X_te_raw if is_clean else inject_stress(
                        X_te_raw, mechanism=mech, m_rate=m_rate,
                        noise_sigma=sigma, seed=seed + 1000, ref_std=ref_std,
                    )[0]
                stress_cache[cache_key] = df_out
                return df_out

            for model in args.models:
                tasks: list[tuple[str, str, float, float, Path]] = [
                    ("val", "none", 0.0, 0.0, out_file(out_dir, ds_id, model, "val", "none", 0.0, 0.0, args.imputer, seed))
                ]
                for mech, m_rate, sigma in conditions:
                    for split in ("cal", "test"):
                        tasks.append((split, mech, m_rate, sigma, out_file(out_dir, ds_id, model, split, mech, m_rate, sigma, args.imputer, seed)))

                pending = [t for t in tasks if not (args.skip_existing and t[4].exists())]
                if not pending:
                    continue

                eval_sets = {
                    f"{split}__{mech}_{m_rate:.2f}_{sigma:.2f}": get_eval_df(split, mech, m_rate, sigma)
                    for split, mech, m_rate, sigma, _ in pending
                }
                if model in {"lr", "lgbm", "xgb", "catboost"}:
                    preds = fit_predict_many_classical(
                        model, X_tr_raw, y_tr, X_va_raw, y_va, eval_sets, n_classes, seed=seed
                    )
                elif model == "tabm":
                    from models.neural_tabm import fit_predict_many_tabm
                    preds = fit_predict_many_tabm(
                        X_tr_raw, y_tr, X_va_raw, y_va, eval_sets, n_classes, seed=seed
                    )
                elif model in {"tabpfn", "tabicl"}:
                    from models.tfm_wrappers import fit_predict_many_tfm
                    preds = fit_predict_many_tfm(
                        model, X_tr_raw, y_tr, eval_sets, n_classes, seed=seed
                    )
                else:
                    raise ValueError(f"Unknown model: {model!r}")

                for split, mech, m_rate, sigma, fp in pending:
                    key = f"{split}__{mech}_{m_rate:.2f}_{sigma:.2f}"
                    probs = preds[key]
                    sample_idx, y_split = split_meta[split]
                    df = pd.DataFrame({
                        "dataset_id": ds_id,
                        "model": model,
                        "split": split,
                        "mechanism": mech,
                        "m_rate": m_rate,
                        "sigma": sigma,
                        "imputer": args.imputer,
                        "seed": seed,
                        "sample_idx": sample_idx,
                        "y_true": y_split,
                    })
                    for c in range(probs.shape[1]):
                        df[f"p_{c}"] = probs[:, c]
                    df.to_parquet(fp, index=False)
                print(f"Fitted once & saved {len(pending)} files: {ds_id} | {model} | seed={seed}")


if __name__ == "__main__":
    main()