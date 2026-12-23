import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold, KFold, ParameterGrid, StratifiedKFold, TimeSeriesSplit

from src.evaluation import compute_main_metric, compute_metrics
from src.models import SEARCH_SPACES, get_model, predict

def get_hardware(model_name: str) -> str:
    """
    Get the name of the hardware a model runs on.

    Args:
        model_name: Name of the model.

    Returns:
        Name of the GPU, or number of CPU cores.
    """
    if model_name.startswith("kumo") and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)

    return f"CPU ({os.cpu_count()} cores)"

def get_folds(
    y: pd.Series, task: str, seed: int, groups: pd.Series | None = None, by_time: bool = False
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Split the training rows into train and validation: 5 folds up to 500 rows, or only one with more.

    Args:
        y: Training target.
        task: "binary", "multiclass" or "regression".
        seed: Seed used to draw the folds.
        groups: Group of each row. A group is never in both train and validation.
        by_time: Whether to validate on later rows than the training ones, using the order of the index.

    Returns:
        Train and validation positions of each fold.
    """
    if by_time:
        order = np.argsort(y.index.to_numpy())
        folds = [(order[train], order[val]) for train, val in TimeSeriesSplit(5).split(order)]

        return folds if len(y) <= 500 else folds[-1:]

    if groups is not None:
        folds = list(GroupKFold(5).split(y, groups=groups))
    elif task == "regression":
        folds = list(KFold(5, shuffle=True, random_state=seed).split(y))
    else:
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y))

    return folds if len(y) <= 500 else folds[:1]

def tune_model(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    task: str,
    max_seconds: int,
    seed: int = 0,
    groups: pd.Series | None = None,
    by_time: bool = False,
) -> dict[str, Any]:
    """
    Try different settings until the time is over and keep the best ones.

    Args:
        name: Name of the model.
        X: Training features.
        y: Training target.
        task: "binary", "multiclass" or "regression".
        max_seconds: Time limit in seconds.
        seed: Seed of the search, the validation split and the model.
        groups: Group of each row, to keep them separated in validation.
        by_time: Whether to validate on later rows than the training ones.

    Returns:
        Best settings, validation score, number of trials and time.
    """
    start = time.perf_counter()
    folds = get_folds(y, task, seed, groups, by_time)

    grid = list(ParameterGrid(SEARCH_SPACES[name]))
    np.random.default_rng(seed).shuffle(grid)

    # The first trial is always the default settings
    best_score, best_params, trials = np.inf, {}, 0
    for params in [{}] + grid:
        if trials > 0 and time.perf_counter() - start > max_seconds:
            break

        scores = []
        for train_idx, val_idx in folds:
            model = get_model(name, task, seed, params)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = predict(model, X.iloc[val_idx], task)
            scores.append(compute_main_metric(y.iloc[val_idx], pred, task))

        trials += 1
        if np.mean(scores) < best_score:
            best_score, best_params = float(np.mean(scores)), params

    return {
        "params": best_params,
        "val_score": best_score,
        "trials": trials,
        "tune_s": time.perf_counter() - start,
    }

def get_best_params(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    task: str,
    n_train: int,
    results_dir: Path,
    max_seconds: int,
    groups: pd.Series | None = None,
    by_time: bool = False,
) -> dict[str, Any]:
    """
    Load the best settings of a model, or tune it if they don't exist.

    Args:
        name: Name of the model.
        X: Training features.
        y: Training target.
        task: "binary", "multiclass" or "regression".
        n_train: Number of training rows.
        results_dir: Folder where the results are saved.
        max_seconds: Time limit in seconds.
        groups: Group of each row, to keep them separated in validation.
        by_time: Whether to validate on later rows than the training ones.

    Returns:
        Best settings, validation score, number of trials and time.
    """
    path = results_dir / "best_params.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    key = f"{name}_{n_train}"

    if key not in saved:
        print(f"Tuning {name} with {n_train} rows")
        saved[key] = tune_model(name, X, y, task, max_seconds, groups=groups, by_time=by_time)
        path.write_text(json.dumps(saved, indent=2))

    return saved[key]

def run_model(
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task: str,
    seed: int,
    params: dict[str, Any] | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    """
    Train a model, predict the test set and measure time and metrics.

    Args:
        name: Name of the model.
        X_train: Training features.
        y_train: Training target.
        X_test: Test features.
        y_test: Test target.
        task: "binary", "multiclass" or "regression".
        seed: Seed of the model.
        params: Settings of the model.

    Returns:
        Metrics and times, and the test predictions.
    """
    start = time.perf_counter()
    model = get_model(name, task, seed, params)
    load_s = time.perf_counter() - start

    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_s = time.perf_counter() - start

    start = time.perf_counter()
    pred = predict(model, X_test, task)
    predict_batch_s = time.perf_counter() - start

    start = time.perf_counter()
    for i in range(20):
        predict(model, X_test.iloc[[i]], task)
    predict_one_row_s = (time.perf_counter() - start) / 20

    result = {
        **compute_metrics(y_test, pred, task),
        "fit_s": fit_s,
        "predict_batch_s": predict_batch_s,
        "predict_one_row_s": predict_one_row_s,
        "load_s": load_s,
    }

    return result, pred

def run_experiment(
    dataset: str,
    X: pd.DataFrame,
    y: pd.Series,
    task: str,
    splits: dict[str, np.ndarray],
    models: list[str],
    train_sizes: list[int],
    seeds: list[int],
    results_dir: str | Path,
    tune_seconds: int = 600,
    groups: pd.Series | None = None,
    by_time: bool = False,
) -> pd.DataFrame:
    """
    Run every model with every size and seed, skipping the runs that are already saved.

    Args:
        dataset: Name of the dataset.
        X: Features of the full dataset.
        y: Target of the full dataset, with classes from 0 to n - 1.
        task: "binary", "multiclass" or "regression".
        splits: Row positions of the test set and each training set.
        models: Names of the models.
        train_sizes: Number of training rows of each size.
        seeds: Seeds to run.
        results_dir: Folder where the results are saved.
        tune_seconds: Time limit to tune each model and size.
        groups: Group of each row, to keep them separated in validation.
        by_time: Whether the rows are ordered by time, to validate on later rows.

    Returns:
        All the saved runs of the dataset.
    """
    results_dir = Path(results_dir)
    (results_dir / "predictions").mkdir(parents=True, exist_ok=True)
    runs_path = results_dir / "runs.csv"

    X_test, y_test = X.iloc[splits["test"]], y.iloc[splits["test"]]
    np.save(results_dir / "y_test.npy", y_test.to_numpy())

    done = set()
    if runs_path.exists():
        runs = pd.read_csv(runs_path)
        done = set(zip(runs["model"], runs["n_train"], runs["seed"]))

    for name in models:
        warmed_up = False

        for n_train in train_sizes:
            for seed in seeds:
                if (name, n_train, seed) in done:
                    continue

                params, tune_s = None, 0
                if name in SEARCH_SPACES:
                    # Always tune with seed 0 and reuse the settings
                    idx = splits[f"train_{n_train}_0"]
                    train_groups = None if groups is None else groups.iloc[idx]
                    best = get_best_params(
                        name, X.iloc[idx], y.iloc[idx], task, n_train, results_dir, tune_seconds,
                        train_groups, by_time,
                    )
                    params, tune_s = best["params"], best["tune_s"]

                idx = splits[f"train_{n_train}_{seed}"]
                X_train, y_train = X.iloc[idx], y.iloc[idx]

                # The first run is slower, so it is not measured
                if not warmed_up:
                    run_model(name, X_train, y_train, X_test, y_test, task, seed, params)
                    warmed_up = True

                print(f"Running {name} with {n_train} rows and seed {seed}")
                result, pred = run_model(
                    name, X_train, y_train, X_test, y_test, task, seed, params
                )
                np.save(results_dir / "predictions" / f"{name}_{n_train}_{seed}.npy", pred)

                run = {
                    "dataset": dataset,
                    "task": task,
                    "model": name,
                    "tuned": name in SEARCH_SPACES,
                    "seed": seed,
                    "n_train": n_train,
                    "n_test": len(X_test),
                    "features": X.shape[1],
                    **result,
                    "tune_s": tune_s,
                    "hardware": get_hardware(name),
                }
                pd.DataFrame([run]).to_csv(
                    runs_path, mode="a", header=not runs_path.exists(), index=False
                )

    return pd.read_csv(runs_path)
