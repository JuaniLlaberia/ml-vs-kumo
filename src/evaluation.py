import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

CLASSIC_COLOR = "#257de0"
KUMO_COLOR = "#f47230"

def compute_main_metric(y_true: pd.Series | np.ndarray, pred: np.ndarray, task: str) -> float:
    """
    Compute RMSE in regression, or log-loss in classification. Lower is better.

    Args:
        y_true: Real values, or classes from 0 to n - 1.
        pred: Values in regression, or probabilities with shape (rows, classes).
        task: "binary", "multiclass" or "regression".

    Returns:
        Value of the metric.
    """
    if task == "regression":
        return root_mean_squared_error(y_true, pred)

    return log_loss(y_true, pred, labels=np.arange(pred.shape[1]))

def compute_metrics(y_true: pd.Series | np.ndarray, pred: np.ndarray, task: str) -> dict[str, float]:
    """
    Compute all the metrics of a task.

    Args:
        y_true: Real values, or classes from 0 to n - 1.
        pred: Values in regression, or probabilities with shape (rows, classes).
        task: "binary", "multiclass" or "regression".

    Returns:
        Value of each metric.
    """
    if task == "regression":
        return {
            "rmse": compute_main_metric(y_true, pred, task),
            "mae": mean_absolute_error(y_true, pred),
            "r2": r2_score(y_true, pred),
        }

    if task == "binary":
        average = "binary"
        labels = (pred[:, 1] >= 0.5).astype(int)
        auc = roc_auc_score(y_true, pred[:, 1])
    else:
        average = "macro"
        labels = pred.argmax(axis=1)
        auc = roc_auc_score(y_true, pred, multi_class="ovr", average="macro")

    return {
        "log_loss": compute_main_metric(y_true, pred, task),
        "auc": auc,
        "f1": f1_score(y_true, labels, average=average, zero_division=0),
        "precision": precision_score(y_true, labels, average=average, zero_division=0),
        "recall": recall_score(y_true, labels, average=average, zero_division=0),
    }

def summarize_runs(runs: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Get the mean and standard deviation over the seeds.

    Args:
        runs: Saved runs of one dataset.
        columns: Metrics or times to summarize.

    Returns:
        One row per training size and model.
    """
    summary = runs.groupby(["n_train", "model"], sort=False)[columns].agg(["mean", "std"])

    return summary.sort_index(level="n_train", sort_remaining=False)

def plot_metric(runs: pd.DataFrame, metric: str) -> plt.Figure:
    """
    Plot the mean and standard deviation of each model, with one plot per training size.

    Args:
        runs: Saved runs of one dataset.
        metric: Metric or time to plot.

    Returns:
        The figure.
    """
    summary = summarize_runs(runs, [metric])[metric]
    sizes = sorted(runs["n_train"].unique())
    models = list(runs["model"].unique())[::-1]

    fig, axes = plt.subplots(
        1, len(sizes), figsize=(5 * len(sizes), 0.45 * len(models) + 1.5),
        sharex=True, sharey=True, squeeze=False, layout="constrained",
    )

    for ax, size in zip(axes[0], sizes):
        data = summary.loc[size].reindex(models)
        for is_kumo, color, label in [(False, CLASSIC_COLOR, "Traditional"), (True, KUMO_COLOR, "Kumo")]:
            rows = [i for i, model in enumerate(models) if model.startswith("kumo") == is_kumo]
            ax.errorbar(
                data["mean"].iloc[rows], rows, xerr=data["std"].iloc[rows],
                fmt="o", markersize=8, linewidth=2, color=color, label=label,
            )
        ax.set_title(f"{size:,} training rows")
        ax.set_xlabel(metric)
        ax.set_yticks(range(len(models)), models)
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside upper right", ncols=2)

    return fig
