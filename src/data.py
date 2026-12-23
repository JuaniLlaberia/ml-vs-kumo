from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def download_zip(url: str, folder: str | Path) -> Path:
    """
    Download a zip file and extract it, if the folder doesn't exist.

    Args:
        url: Address of the zip file.
        folder: Folder where the files are extracted.

    Returns:
        Folder with the extracted files.
    """
    folder = Path(folder)
    if not folder.exists():
        path, _ = urlretrieve(url)
        ZipFile(path).extractall(folder)

    return folder

def random_test_split(y: pd.Series, test_size: int, stratify: bool = True, seed: int = 0) -> np.ndarray:
    """
    Choose random rows for the test set.

    Args:
        y: Target of the full dataset.
        test_size: Number of test rows.
        stratify: Whether to keep the same class balance.
        seed: Seed used to draw the rows.

    Returns:
        Positions of the test rows.
    """
    _, test_idx = train_test_split(
        np.arange(len(y)),
        test_size=test_size,
        stratify=y if stratify else None,
        random_state=seed,
    )

    return test_idx

def get_splits(
    y: pd.Series,
    test_idx: np.ndarray,
    train_sizes: list[int],
    seeds: list[int],
    path: str | Path,
    stratify: bool = True,
) -> dict[str, np.ndarray]:
    """
    Load the splits, or create and save them if they don't exist.

    Args:
        y: Target of the full dataset.
        test_idx: Positions of the test rows.
        train_sizes: Number of training rows of each size.
        seeds: Seeds used to draw the training rows.
        path: File (.npz) where the splits are saved.
        stratify: Whether to keep the same class balance.

    Returns:
        Row positions, with the keys "test" and "train_{size}_{seed}".
    """
    path = Path(path)

    if path.exists():
        splits = dict(np.load(path))
        expected = {f"train_{size}_{seed}" for size in train_sizes for seed in seeds}
        if splits.pop("n_rows") != len(y) or not expected <= splits.keys():
            raise ValueError(f"The saved splits don't match this dataset or setup: {path}")

        return splits

    y = np.asarray(y)
    train_pool = np.setdiff1d(np.arange(len(y)), test_idx)
    splits = {"test": np.asarray(test_idx)}

    for size in train_sizes:
        for seed in seeds:
            train_idx, _ = train_test_split(
                train_pool,
                train_size=size,
                stratify=y[train_pool] if stratify else None,
                random_state=seed,
            )
            splits[f"train_{size}_{seed}"] = train_idx

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, n_rows=len(y), **splits)

    return splits
