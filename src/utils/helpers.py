"""General utility functions for multitask classification.

Provides prediction conversion, device management, and metrics formatting
utilities used across the pipeline.
"""

from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd
import torch


TensorCollection = Union[torch.Tensor, dict, list, tuple]


def probs_to_preds(
    probs: np.ndarray,
    tie_break_policy: str = "random",
    tol: float = 1e-5,
) -> np.ndarray:
    """Convert probability distributions to hard predictions.

    Parameters
    ----------
    probs
        Array of shape [n_examples, n_classes] with class probabilities
    tie_break_policy
        How to handle ties: "random" (random choice) or "abstain" (return -1)
    tol
        Tolerance for detecting ties between class probabilities

    Returns
    -------
    np.ndarray
        Array of shape [n_examples] with integer predictions
    """
    if probs.ndim == 1:
        return (probs > 0.5).astype(int)

    preds = np.argmax(probs, axis=1)

    # Handle ties
    max_probs = np.max(probs, axis=1, keepdims=True)
    tie_mask = np.sum(np.abs(probs - max_probs) < tol, axis=1) > 1

    if tie_mask.any():
        if tie_break_policy == "random":
            for i in np.where(tie_mask)[0]:
                tied_classes = np.where(np.abs(probs[i] - max_probs[i]) < tol)[0]
                preds[i] = np.random.choice(tied_classes)
        elif tie_break_policy == "abstain":
            preds[tie_mask] = -1

    return preds


def move_to_device(obj: TensorCollection, device: int = -1) -> TensorCollection:
    """Recursively move tensors to the specified CUDA device.

    Parameters
    ----------
    obj
        A tensor, dict, list, or tuple potentially containing tensors
    device
        CUDA device index (-1 for CPU)

    Returns
    -------
    TensorCollection
        The input with all tensors moved to the target device
    """
    if device < 0 or not torch.cuda.is_available():
        return obj
    elif isinstance(obj, torch.Tensor):
        return obj.cuda(device)
    elif isinstance(obj, dict):
        return {key: move_to_device(value, device) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [move_to_device(item, device) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(move_to_device(item, device) for item in obj)
    else:
        return obj


def metrics_dict_to_dataframe(metrics_dict: Dict[str, float]) -> pd.DataFrame:
    """Convert a metrics dict to a pandas DataFrame.

    Parses metric keys of format "label/dataset/split/metric" into
    structured columns.

    Parameters
    ----------
    metrics_dict
        Mapping from "label/dataset/split/metric" strings to float scores

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: label, dataset, split, metric, score
    """
    rows = []
    for full_metric, score in metrics_dict.items():
        parts = full_metric.split("/")
        if len(parts) == 4:
            label_name, dataset_name, split, metric = parts
            rows.append((label_name, dataset_name, split, metric, score))
        else:
            rows.append(("", "", "", full_metric, score))

    return pd.DataFrame(
        rows, columns=["label", "dataset", "split", "metric", "score"]
    )
