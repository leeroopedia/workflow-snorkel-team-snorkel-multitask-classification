"""Multi-metric evaluation scorer.

Computes standard classification metrics (accuracy, F1, precision, recall)
on model predictions. Supports both hard and probabilistic predictions with
optional abstain handling.

Based on Snorkel's Scorer class.
"""

from typing import Callable, Dict, List, Mapping, Optional

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


METRICS: Dict[str, Callable] = {
    "accuracy": lambda golds, preds, probs: accuracy_score(golds, preds),
    "f1": lambda golds, preds, probs: f1_score(
        golds, preds, average="weighted", zero_division=0
    ),
    "precision": lambda golds, preds, probs: precision_score(
        golds, preds, average="weighted", zero_division=0
    ),
    "recall": lambda golds, preds, probs: recall_score(
        golds, preds, average="weighted", zero_division=0
    ),
}


class Scorer:
    """Evaluate classification predictions using standard metrics.

    Parameters
    ----------
    metrics
        List of metric names from: "accuracy", "f1", "precision", "recall"
    custom_metric_funcs
        Optional dict mapping custom metric names to functions with
        signature (golds, preds, probs) -> float
    abstain_label
        Label value indicating abstentions to filter out before scoring

    Raises
    ------
    ValueError
        If a specified metric is not recognized
    """

    def __init__(
        self,
        metrics: Optional[List[str]] = None,
        custom_metric_funcs: Optional[Mapping[str, Callable[..., float]]] = None,
        abstain_label: Optional[int] = -1,
    ) -> None:
        self.metric_funcs: Dict[str, Callable] = {}
        self.abstain_label = abstain_label

        if metrics:
            for metric_name in metrics:
                if metric_name not in METRICS:
                    raise ValueError(
                        f"Unknown metric: '{metric_name}'. "
                        f"Available: {list(METRICS.keys())}"
                    )
                self.metric_funcs[metric_name] = METRICS[metric_name]

        if custom_metric_funcs:
            self.metric_funcs.update(custom_metric_funcs)

    def score(
        self,
        golds: np.ndarray,
        preds: Optional[np.ndarray] = None,
        probs: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Compute all configured metrics.

        Parameters
        ----------
        golds
            Ground truth labels as integer array
        preds
            Predicted labels as integer array
        probs
            Predicted probabilities as float array [n_examples, n_classes]

        Returns
        -------
        Dict[str, float]
            Mapping from metric names to their scores
        """
        if len(golds) == 0:
            raise ValueError("Cannot score empty labels")

        # Filter abstentions
        if self.abstain_label is not None and preds is not None:
            mask = (golds != self.abstain_label) & (preds != self.abstain_label)
            golds = golds[mask]
            if preds is not None:
                preds = preds[mask]
            if probs is not None:
                probs = probs[mask]

        metric_dict: Dict[str, float] = {}
        for metric_name, metric_func in self.metric_funcs.items():
            result = metric_func(golds, preds, probs)
            if isinstance(result, dict):
                metric_dict.update(result)
            else:
                metric_dict[metric_name] = result

        return metric_dict
