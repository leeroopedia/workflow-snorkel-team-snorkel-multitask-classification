"""Custom loss functions for multi-task classification.

Provides cross-entropy loss that accepts probabilistic (soft) label targets,
enabling training on the output of Snorkel's LabelModel which produces
probability distributions over classes rather than hard integer labels.

Based on Snorkel's classification loss module.
"""

from typing import Optional

import torch
import torch.nn.functional as F


def cross_entropy_with_probs(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Cross-entropy loss for probabilistic (soft) label targets.

    Standard PyTorch cross-entropy requires integer labels. This function
    accepts float probability distributions as targets, computing the
    expected cross-entropy loss across all classes.

    Parameters
    ----------
    input
        Logits tensor of shape [n_examples, n_classes]
    target
        Probabilistic label tensor of shape [n_examples, n_classes],
        where each row sums to 1.0
    weight
        Optional per-class weight tensor of shape [n_classes]
    reduction
        Loss reduction mode: "none", "mean", or "sum"

    Returns
    -------
    torch.Tensor
        The computed loss value

    Raises
    ------
    ValueError
        If reduction is not one of "none", "mean", "sum"

    Examples
    --------
    >>> logits = torch.randn(4, 3)
    >>> soft_labels = torch.tensor([[0.8, 0.1, 0.1],
    ...                             [0.1, 0.8, 0.1],
    ...                             [0.1, 0.1, 0.8],
    ...                             [0.4, 0.3, 0.3]])
    >>> loss = cross_entropy_with_probs(logits, soft_labels)
    """
    num_points, num_classes = input.shape
    cum_losses = input.new_zeros(num_points)

    for y in range(num_classes):
        target_temp = input.new_full((num_points,), y, dtype=torch.long)
        y_loss = F.cross_entropy(input, target_temp, reduction="none")
        if weight is not None:
            y_loss = y_loss * weight[y]
        cum_losses += target[:, y].float() * y_loss

    if reduction == "none":
        return cum_losses
    elif reduction == "mean":
        return cum_losses.mean()
    elif reduction == "sum":
        return cum_losses.sum()
    else:
        raise ValueError("Keyword 'reduction' must be one of ['none', 'mean', 'sum']")
