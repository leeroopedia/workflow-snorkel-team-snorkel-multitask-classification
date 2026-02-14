"""Model definitions for multitask classification."""

from .task import Operation, Task
from .multitask_classifier import MultitaskClassifier
from .loss import cross_entropy_with_probs

__all__ = [
    "Operation",
    "Task",
    "MultitaskClassifier",
    "cross_entropy_with_probs",
]
