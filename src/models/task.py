"""Task and Operation abstractions for multi-task learning.

A Task defines a computational path through a shared module pool. Each Task
has an ordered sequence of Operations that route data through specific modules,
forming a dynamic computation graph. Multiple tasks can share modules by
referencing the same module names in their module pools.

Based on Snorkel's classification task module.
"""

import logging
from functools import partial
from typing import Callable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from src.utils.scorer import Scorer

logger = logging.getLogger(__name__)


class Operation:
    """A single forward-pass operation within a Task's computation graph.

    An Operation specifies which module to execute and where its inputs come
    from. Inputs can reference raw data fields (via "_input_") or outputs of
    previous operations in the sequence.

    Parameters
    ----------
    module_name
        Name of the module in the shared module pool to execute
    inputs
        Input sources as field names or (operation_name, key) tuples.
        Use "_input_" to reference the original model input.
    name
        Optional operation name (defaults to module_name)

    Examples
    --------
    >>> op1 = Operation(module_name="linear1", inputs=[("_input_", "input_data")])
    >>> op2 = Operation(module_name="linear2", inputs=["linear1"])
    >>> sequence = [op1, op2]
    """

    def __init__(
        self,
        module_name: str,
        inputs: Sequence[Union[str, Tuple[str, str]]],
        name: Optional[str] = None,
    ) -> None:
        self.name = name or module_name
        self.module_name = module_name
        self.inputs = inputs

    def __repr__(self) -> str:
        return (
            f"Operation(name={self.name}, "
            f"module_name={self.module_name}, "
            f"inputs={self.inputs})"
        )


class Task:
    """A named task with its own computation path, loss, and scorer.

    Each Task encapsulates:
    - A module pool (shared or task-specific PyTorch modules)
    - An operation sequence defining the forward pass
    - A loss function for training
    - An output function for converting logits to probabilities
    - A scorer for evaluation metrics

    Parameters
    ----------
    name
        Unique task identifier (must match Y_dict keys in the dataset)
    module_pool
        ModuleDict of PyTorch modules; modules with the same name across
        tasks will be shared in the MultitaskClassifier
    op_sequence
        Ordered list of Operations defining the forward pass
    scorer
        Scorer instance for computing evaluation metrics
    loss_func
        Loss function (defaults to F.cross_entropy). Use
        cross_entropy_with_probs for probabilistic labels.
    output_func
        Function to convert logits to outputs (defaults to softmax)
    """

    def __init__(
        self,
        name: str,
        module_pool: nn.ModuleDict,
        op_sequence: Sequence[Operation],
        scorer: Optional[Scorer] = None,
        loss_func: Optional[Callable[..., torch.Tensor]] = None,
        output_func: Optional[Callable[..., torch.Tensor]] = None,
    ) -> None:
        self.name = name
        self.module_pool = module_pool
        self.op_sequence = op_sequence
        self.loss_func = loss_func or F.cross_entropy
        self.output_func = output_func or partial(F.softmax, dim=1)
        self.scorer = scorer or Scorer(metrics=["accuracy"])

        logger.info(f"Created task: {self.name}")

    def __repr__(self) -> str:
        return f"Task(name={self.name})"
