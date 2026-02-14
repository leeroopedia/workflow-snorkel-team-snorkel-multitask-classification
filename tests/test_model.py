"""Tests for Task, Operation, and MultitaskClassifier."""

import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.task import Operation, Task
from src.models.multitask_classifier import MultitaskClassifier
from src.models.loss import cross_entropy_with_probs
from src.utils.scorer import Scorer


def _make_simple_task(name: str = "task_a", input_dim: int = 4, n_classes: int = 2):
    """Create a minimal task for testing."""
    module_pool = nn.ModuleDict({
        "body": nn.Linear(input_dim, 8),
        f"head_{name}": nn.Linear(8, n_classes),
    })
    op_sequence = [
        Operation(module_name="body", inputs=[("_input_", "input_data")]),
        Operation(module_name=f"head_{name}", inputs=["body"]),
    ]
    return Task(
        name=name,
        module_pool=module_pool,
        op_sequence=op_sequence,
        scorer=Scorer(metrics=["accuracy"]),
    )


def test_operation_creation():
    """Test Operation instantiation."""
    op = Operation(module_name="linear1", inputs=["prev_op"])
    assert op.name == "linear1"
    assert op.module_name == "linear1"


def test_operation_custom_name():
    """Test Operation with custom name."""
    op = Operation(module_name="linear", inputs=["x"], name="my_op")
    assert op.name == "my_op"


def test_task_creation():
    """Test Task creation with default functions."""
    task = _make_simple_task()
    assert task.name == "task_a"
    assert task.loss_func is F.cross_entropy
    assert len(task.op_sequence) == 2


def test_multitask_classifier_single_task():
    """Test MultitaskClassifier with a single task."""
    task = _make_simple_task()
    model = MultitaskClassifier(tasks=[task])
    assert "task_a" in model.task_names
    assert "body" in model.module_pool
    assert "head_task_a" in model.module_pool


def test_multitask_classifier_forward():
    """Test forward pass through MultitaskClassifier."""
    task = _make_simple_task()
    model = MultitaskClassifier(tasks=[task])
    X_dict = {"input_data": torch.randn(4, 4)}
    outputs = model.forward(X_dict, task_names=["task_a"])
    assert f"head_task_a" in outputs


def test_multitask_classifier_two_tasks():
    """Test MultitaskClassifier with two tasks sharing a body."""
    task_a = _make_simple_task("task_a")
    task_b = _make_simple_task("task_b")
    model = MultitaskClassifier(tasks=[task_a, task_b])
    assert "task_a" in model.task_names
    assert "task_b" in model.task_names
    # Body should be shared
    assert "body" in model.module_pool


def test_multitask_classifier_duplicate_task_raises():
    """Test that duplicate task names raise ValueError."""
    task_a = _make_simple_task("task_a")
    task_a_dup = _make_simple_task("task_a")
    with pytest.raises(ValueError, match="Duplicate task name"):
        MultitaskClassifier(tasks=[task_a, task_a_dup])


def test_calculate_loss():
    """Test loss computation."""
    task = _make_simple_task()
    model = MultitaskClassifier(tasks=[task])
    X_dict = {"input_data": torch.randn(4, 4)}
    Y_dict = {"task_a": torch.randint(0, 2, (4,))}
    loss_dict, count_dict = model.calculate_loss(X_dict, Y_dict)
    assert "task_a" in loss_dict
    assert loss_dict["task_a"].item() > 0


def test_cross_entropy_with_probs():
    """Test soft-label cross entropy."""
    logits = torch.randn(4, 3)
    soft_labels = torch.tensor([
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
        [0.33, 0.33, 0.34],
    ])
    loss = cross_entropy_with_probs(logits, soft_labels)
    assert loss.shape == ()
    assert loss.item() > 0


def test_cross_entropy_with_probs_reduction():
    """Test different reduction modes."""
    logits = torch.randn(4, 2)
    labels = torch.tensor([[0.9, 0.1], [0.1, 0.9], [0.5, 0.5], [0.7, 0.3]])

    loss_none = cross_entropy_with_probs(logits, labels, reduction="none")
    assert loss_none.shape == (4,)

    loss_sum = cross_entropy_with_probs(logits, labels, reduction="sum")
    assert loss_sum.shape == ()

    with pytest.raises(ValueError):
        cross_entropy_with_probs(logits, labels, reduction="invalid")
