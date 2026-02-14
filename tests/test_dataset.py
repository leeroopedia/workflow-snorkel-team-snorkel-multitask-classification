"""Tests for DictDataset and DictDataLoader."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch

from src.data.dataset import DictDataset, DictDataLoader


def test_dict_dataset_creation():
    """Test basic DictDataset creation."""
    X_dict = {"input_data": torch.randn(10, 5)}
    Y_dict = {"task_a": torch.randint(0, 2, (10,))}
    ds = DictDataset(name="test", split="train", X_dict=X_dict, Y_dict=Y_dict)
    assert len(ds) == 10
    assert ds.name == "test"
    assert ds.split == "train"


def test_dict_dataset_getitem():
    """Test indexing into a DictDataset."""
    X = torch.randn(5, 3)
    Y = torch.randint(0, 2, (5,))
    ds = DictDataset(
        name="test", split="train",
        X_dict={"features": X}, Y_dict={"task": Y}
    )
    x, y = ds[0]
    assert "features" in x
    assert "task" in y
    assert x["features"].shape == (3,)


def test_dict_dataset_from_tensors():
    """Test the from_tensors class method."""
    X = torch.randn(20, 8)
    Y = torch.randint(0, 3, (20,))
    ds = DictDataset.from_tensors(X, Y, split="test")
    assert len(ds) == 20
    assert "input_data" in ds.X_dict
    assert "task" in ds.Y_dict


def test_dict_dataset_rejects_non_tensor_labels():
    """Test that non-tensor labels raise ValueError."""
    with pytest.raises(ValueError, match="should be torch.Tensor"):
        DictDataset(
            name="test", split="train",
            X_dict={"x": torch.randn(5, 3)},
            Y_dict={"task": [0, 1, 0, 1, 0]},
        )


def test_dict_dataloader():
    """Test DictDataLoader batching."""
    X = torch.randn(16, 4)
    Y = torch.randint(0, 2, (16,))
    ds = DictDataset(
        name="test", split="train",
        X_dict={"input_data": X}, Y_dict={"task": Y}
    )
    dl = DictDataLoader(ds, batch_size=8, shuffle=False)
    batches = list(dl)
    assert len(batches) == 2
    x_batch, y_batch = batches[0]
    assert x_batch["input_data"].shape == (8, 4)
    assert y_batch["task"].shape == (8,)


def test_dict_dataset_multitask():
    """Test DictDataset with multiple tasks."""
    X = torch.randn(10, 6)
    Y_a = torch.randint(0, 2, (10,))
    Y_b = torch.randint(0, 3, (10,))
    ds = DictDataset(
        name="test", split="train",
        X_dict={"input_data": X},
        Y_dict={"task_a": Y_a, "task_b": Y_b},
    )
    assert len(ds) == 10
    x, y = ds[0]
    assert "task_a" in y
    assert "task_b" in y
