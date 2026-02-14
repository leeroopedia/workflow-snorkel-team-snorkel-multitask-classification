"""Trainer for MultitaskClassifier models.

Orchestrates the multi-task training loop with configurable batch scheduling,
checkpointing, learning rate scheduling, and gradient clipping. Supports
training on multiple tasks simultaneously with shuffled or sequential batch
ordering.

Based on Snorkel's Trainer class.
"""

import logging
import os
from collections import defaultdict
from typing import Any, DefaultDict, Dict, List, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from src.data.dataset import DictDataLoader
from src.models.multitask_classifier import MultitaskClassifier

logger = logging.getLogger(__name__)

Metrics = Dict[str, float]


class Trainer:
    """Training loop for MultitaskClassifier.

    Manages the full training process including optimization, loss computation,
    gradient clipping, evaluation, and optional checkpointing.

    Parameters
    ----------
    n_epochs
        Number of training epochs
    lr
        Learning rate
    l2
        L2 regularization (weight decay)
    grad_clip
        Maximum gradient norm for clipping (0 to disable)
    optimizer
        Optimizer name: "sgd", "adam", or "adamax"
    lr_scheduler
        LR scheduler: "constant", "linear", "exponential", or "step"
    batch_scheduler
        Batch ordering: "shuffled" or "sequential"
    progress_bar
        Whether to display a tqdm progress bar
    train_split
        Name of the training data split
    valid_split
        Name of the validation data split
    test_split
        Name of the test data split
    checkpointing
        Whether to save model checkpoints
    checkpoint_dir
        Directory for saving checkpoints
    log_every
        Evaluate on validation set every N batches (0 = end of epoch only)
    """

    def __init__(
        self,
        n_epochs: int = 1,
        lr: float = 0.01,
        l2: float = 0.0,
        grad_clip: float = 1.0,
        optimizer: str = "adam",
        lr_scheduler: str = "constant",
        batch_scheduler: str = "shuffled",
        progress_bar: bool = True,
        train_split: str = "train",
        valid_split: str = "valid",
        test_split: str = "test",
        checkpointing: bool = False,
        checkpoint_dir: str = "./checkpoints",
        log_every: int = 0,
    ) -> None:
        self.n_epochs = n_epochs
        self.lr = lr
        self.l2 = l2
        self.grad_clip = grad_clip
        self.optimizer_name = optimizer
        self.lr_scheduler_name = lr_scheduler
        self.batch_scheduler_name = batch_scheduler
        self.progress_bar = progress_bar
        self.train_split = train_split
        self.valid_split = valid_split
        self.test_split = test_split
        self.checkpointing = checkpointing
        self.checkpoint_dir = checkpoint_dir
        self.log_every = log_every

    def fit(
        self, model: MultitaskClassifier, dataloaders: List[DictDataLoader]
    ) -> Dict[str, List[float]]:
        """Train the MultitaskClassifier.

        Parameters
        ----------
        model
            The multi-task model to train
        dataloaders
            List of DictDataLoaders with train/valid/test splits

        Returns
        -------
        Dict[str, List[float]]
            Training history mapping metric names to lists of values per epoch
        """
        # Separate dataloaders by split
        train_dataloaders = [
            dl for dl in dataloaders
            if dl.dataset.split == self.train_split
        ]
        valid_dataloaders = [
            dl for dl in dataloaders
            if dl.dataset.split == self.valid_split
        ]

        if not train_dataloaders:
            raise ValueError(
                f"No dataloaders found with split='{self.train_split}'"
            )

        # Set up optimizer
        optimizer = self._create_optimizer(model)

        # Set up LR scheduler
        n_batches_per_epoch = sum(len(dl) for dl in train_dataloaders)
        lr_scheduler = self._create_lr_scheduler(
            optimizer, n_batches_per_epoch
        )

        # Checkpointing setup
        if self.checkpointing:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            best_valid_metric = -float("inf")

        # Training history
        history: Dict[str, List[float]] = defaultdict(list)

        logger.info(
            f"Starting training: {self.n_epochs} epochs, "
            f"lr={self.lr}, optimizer={self.optimizer_name}"
        )

        for epoch in range(self.n_epochs):
            model.train()
            running_losses: DefaultDict[str, float] = defaultdict(float)
            running_counts: DefaultDict[str, float] = defaultdict(float)

            # Build batch list from all training dataloaders
            all_batches = []
            for dl in train_dataloaders:
                for batch in dl:
                    all_batches.append((batch, dl))

            # Shuffle batches if configured
            if self.batch_scheduler_name == "shuffled":
                import random
                random.shuffle(all_batches)

            batches_iter = tqdm(
                all_batches,
                total=len(all_batches),
                disable=(not self.progress_bar),
                desc=f"Epoch {epoch}",
            )

            for (X_dict, Y_dict), dataloader in batches_iter:
                optimizer.zero_grad()

                loss_dict, count_dict = model.calculate_loss(X_dict, Y_dict)

                # Track running losses
                for task_name in loss_dict:
                    identifier = f"{task_name}/{dataloader.dataset.name}/{dataloader.dataset.split}/loss"
                    running_losses[identifier] += (
                        loss_dict[task_name].item() * count_dict[task_name]
                    )
                    running_counts[task_name] += count_dict[task_name]

                if not loss_dict:
                    continue

                # Compute total loss and backpropagate
                loss = torch.stack(list(loss_dict.values())).sum()
                loss.backward()

                # Gradient clipping
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), self.grad_clip
                    )

                optimizer.step()

                if lr_scheduler is not None:
                    lr_scheduler.step()

            # Aggregate epoch training loss
            total_loss = sum(running_losses.values())
            total_count = sum(running_counts.values())
            epoch_loss = total_loss / total_count if total_count > 0 else 0.0
            history["train/loss"].append(epoch_loss)
            logger.info(f"Epoch {epoch}: train_loss={epoch_loss:.4f}")

            # Validation evaluation
            if valid_dataloaders:
                valid_metrics = model.score(valid_dataloaders)
                for metric_name, metric_value in valid_metrics.items():
                    history[metric_name].append(metric_value)

                logger.info(f"Epoch {epoch}: valid_metrics={valid_metrics}")

                # Checkpointing
                if self.checkpointing and valid_metrics:
                    first_metric = next(iter(valid_metrics.values()))
                    if first_metric > best_valid_metric:
                        best_valid_metric = first_metric
                        path = os.path.join(
                            self.checkpoint_dir, "best_model.pt"
                        )
                        model.save(path)
                        logger.info(
                            f"Saved best model (metric={first_metric:.4f})"
                        )

        logger.info("Training complete!")
        return dict(history)

    def _create_optimizer(self, model: nn.Module) -> optim.Optimizer:
        """Create the optimizer based on configuration."""
        parameters = filter(lambda p: p.requires_grad, model.parameters())

        if self.optimizer_name == "sgd":
            return optim.SGD(
                parameters, lr=self.lr, weight_decay=self.l2, momentum=0.9
            )
        elif self.optimizer_name == "adam":
            return optim.Adam(
                parameters, lr=self.lr, weight_decay=self.l2
            )
        elif self.optimizer_name == "adamax":
            return optim.Adamax(
                parameters, lr=self.lr, weight_decay=self.l2
            )
        else:
            raise ValueError(f"Unknown optimizer: '{self.optimizer_name}'")

    def _create_lr_scheduler(
        self,
        optimizer: optim.Optimizer,
        n_batches_per_epoch: int,
    ) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Create the learning rate scheduler."""
        total_steps = n_batches_per_epoch * self.n_epochs

        if self.lr_scheduler_name == "constant":
            return None
        elif self.lr_scheduler_name == "linear":
            return optim.lr_scheduler.LambdaLR(
                optimizer, lambda step: max(0.0, (total_steps - step) / total_steps)
            )
        elif self.lr_scheduler_name == "exponential":
            return optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
        elif self.lr_scheduler_name == "step":
            return optim.lr_scheduler.StepLR(
                optimizer, step_size=n_batches_per_epoch, gamma=0.5
            )
        else:
            raise ValueError(
                f"Unknown lr_scheduler: '{self.lr_scheduler_name}'"
            )
