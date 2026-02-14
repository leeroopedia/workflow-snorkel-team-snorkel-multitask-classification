#!/usr/bin/env python3
"""Train a multi-task classifier using Snorkel's task graph architecture.

This script runs the full Multitask Classification workflow:
1. Prepare DictDatasets (with synthetic or user-provided data)
2. Define Tasks and Operations (shared body, per-task heads)
3. Build MultitaskClassifier
4. Configure and run training
5. Evaluate and report metrics

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --epochs 20 --lr 0.001
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from functools import partial
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import DictDataLoader
from src.data.synthetic import create_dataloaders
from src.models.task import Operation, Task
from src.models.loss import cross_entropy_with_probs
from src.models.multitask_classifier import MultitaskClassifier
from src.training.trainer import Trainer
from src.utils.scorer import Scorer
from src.utils.config import load_config, get_task_configs, get_training_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_tasks(
    feature_dim: int,
    hidden_dim: int,
    dropout: float,
    task_configs: List[Dict],
    use_soft_labels: bool = False,
) -> List[Task]:
    """Build Task objects with a shared body and per-task classification heads.

    The shared body is a two-layer MLP that produces a hidden representation.
    Each task gets its own linear classification head on top of the shared body.

    Parameters
    ----------
    feature_dim
        Input feature dimensionality
    hidden_dim
        Hidden layer dimensionality in the shared body
    dropout
        Dropout probability in the shared body
    task_configs
        List of task configs with 'name', 'n_classes', and 'metrics'
    use_soft_labels
        If True, use cross_entropy_with_probs as the loss function

    Returns
    -------
    List[Task]
        Configured Task objects ready for MultitaskClassifier
    """
    # Shared body network
    body = nn.Sequential(
        nn.Linear(feature_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
    )

    tasks = []
    for task_cfg in task_configs:
        task_name = task_cfg["name"]
        n_classes = task_cfg.get("n_classes", 2)
        metrics = task_cfg.get("metrics", ["accuracy"])

        # Per-task classification head
        head = nn.Linear(hidden_dim, n_classes)

        # Module pool: shared body + task-specific head
        module_pool = nn.ModuleDict({
            "body": body,
            f"head_{task_name}": head,
        })

        # Operation sequence: body -> head
        op_sequence = [
            Operation(
                module_name="body",
                inputs=[("_input_", "input_data")],
            ),
            Operation(
                module_name=f"head_{task_name}",
                inputs=["body"],
            ),
        ]

        # Loss function
        loss_func = cross_entropy_with_probs if use_soft_labels else F.cross_entropy

        task = Task(
            name=task_name,
            module_pool=module_pool,
            op_sequence=op_sequence,
            scorer=Scorer(metrics=metrics),
            loss_func=loss_func,
            output_func=partial(F.softmax, dim=1),
        )
        tasks.append(task)

    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size",
    )
    parser.add_argument(
        "--soft-labels",
        action="store_true",
        help="Use probabilistic (soft) labels for training",
    )
    parser.add_argument(
        "--checkpoint",
        action="store_true",
        help="Enable model checkpointing",
    )
    parser.add_argument(
        "--save-model",
        type=str,
        default=None,
        help="Path to save the final trained model",
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)
    task_configs = get_task_configs(config)
    training_config = get_training_config(config)
    data_config = config.get("data", {})
    model_config = config.get("model", {})

    # Apply CLI overrides
    if args.epochs is not None:
        training_config["n_epochs"] = args.epochs
    if args.lr is not None:
        training_config["lr"] = args.lr
    if args.batch_size is not None:
        data_config["batch_size"] = args.batch_size
    if args.soft_labels:
        data_config["use_soft_labels"] = True
    if args.checkpoint:
        training_config["checkpointing"] = True

    use_soft_labels = data_config.get("use_soft_labels", False)

    # ========== Step 1: Prepare DictDatasets ==========
    logger.info("Step 1: Preparing DictDatasets...")
    dataloaders = create_dataloaders(
        n_train=data_config.get("n_train", 1000),
        n_valid=data_config.get("n_valid", 200),
        n_test=data_config.get("n_test", 200),
        feature_dim=data_config.get("feature_dim", 10),
        task_configs=task_configs,
        batch_size=data_config.get("batch_size", 32),
        use_soft_labels=use_soft_labels,
    )
    logger.info(f"Created {len(dataloaders)} dataloaders")

    # ========== Step 2: Define Tasks and Operations ==========
    logger.info("Step 2: Defining tasks and operations...")
    tasks = build_tasks(
        feature_dim=data_config.get("feature_dim", 10),
        hidden_dim=model_config.get("hidden_dim", 64),
        dropout=model_config.get("dropout", 0.1),
        task_configs=task_configs,
        use_soft_labels=use_soft_labels,
    )
    logger.info(f"Defined {len(tasks)} tasks: {[t.name for t in tasks]}")

    # ========== Step 3: Build MultitaskClassifier ==========
    logger.info("Step 3: Building MultitaskClassifier...")
    model = MultitaskClassifier(tasks=tasks, name="MultitaskDemo")
    logger.info(f"Model: {model}")

    # ========== Step 4: Configure and Run Training ==========
    logger.info("Step 4: Training...")
    trainer = Trainer(
        n_epochs=training_config.get("n_epochs", 10),
        lr=training_config.get("lr", 0.001),
        l2=training_config.get("l2", 0.0),
        grad_clip=training_config.get("grad_clip", 1.0),
        optimizer=training_config.get("optimizer", "adam"),
        lr_scheduler=training_config.get("lr_scheduler", "constant"),
        batch_scheduler=training_config.get("batch_scheduler", "shuffled"),
        progress_bar=training_config.get("progress_bar", True),
        checkpointing=training_config.get("checkpointing", False),
        checkpoint_dir=training_config.get("checkpoint_dir", "./checkpoints"),
    )
    history = trainer.fit(model=model, dataloaders=dataloaders)

    # ========== Step 5: Evaluate and Predict ==========
    logger.info("Step 5: Evaluating on test set...")
    test_dataloaders = [
        dl for dl in dataloaders if dl.dataset.split == "test"
    ]
    if test_dataloaders:
        test_metrics = model.score(test_dataloaders)
        logger.info("Test Metrics:")
        for metric_name, metric_value in test_metrics.items():
            logger.info(f"  {metric_name}: {metric_value:.4f}")

        # Also show as DataFrame
        test_df = model.score(test_dataloaders, as_dataframe=True)
        logger.info(f"\n{test_df.to_string(index=False)}")

    # Save model if requested
    if args.save_model:
        model.save(args.save_model)
        logger.info(f"Model saved to {args.save_model}")

    logger.info("Workflow complete!")


if __name__ == "__main__":
    main()
