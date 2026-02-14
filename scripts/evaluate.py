#!/usr/bin/env python3
"""Evaluate a trained MultitaskClassifier on test data.

Loads a saved model and evaluates it on synthetic or custom test data,
reporting per-task metrics.

Usage:
    python scripts/evaluate.py --config config/default.yaml --model-path checkpoints/best_model.pt
    python scripts/evaluate.py --help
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.synthetic import create_dataloaders
from src.models.task import Operation, Task
from src.models.loss import cross_entropy_with_probs
from src.models.multitask_classifier import MultitaskClassifier
from src.utils.scorer import Scorer
from src.utils.config import load_config, get_task_configs
from src.utils.helpers import probs_to_preds

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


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
        "--model-path",
        type=str,
        required=True,
        help="Path to saved model state dict (.pt file)",
    )
    parser.add_argument(
        "--as-dataframe",
        action="store_true",
        help="Print metrics as a formatted DataFrame",
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)
    task_configs = get_task_configs(config)
    data_config = config.get("data", {})
    model_config = config.get("model", {})

    feature_dim = data_config.get("feature_dim", 10)
    hidden_dim = model_config.get("hidden_dim", 64)
    dropout = model_config.get("dropout", 0.1)

    # Rebuild model architecture (must match saved model)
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

        head = nn.Linear(hidden_dim, n_classes)
        module_pool = nn.ModuleDict({
            "body": body,
            f"head_{task_name}": head,
        })
        op_sequence = [
            Operation(module_name="body", inputs=[("_input_", "input_data")]),
            Operation(module_name=f"head_{task_name}", inputs=["body"]),
        ]
        task = Task(
            name=task_name,
            module_pool=module_pool,
            op_sequence=op_sequence,
            scorer=Scorer(metrics=metrics),
            output_func=partial(F.softmax, dim=1),
        )
        tasks.append(task)

    model = MultitaskClassifier(tasks=tasks, name="MultitaskEval")

    # Load saved weights
    logger.info(f"Loading model from {args.model_path}")
    model.load(args.model_path)

    # Create test data
    dataloaders = create_dataloaders(
        n_train=0,
        n_valid=0,
        n_test=data_config.get("n_test", 200),
        feature_dim=feature_dim,
        task_configs=task_configs,
        batch_size=data_config.get("batch_size", 32),
    )
    test_dataloaders = [dl for dl in dataloaders if dl.dataset.split == "test"]

    if not test_dataloaders:
        logger.error("No test dataloaders found")
        sys.exit(1)

    # Score
    if args.as_dataframe:
        result = model.score(test_dataloaders, as_dataframe=True)
        print(result.to_string(index=False))
    else:
        result = model.score(test_dataloaders)
        logger.info("Test Metrics:")
        for metric_name, metric_value in result.items():
            logger.info(f"  {metric_name}: {metric_value:.4f}")

    # Also get predictions
    for dl in test_dataloaders:
        predictions = model.predict(dl, return_preds=True)
        for task_name in predictions["golds"]:
            golds = predictions["golds"][task_name]
            preds = predictions["preds"][task_name]
            probs = predictions["probs"][task_name]
            logger.info(
                f"Task '{task_name}': {len(golds)} examples, "
                f"pred distribution: {torch.unique(preds, return_counts=True)}"
            )


if __name__ == "__main__":
    main()
