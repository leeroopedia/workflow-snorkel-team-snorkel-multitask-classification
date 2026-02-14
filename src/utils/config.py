"""Configuration loading and validation utilities.

Loads YAML configuration files and provides typed access to workflow
parameters.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Parameters
    ----------
    config_path
        Path to a .yaml configuration file

    Returns
    -------
    Dict[str, Any]
        Parsed configuration dictionary

    Raises
    ------
    FileNotFoundError
        If the config file does not exist
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    logger.info(f"Loaded config from {config_path}")
    return config


def get_task_configs(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract task configurations from the loaded config.

    Parameters
    ----------
    config
        Full configuration dictionary

    Returns
    -------
    List[Dict[str, Any]]
        List of task configuration dicts
    """
    return config.get("tasks", [{"name": "task", "n_classes": 2, "metrics": ["accuracy"]}])


def get_training_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract training hyperparameters from the loaded config.

    Parameters
    ----------
    config
        Full configuration dictionary

    Returns
    -------
    Dict[str, Any]
        Training configuration dict with defaults applied
    """
    defaults = {
        "n_epochs": 1,
        "lr": 0.01,
        "l2": 0.0,
        "grad_clip": 1.0,
        "optimizer": "adam",
        "lr_scheduler": "constant",
        "batch_scheduler": "shuffled",
        "progress_bar": True,
        "checkpointing": False,
        "checkpoint_dir": "./checkpoints",
    }
    training = config.get("training", {})
    for key, default in defaults.items():
        training.setdefault(key, default)
    return training
