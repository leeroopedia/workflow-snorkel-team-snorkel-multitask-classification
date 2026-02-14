"""MultitaskClassifier: a multi-task neural network built from Task definitions.

The classifier merges module pools from all tasks into a single shared pool,
then executes each task's operation sequence during forward passes. Modules
with the same name across tasks are shared automatically. Supports multi-device
execution, save/load, scoring, and prediction.

Based on Snorkel's MultitaskClassifier.
"""

import logging
import os
from collections import defaultdict
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data.dataset import DictDataLoader
from src.utils.scorer import Scorer
from src.utils.helpers import probs_to_preds, move_to_device, metrics_dict_to_dataframe

from .task import Operation, Task

logger = logging.getLogger(__name__)

OutputDict = Dict[str, Union[Any, Mapping[str, Any]]]


class MultitaskClassifier(nn.Module):
    """A classifier built from one or more Tasks for multi-task learning.

    Merges module pools from all provided tasks into a single shared pool.
    During forward passes, each task's operation sequence routes data through
    the appropriate modules. Modules with identical names across tasks are
    shared (stored once), enabling flexible weight sharing.

    Parameters
    ----------
    tasks
        List of Task objects defining the multi-task model
    name
        Optional classifier name for logging
    device
        GPU device index (-1 for CPU)
    dataparallel
        Whether to wrap modules with DataParallel

    Attributes
    ----------
    module_pool
        Merged ModuleDict containing all unique modules
    task_names
        Set of task names in this model
    op_sequences
        Mapping from task name to its operation sequence
    loss_funcs
        Mapping from task name to loss function
    output_funcs
        Mapping from task name to output function
    scorers
        Mapping from task name to scorer
    """

    def __init__(
        self,
        tasks: List[Task],
        name: Optional[str] = None,
        device: int = -1,
        dataparallel: bool = False,
    ) -> None:
        super().__init__()
        self.name = name or type(self).__name__
        self.device_setting = device
        self.use_dataparallel = dataparallel

        # Initialize model attributes
        self.module_pool = nn.ModuleDict()
        self.task_names: Set[str] = set()
        self.op_sequences: Dict[str, Sequence[Operation]] = {}
        self.loss_funcs: Dict[str, Callable[..., torch.Tensor]] = {}
        self.output_funcs: Dict[str, Callable[..., torch.Tensor]] = {}
        self.scorers: Dict[str, Scorer] = {}

        # Build network from tasks
        self._build_network(tasks)

        # Log summary
        all_ops = [op.name for t in tasks for op in t.op_sequence]
        unique_ops = set(all_ops)
        all_mods = [mod_name for t in tasks for mod_name in t.module_pool]
        unique_mods = set(all_mods)
        logger.info(
            f"Created multi-task model '{self.name}' with "
            f"tasks={self.task_names}, "
            f"{len(unique_ops)} operations ({len(all_ops) - len(unique_ops)} shared), "
            f"{len(unique_mods)} modules ({len(all_mods) - len(unique_mods)} shared)"
        )

        self._move_to_device()

    def __repr__(self) -> str:
        return f"MultitaskClassifier(name={self.name}, tasks={self.task_names})"

    def _build_network(self, tasks: List[Task]) -> None:
        """Register all tasks and merge their module pools."""
        for task in tasks:
            if not isinstance(task, Task):
                raise ValueError(f"Expected Task, got {type(task)}")
            if task.name in self.task_names:
                raise ValueError(
                    f"Duplicate task name '{task.name}'. Each task must have a unique name."
                )
            self._add_task(task)

    def _add_task(self, task: Task) -> None:
        """Add a single task to the classifier."""
        for key in task.module_pool.keys():
            if key in self.module_pool:
                # Share the existing module
                task.module_pool[key] = self.module_pool[key]
            else:
                self.module_pool[key] = task.module_pool[key]

        self.task_names.add(task.name)
        self.op_sequences[task.name] = task.op_sequence
        self.loss_funcs[task.name] = task.loss_func
        self.output_funcs[task.name] = task.output_func
        self.scorers[task.name] = task.scorer

    def forward(
        self, X_dict: Dict[str, Any], task_names: Iterable[str]
    ) -> OutputDict:
        """Execute the forward pass for the specified tasks.

        Parameters
        ----------
        X_dict
            Input data fields
        task_names
            Names of tasks to run forward passes for

        Returns
        -------
        OutputDict
            Mapping from operation names to their outputs

        Raises
        ------
        ValueError
            If an operation fails to execute
        """
        X_dict_moved = move_to_device(X_dict, self.device_setting)
        outputs: OutputDict = {"_input_": X_dict_moved}

        for task_name in task_names:
            op_sequence = self.op_sequences[task_name]

            for operation in op_sequence:
                if operation.name in outputs:
                    continue

                try:
                    if operation.inputs:
                        inputs = []
                        for op_input in operation.inputs:
                            if isinstance(op_input, tuple):
                                op_name, field_key = op_input
                                inputs.append(outputs[op_name][field_key])
                            else:
                                inputs.append(outputs[op_input])
                        output = self.module_pool[operation.module_name](*inputs)
                    else:
                        output = self.module_pool[operation.module_name](outputs)
                except Exception as e:
                    raise ValueError(
                        f"Operation {operation} failed: {repr(e)}"
                    )

                outputs[operation.name] = output

        return outputs

    def calculate_loss(
        self, X_dict: Dict[str, Any], Y_dict: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        """Compute per-task losses for a batch.

        Parameters
        ----------
        X_dict
            Input data fields
        Y_dict
            Mapping from task/label names to label tensors

        Returns
        -------
        Tuple[Dict[str, torch.Tensor], Dict[str, float]]
            Per-task loss tensors and example counts
        """
        loss_dict: Dict[str, torch.Tensor] = {}
        count_dict: Dict[str, float] = {}

        labels_to_tasks = self._get_labels_to_tasks(Y_dict.keys())
        outputs = self.forward(X_dict, task_names=labels_to_tasks.values())

        for label_name, task_name in labels_to_tasks.items():
            Y = Y_dict[label_name]

            # Identify active (non-abstain) examples
            if len(Y.size()) == 1:
                active = Y.detach() != -1
            else:
                active = torch.any(Y.detach() != -1, dim=1)

            if active.any():
                count_dict[label_name] = active.sum().item()
                inputs = outputs[self.op_sequences[task_name][-1].name]

                if not active.all() and isinstance(inputs, torch.Tensor):
                    inputs = inputs[active]
                    Y = Y[active]

                loss_dict[label_name] = self.loss_funcs[task_name](
                    inputs, move_to_device(Y, self.device_setting)
                )

        return loss_dict, count_dict

    @torch.no_grad()
    def _calculate_probs(
        self, X_dict: Dict[str, Any], task_names: Iterable[str]
    ) -> Dict[str, np.ndarray]:
        """Compute output probabilities for each task."""
        self.eval()
        prob_dict = {}
        outputs = self.forward(X_dict, task_names)

        for task_name in task_names:
            inputs = outputs[self.op_sequences[task_name][-1].name]
            prob_dict[task_name] = self.output_funcs[task_name](inputs).cpu().numpy()

        return prob_dict

    @torch.no_grad()
    def predict(
        self,
        dataloader: DictDataLoader,
        return_preds: bool = False,
        remap_labels: Optional[Dict[str, Optional[str]]] = None,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """Generate predictions for all tasks on the given data.

        Parameters
        ----------
        dataloader
            Data to predict on
        return_preds
            If True, include hard predictions alongside probabilities
        remap_labels
            Optional label-to-task remapping

        Returns
        -------
        Dict[str, Dict[str, torch.Tensor]]
            Dictionary with 'golds', 'probs', and optionally 'preds'
        """
        self.eval()
        remap_labels = remap_labels or {}

        gold_dict_list: Dict[str, List[np.ndarray]] = defaultdict(list)
        prob_dict_list: Dict[str, List[np.ndarray]] = defaultdict(list)

        labels_to_tasks = self._get_labels_to_tasks(
            label_names=dataloader.dataset.Y_dict.keys(),
            remap_labels=remap_labels,
        )

        for X_batch_dict, Y_batch_dict in dataloader:
            prob_batch_dict = self._calculate_probs(
                X_batch_dict, labels_to_tasks.values()
            )
            for label_name, task_name in labels_to_tasks.items():
                Y = Y_batch_dict[label_name]
                prob_dict_list[label_name].extend(prob_batch_dict[task_name])
                gold_dict_list[label_name].extend(Y.cpu().numpy())

        gold_dict: Dict[str, torch.Tensor] = {}
        prob_dict: Dict[str, torch.Tensor] = {}

        for task_name in gold_dict_list:
            gold_dict[task_name] = torch.Tensor(np.array(gold_dict_list[task_name]))
            prob_dict[task_name] = torch.Tensor(np.array(prob_dict_list[task_name]))

        results: Dict[str, Dict[str, torch.Tensor]] = {
            "golds": gold_dict,
            "probs": prob_dict,
        }

        if return_preds:
            pred_dict: Dict[str, torch.Tensor] = {}
            for task_name, probs in prob_dict.items():
                pred_dict[task_name] = torch.Tensor(probs_to_preds(probs.numpy()))
            results["preds"] = pred_dict

        return results

    @torch.no_grad()
    def score(
        self,
        dataloaders: List[DictDataLoader],
        remap_labels: Optional[Dict[str, Optional[str]]] = None,
        as_dataframe: bool = False,
    ) -> Union[Dict[str, float], pd.DataFrame]:
        """Evaluate the model across all tasks and dataloaders.

        Parameters
        ----------
        dataloaders
            List of dataloaders to evaluate on
        remap_labels
            Optional label-to-task remapping
        as_dataframe
            If True, return results as a pandas DataFrame

        Returns
        -------
        Union[Dict[str, float], pd.DataFrame]
            Metrics keyed by "task/dataset/split/metric"
        """
        self.eval()
        remap_labels = remap_labels or {}
        metric_score_dict: Dict[str, float] = {}

        for dataloader in dataloaders:
            Y_dict = dataloader.dataset.Y_dict
            labels_to_tasks = self._get_labels_to_tasks(
                label_names=Y_dict.keys(), remap_labels=remap_labels
            )

            results = self.predict(
                dataloader, return_preds=True, remap_labels=remap_labels
            )

            for label_name, task_name in labels_to_tasks.items():
                metric_scores = self.scorers[task_name].score(
                    golds=results["golds"][label_name].numpy(),
                    preds=results["preds"][label_name].numpy(),
                    probs=results["probs"][label_name].numpy(),
                )

                for metric_name, metric_value in metric_scores.items():
                    identifier = "/".join([
                        label_name,
                        dataloader.dataset.name,
                        dataloader.dataset.split,
                        metric_name,
                    ])
                    metric_score_dict[identifier] = metric_value

        if as_dataframe:
            return metrics_dict_to_dataframe(metric_score_dict)

        return metric_score_dict

    def _get_labels_to_tasks(
        self,
        label_names: Iterable[str],
        remap_labels: Optional[Dict[str, Optional[str]]] = None,
    ) -> Dict[str, str]:
        """Map label names to their corresponding task names."""
        remap_labels = remap_labels or {}
        labels_to_tasks: Dict[str, str] = {}

        for label in label_names:
            if label in remap_labels:
                task = remap_labels.get(label)
                if task is not None:
                    labels_to_tasks[label] = task
            elif label in self.op_sequences:
                labels_to_tasks[label] = label

        return labels_to_tasks

    def _move_to_device(self) -> None:
        """Move the model to the configured device."""
        device = self.device_setting
        if device >= 0:
            if torch.cuda.is_available():
                logger.info(f"Moving model to GPU (cuda:{device})")
                self.to(torch.device(f"cuda:{device}"))
            else:
                logger.info("No CUDA device available, using CPU")

    def save(self, model_path: str) -> None:
        """Save model state dict to disk.

        Parameters
        ----------
        model_path
            File path for the saved model
        """
        dirpath = os.path.dirname(model_path)
        if dirpath and not os.path.exists(dirpath):
            os.makedirs(dirpath)

        torch.save(self.state_dict(), model_path)
        logger.info(f"[{self.name}] Model saved to {model_path}")

    def load(self, model_path: str) -> None:
        """Load model state dict from disk.

        Parameters
        ----------
        model_path
            File path to the saved model
        """
        self.load_state_dict(
            torch.load(model_path, map_location=torch.device("cpu"))
        )
        logger.info(f"[{self.name}] Model loaded from {model_path}")
        self._move_to_device()
