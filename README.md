# Snorkel Multitask Classification

> Build and train multi-task neural network classifiers with shared modules, dynamic task graphs, and probabilistic label support using Snorkel's architecture.

## Overview

### What is this?

A complete workflow for training neural networks that learn multiple related tasks simultaneously. Instead of training separate models for each task, this approach uses a shared body network with task-specific classification heads, allowing tasks to benefit from each other's learned representations. It also supports training with probabilistic (soft) labels, which is useful when labels come from Snorkel's weak supervision pipeline rather than manual annotation.

### Why use this?

Training separate models for related classification tasks wastes compute and misses opportunities for knowledge sharing between tasks. This workflow solves that by:

- **Sharing representations** across tasks via a common module pool, reducing total parameters and improving generalization
- **Supporting soft labels** from Snorkel's LabelModel, so you can train end-models directly on probabilistic labels without converting to hard labels first
- **Providing a flexible task graph** where you define computation paths through shared and task-specific modules, rather than being locked into a fixed architecture

### When to use this?

Use this workflow when you need to:

- Train a classifier on **multiple related tasks** that can share feature representations
- Train on **probabilistic labels** produced by Snorkel's LabelModel (weak supervision output)
- Build a model with **configurable weight sharing** between tasks via a dynamic operation graph
- Use Snorkel's training infrastructure with **checkpointing, logging, and LR scheduling**

**Example use cases:**
- Sentiment analysis + topic classification on the same text corpus
- Multi-label document classification where labels come from labeling functions
- Any end-model training step following Snorkel's weak supervision pipeline

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 1.6+ (CPU is sufficient for the demo; GPU recommended for real workloads)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-snorkel-team-snorkel-multitask-classification.git
cd workflow-snorkel-team-snorkel-multitask-classification
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train with default config (synthetic data, 2 tasks, 10 epochs)
python scripts/train.py --config config/default.yaml

# Train with custom hyperparameters
python scripts/train.py --config config/default.yaml --epochs 20 --lr 0.0005

# Train with soft (probabilistic) labels
python scripts/train.py --config config/default.yaml --soft-labels

# Train and save the model
python scripts/train.py --config config/default.yaml --save-model checkpoints/model.pt
```

---

## Project Structure

```
workflow-snorkel-team-snorkel-multitask-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── __init__.py
│   └── default.yaml              # Default hyperparameters and task definitions
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py            # DictDataset and DictDataLoader
│   │   └── synthetic.py          # Synthetic data generation for demos
│   ├── models/
│   │   ├── __init__.py
│   │   ├── task.py               # Task and Operation abstractions
│   │   ├── multitask_classifier.py  # MultitaskClassifier (core model)
│   │   └── loss.py               # cross_entropy_with_probs for soft labels
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # Training loop with scheduling and checkpointing
│   └── utils/
│       ├── __init__.py
│       ├── scorer.py             # Multi-metric evaluation
│       ├── helpers.py            # probs_to_preds, device utilities
│       └── config.py             # YAML config loading
├── scripts/
│   ├── train.py                  # Main training entry point
│   ├── evaluate.py               # Model evaluation script
│   └── export.py                 # Model export script
└── tests/
    ├── __init__.py
    ├── test_dataset.py           # Dataset and dataloader tests
    └── test_model.py             # Task, Operation, and classifier tests
```

**Why this structure?** This follows standard ML training project conventions. The `src/` directory separates concerns into data handling, model definitions, training logic, and utilities. The `scripts/` directory provides clear entry points. The `config/` directory externalizes hyperparameters from code, making experiments reproducible without code changes.

---

## Configuration

All hyperparameters are defined in `config/default.yaml`. Override via CLI flags or by creating new config files.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.n_train` | Number of training examples | `1000` |
| `data.feature_dim` | Feature vector dimensionality | `10` |
| `data.batch_size` | Batch size for data loading | `32` |
| `data.use_soft_labels` | Use probabilistic labels for training | `false` |
| `model.hidden_dim` | Hidden layer size in shared body | `64` |
| `model.dropout` | Dropout rate in shared body | `0.1` |
| `training.n_epochs` | Number of training epochs | `10` |
| `training.lr` | Learning rate | `0.001` |
| `training.optimizer` | Optimizer: `sgd`, `adam`, `adamax` | `adam` |
| `training.lr_scheduler` | LR schedule: `constant`, `linear`, `exponential`, `step` | `constant` |
| `training.grad_clip` | Max gradient norm (0 to disable) | `1.0` |
| `training.checkpointing` | Save best model during training | `false` |
| `loss.type` | Loss function: `cross_entropy` or `cross_entropy_with_probs` | `cross_entropy` |

### Task Definitions

Tasks are defined in the `tasks` section of the config:

```yaml
tasks:
  - name: "task_a"
    n_classes: 2
    metrics: ["accuracy", "f1"]
  - name: "task_b"
    n_classes: 3
    metrics: ["accuracy"]
```

---

## Detailed Usage

### Step-by-Step Guide

This workflow follows 5 steps, matching Snorkel's multitask classification pipeline:

#### Step 1: Prepare DictDatasets

Create `DictDataset` instances wrapping feature tensors (`X_dict`) and label tensors (`Y_dict`). Each dataset has a name and split identifier.

```python
from src.data.dataset import DictDataset, DictDataLoader

dataset = DictDataset(
    name="my_data",
    split="train",
    X_dict={"input_data": X_tensor},
    Y_dict={"task_a": Y_a_tensor, "task_b": Y_b_tensor},
)
loader = DictDataLoader(dataset, batch_size=32, shuffle=True)
```

#### Step 2: Define Tasks and Operations

Each `Task` specifies a computation path through shared modules:

```python
from src.models.task import Task, Operation

task = Task(
    name="task_a",
    module_pool=nn.ModuleDict({"body": body_net, "head_a": head_net}),
    op_sequence=[
        Operation(module_name="body", inputs=[("_input_", "input_data")]),
        Operation(module_name="head_a", inputs=["body"]),
    ],
)
```

#### Step 3: Build MultitaskClassifier

```python
from src.models.multitask_classifier import MultitaskClassifier

model = MultitaskClassifier(tasks=[task_a, task_b])
```

Modules with the same name across tasks are shared automatically.

#### Step 4: Train

```python
from src.training.trainer import Trainer

trainer = Trainer(n_epochs=10, lr=0.001, optimizer="adam")
history = trainer.fit(model=model, dataloaders=[train_dl, valid_dl, test_dl])
```

#### Step 5: Evaluate

```python
metrics = model.score([test_dl], as_dataframe=True)
print(metrics)
```

### Using Soft Labels

When training on output from Snorkel's LabelModel, pass probability distributions as labels:

```python
from src.models.loss import cross_entropy_with_probs

# Y_probs shape: [n_examples, n_classes] from LabelModel.predict_proba()
task = Task(
    name="task_a",
    module_pool=module_pool,
    op_sequence=op_sequence,
    loss_func=cross_entropy_with_probs,  # Accepts soft labels
)
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project follows PEP 8 conventions with type hints on all function signatures.

---

## References

- [Snorkel repository](https://github.com/snorkel-team/snorkel) - Original implementation
- [Snorkel documentation](https://snorkel.readthedocs.io) - Official docs
- [Multi-Task Learning overview](https://arxiv.org/abs/1706.05098) - Survey paper on MTL approaches

---

## License

This project is provided under the Apache 2.0 License, consistent with the original Snorkel project.
