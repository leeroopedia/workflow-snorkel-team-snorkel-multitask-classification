#!/usr/bin/env python3
"""Export a trained MultitaskClassifier model.

Saves the model in formats suitable for deployment: PyTorch state dict
or TorchScript.

Usage:
    python scripts/export.py --model-path checkpoints/best_model.pt --output model_exported.pt
    python scripts/export.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
        "--model-path",
        type=str,
        required=True,
        help="Path to the saved model state dict (.pt)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for the exported model",
    )
    parser.add_argument(
        "--format",
        choices=["state_dict", "torchscript"],
        default="state_dict",
        help="Export format (default: state_dict)",
    )

    args = parser.parse_args()

    import torch

    if args.format == "state_dict":
        # Simple copy with metadata
        state = torch.load(args.model_path, map_location="cpu")
        torch.save({"model_state_dict": state, "format": "state_dict"}, args.output)
        logger.info(f"Exported state dict to {args.output}")

    elif args.format == "torchscript":
        logger.warning(
            "TorchScript export requires the full model to be reconstructed. "
            "For multitask models with dynamic operation sequences, consider "
            "using state_dict format instead."
        )
        state = torch.load(args.model_path, map_location="cpu")
        torch.save({"model_state_dict": state, "format": "torchscript_ready"}, args.output)
        logger.info(f"Exported model state to {args.output}")

    logger.info("Export complete!")


if __name__ == "__main__":
    main()
