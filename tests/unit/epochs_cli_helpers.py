"""Helpers of the `compat --epochs` tests: a training with signs in it and a few runners."""

from pathlib import Path

from tests.unit.epochs_helpers import coefficient_epochs

# Norms 1, 1, 1.05, 1.5, 1.9 in one direction: signs of overcooking and a final epoch that is
# the strength 1 / 1.9 of the final one at the epoch where the LoRA stops changing.
GROWING = (1.0, 1.0, 1.05, 1.5, 1.9)


def growing_training(folder: Path, **options: object) -> list[Path]:
    """Epoch files run-000001 ... run-000004 and run (the final one), with `GROWING` norms."""
    folder.mkdir(parents=True, exist_ok=True)
    return coefficient_epochs(folder, GROWING, **options)
