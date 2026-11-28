"""Validated configuration shared by command-line workflows."""

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass
class TrainConfig:
    data_dir: str = "data/aptos"
    output_dir: str = "outputs/image"
    model: str = "swin_v2_s"
    num_classes: int = 5
    image_size: int = 224
    batch_size: int = 16
    num_workers: int = 0
    epochs: int = 30
    learning_rate: float = 0.001
    freeze_backbone: bool = True
    balanced_sampling: bool = True
    seed: int = 42
    accelerator: str = "auto"

    def __post_init__(self):
        if self.model not in {"swin_v2_s", "swin_v2_b", "densenet161"}:
            raise ValueError(f"Unknown model: {self.model}")
        for name in ("num_classes", "image_size", "batch_size", "epochs"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_classes < 2 or self.batch_size < 2:
            raise ValueError("num_classes and batch_size must be at least 2")
        if type(self.num_workers) is not int or self.num_workers < 0:
            raise ValueError("num_workers must be a nonnegative integer")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

    def as_dict(self):
        return asdict(self)


def load_config(path):
    """Load YAML. Data and output paths are relative to the working directory."""
    with Path(path).open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a YAML mapping")
    return TrainConfig(**values)
