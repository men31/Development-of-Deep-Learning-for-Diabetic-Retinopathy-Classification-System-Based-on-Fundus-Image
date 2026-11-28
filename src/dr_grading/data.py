"""ImageFolder data loading with consistent labels and optional class balancing."""

from pathlib import Path

import lightning as L
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2


def image_transform(image_size=224, augment=False):
    """Resize RGB images and scale pixels to [0, 1], matching the source experiments."""
    operations = [v2.ToImage(), v2.Resize((image_size, image_size))]
    if augment:
        operations.append(v2.RandomHorizontalFlip())
    operations.append(v2.ToDtype(torch.float32, scale=True))
    return v2.Compose(operations)


class ImageDataModule(L.LightningDataModule):
    """Load explicit train/val/test directories without changing their membership.

    Each split must contain the same class directories. Labels follow alphabetical
    directory order, so ordinal grades should use names such as 0, 1, 2, 3, 4.
    Class balancing applies only to the training loader.
    """

    def __init__(self, data_dir, image_size=224, batch_size=16, num_workers=0,
                 balanced=False, seed=42):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.balanced = balanced
        self.seed = seed

    def setup(self, stage=None):
        reference = ImageFolder(self.data_dir / "train")
        self.class_to_idx = reference.class_to_idx
        splits = {None: ("train", "val", "test"), "fit": ("train", "val"),
                  "validate": ("val",), "test": ("test",), "predict": ("test",)}
        if stage not in splits:
            raise ValueError(f"Unsupported stage: {stage}")
        for split in splits[stage]:
            dataset = ImageFolder(
                self.data_dir / split,
                transform=image_transform(self.image_size, augment=split == "train"),
            )
            if dataset.class_to_idx != self.class_to_idx:
                raise ValueError(f"Class directories in {split} differ from train")
            setattr(self, f"{split}_dataset", dataset)

    def _loader(self, split):
        dataset = getattr(self, f"{split}_dataset")
        generator = torch.Generator().manual_seed(self.seed)
        sampler = None
        if split == "train" and self.balanced:
            targets = torch.tensor(dataset.targets)
            counts = torch.bincount(targets)
            weights = 1.0 / counts[targets].double()
            sampler = WeightedRandomSampler(weights, len(dataset), generator=generator)
        return DataLoader(
            dataset, batch_size=self.batch_size,
            shuffle=split == "train" and sampler is None, sampler=sampler,
            num_workers=self.num_workers, persistent_workers=self.num_workers > 0,
            generator=generator,
        )

    def train_dataloader(self):
        return self._loader("train")

    def val_dataloader(self):
        return self._loader("val")

    def test_dataloader(self):
        return self._loader("test")

    def predict_dataloader(self):
        return self._loader("test")
