"""Image training and deterministic feature export."""

import json
from pathlib import Path

import h5py
import lightning as L
import numpy as np
import torch
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader
from torchmetrics import MetricCollection
from torchmetrics.classification import F1Score, CohenKappa, MatthewsCorrCoef
from torchvision.datasets import ImageFolder

from .config import load_config
from .data import ImageDataModule, image_transform
from .models import DenseNet161, Swin_V2_B, Swin_V2_S, LightningModelWrapper


def build_model(config, return_latent=False):
    """Create a pretrained backbone with the original project's classifier head."""
    constructors = {"densenet161": DenseNet161, "swin_v2_s": Swin_V2_S,
                    "swin_v2_b": Swin_V2_B}
    return constructors[config.model](
        num_classes=config.num_classes, transfer=config.freeze_backbone,
        return_latent=return_latent,
    )


def wrap_model(model, config):
    metrics = MetricCollection({
        "f1": F1Score(task="multiclass", num_classes=config.num_classes, average="macro"),
        "qwk": CohenKappa(task="multiclass", num_classes=config.num_classes, weights="quadratic"),
        "mcc": MatthewsCorrCoef(task="multiclass", num_classes=config.num_classes),
    })
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    return LightningModelWrapper(model, metrics, optimizer=optimizer)


def train_image(config_path, fast_dev_run=False):
    """Train, select by validation macro F1, then evaluate the selected checkpoint."""
    config = load_config(config_path)
    L.seed_everything(config.seed, workers=True)
    data = ImageDataModule(
        config.data_dir, config.image_size, config.batch_size, config.num_workers,
        config.balanced_sampling, config.seed,
    )
    data.setup("fit")
    if len(data.class_to_idx) != config.num_classes:
        raise ValueError("num_classes does not match the training class directories")
    if len(data.train_dataset) % config.batch_size == 1:
        raise ValueError("The final training batch has one image; choose another batch_size (BatchNorm requires >=2)")
    model = wrap_model(build_model(config), config)
    logger = CSVLogger(config.output_dir, name=config.model)
    run_dir = Path(logger.log_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config.as_dict()), encoding="utf-8")
    (run_dir / "class_to_idx.json").write_text(json.dumps(data.class_to_idx, indent=2), encoding="utf-8")
    checkpoint = ModelCheckpoint(
        dirpath=run_dir / "checkpoints", monitor="val_f1", mode="max", save_top_k=1,
        filename="best-{epoch:03d}-{val_f1:.4f}",
    )
    trainer = L.Trainer(
        max_epochs=config.epochs, accelerator=config.accelerator, devices=1,
        precision="32-true", logger=logger, callbacks=[checkpoint],
        fast_dev_run=fast_dev_run,
    )
    trainer.fit(model, datamodule=data)
    if fast_dev_run:
        return
    metrics = trainer.test(model, datamodule=data, ckpt_path="best")[0]
    (run_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Results: {run_dir}\nBest checkpoint: {checkpoint.best_model_path}")


def extract_features(config_path, checkpoint_path, output_dir):
    """Export every image exactly once, with deterministic transforms and identifiers.

    Use a checkpoint trained only on the training split. HDF5 outputs include
    features, labels, source paths, class mapping, and model provenance.
    """
    config = load_config(config_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    destinations = [output / f"{split}.h5" for split in ("train", "val", "test")]
    if any(path.exists() for path in destinations):
        raise FileExistsError("Feature files already exist; select a new output directory")
    model = wrap_model(build_model(config, return_latent=True), config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    reference = ImageFolder(Path(config.data_dir) / "train").class_to_idx
    if len(reference) != config.num_classes:
        raise ValueError("num_classes does not match the dataset")
    for split, destination in zip(("train", "val", "test"), destinations):
        dataset = ImageFolder(Path(config.data_dir) / split,
                              transform=image_transform(config.image_size))
        if dataset.class_to_idx != reference:
            raise ValueError(f"Class mapping differs in {split}")
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False,
                            num_workers=config.num_workers)
        features, labels = [], []
        with torch.inference_mode():
            for images, target in loader:
                features.append(model(images.to(device)).cpu().numpy())
                labels.append(target.numpy())
        with h5py.File(destination, "w") as handle:
            handle.create_dataset("features", data=np.concatenate(features))
            handle.create_dataset("labels", data=np.concatenate(labels))
            paths = [str(Path(path).relative_to(config.data_dir)) for path, _ in dataset.samples]
            handle.create_dataset("paths", data=paths, dtype=h5py.string_dtype())
            handle.attrs["class_to_idx"] = json.dumps(reference)
            handle.attrs["checkpoint"] = str(Path(checkpoint_path).resolve())
            handle.attrs["config"] = json.dumps(config.as_dict())
        print(f"Exported {len(dataset)} images to {destination}")
