import json

import h5py
import torch
from torch import nn
from PIL import Image
import yaml

from dr_grading import workflows


class TinyModel(nn.Module):
    def __init__(self, return_latent):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 8))
        self.head = nn.Linear(8, 2)
        self.return_latent = return_latent

    def forward(self, images):
        features = self.encoder(images)
        return features if self.return_latent else self.head(features)


def test_train_then_export_preserves_all_samples(tmp_path, monkeypatch):
    data_dir = tmp_path / "images"
    for split in ("train", "val", "test"):
        for label in ("0", "1"):
            folder = data_dir / split / label
            folder.mkdir(parents=True)
            for index in range(2):
                Image.new("RGB", (8, 8), (int(label) * 200, index * 50, 0)).save(folder / f"{index}.png")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "data_dir": str(data_dir), "output_dir": str(tmp_path / "runs"),
        "num_classes": 2, "image_size": 8, "batch_size": 2, "epochs": 1,
        "accelerator": "cpu",
    }))
    monkeypatch.setattr(workflows, "build_model", lambda config, return_latent=False: TinyModel(return_latent))
    workflows.train_image(config)
    run = tmp_path / "runs" / "swin_v2_s" / "version_0"
    assert "test_f1" in json.loads((run / "test_metrics.json").read_text())
    checkpoint = next((run / "checkpoints").glob("*.ckpt"))
    destination = tmp_path / "features"
    workflows.extract_features(config, checkpoint, destination)
    for split in ("train", "val", "test"):
        with h5py.File(destination / f"{split}.h5") as handle:
            assert handle["features"].shape == (4, 8)
            assert len(set(handle["paths"].asstr()[:])) == 4
            assert list(handle["labels"][:]) == [0, 0, 1, 1]
