import pytest
import torch
from PIL import Image

from dr_grading.data import ImageDataModule


def make_images(root, splits=("train", "val", "test")):
    for split in splits:
        for label, count in (("0", 8), ("1", 2)):
            directory = root / split / label
            directory.mkdir(parents=True)
            for index in range(count):
                Image.new("RGB", (8, 8), color=(index, 10, 30)).save(directory / f"{index}.png")


def test_sampler_weights_match_labels_and_zero_workers_work(tmp_path):
    make_images(tmp_path)
    data = ImageDataModule(tmp_path, image_size=8, batch_size=2, balanced=True)
    data.setup()
    loader = data.train_dataloader()
    targets = torch.tensor(data.train_dataset.targets)
    weights = loader.sampler.weights
    assert torch.allclose(weights[targets == 0].sum(), weights[targets == 1].sum())
    assert next(iter(loader))[0].shape == (2, 3, 8, 8)
    assert len(list(data.test_dataloader())) == 5
    assert not data.test_dataloader().persistent_workers


def test_mismatched_class_folders_rejected(tmp_path):
    make_images(tmp_path)
    (tmp_path / "val" / "1").rename(tmp_path / "val" / "2")
    with pytest.raises(ValueError, match="Class directories"):
        ImageDataModule(tmp_path).setup("fit")
