import lightning as L
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics import MetricCollection
from torchmetrics.classification import F1Score

from dr_grading.models.lightning import LightningModelWrapper


def test_lightning_steps_registered_scheduler():
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    metrics = MetricCollection({"f1": F1Score(task="multiclass", num_classes=2, average="macro")})
    wrapped = LightningModelWrapper(model, metrics, optimizer=optimizer, scheduler=scheduler)
    loader = DataLoader(TensorDataset(torch.randn(8, 4), torch.tensor([0, 1] * 4)), batch_size=4)
    trainer = L.Trainer(max_epochs=2, accelerator="cpu", devices=1, logger=False,
                        enable_checkpointing=False, enable_progress_bar=False,
                        enable_model_summary=False, num_sanity_val_steps=0)
    trainer.fit(wrapped, train_dataloaders=loader, val_dataloaders=loader)
    assert optimizer.param_groups[0]["lr"] == 0.025
    assert "val_f1" in trainer.callback_metrics
