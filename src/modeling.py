"""ResNet и U-Net для УЗИ, их функции потерь и шаги обучения Lightning."""

from abc import ABC, abstractmethod
from dataclasses import asdict

import pytorch_lightning as pl
import segmentation_models_pytorch as smp
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

from src.baselines.config import CLASSES, Config
from src.baselines.evaluation import (
    CLASSIFICATION_COLUMNS,
    SEGMENTATION_COLUMNS,
    SEGMENTATION_THRESHOLD,
    classification_scores,
    classification_statistics,
    segmentation_scores,
    segmentation_statistics,
)


class UltrasoundModel(pl.LightningModule, ABC):
    """Общий цикл обучения с раздельной оценкой всего фолда и BUSI."""

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.validation = []

    # Lightning объявляет эти методы с *args и **kwargs. Здесь входы фиксированы.
    def forward(self, x):  # pylint: disable=arguments-differ
        # Один канал яркости транслируется в три канала с нормировкой ImageNet.
        return self.net((x - self.mean) / self.std)

    @abstractmethod
    def probabilities(self, x):
        """Вероятности классов или пикселей."""

    @abstractmethod
    def loss(self, logits, target):
        """Функция потерь для одного батча."""

    @staticmethod
    @abstractmethod
    def statistics(probs, target):
        """Статистики по отдельным кадрам."""

    @staticmethod
    @abstractmethod
    def scores(stats):
        """Метрики по всей подвыборке."""

    def training_step(self, batch):  # pylint: disable=arguments-differ
        x, y, _ = batch
        loss = self.loss(self(x), y)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch):  # pylint: disable=arguments-differ
        x, y, busi = batch
        self.validation.append((self.statistics(self.probabilities(x), y), busi.cpu()))

    def on_validation_epoch_end(self):
        stats = torch.cat([stats for stats, _ in self.validation])
        busi = torch.cat([mask for _, mask in self.validation])
        self.validation.clear()
        for subset, values in (("all", stats), ("busi", stats[busi])):
            metrics = self.scores(values)
            self.log_dict(
                {f"{subset}_{name}": value for name, value in metrics.items() if isinstance(value, float)},
                prog_bar=subset == "busi",
            )

    def configure_optimizers(self):
        options = {key: value for key, value in asdict(self.config.optimizer).items() if value is not None}
        optimizer = getattr(torch.optim, options.pop("name"))
        return optimizer(self.parameters(), **options)


class ClassificationModel(UltrasoundModel):
    """ResNet с выходом на три класса и выбором эпохи по Macro-F1."""

    statistic_columns = CLASSIFICATION_COLUMNS
    statistics = staticmethod(classification_statistics)
    scores = staticmethod(classification_scores)

    def __init__(self, config: Config, initialize=True):
        super().__init__(config)
        weights = "DEFAULT" if initialize and config.pretrained else None
        self.net = models.get_model(config.encoder, weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, len(CLASSES))

    def probabilities(self, x):
        return self(x).softmax(1)

    def loss(self, logits, target):
        return F.cross_entropy(logits, target, label_smoothing=self.config.loss.label_smoothing)

    def predict_step(self, batch, batch_idx):  # pylint: disable=arguments-differ,unused-argument
        """Сохраняет вероятности классов до выбора максимума."""
        x, target, _ = batch
        probs = self.probabilities(x).float()
        return self.statistics(probs, target), probs.cpu()


class SegmentationModel(UltrasoundModel):
    """U-Net с бинарной маской и выбором эпохи по выбранной метрике."""

    statistic_columns = SEGMENTATION_COLUMNS
    statistics = staticmethod(segmentation_statistics)
    scores = staticmethod(segmentation_scores)

    def __init__(self, config: Config, initialize=True):
        super().__init__(config)
        self.net = smp.Unet(
            encoder_name=config.encoder,
            encoder_weights="imagenet" if initialize and config.pretrained else None,
            in_channels=3,
            classes=1,
        )

    def probabilities(self, x):
        return self(x).sigmoid()

    def loss(self, logits, target):
        probs = logits.sigmoid().flatten(1)
        mask = target.flatten(1)
        dice = (2 * (probs * mask).sum(1) + 1) / (probs.sum(1) + mask.sum(1) + 1)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        weights = self.config.loss
        return weights.bce_weight * bce + weights.dice_weight * (1 - dice.mean())

    def predict_step(self, batch, batch_idx):  # pylint: disable=arguments-differ,unused-argument
        """Возвращает бинарные маски и счётчики для метрик по кадрам."""
        x, target, _ = batch
        probs = self.probabilities(x)
        return self.statistics(probs, target), (probs[:, 0] >= SEGMENTATION_THRESHOLD).cpu()
