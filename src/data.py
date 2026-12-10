"""Фолды EDA, подготовка снимков и загрузчики обеих задач."""

from abc import ABC, abstractmethod
from dataclasses import asdict

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.baselines.config import CLASSES, FOLDS, ROOT, Config, build_augmentations


def read_samples(folder=ROOT / "data/processed"):
    """Соединяет таблицы EDA и проверяет, что группы кадров не пересекаются."""
    samples = pd.read_csv(folder / "manifest.csv").merge(
        pd.read_csv(folder / "splits.csv"), on="sample_id", how="outer", validate="1:1"
    )
    if samples.isna().any().any() or set(samples.partition) != {
        "development",
        "holdout",
        "reserve",
    }:
        raise ValueError("Проверьте полноту manifest.csv и splits.csv")
    if not samples.class_name.map({name: i for i, name in enumerate(CLASSES)}).eq(samples.class_id).all():
        raise ValueError("Неверный порядок классов")
    dev = samples.partition.eq("development")
    if set(samples.loc[dev, "fold"]) != set(FOLDS) or not samples.loc[~dev, "fold"].eq(-1).all():
        raise ValueError("Неожиданные номера фолдов")
    if not samples.loc[samples.partition.eq("holdout"), "dataset"].eq("busi").all():
        raise ValueError("В hold-out допустим только BUSI")
    groups = samples[samples.partition != "reserve"].groupby("group_id")
    if groups.fold.nunique().gt(1).any():
        raise ValueError("Связанные кадры попали в разные части разбиения")
    return samples


def split_fold(samples, fold):
    """Выделяет train и validation только из development."""
    if fold not in FOLDS:
        raise ValueError(f"Неизвестный фолд {fold}")
    dev = samples[samples.partition == "development"]
    return dev[dev.fold != fold], dev[dev.fold == fold]


def source_weights(sources, groups):
    """Сохраняет массу каждой группы и делит её поровну между доступными источниками."""
    frame = pd.DataFrame({"source": list(sources), "group": list(groups)})
    grouped = frame.groupby("group")["source"]
    group_size = grouped.transform("size")
    num_sources = grouped.transform("nunique")
    cell_size = frame.groupby(["group", "source"])["source"].transform("size")
    return (group_size / (num_sources * cell_size)).to_numpy()


def stretch(gray, percentiles):
    """Растягивает яркость между заданными процентилями кадра."""
    low, high = np.percentile(gray, percentiles)
    if high <= low:
        return gray
    return np.clip((gray - low) * (255 / (high - low)), 0, 255).round().astype(np.uint8)


def read_image(path):
    """Читает снимок в оттенках серого так же, как в EDA."""
    image = cv2.imread(str(ROOT / path))
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def image_tensor(image):
    """Возвращает один канал яркости со значениями от 0 до 1."""
    return torch.from_numpy(image.copy()).float().unsqueeze(0) / 255


class UltrasoundDataset(Dataset, ABC):
    """Общие преобразования снимка до аугментаций."""

    def __init__(self, rows: pd.DataFrame, config: Config, train: bool = False):
        resize = config.size
        self.augment = None
        if train:
            rows = rows[rows.dataset.isin(config.sources)]
            if rows.empty:
                raise ValueError(f"Для эксперимента {config.experiment} нет обучающих кадров")
            resize = config.train_crop_from or config.size
            crop_size = config.size if config.train_crop_from else None
            self.augment = build_augmentations(config.train_augmentations, config.seed, crop_size=crop_size)
        self.rows = rows.reset_index(drop=True)
        self.shape = (resize, resize)
        self.percentiles = config.percentiles

    def __len__(self):
        return len(self.rows)

    @abstractmethod
    def __getitem__(self, index):
        """Возвращает кадр, целевое значение и признак принадлежности к BUSI."""

    def prepare_image(self, gray):
        """Меняет размер кадра и при необходимости растягивает яркость."""
        image = cv2.resize(gray, self.shape, interpolation=cv2.INTER_AREA)
        return stretch(image, self.percentiles) if self.percentiles else image


def seed_worker(_worker_id):
    """У каждого процесса DataLoader свой воспроизводимый поток Albumentations."""
    worker = torch.utils.data.get_worker_info()
    if worker is not None and worker.dataset.augment is not None:
        worker.dataset.augment.set_random_seed(worker.seed % 2**32)


def batch_loader(dataset, config, train, groups):
    """Перемешивает train только при отсутствии взвешенного сэмплера."""
    sampler = None
    if groups is not None:
        sampler = WeightedRandomSampler(
            source_weights(dataset.rows.dataset, groups),
            num_samples=len(dataset),
            replacement=True,
            generator=torch.Generator().manual_seed(config.seed),
        )
    return DataLoader(
        dataset,
        shuffle=train and sampler is None,
        sampler=sampler,
        worker_init_fn=seed_worker,
        **asdict(config.loader),
    )


class ClassificationDataset(UltrasoundDataset):
    """Снимки с метками классов. Файлы масок для этой задачи не нужны."""

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        image = self.prepare_image(read_image(row.image_path))
        if self.augment:
            image = self.augment(image=image)["image"]
        return image_tensor(image), int(row.class_id), row.dataset == "busi"


def classification_loader(rows, config: Config, train=False):
    """Перемешивает снимки только при обучении классификатора."""
    dataset = ClassificationDataset(rows, config, train=train)
    groups = dataset.rows.class_id if train and config.sampling == "balanced_sources" else None
    return batch_loader(dataset, config, train, groups)


def binary_mask(path):
    """Читает исходную маску, включая оба цвета разметки UCLM."""
    raw = cv2.imread(str(ROOT / path))
    if raw is None:
        raise FileNotFoundError(path)
    return raw.any(axis=2).astype(np.uint8)


def read_mask(row, shape):
    """Проверяет размер маски до геометрических преобразований."""
    mask = binary_mask(row.mask_path)
    if mask.shape == shape:
        return mask
    if row.dataset == "uclm" and row.class_id == 0 and not mask.any():
        return np.zeros(shape, dtype=np.uint8)
    raise ValueError(f"Размер маски не совпадает с кадром {row.sample_id}")


class SegmentationDataset(UltrasoundDataset):
    """Пары снимок–маска с синхронными геометрическими преобразованиями."""

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        gray = read_image(row.image_path)
        image = self.prepare_image(gray)
        mask = cv2.resize(read_mask(row, gray.shape), self.shape, interpolation=cv2.INTER_NEAREST)
        if self.augment:
            pair = self.augment(image=image, mask=mask)
            image, mask = pair["image"], pair["mask"]
        target = torch.from_numpy(mask.copy()).float().unsqueeze(0)
        return image_tensor(image), target, row.dataset == "busi"


def segmentation_loader(rows, config: Config, train=False):
    """Собирает батчи снимков и масок для U-Net."""
    dataset = SegmentationDataset(rows, config, train=train)
    groups = None
    if train and config.sampling == "balanced_sources":
        groups = [bool(binary_mask(path).any()) for path in dataset.rows.mask_path]
    return batch_loader(dataset, config, train, groups)
