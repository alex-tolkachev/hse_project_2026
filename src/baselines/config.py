"""Настройки экспериментов и чтение плана из YAML."""

from dataclasses import asdict, dataclass, field, replace
from inspect import isclass
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/independent_baselines.yaml"
FOLDS = (0, 1, 2)
CLASSES = ("normal", "benign", "malignant")


@dataclass(frozen=True)
class Loader:
    """Параметры DataLoader."""

    batch_size: int = field(metadata={"gt": 0})
    num_workers: int = field(metadata={"ge": 0})
    pin_memory: bool


@dataclass(frozen=True)
class Trainer:
    """Настройки однопроцессного обучения Lightning."""

    max_epochs: int = field(metadata={"gt": 0})
    accelerator: Literal["auto", "cpu", "gpu", "cuda", "mps"]
    devices: Literal[1]
    precision: Literal["32-true", "16-mixed", "bf16-mixed"]
    num_sanity_val_steps: int = field(metadata={"ge": 0})
    accumulate_grad_batches: int = field(default=1, metadata={"gt": 0})
    gradient_clip_val: float | None = field(default=None, metadata={"ge": 0})

    def kwargs(self):
        """Передаёт Lightning все указанные параметры."""
        return {name: value for name, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class Optimizer:
    """Параметры оптимизатора PyTorch."""

    name: Literal["AdamW", "Adam", "SGD"]
    lr: float = field(metadata={"gt": 0})
    weight_decay: float = field(metadata={"ge": 0})
    momentum: float | None = field(default=None, metadata={"ge": 0})


@dataclass(frozen=True)
class ClassificationLoss:
    """Параметры кросс-энтропии."""

    label_smoothing: float = field(metadata={"ge": 0, "le": 1})


@dataclass(frozen=True)
class SegmentationLoss:
    """Веса двух слагаемых потерь U-Net."""

    bce_weight: float = field(metadata={"ge": 0})
    dice_weight: float = field(metadata={"ge": 0})


@dataclass(frozen=True)
class OnlineAugmentations:
    """Имена групп и порядок преобразований для обучения."""

    groups: tuple[str, ...]
    transforms: list[dict]


@dataclass(frozen=True, kw_only=True)
class Config:  # pylint: disable=too-many-instance-attributes
    """Настройки одного эксперимента."""

    task: Literal["classification", "segmentation"]
    experiment: str = field(metadata={"pattern": r"^[a-zA-Z0-9_-]+$"})
    sources: tuple[Literal["busi", "uclm", "busbra"], ...] = field(metadata={"min_length": 1})
    sampling: Literal["shuffle", "balanced_sources"]
    percentiles: tuple[float, float] | None = None
    train_augmentations: OnlineAugmentations
    train_crop_from: int | None = field(default=None, metadata={"gt": 0})
    seed: int = field(metadata={"ge": 0, "le": 2**32 - 1})
    encoder: Literal["resnet18", "resnet34"]
    pretrained: bool
    size: int = field(metadata={"ge": 32, "multiple_of": 32})
    loader: Loader
    trainer: Trainer
    optimizer: Optimizer
    metric: str
    loss: ClassificationLoss | SegmentationLoss


@dataclass(frozen=True)
class Preview:
    """Проверка на нескольких батчах без записи чекпойнтов."""

    fold: Literal[0, 1, 2]
    batches: int = field(metadata={"gt": 0})
    batch_size: int = field(metadata={"gt": 0})


@dataclass(frozen=True)
class Plan:
    """Эксперименты и фолды, выбранные в YAML."""

    preview: Preview
    configs: list[Config] = field(metadata={"min_length": 1})
    folds: list[Literal[0, 1, 2]]

    @property
    def demo(self):
        """Берёт последний эксперимент и заменяет настройки пробного запуска."""
        config = self.configs[-1]
        loader = replace(config.loader, batch_size=self.preview.batch_size)
        return replace(config, pretrained=False, loader=loader)

    @property
    def runs(self):
        """Пары конфигов и фолдов в порядке из YAML."""
        return [(cfg, fold) for cfg in self.configs for fold in self.folds]

    @property
    def metric(self):
        """Единая метрика сравнения всех экспериментов."""
        return self.configs[0].metric


def build_augmentations(settings: OnlineAugmentations, seed, *, crop_size=None):
    """Создаёт Compose с отдельным генератором для экземпляра датасета."""
    import albumentations as A  # pylint: disable=import-outside-toplevel

    transforms = []
    if crop_size is not None:
        transforms.append(A.RandomCrop(height=crop_size, width=crop_size, p=1.0))
    for spec in settings.transforms:
        params = spec.copy()
        name = params.pop("name", None)
        transform = getattr(A, name, None) if isinstance(name, str) else None
        if not isclass(transform) or not issubclass(transform, A.BasicTransform):
            raise ValueError(f"Ожидалось одиночное преобразование Albumentations: {name!r}")
        transforms.append(transform(strict=True, **params))
    return A.Compose(transforms, seed=seed, strict=True) if transforms else None


def resolve_augmentations(names, groups):
    """Разворачивает и проверяет только выбранные группы преобразований."""
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise TypeError("train_augmentations должен быть списком имён групп")
    transforms = []
    for name in names:
        if name not in groups:
            raise ValueError(f"Неизвестная группа аугментаций: {name}")
        if not isinstance(groups[name], list) or not groups[name]:
            raise ValueError(f"Группа {name} должна содержать список преобразований")
        transforms.extend(groups[name])
    if any(not isinstance(spec, dict) for spec in transforms):
        raise ValueError("Каждое преобразование должно быть словарём параметров")
    settings = OnlineAugmentations(groups=tuple(names), transforms=transforms)
    build_augmentations(settings, seed=0)
    return settings


def _validate_config(config):
    if config.task == "classification":
        if config.metric != "macro_f1" or not isinstance(config.loss, ClassificationLoss):
            raise ValueError("Для классификации нужны macro_f1 и параметры кросс-энтропии")
    elif config.metric not in ("dice", "iou") or not isinstance(config.loss, SegmentationLoss):
        raise ValueError("Для сегментации нужны dice или iou и веса BCE/Dice")
    elif not (config.loss.bce_weight or config.loss.dice_weight):
        raise ValueError("Хотя бы один вес потерь должен быть положительным")
    if config.optimizer.momentum is not None and config.optimizer.name != "SGD":
        raise ValueError("momentum применим только к SGD")
    percentiles = config.percentiles
    if percentiles is not None and not 0 <= percentiles[0] < percentiles[1] <= 100:
        raise ValueError("Процентили должны удовлетворять 0 ≤ low < high ≤ 100")
    if config.train_crop_from is not None and config.train_crop_from <= config.size:
        raise ValueError("train_crop_from должен быть больше итогового size")


def _validated_plan(configs, folds, preview):
    """Проверяет YAML и возвращает обычные dataclass для обучения."""
    from pydantic import TypeAdapter  # pylint: disable=import-outside-toplevel

    plan = TypeAdapter(Plan).validate_python({"configs": configs, "folds": folds, "preview": preview}, extra="forbid")
    if len(set(plan.folds)) != len(plan.folds) or len({cfg.experiment for cfg in plan.configs}) != len(plan.configs):
        raise ValueError("Номера фолдов и имена экспериментов не должны повторяться")
    for cfg in plan.configs:
        _validate_config(cfg)
    return plan


def _read_yaml(path):
    import yaml  # pylint: disable=import-outside-toplevel

    with path.open("rb") as file:
        return yaml.safe_load(file)


def _check_keys(section, allowed, name):
    if not isinstance(section, dict):
        raise TypeError(f"{name} должен быть словарём")
    if extra := section.keys() - allowed:
        raise ValueError(f"Недопустимые поля в {name}: {sorted(extra)}")


def _experiment_options(name, options, task, groups):
    options = options.copy()
    _check_keys(options, {"sources", "sampling", "percentiles", "train_augmentations", "train_crop_from"}, name)
    if "train_crop_from" in options:
        crop = options["train_crop_from"]
        if not isinstance(crop, dict) or crop.keys() != {"classification", "segmentation"}:
            raise ValueError(f"{name}.train_crop_from должен содержать размеры для classification и segmentation")
        options["train_crop_from"] = crop[task]
    options["train_augmentations"] = resolve_augmentations(options.get("train_augmentations"), groups)
    return options


def load_plan(task, path=DEFAULT_CONFIG):
    """Читает настройки обучения, выбранной задачи и обработки для каждого опыта."""
    path = Path(path)
    spec = _read_yaml(path)
    _check_keys(
        spec, {"augmentation_groups", "preview", "defaults", "experiments", "classification", "segmentation"}, "YAML"
    )
    defaults = spec["defaults"]
    _check_keys(defaults, {"seed", "encoder", "pretrained", "size", "loader", "trainer", "optimizer"}, "defaults")
    settings = spec[task]
    _check_keys(settings, {"folds", "experiments", "metric", "loss"}, task)
    groups = _read_yaml(path.parent / spec["augmentation_groups"])

    common = {**defaults, "task": task, "metric": settings["metric"], "loss": settings["loss"]}
    configs = []
    for name in settings["experiments"]:
        if name not in spec["experiments"]:
            raise ValueError(f"Неизвестный эксперимент: {name}")
        options = _experiment_options(name, spec["experiments"][name], task, groups)
        configs.append({**common, "experiment": name, **options})
    return _validated_plan(configs, settings["folds"], spec["preview"])
