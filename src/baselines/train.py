"""Обучение по фолдам, сохранение результатов и оценка ансамбля."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from ..data import classification_loader, read_samples, segmentation_loader, split_fold
from ..modeling import ClassificationModel, SegmentationModel
from .config import DEFAULT_CONFIG, FOLDS, Config, Plan, load_plan
from .evaluation import is_complete, run_folder, save_predictions

TASKS = {
    "classification": (ClassificationModel, classification_loader),
    "segmentation": (SegmentationModel, segmentation_loader),
}


def _make_trainer(folder, config):
    checkpoint = ModelCheckpoint(
        dirpath=folder / "checkpoints",
        filename="best",
        monitor=f"busi_{config.metric}",
        mode="max",
        save_weights_only=True,
        enable_version_counter=False,
    )
    return pl.Trainer(
        **config.trainer.kwargs(),
        callbacks=[checkpoint],
        logger=CSVLogger(str(folder), name="history"),
    )


def _save_history(trainer, folder, metric):
    # Lightning записывает train и validation в разные строки одного CSV.
    # Сохраняем их до повторной оценки лучшего чекпойнта.
    log = pd.read_csv(Path(trainer.logger.log_dir) / "metrics.csv")
    history = log.drop(columns="step").groupby("epoch").last()
    history.index += 1
    history.to_csv(folder / "history.csv")
    return int(history[f"busi_{metric}"].idxmax())


def train_fold(config: Config, fold: int, *, samples=None):
    """Обучает один фолд и сохраняет прогнозы его лучшего чекпойнта."""
    samples = read_samples() if samples is None else samples
    train, valid = split_fold(samples, fold)
    folder = run_folder(config, samples) / f"fold-{fold}"
    report_path = folder / "validation.json"
    print(f"{config.task} · {config.experiment} · фолд {fold} → {folder}")
    if is_complete(folder, config.task):
        print("Используем сохранённый результат")
        return json.loads(report_path.read_text())

    # Отчёт отмечает фолд как готовый только после записи новых прогнозов.
    report_path.unlink(missing_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    config_json = json.dumps(asdict(config), indent=2, ensure_ascii=False)
    (folder / "config.json").write_text(config_json)
    pl.seed_everything(config.seed, workers=True)
    model_class, loader = TASKS[config.task]
    valid_loader = loader(valid, config)

    trainer = _make_trainer(folder, config)
    model = model_class(config)
    trainer.fit(model, loader(train, config, train=True), valid_loader)
    report = {
        "config": json.loads(config_json),
        "fold": fold,
        "best_epoch": _save_history(trainer, folder, config.metric),
    }
    batches = trainer.predict(model, valid_loader, ckpt_path=str(folder / "checkpoints/best.ckpt"))
    report.update(save_predictions(folder, valid_loader.dataset.rows, model, batches))
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def train_preview(plan: Plan, train, valid):
    """Проверяет несколько батчей на модели без предобученных весов."""
    config = plan.demo
    model_class, loader = TASKS[config.task]
    print("Пробный эксперимент", config.experiment)
    pl.seed_everything(config.seed, workers=True)
    train_loader = loader(train, config, train=True)
    val_loader = loader(valid, config)
    model = model_class(config)
    trainer = pl.Trainer(
        fast_dev_run=plan.preview.batches,
        enable_model_summary=False,
        **config.trainer.kwargs(),
    )
    trainer.fit(model, train_loader, val_loader)
    return float(trainer.callback_metrics["train_loss"])


def train_plan(plan: Plan, *, samples=None):
    """Выполняет выбранные фолды на одном разбиении из EDA."""
    runs = plan.runs
    if not runs:
        print(f"{plan.configs[0].task} · folds: [] · обучение пропущено")
        return
    samples = read_samples() if samples is None else samples
    for config, fold in runs:
        result = train_fold(config, fold, samples=samples)
        score = result["busi"][config.metric]
        print(f"Лучшая эпоха {result['best_epoch']} · BUSI {config.metric} {score:.4f}")


def _load_ensemble(folder, model_class, config, device):
    ensemble = []
    for fold in FOLDS:
        path = folder / f"fold-{fold}"
        if not is_complete(path, config.task):
            raise FileNotFoundError(f"Сначала завершите обучение фолда {fold}: {path}")
        model = model_class(config, initialize=False)
        state = torch.load(path / "checkpoints/best.ckpt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"])
        ensemble.append(model.to(device).eval())
    return ensemble


@torch.inference_mode()
def evaluate_holdout(config: Config, device="cpu"):
    """Оценивает на BUSI три чекпойнта и среднее их вероятностей."""
    model_class, loader = TASKS[config.task]
    samples = read_samples()
    folder = run_folder(config, samples)
    ensemble = _load_ensemble(folder, model_class, config, device)

    results = {f"fold-{k}": [] for k in FOLDS}
    results["ensemble"] = []
    for x, y, _ in loader(samples[samples.partition == "holdout"], config):
        x = x.to(device)
        probs = torch.stack([model.probabilities(x).cpu() for model in ensemble])
        for k, p in enumerate(probs):
            results[f"fold-{k}"].append(model_class.statistics(p, y))
        results["ensemble"].append(model_class.statistics(probs.mean(0), y))
    report = {k: model_class.scores(torch.cat(v)) for k, v in results.items()}
    (folder / "holdout.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    """Показывает или выполняет план из заданного YAML."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--task", choices=["classification", "segmentation"])
    parser.add_argument("--dry-run", action="store_true", help="Проверить настройки без обучения")
    args = parser.parse_args()
    tasks = [args.task] if args.task else ["classification", "segmentation"]
    plans = [load_plan(task, args.config) for task in tasks]
    if args.dry_run:
        print(json.dumps([asdict(plan) for plan in plans], indent=2))
        return
    for plan in plans:
        train_plan(plan)


if __name__ == "__main__":
    main()
