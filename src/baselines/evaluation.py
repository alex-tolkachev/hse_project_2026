"""Метрики, файлы запусков и OOF-отчёты для обеих задач."""

import json
from dataclasses import asdict
from hashlib import sha256

import numpy as np
import pandas as pd
import torch

from .config import CLASSES, FOLDS, ROOT, Config

CLASSIFICATION_COLUMNS = ("class_id", "predicted_class_id")
SEGMENTATION_COLUMNS = ("intersection", "predicted_pixels", "target_pixels", "pixels")
SEGMENTATION_THRESHOLD = 0.5
IDENTITY = ["sample_id", "dataset", "group_id", "fold", "class_id"]


def confusion(truth, pred, n):
    """Возвращает матрицу ошибок со строками по истинным классам."""
    return torch.bincount(truth * n + pred, minlength=n * n).reshape(n, n)


def classification_statistics(probs, target):
    """Возвращает истинный и предсказанный класс каждого кадра."""
    return torch.stack([target, probs.argmax(1)], dim=1).cpu()


def classification_scores(stats):
    """Вычисляет метрики и матрицы ошибок классификации."""
    truth, pred = stats.T
    cm = confusion(truth, pred, len(CLASSES))
    f1 = 2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    recall = cm.diag() / cm.sum(1).clamp_min(1)
    precision = cm.diag() / cm.sum(0).clamp_min(1)
    return {
        **{f"recall_{name}": recall[i].item() for i, name in enumerate(CLASSES)},
        **{f"precision_{name}": precision[i].item() for i, name in enumerate(CLASSES)},
        "macro_f1": f1.mean().item(),
        "classes": cm.tolist(),
        "lesion": confusion((truth > 0).long(), (pred > 0).long(), 2).tolist(),
        "malignant": confusion((truth == 2).long(), (pred == 2).long(), 2).tolist(),
    }


def segmentation_statistics(probs, target, threshold=SEGMENTATION_THRESHOLD):
    """Считает по кадрам площади пересечения, прогноза, эталона и изображения."""
    pred = (probs >= threshold).flatten(1)
    truth = target.bool().flatten(1)
    return torch.stack(
        [
            (pred & truth).sum(1),
            pred.sum(1),
            truth.sum(1),
            torch.full_like(truth[:, 0], truth.size(1), dtype=torch.long),
        ],
        dim=1,
    ).cpu()


def segmentation_scores(stats):
    """Считает качество на кадрах с образованием и ложные маски на normal."""
    intersection, predicted, actual, pixels = stats.T
    positive = actual > 0
    total = predicted + actual
    return {
        "miss_rate": (intersection[positive] == 0).float().mean().item(),
        "dice": (2 * intersection[positive] / total[positive]).mean().item(),
        "iou": (intersection[positive] / (total - intersection)[positive]).mean().item(),
        "normal_fp_rate": (predicted[~positive] > 0).float().mean().item(),
        "normal_fp_area": (predicted[~positive] / pixels[~positive]).mean().item(),
    }


def run_folder(config: Config, samples):
    """Определяет каталог по задаче, параметрам и содержимому таблиц EDA."""
    digest = sha256(json.dumps(asdict(config), sort_keys=True).encode())
    digest.update(samples.to_csv(index=False).encode())
    return (
        ROOT
        / "models/independent_baselines"
        / config.task
        / f"{config.experiment}-{config.encoder}-{digest.hexdigest()[:12]}"
    )


def is_complete(folder, task):
    """Проверяет наличие отчёта, истории, чекпойнта и прогнозов фолда."""
    required = ["validation.json", "history.csv", "checkpoints/best.ckpt", "predictions.csv"]
    if task == "segmentation":
        required.append("masks.npz")
    return all((folder / name).is_file() for name in required)


def save_predictions(folder, rows, model, batches):
    """Записывает прогнозы в порядке последовательного загрузчика validation."""
    stats = torch.cat([stats for stats, _ in batches])
    outputs = torch.cat([output for _, output in batches])
    frame = rows[IDENTITY].reset_index(drop=True).copy()
    if len(frame) != len(stats) or len(frame) != len(outputs):
        raise ValueError("Число прогнозов не совпало с размером validation")
    if model.config.task == "classification":
        if not np.array_equal(frame.class_id, stats[:, 0].numpy()):
            raise ValueError("Метки прогнозов не совпали с validation")
        frame[[f"p_{name}" for name in CLASSES]] = outputs.numpy()
    else:
        np.savez_compressed(
            folder / "masks.npz", sample_id=np.asarray(frame.sample_id, dtype=str), masks=outputs.numpy()
        )
    frame[list(model.statistic_columns)] = stats.numpy()
    frame.to_csv(folder / "predictions.csv", index=False)
    busi = torch.from_numpy(frame.dataset.eq("busi").to_numpy())
    return {"all": model.scores(stats), "busi": model.scores(stats[busi])}


def read_oof(folder, samples):
    """Проверяет состав каждого фолда до объединения прогнозов development."""
    frames = []
    development = samples[samples.partition == "development"]
    for fold in FOLDS:
        frame = pd.read_csv(folder / f"fold-{fold}" / "predictions.csv")
        expected = development.loc[development.fold == fold, IDENTITY].sort_values("sample_id").reset_index(drop=True)
        actual = frame[IDENTITY].sort_values("sample_id").reset_index(drop=True)
        if actual.sample_id.duplicated().any() or not actual.equals(expected):
            raise ValueError(f"Прогнозы фолда {fold} не совпадают с разбиением development")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).set_index("sample_id", verify_integrity=True)


def oof_scores(frame, task):
    """Пересчитывает метрики на объединённых прогнозах, сохраняя вес каждого кадра."""
    columns, scores = {
        "classification": (CLASSIFICATION_COLUMNS, classification_scores),
        "segmentation": (SEGMENTATION_COLUMNS, segmentation_scores),
    }[task]
    return scores(torch.from_numpy(frame[list(columns)].to_numpy()))


def read_results(plan, samples):
    """Читает завершённые фолды без создания моделей и запуска обучения."""
    scores = []
    histories = []
    for cfg in plan.configs:
        folder = run_folder(cfg, samples)
        for fold in FOLDS:
            path = folder / f"fold-{fold}"
            if not is_complete(path, cfg.task):
                continue
            report = json.loads((path / "validation.json").read_text())
            keys = {"experiment": cfg.experiment, "fold": fold, "best_epoch": report["best_epoch"]}
            histories.append(pd.read_csv(path / "history.csv").assign(**keys))
            for subset in ("busi", "all"):
                metrics = {key: value for key, value in report[subset].items() if isinstance(value, float)}
                scores.append({**keys, "subset": subset, **metrics})
    history = pd.concat(histories, ignore_index=True) if histories else pd.DataFrame()
    return pd.DataFrame(scores), history


def collect_oof(plan, samples):
    """Возвращает отчёты BUSI только для опытов с тремя полными фолдами."""
    reports = {}
    for cfg in plan.configs:
        folder = run_folder(cfg, samples)
        paths = [folder / f"fold-{fold}" for fold in FOLDS]
        if all(is_complete(path, cfg.task) for path in paths):
            predictions = read_oof(folder, samples)
            busi = predictions[predictions.dataset == "busi"]
            reports[cfg.experiment] = {"n": len(busi), **oof_scores(busi, cfg.task)}
    return reports


def fold_summary(scores, reports):
    """Сопоставляет среднее, выборочное стандартное отклонение и OOF на BUSI."""
    busi = scores[scores.subset == "busi"].drop(columns=["subset", "best_epoch"])
    values = busi.melt(id_vars=["experiment", "fold"], var_name="metric")
    summary = values.groupby(["experiment", "metric"]).value.agg(["count", "mean", "std"])
    summary["oof"] = [reports.get(name, {}).get(metric) for name, metric in summary.index]
    return summary


def plot_history(history, metric):
    """Для каждого фолда сопоставляет эксперименты и отмечает лучшую эпоху."""
    # Графики нужны только при просмотре отчёта.
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
    from matplotlib.ticker import MaxNLocator  # pylint: disable=import-outside-toplevel

    folds = sorted(history["fold"].unique())
    fig, axes = plt.subplots(len(folds), 2, squeeze=False, figsize=(11, 3 * len(folds)), layout="constrained")
    colors = {name: f"C{index % 10}" for index, name in enumerate(history["experiment"].unique())}
    for (loss_ax, score_ax), fold in zip(axes, folds, strict=True):
        for mode, rows in history[history["fold"] == fold].groupby("experiment"):
            loss_ax.plot(rows.epoch, rows.train_loss, ".-", label=mode, color=colors[mode])
            score_ax.plot(rows.epoch, rows[f"busi_{metric}"], ".-", label=mode, color=colors[mode])
            best = rows[rows.epoch == rows.best_epoch]
            score_ax.scatter(best.epoch, best[f"busi_{metric}"], s=90, facecolors="none", edgecolors=colors[mode])
        loss_ax.set_title(f"Фолд {fold} · Потери на обучении")
        score_ax.set_title(f"Фолд {fold} · {metric} на валидации BUSI")
        for axis in (loss_ax, score_ax):
            axis.set_xlabel("Эпоха")
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.grid(alpha=0.2)
            axis.legend()
    return fig


def select_config(scores, plan):
    """Сравнивает средние на BUSI только при наличии всех фолдов каждого эксперимента."""
    if scores.empty:
        return None
    busi = scores[scores.subset == "busi"]
    for cfg in plan.configs:
        if set(busi.loc[busi["experiment"] == cfg.experiment, "fold"]) != set(FOLDS):
            return None
    means = busi.groupby("experiment")[plan.metric].mean()
    return max(plan.configs, key=lambda cfg: means[cfg.experiment])


def paired_differences(scores, metric):
    """Изменение метрики на одних и тех же кадрах BUSI для каждого сравнения EDA."""
    table = scores[scores.subset == "busi"].pivot(index="fold", columns="experiment", values=metric)
    comparisons = [
        ("B", "A"),
        ("C", "B"),
        ("D", "C"),
        ("E", "B"),
        ("C", "F"),
        ("F", "B"),
        ("C", "E"),
        ("G", "B"),
        ("H", "B"),
    ]
    deltas = {
        f"{end} − {start}": table[end] - table[start] for end, start in comparisons if end in table and start in table
    }
    return pd.DataFrame(deltas).dropna(how="all")


def show_validation(plan, samples):
    """Показывает общие таблицы обеих задач и возвращает выбранный конфиг и OOF."""
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
    from IPython.display import display  # pylint: disable=import-outside-toplevel

    scores, history = read_results(plan, samples)
    if scores.empty:
        print(f"{plan.configs[0].task} · полных запусков пока нет")
        return None, {}

    oof = collect_oof(plan, samples)
    plot_history(history, plan.metric)
    plt.show()
    display(scores.set_index(["subset", "experiment", "fold"]).sort_index().round(4))
    print("BUSI · число фолдов, среднее, стандартное отклонение и OOF")
    display(fold_summary(scores, oof).round(4))
    differences = paired_differences(scores, plan.metric)
    if not differences.empty:
        print("Парные разности по фолдам BUSI", plan.metric)
        display(differences.round(4))
    best = select_config(scores, plan)
    if best:
        print("Выбран эксперимент", best.experiment)
    return best, oof
