"""Эксперимент 4. Устойчивость ближайшего класса при генерации CIFAR-10.

Команда ``python -m scripts.exp4 --help`` показывает четыре этапа эксперимента.
Сырые траектории и центроиды хранятся в ``results/raw/``. CSV, JSON и рисунки
создаются в каталогах из конфига проекта.
"""
from __future__ import annotations

import argparse
import copy
import csv

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm.auto import tqdm

from src.classifier import CifarResNet18, classifier_fingerprint, load_classifier
from src.data import (
    CIFAR10_CLASSES, CIFAR10_CLASSES_RU, NUM_CLASSES, get_transforms,
    load_cifar10_from_config, to_unit_range,
)
from src.diffusion import GaussianDiffusion
from src.plotting import apply_style, save_figure
from src.training import amp_dtype_for, load_ema_model, save_checkpoint
from src.unet import UNet
from src.utils import (
    ensure_dir, get_device, get_logger, load_config, make_generator,
    resolve_path, save_json, seed_worker, set_seed,
)

VIEWS = {"x_t": r"$x_t$", "x0_pred": r"$\hat{x}_0(t)$"}


@torch.inference_mode()
def accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Вычисляет долю правильных ответов на всём наборе loader.

    Переводит сеть в режим eval и отключает расчёт градиентов.
    Верный ответ определяется по argmax десяти логитов, без применения softmax.
    """
    model.eval()
    correct = 0
    for images, labels in loader:
        predicted = model(images.to(device, non_blocking=True)).argmax(dim=1)
        correct += (predicted == labels.to(device, non_blocking=True)).sum().item()
    return correct / len(loader.dataset)


def train_classifier(cfg: dict, _args: argparse.Namespace, device: torch.device) -> None:
    """Обучает ResNet-18 на CIFAR-10 и сохраняет лучшую эпоху по val.

    Случайный кроп и отражение действуют только на train. Оптимизатор SGD
    с косинусным расписанием минимизирует кросс-энтропию. После обучения тестируется
    лучший чекпойнт. История эпох записывается в classifier_training.json.
    """
    cfg_cls = cfg["classifier"]
    if cfg_cls["epochs"] < 1:
        raise ValueError("classifier.epochs должен быть положительным.")
    logger = get_logger("train_classifier", resolve_path(cfg["paths"]["logs_dir"]) / "classifier.log")
    splits = load_cifar10_from_config(cfg)
    augment = get_transforms(train=True, hflip=cfg["data"]["hflip"])
    splits.train.dataset.transform = transforms.Compose([
        transforms.RandomCrop(32, padding=cfg_cls["crop_padding"], padding_mode="reflect"),
        *augment.transforms,
    ])
    common = dict(
        batch_size=cfg_cls["batch_size"], num_workers=cfg_cls["num_workers"],
        pin_memory=device.type == "cuda", worker_init_fn=seed_worker,
    )
    train_loader = DataLoader(splits.train, shuffle=True, generator=make_generator(cfg["seed"]), **common)
    val_loader = DataLoader(splits.val, **common)
    model = CifarResNet18().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=cfg_cls["lr"], momentum=cfg_cls["momentum"], weight_decay=cfg_cls["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg_cls["epochs"])
    checkpoint = resolve_path(cfg_cls["checkpoint"])
    best_val = -1.0
    best_epoch = 0
    history = []
    for epoch in range(1, cfg_cls["epochs"] + 1):
        model.train()
        train_loss = torch.zeros((), device=device)
        train_correct = torch.zeros((), device=device, dtype=torch.long)
        for images, labels in tqdm(train_loader, desc=f"Эпоха {epoch}", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.detach() * len(labels)
            train_correct += (logits.detach().argmax(dim=1) == labels).sum()
        val_accuracy = accuracy(model, val_loader, device)
        row = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"],
                   train_loss=train_loss.item() / len(splits.train),
                   train_accuracy=train_correct.item() / len(splits.train), val_accuracy=val_accuracy)
        history.append(row)
        logger.info("Эпоха %d: loss %.4f, val accuracy %.4f", epoch, row["train_loss"], val_accuracy)
        if val_accuracy > best_val:
            best_val, best_epoch = val_accuracy, epoch
            save_checkpoint({"classifier": model.state_dict(), "epoch": epoch, "val_accuracy": best_val}, checkpoint)
        scheduler.step()

    best_model = load_classifier(checkpoint, device)
    test_accuracy = accuracy(best_model, DataLoader(splits.test, **common), device)
    logger.info("Лучшая эпоха %d, val %.4f, test %.4f", best_epoch, best_val, test_accuracy)
    save_json({
        "seed": cfg["seed"], "classifier": cfg_cls, "history": history, "best_epoch": best_epoch,
        "best_val_accuracy": best_val, "test_accuracy": test_accuracy,
    }, resolve_path(cfg["paths"]["results_dir"]) / "classifier_training.json")


@torch.inference_mode()
def measure_centroids(cfg, model, device):
    """Строит центроиды чистого train и сравнивает два правила на test.

    Суммирует 512-мерные признаки внутри каждого класса и делит сумму на число
    его изображений. Возвращает тензор [10, 512] и статистику линейной головы,
    евклидова ближайшего центроида и их согласия на размеченных данных.
    """
    splits = load_cifar10_from_config(cfg)
    clean_train = copy.copy(splits.train.dataset)
    clean_train.transform = get_transforms(train=False)
    train = Subset(clean_train, splits.train.indices)
    batch_size = cfg["classifier"]["batch_size"]
    sums = torch.zeros(NUM_CLASSES, model.fc.in_features, dtype=torch.float64)
    counts = torch.zeros(NUM_CLASSES, dtype=torch.long)
    for images, labels in tqdm(DataLoader(train, batch_size=batch_size), desc="Центроиды"):
        features = model.features(images.to(device)).cpu().double()
        sums.index_add_(0, labels, features)
        counts += labels.bincount(minlength=NUM_CLASSES)
    if (counts == 0).any():
        raise ValueError("Для каждого класса нужны обучающие изображения.")
    centroids = (sums / counts[:, None]).float().to(device)

    head_correct = centroid_correct = agreements = 0
    for images, labels in tqdm(DataLoader(splits.test, batch_size=batch_size), desc="Тест"):
        features = model.features(images.to(device))
        head = model.fc(features).argmax(dim=1).cpu()
        nearest = torch.cdist(features, centroids).argmin(dim=1).cpu()
        head_correct += (head == labels).sum().item()
        centroid_correct += (nearest == labels).sum().item()
        agreements += (head == nearest).sum().item()
    n_test = len(splits.test)
    return centroids.cpu(), {
        "train_counts": dict(zip(CIFAR10_CLASSES, counts.tolist())),
        "n_test": n_test,
        "head_accuracy": head_correct / n_test,
        "centroid_accuracy": centroid_correct / n_test,
        "agreement": agreements / n_test,
        "classifier": cfg["classifier"]["checkpoint"],
    }


def build_centroids(cfg: dict, _args: argparse.Namespace, device: torch.device) -> None:
    """Сохраняет центроиды и метрики проверки классификатора.

    Центроиды сохраняются в raw/exp4_centroids.pt с SHA-256 весов. При анализе
    траекторий этот хеш связывает координаты центроидов с конкретной моделью.
    """
    checkpoint = resolve_path(cfg["classifier"]["checkpoint"])
    model = load_classifier(checkpoint, device)
    centroids, metrics = measure_centroids(cfg, model, device)
    metrics["classifier_sha256"] = classifier_fingerprint(checkpoint)
    results = resolve_path(cfg["paths"]["results_dir"])
    save_checkpoint({"centroids": centroids, "metrics": metrics}, results / "raw/exp4_centroids.pt")
    save_json(metrics, results / "exp4_classifier.json")
    print(metrics)


def sample_trajectories(cfg: dict, args: argparse.Namespace, device: torch.device) -> None:
    """Генерирует изображения и сохраняет состояния обратного процесса.

    В каждом батче seed зависит от номера его первого изображения. Для x_t и
    x0_pred сохраняются тензоры [батч, шаги, 3, 32, 32]. На t=0 оба тензора
    содержат финальный кадр. Манифест создаётся после записи всех батчей.
    При --resume готовые батчи пропускаются после проверки настроек.
    """
    params = cfg["experiment4"]
    count = params["n_samples"] if args.samples is None else args.samples
    stride = params["record_every"] if args.record_every is None else args.record_every
    batch_size = params["batch_size"] if args.batch_size is None else args.batch_size
    if min(count, stride, batch_size) < 1:
        raise ValueError("Число изображений, размер батча и интервал записи должны быть положительными.")
    seed = cfg["seed"]
    dtype = amp_dtype_for(device)
    model = load_ema_model(UNet.from_config(cfg), resolve_path(params["checkpoint"]), device)
    if device.type == "cpu":
        model.to(memory_format=torch.channels_last)
    diffusion = GaussianDiffusion.from_config(cfg).to(device)
    steps = sorted(set(range(0, diffusion.num_steps + 1, stride)) | {diffusion.num_steps}, reverse=True)
    shape = (cfg["model"]["in_channels"], cfg["model"]["image_size"], cfg["model"]["image_size"])
    folder = ensure_dir(resolve_path(cfg["paths"]["results_dir"]) / "raw" / args.run)
    manifest = folder / "manifest.pt"
    settings_file = folder / "settings.pt"
    settings = {
        "steps": steps, "count": count, "batch_size": batch_size, "seed": seed,
        "device": str(device), "dtype": str(dtype), "checkpoint": params["checkpoint"],
        "diffusion": cfg["diffusion"], "sampling": cfg["sampling"], "model": cfg["model"],
    }
    if args.resume:
        if not settings_file.exists() or torch.load(settings_file, weights_only=True) != settings:
            raise ValueError("Настройки возобновления отличаются от записанных. Укажите новое имя запуска.")
    else:
        if settings_file.exists() or manifest.exists() or any(folder.glob("[0-9]*.pt")):
            raise ValueError("Каталог запуска уже используется. Укажите --resume или новое имя запуска.")
        save_checkpoint(settings, settings_file)
    for start in range(0, count, batch_size):
        path = folder / f"{start:05d}.pt"
        if path.exists():
            continue
        batch_count = min(batch_size, count - start)
        result = diffusion.p_sample_loop(
            model, shape=(batch_count, *shape), generator=make_generator(seed + start, device),
            record_steps=steps, autocast_dtype=dtype, progress=True, **cfg["sampling"],
        )
        states = torch.stack([result.x_t[t] for t in steps], dim=1)
        estimates = torch.stack([result.x0_pred[t] if t else result.x_t[0] for t in steps], dim=1)
        save_checkpoint({"x_t": states, "x0_pred": estimates}, path)
        print(f"Траектории: {start + batch_count}/{count}", flush=True)
    save_checkpoint(settings, manifest)


def stability_onset(nearest: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Возвращает первый шаг финальной непрерывной серии для каждой картинки.

    Столбцы идут в порядке T → 0. Серия начинается сразу после
    последнего кадра, ближайший класс которого отличается от финального.
    Если такого кадра нет, серия начинается в T.
    """
    onsets = []
    for labels in nearest:
        mismatches = np.flatnonzero(labels != labels[-1])
        first = mismatches[-1] + 1 if mismatches.size else 0
        onsets.append(steps[first])
    return np.asarray(onsets, dtype=steps.dtype)


def wilson(successes: int | np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Вычисляет нижнюю и верхнюю границы 95%-го интервала Уилсона.

    successes задаёт число совпадений, n — число независимых изображений.
    Аргумент successes может быть вектором. Тогда интервалы считаются
    отдельно для каждого шага и интерпретируются как точечные.
    """
    p = np.asarray(successes) / n
    z = 1.959963984540054
    scale = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / scale
    radius = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / scale
    return np.clip(center - radius, 0, 1), np.clip(center + radius, 0, 1)


@torch.inference_mode()
def extract(folder, meta, model, centroids, batch_size, device):
    """Превращает записанные кадры в расстояния до центроидов.

    Для каждого представления возвращает массив [изображения, шаги, 10].
    Шаги внутри батча объединяются и делятся на порции для классификатора.
    Линейная голова вычисляется для финального изображения. Её метка общая
    для обеих траекторий и используется как ориентир при сравнении.
    """
    distances = {name: [] for name in VIEWS}
    predictions, confidence, examples = [], [], []
    for start in range(0, meta["count"], meta["batch_size"]):
        raw = torch.load(folder / f"{start:05d}.pt", weights_only=True)
        final = raw["x_t"][:, -1]
        logits = model(final.to(device))
        scores, labels = logits.softmax(dim=1).max(dim=1)
        predictions.extend(labels.cpu().tolist())
        confidence.extend(scores.cpu().tolist())
        if start == 0:
            examples = final[:4]
        for name in VIEWS:
            states = raw[name]
            chunks = states.flatten(0, 1).split(batch_size)
            values = [torch.cdist(model.features(chunk.to(device)), centroids).cpu() for chunk in chunks]
            distances[name].append(torch.cat(values).reshape(*states.shape[:2], -1).numpy())
    combined = {key: np.concatenate(parts) for key, parts in distances.items()}
    return combined, np.array(predictions), confidence, examples


def save_tables(results, run, steps, distances, predictions, confidence, threshold, repeats, seed):
    """Рассчитывает статистику и сохраняет три таблицы CSV.

    В distances хранятся десять расстояний для каждого кадра. В alignment —
    согласие по шагам и агрегированные расстояния. В samples — t* и итоговые
    метки для каждой картинки. Разность t* оценивается парным бутстрепом:
    перевыбираются картинки вместе с обоими представлениями.
    """
    n = len(predictions)
    summary = {}
    agreement = {}
    onsets = {}
    with (
        (results / f"{run}_distances.csv").open("w", newline="", encoding="utf-8") as distance_file,
        (results / f"{run}_alignment.csv").open("w", newline="", encoding="utf-8") as alignment_file,
        (results / f"{run}_samples.csv").open("w", newline="", encoding="utf-8") as sample_file,
    ):
        scores, curves, samples = map(csv.writer, (distance_file, alignment_file, sample_file))
        scores.writerow(["sample", "view", "t", *CIFAR10_CLASSES])
        curves.writerow([
            "view", "t", "agreement", "ci_low", "ci_high",
            "mean_final_class", "mean_other_classes", "median_final_class_margin",
        ])
        samples.writerow(["sample", "view", "t_star", "stable", "final_centroid", "head_class", "head_softmax"])
        for name, d in distances.items():
            nearest = d.argmin(axis=2)
            match = nearest == predictions[:, None]
            onsets[name] = stability_onset(nearest, steps)
            stable = onsets[name] >= threshold
            k = match.sum(axis=0)
            low, high = wilson(k, n)
            target = d[np.arange(n), :, predictions]
            others = (d.sum(axis=2) - target) / (d.shape[2] - 1)
            two_smallest = np.partition(d, 1, axis=2)[:, :, :2]
            competitor = np.where(match, two_smallest[:, :, 1], two_smallest[:, :, 0])
            margin = np.median(competitor - target, axis=0)
            agreement[name] = (k / n, low, high, target.mean(axis=0), others.mean(axis=0), margin)
            curves.writerows((name, *row) for row in zip(steps, *agreement[name]))
            for i, t_star in enumerate(onsets[name]):
                samples.writerow([i, name, t_star, int(stable[i]), CIFAR10_CLASSES[nearest[i, -1]],
                                  CIFAR10_CLASSES[predictions[i]], confidence[i]])
                scores.writerows([i, name, t, *values] for t, values in zip(steps, d[i]))
            final_centroid = nearest[:, -1]
            final_class_path = d[np.arange(n), :, final_centroid]
            start_index = np.searchsorted(-steps, -onsets[name])
            approach = final_class_path[np.arange(n), start_index] - final_class_path[:, -1]
            summary[name] = {
                "median_t_star": float(np.median(onsets[name])),
                "stable": int(stable.sum()),
                "stable_ci95": [float(x) for x in wilson(stable.sum(), n)],
                "final_agreement": int(k[-1]),
                "final_agreement_ci95": [float(low[-1]), float(high[-1])],
                "stable_with_net_approach": int((stable & (approach > 0)).sum()),
                "stability_sensitivity": {
                    str(cutoff): int((onsets[name] >= cutoff).sum())
                    for cutoff in sorted({max(1, threshold // 2), threshold, threshold * 2})
                },
                "selected_step_agreement": {
                    str(t): int(k[i]) for i, t in enumerate(steps)
                    if t in {0, 100, 200, 500, 600, steps[0]}
                },
            }
    delta = onsets["x0_pred"] - onsets["x_t"]
    rng = np.random.default_rng(seed)
    paired_means = rng.choice(delta, size=(repeats, n), replace=True).mean(axis=1)
    summary["paired"] = {
        "estimate_earlier": int((delta > 0).sum()),
        "state_earlier": int((delta < 0).sum()),
        "tie": int((delta == 0).sum()),
        "mean_delta_t_star": float(delta.mean()),
        "mean_delta_ci95": np.quantile(paired_means, [.025, .975]).tolist(),
    }
    return summary, agreement, onsets


def plot_examples(path, steps, distances, predictions, examples) -> None:
    """Показывает финальное изображение и десять кривых для каждого представления.

    Толстая линия отмечает класс линейной головы на финальном кадре. Нижняя
    линия на любом шаге соответствует текущему ближайшему центроиду. Графики
    идут в порядке обратной генерации от T к 0.
    """
    fig, axes = plt.subplots(len(examples), 3, figsize=(12, 2.45 * len(examples)), squeeze=False,
                             layout="constrained", width_ratios=[1, 3, 3])
    colors = plt.get_cmap("tab10").colors
    for i, image in enumerate(examples):
        axes[i, 0].imshow(to_unit_range(image).permute(1, 2, 0).numpy())
        axes[i, 0].set_title(f"№{i + 1} · {CIFAR10_CLASSES_RU[predictions[i]]}", fontsize=9)
        axes[i, 0].axis("off")
        for ax, (name, label) in zip(axes[i, 1:], VIEWS.items()):
            for j, cls in enumerate(CIFAR10_CLASSES_RU):
                marked = j == predictions[i]
                ax.plot(steps, distances[name][i, :, j], label=cls, color=colors[j],
                        alpha=1 if marked else .52, linewidth=2.2 if marked else .9,
                        zorder=3 if marked else 2)
            ax.set(xlim=(steps[0], 0), title=label, xlabel="Шаг t", ylabel="Расстояние L2")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    axes[0, 1].legend(handles, labels, ncols=2, fontsize=6.2)
    save_figure(fig, path)
    plt.close(fig)


def plot_results(figures, run, steps, distances, predictions, examples, agreement, onsets, threshold) -> None:
    """Сохраняет индивидуальные графики и сводные рисунки.

    Помимо расстояний строит долю совпадений с финальной головой, распределение
    t* и разницу между расстояниями до итогового класса и его ближайшего конкурента.
    Горизонтальный или вертикальный порог на графике показывает границу критерия.
    """
    apply_style()
    plot_examples(figures / f"{run}_examples.png", steps, distances, predictions, examples)
    plot_examples(figures / f"{run}_examples_talk.png", steps, distances, predictions, examples[:2])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (name, label) in zip(axes, VIEWS.items()):
        _, _, _, target, others, _ = agreement[name]
        ax.plot(steps, target, label="Класс итоговой головы")
        ax.plot(steps, others, label="Среднее по остальным 9")
        ax.set(xlim=(steps[0], 0), title=label, xlabel="Шаг t", ylabel="Среднее расстояние L2")
        ax.legend()
    save_figure(fig, figures / f"{run}_mean_distances.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for color, (name, label) in zip(("#237487", "#BC5530"), VIEWS.items()):
        share, low, high, *_ = agreement[name]
        axes[0].plot(steps, share, label=label, color=color)
        axes[0].fill_between(steps, low, high, alpha=.16, color=color)
        axes[1].hist(onsets[name], bins=np.linspace(0, steps[0], 21), label=label, alpha=.5, color=color)
    axes[0].set(xlim=(steps[0], 0), ylim=(0, 1), xlabel="Шаг t", ylabel="Доля совпадений с итоговой головой")
    axes[1].axvline(threshold, color="0.35", linestyle=":", label="Порог длительности")
    axes[1].set(xlim=(steps[0], 0), xlabel="Начало финальной серии, t*", ylabel="Изображения")
    for ax in axes:
        ax.legend()
    save_figure(fig, figures / f"{run}_stability.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for color, (name, label) in zip(("#237487", "#BC5530"), VIEWS.items()):
        ax.plot(steps, agreement[name][-1], label=label, color=color)
    ax.axhline(0, color="0.35", linestyle=":")
    ax.set(
        xlim=(steps[0], 0), xlabel="Шаг t",
        ylabel="Медиана разности расстояний L2",
        title="Ближайший конкурент минус финальный класс",
    )
    ax.legend()
    save_figure(fig, figures / f"{run}_margin.png")
    plt.close(fig)


def analyze_trajectories(cfg: dict, args: argparse.Namespace, device: torch.device) -> None:
    """Анализирует завершённую запись обратных траекторий.

    Загружает манифест, ResNet-18 и центроиды для того же чекпойнта.
    Сохраняет CSV, JSON и графики. Повторный запуск анализа можно выполнить
    по уже сохранённым кадрам после обучения нового классификатора и пересчёта центроидов.
    """
    checkpoint = resolve_path(cfg["classifier"]["checkpoint"])
    model = load_classifier(checkpoint, device)
    results = resolve_path(cfg["paths"]["results_dir"])
    figures = ensure_dir(resolve_path(cfg["paths"]["figures_dir"]))
    folder = results / "raw" / args.run
    meta = torch.load(folder / "manifest.pt", weights_only=True)
    stats = torch.load(results / "raw/exp4_centroids.pt", weights_only=True)
    if stats["metrics"].get("classifier_sha256") != classifier_fingerprint(checkpoint):
        raise ValueError("Пересчитайте центроиды для текущих весов классификатора.")
    steps = np.array(meta["steps"])
    exp = cfg["experiment4"]
    if min(exp["min_stable_steps"], exp["bootstrap_repeats"]) < 1:
        raise ValueError("Порог устойчивости и число повторов бутстрепа должны быть положительными.")
    distances, predictions, confidence, examples = extract(
        folder, meta, model, stats["centroids"].to(device), cfg["classifier"]["batch_size"], device,
    )
    summary, agreement, onsets = save_tables(
        results, args.run, steps, distances, predictions, confidence,
        exp["min_stable_steps"], exp["bootstrap_repeats"], cfg["seed"],
    )
    save_json({
        **meta, "min_stable_steps": exp["min_stable_steps"], "bootstrap_repeats": exp["bootstrap_repeats"],
        "bootstrap_seed": cfg["seed"], "classifier": stats["metrics"], **summary,
    }, results / f"{args.run}_summary.json")
    plot_results(figures, args.run, steps, distances, predictions, examples, agreement, onsets,
                 exp["min_stable_steps"])
    print(summary)


def main() -> None:
    """Читает параметры выбранного этапа и вызывает его с единым seed.

    Этапы доступны отдельно, чтобы можно было повторить анализ из готовых кадров,
    запустить несколько траекторий с разными параметрами или продолжить запись.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="stage", required=True)
    for name, run, help_text in (
        ("train", train_classifier, "Обучить ResNet-18"),
        ("centroids", build_centroids, "Рассчитать и проверить центроиды"),
        ("sample", sample_trajectories, "Записать обратные траектории DDPM"),
        ("analyze", analyze_trajectories, "Рассчитать расстояния и построить графики"),
    ):
        command = subcommands.add_parser(name, help=help_text)
        command.add_argument("--config")
        command.set_defaults(run_stage=run)
        if name in ("sample", "analyze"):
            command.add_argument("--run", default="exp4")
        if name == "sample":
            command.add_argument("--samples", type=int)
            command.add_argument("--record-every", type=int)
            command.add_argument("--batch-size", type=int)
            command.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    args.run_stage(cfg, args, get_device())


if __name__ == "__main__":
    main()
