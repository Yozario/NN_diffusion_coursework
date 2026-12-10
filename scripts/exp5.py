"""Проверяет сохранение исходного класса при зашумлении и восстановлении CIFAR-10.

Запуск: python -m scripts.exp5 --per-class 5 --timesteps 50 200 500 700
Требуются веса DDPM, веса классификатора и центроиды из эксперимента 4.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from src.classifier import classifier_fingerprint, load_classifier
from src.data import NUM_CLASSES, load_cifar10_from_config, stratified_split, subset_targets
from src.diffusion import GaussianDiffusion
from src.plotting import apply_style, save_figure
from src.training import amp_dtype_for, load_checkpoint, load_ema_model
from src.unet import UNet
from src.utils import ensure_dir, get_device, load_config, make_generator, resolve_path, set_seed


def correct_counts(classifier, centroids, images, labels) -> torch.Tensor:
    """Возвращает два числа правильных ответов относительно исходной метки.

    Один проход по признакам используется для линейной головы и евклидова
    ближайшего центроида. Порядок значений в результате совпадает с CSV.
    """
    features = classifier.features(images)
    head = classifier.fc(features).argmax(dim=1)
    nearest = torch.cdist(features, centroids).argmin(dim=1)
    return torch.stack(((head == labels).sum(), (nearest == labels).sum())).cpu()


def plot_accuracy(rows: list[dict], path: Path) -> None:
    """Сравнивает точность на шумных и восстановленных кадрах для двух методов.

    Обе кривые начинаются с точности на тех же чистых изображениях при t=0.
    Далее по горизонтали откладывается глубина исходного зашумления.
    """
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ("head_accuracy", "centroid_accuracy"),
                                 ("Линейная голова", "Ближайший центроид")):
        for stage, label in (("noisy", "До восстановления"), ("restored", "После восстановления")):
            points = [row for row in rows if row["stage"] in ("clean", stage)]
            ax.plot([row["t"] for row in points], [100 * row[metric] for row in points],
                    marker="o", label=label)
        ax.set(title=title, xlabel="Глубина зашумления t", ylim=(0, 100))
        ax.legend()
    axes[0].set_ylabel("Точность по исходной метке, %")
    save_figure(fig, path)


@torch.inference_mode()
def evaluate(cfg: dict, args: argparse.Namespace) -> list[dict]:
    """Оценивает одну и ту же размеченную подвыборку на всех глубинах шума.

    Для каждого батча один пошаговый прямой процесс сохраняет нужные x_t.
    Полная обратная цепочка отдельно стартует из каждого из этих x_t.
    Истинные метки используются только при подсчёте точности.
    """
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device()
    diffusion = GaussianDiffusion.from_config(cfg).to(device)
    steps = sorted(set(args.timesteps))
    if not 1 <= steps[0] <= steps[-1] <= diffusion.num_steps:
        raise ValueError(f"--timesteps: шаги должны лежать в 1..{diffusion.num_steps}.")
    if min(args.per_class, args.batch_size) < 1:
        raise ValueError("--per-class и --batch-size должны быть положительными.")

    results = resolve_path(cfg["paths"]["results_dir"])
    classifier_path = resolve_path(cfg["classifier"]["checkpoint"])
    classifier = load_classifier(classifier_path, device)
    stats = load_checkpoint(results / "raw/exp4_centroids.pt")
    if stats["metrics"]["classifier_sha256"] != classifier_fingerprint(classifier_path):
        raise ValueError("Пересчитайте центроиды командой python -m scripts.exp4 centroids.")
    centroids = stats["centroids"].to(device)
    ema_path = resolve_path(cfg["experiment4"]["checkpoint"])
    model = load_ema_model(UNet.from_config(cfg), ema_path, device)
    dtype = amp_dtype_for(device)

    test = load_cifar10_from_config(cfg).test
    _, indices = stratified_split(subset_targets(test), args.per_class * NUM_CLASSES, seed)
    loader = DataLoader(Subset(test, indices.tolist()), batch_size=args.batch_size)
    forward_rng = make_generator(seed, device)
    reverse_rng = make_generator(seed + 1, device)
    keys = [(0, "clean")] + [(t, stage) for t in steps for stage in ("noisy", "restored")]
    totals = {key: torch.zeros(2, dtype=torch.long) for key in keys}

    for images, labels in tqdm(loader, desc="Контроль CIFAR-10"):
        images, labels = images.to(device), labels.to(device)
        totals[0, "clean"] += correct_counts(classifier, centroids, images, labels)
        _, noisy = diffusion.q_sample_iterative(images, steps[-1], generator=forward_rng, record=steps)
        for t in steps:
            x_t = noisy[t]
            restored = diffusion.p_sample_loop(
                model, x_start=x_t, t_start=t, generator=reverse_rng,
                autocast_dtype=dtype, **cfg["sampling"],
            ).images
            totals[t, "noisy"] += correct_counts(classifier, centroids, x_t, labels)
            totals[t, "restored"] += correct_counts(classifier, centroids, restored, labels)

    n = len(indices)
    rows = []
    for (t, stage), counts in totals.items():
        head, nearest = counts.tolist()
        rows.append({
            "t": t, "stage": stage, "n": n, "head_correct": head, "centroid_correct": nearest,
            "head_accuracy": head / n, "centroid_accuracy": nearest / n,
        })
    return rows


def main() -> None:
    """Читает параметры запуска и сохраняет результаты в CSV и PNG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--per-class", type=int, default=5, help="Сколько тестовых картинок брать на класс")
    parser.add_argument("--timesteps", type=int, nargs="+", default=[50, 200, 500, 700])
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    cfg = load_config(args.config)
    rows = evaluate(cfg, args)

    results = ensure_dir(resolve_path(cfg["paths"]["results_dir"]))
    csv_path = results / "exp5_accuracy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure_path = resolve_path(cfg["paths"]["figures_dir"]) / "exp5_accuracy.png"
    plot_accuracy(rows, figure_path)
    print(f"Таблица: {csv_path}\nГрафик: {figure_path}")


if __name__ == "__main__":
    main()
