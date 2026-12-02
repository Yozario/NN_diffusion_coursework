r"""Эксперимент 2, дополнение: сравнение сети с простыми методами шумоподавления.

PSNR восстановления сам по себе не говорит, хорошо ли работает сеть. Поэтому на тех же картинках
и с тем же шумом, что в эксперименте 2, полный обратный процесс сравнивается с двумя
способами, которые ничего не знают о том, как устроены картинки:

  * обращение масштаба: x_t / sqrt(ᾱ_t) — сигнал возвращается к исходной амплитуде, шум остаётся;
  * то же плюс размытие по Гауссу. Шум мелкозернистый, и размытие убирает его вместе с деталями.
    Сила размытия σ подбирается для каждого t отдельно — по наибольшему PSNR на других картинках
    (из val), чтобы сравнение было честным.

Выигрыш сети над размытием считается по парам «та же картинка — тот же шум»: разность PSNR для
каждой картинки, затем среднее и 95%-й доверительный интервал.

Результаты (пути из configs/default.yaml):
  results/exp2_baselines.csv          — PSNR и SSIM всех способов по шагам t, выбранная σ
  results/exp2_baselines_summary.json — выигрыш сети над размытием по шагам t
  figures/exp2_baselines.png          — PSNR, SSIM и разность PSNR по шагам t
  figures/exp2_baselines_grid.png     — примеры: x_t и три метода

Запуск из корня репозитория (нужны веса):
    python -m scripts.exp2_baselines
    python -m scripts.exp2_reconstruction --with-baselines  # общий проход для всего эксперимента
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF

from scripts.exp2_reconstruction import (
    Examples, ImagesByStep, Metrics, fixed_noise, measure_images, pick_distinct_classes,
    reconstruction_images, write_csv,
)
from src.data import CIFAR10_CLASSES_RU, fixed_examples, load_cifar10_from_config, to_unit_range
from src.diffusion import GaussianDiffusion
from src.metrics import mean_ci, psnr
from src.plotting import COLORS, REFERENCE, apply_style, save_figure, show_image_grid
from src.training import amp_dtype_for, load_ema_model
from src.unet import UNet
from src.utils import ensure_dir, get_device, get_logger, load_config, resolve_path, save_json, set_seed

METHODS = {
    "rescale": "Масштабирование",
    "blur": "Масштабирование + гауссово размытие",
    "full": "Полный обратный процесс",
}
STYLE = {
    "rescale": dict(color=REFERENCE, linestyle="--", marker="o"),
    "blur": dict(color=COLORS["aqua"], linestyle="-", marker="^"),
    "full": dict(color=COLORS["orange"], linestyle="-", marker="s"),
}


def rescale(diffusion: GaussianDiffusion, x_t: torch.Tensor, t: int) -> torch.Tensor:
    """x_t / sqrt(ᾱ_t), обрезанное до [−1, 1]: исходная амплитуда сигнала, шум не убран."""
    return (x_t / diffusion.sqrt_alphas_cumprod[t]).clamp(-1.0, 1.0)


def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Размытие по Гауссу со стандартным отклонением ``sigma`` пикселей (ядро ±3σ)."""
    return TF.gaussian_blur(x, kernel_size=2 * int(np.ceil(3 * sigma)) + 1, sigma=sigma)


def tune_sigma(diffusion: GaussianDiffusion, x0: torch.Tensor, t: int, sigmas: list[float], seed: int) -> float:
    """Выбирает σ с наибольшим средним PSNR на отдельной валидационной выборке."""
    x_t = diffusion.q_sample(x0, t, noise=fixed_noise(x0.shape, seed + 6000 + t, x0.device))
    base, ref = rescale(diffusion, x_t, t), to_unit_range(x0)
    scores = [psnr(to_unit_range(blur(base, s)), ref).mean().item() for s in sigmas]
    return float(sigmas[int(np.argmax(scores))])


def add_baselines(
    images_by_step: ImagesByStep, diffusion: GaussianDiffusion, x_tune: torch.Tensor,
    sigmas: list[float], seed: int, chosen: dict[int, float],
) -> Iterator[tuple[int, dict[str, torch.Tensor]]]:
    """Применяет простые методы к той же тестовой x_t и записывает выбранную на val силу размытия."""
    for t, images in images_by_step:
        sigma = tune_sigma(diffusion, x_tune, t, sigmas, seed)
        base = rescale(diffusion, images["noisy"], t)
        chosen[t] = sigma
        yield t, {**images, "rescale": base, "blur": blur(base, sigma)}


def plot_comparison(rows: list[dict[str, Any]], gains: list[dict[str, Any]], path: Path) -> None:
    """Показывает PSNR и SSIM методов, а также парную разность PSNR с доверительным интервалом."""
    fig, (ax_p, ax_s, ax_g) = plt.subplots(1, 3, figsize=(15, 4.7))
    fig.subplots_adjust(bottom=0.28, top=0.82, wspace=0.30)
    for name, label in METHODS.items():
        sel = [r for r in rows if r["method"] == name]
        t = np.array([r["t"] for r in sel])
        for ax, key in [(ax_p, "psnr"), (ax_s, "ssim")]:
            y = np.array([r[key] for r in sel])
            ci = np.array([r[key + "_ci"] for r in sel])
            ax.fill_between(t, y - ci, y + ci, color=STYLE[name]["color"], alpha=0.23, linewidth=0)
            ax.plot(t, y, label=label, markersize=4, **STYLE[name])
    ax_p.set(title="(а) PSNR относительно оригинала", ylabel="PSNR, дБ")
    ax_s.set(title="(б) SSIM относительно оригинала", ylabel="SSIM")

    t = np.array([g["t"] for g in gains])
    y, ci = np.array([g["gain_db"] for g in gains]), np.array([g["gain_ci"] for g in gains])
    ax_g.errorbar(t, y, yerr=ci, fmt="s-", color=COLORS["orange"], ecolor="#3d3d3a", capsize=3, markersize=4)
    ax_g.axhline(0, color=REFERENCE, linewidth=1)
    ax_g.set(title="(в) Полный процесс минус лучшее размытие", ylabel="Разность PSNR, дБ")
    for ax in (ax_p, ax_s, ax_g):
        ax.set(xlabel="Шаг зашумления t", xlim=(0, max(t) * 1.02))
    handles, labels = ax_p.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.095), ncols=3, fontsize=12)
    fig.text(0.5, 0.065, "Полупрозрачные полосы и отрезки погрешности показывают 95%-е доверительные интервалы.",
             ha="center", fontsize=10)
    fig.suptitle("Полный обратный процесс и простые методы шумоподавления", fontweight="bold", y=0.98)
    save_figure(fig, path)


def plot_examples(
    x0_keep: torch.Tensor, labels_keep: torch.Tensor, examples: Examples, chosen: dict[int, float],
    grid_timesteps: list[int], path: Path,
) -> None:
    """Показывает исходную картинку и три метода, применённые к каждой зашумлённой картинке."""
    columns, col_labels = [x0_keep], ["Оригинал\nt = 0"]
    for t in grid_timesteps:
        for name, short in [
            ("noisy", "Зашумление"), ("rescale", "Деление на\n" + r"$\sqrt{\bar\alpha_t}$"),
            ("blur", f"Размытие\nσ = {chosen[t]:g}"), ("full", "Обратный\nпроцесс"),
        ]:
            columns.append(examples[t][name])
            col_labels.append(f"{short}\nt = {t}")
    fig = show_image_grid(torch.stack(columns, dim=1), row_labels=[CIFAR10_CLASSES_RU[int(c)] for c in labels_keep],
                          col_labels=col_labels,
                          title="Три метода шумоподавления для одной и той же зашумлённой картинки",
                          cell_size=1.18)
    save_figure(fig, path)


def save_comparison(
    metrics: Metrics, examples: Examples, chosen: dict[int, float], x0_keep: torch.Tensor,
    labels_keep: torch.Tensor, tune_images: int, grid_timesteps: list[int], results_dir: Path, figures_dir: Path,
) -> None:
    """Сохраняет сводку из покартинных метрик и рисунки сравнения."""
    rows, gains = [], []
    for t, by_method in metrics.items():
        for name in METHODS:
            p, s = by_method[name]
            p_mean, p_ci = mean_ci(p)
            s_mean, s_ci = mean_ci(s)
            rows.append({"t": t, "method": name, "blur_sigma": chosen[t] if name == "blur" else "",
                         "psnr": p_mean, "psnr_ci": p_ci, "ssim": s_mean, "ssim_ci": s_ci, "n": p.numel()})
        # Вычитание выполняется по картинкам: шум и оригинал в каждой паре общие.
        gain, gain_ci = mean_ci(by_method["full"][0] - by_method["blur"][0])
        # PSNR логарифмический, поэтому эта формула даёт геометрическое среднее отношений MSE.
        gains.append({"t": t, "blur_sigma": chosen[t], "gain_db": gain, "gain_ci": gain_ci,
                      "mse_ratio": 10 ** (gain / 10)})
    write_csv(rows, results_dir / "exp2_baselines.csv")
    save_json({"n_images": rows[0]["n"], "tune_images": tune_images,
               "gain_over_best_blur": {str(g["t"]): {"blur_sigma": g["blur_sigma"], "gain_db": round(g["gain_db"], 3),
                                                     "gain_ci": round(g["gain_ci"], 3),
                                                     "mse_ratio": round(g["mse_ratio"], 2)} for g in gains}},
              results_dir / "exp2_baselines_summary.json")
    plot_comparison(rows, gains, figures_dir / "exp2_baselines.png")
    plot_examples(x0_keep, labels_keep, examples, chosen, grid_timesteps, figures_dir / "exp2_baselines_grid.png")


def main() -> None:
    """Запускает сравнение с простыми методами из общего конфига."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml", help="путь к конфигу")
    parser.add_argument("--checkpoint", default=None, help="веса модели вместо experiment2.checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"]
    set_seed(seed)
    ecfg = cfg["experiment2"]
    paths = cfg["paths"]
    logger = get_logger("exp2_baselines", log_file=resolve_path(paths["logs_dir"]) / "exp2_baselines.log")
    results_dir = ensure_dir(paths["results_dir"])
    figures_dir = ensure_dir(paths["figures_dir"])
    apply_style()

    device = get_device()
    amp_dtype = amp_dtype_for(device)
    checkpoint = resolve_path(args.checkpoint or ecfg["checkpoint"])
    if not checkpoint.exists():
        raise SystemExit(f"Нет файла весов {checkpoint}. Скачайте его по ссылке из README (раздел «Веса моделей»).")
    model = load_ema_model(UNet.from_config(cfg), checkpoint, device)
    diffusion = GaussianDiffusion.from_config(cfg).to(device)

    splits = load_cifar10_from_config(cfg)
    # Те же тестовые картинки, что в эксперименте 2 (часть Б), и отдельные картинки из val для подбора σ.
    x0, labels = fixed_examples(splits.test, n=ecfg["n_images"], seed=seed + 5, one_per_class=False)
    x_tune, _ = fixed_examples(splits.val, n=ecfg["blur_tune_images"], seed=seed + 6, one_per_class=False)
    x0, x_tune = x0.to(device), x_tune.to(device)
    keep = pick_distinct_classes(labels, ecfg["grid_images"])
    missing = set(ecfg["baseline_grid_timesteps"]) - set(ecfg["timesteps"])
    if missing:
        raise SystemExit(f"baseline_grid_timesteps должны входить в timesteps, лишние: {sorted(missing)}")

    logger.info("Сравнение на %d тестовых картинках, σ подбирается на %d картинках из val; устройство: %s",
                x0.shape[0], x_tune.shape[0], device)
    images_by_step = reconstruction_images(diffusion, model, x0, ecfg["timesteps"], ecfg["batch_size"], seed,
                                           amp_dtype, cfg["sampling"], logger)
    chosen: dict[int, float] = {}
    metrics, examples = measure_images(
        add_baselines(images_by_step, diffusion, x_tune, ecfg["blur_sigmas"], seed, chosen), x0, keep, logger,
    )
    save_comparison(metrics, examples, chosen, x0[keep].cpu(), labels[keep], len(x_tune),
                    ecfg["baseline_grid_timesteps"], results_dir, figures_dir)
    logger.info("Готово. Рисунки: %s, таблицы: %s", figures_dir, results_dir)


if __name__ == "__main__":
    main()
