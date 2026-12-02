r"""Эксперимент 2. Восстановление картинок после зашумления до шага t.

Обученная модель (EMA-веса) проверяется на тестовых картинках CIFAR-10. Три части:

  А. Ошибка предсказания шума по шагам t: MSE(ε, ε_θ(x_t, t)).
  Б. Восстановление: x_0 → x_t по замкнутой формуле → полный обратный процесс за t шагов.
     Для каждого t считаются PSNR и SSIM относительно x_0 (среднее и 95%-й доверительный интервал).
     Для сравнения те же метрики считаются для самой зашумлённой x_t — это деградация картинки.
  В. Примеры: сетка «оригинал → x_t → восстановление» и несколько восстановлений одной
     и той же x_t с разным шумом обратного процесса.

Результаты (пути из configs/default.yaml):
  results/exp2_noise_error.csv            — ошибка предсказания шума по шагам t
  results/exp2_reconstruction.csv         — PSNR и SSIM по шагам t и способам восстановления
  results/exp2_summary.json               — ключевые числа для отчёта
  figures/exp2_noise_error.png            — графики части А
  figures/exp2_psnr_ssim.png              — графики части Б
  figures/exp2_reconstruction_grid.png    — сетка примеров
  figures/exp2_stochastic.png             — разные восстановления одной x_t

Запуск из корня репозитория (~30 мин на RTX 3050 Laptop; нужны веса checkpoints/ema_final.pt):
    python -m scripts.exp2_reconstruction
    python -m scripts.exp2_reconstruction --with-baselines
    python -m scripts.exp2_reconstruction --checkpoint checkpoints/ema_step050000.pt
"""

from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager
from logging import Logger
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import CIFAR10_CLASSES_RU, fixed_examples, load_cifar10_from_config, to_unit_range
from src.diffusion import GaussianDiffusion
from src.metrics import mean_ci, psnr, ssim
from src.plotting import COLORS, REFERENCE, apply_style, save_figure, show_image_grid
from src.training import amp_dtype_for, load_ema_model
from src.unet import UNet
from src.utils import (
    ensure_dir, get_device, get_logger, load_config, make_generator, resolve_path, save_json, set_seed,
)

ImagesByStep = Iterable[tuple[int, dict[str, torch.Tensor]]]
Metrics = dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]]
Examples = dict[int, dict[str, torch.Tensor]]

METHODS = {
    "noisy": "Зашумлённая картинка $x_t$",
    "full": "Полный обратный процесс",
}
METHOD_STYLE = {
    "noisy": dict(color=REFERENCE, linestyle="--", marker="o"),
    "full": dict(color=COLORS["orange"], linestyle="-", marker="s"),
}


def autocast(device: torch.device, dtype: torch.dtype | None) -> AbstractContextManager:
    """Контекст смешанной точности; при ``dtype=None`` ничего не меняет."""
    return torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None)


def fixed_noise(shape: torch.Size, seed: int, device: torch.device) -> torch.Tensor:
    """Шум из генератора на CPU: одинаковый при запуске на CPU и на видеокарте."""
    return torch.randn(shape, generator=make_generator(seed)).to(device)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Записывает строки с общим набором столбцов в CSV."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def pick_distinct_classes(labels: torch.Tensor, n: int) -> list[int]:
    """Индексы первых ``n`` картинок с разными классами — для сеток примеров."""
    picked, seen = [], set()
    for i, c in enumerate(labels.tolist()):
        if c not in seen:
            picked.append(i)
            seen.add(c)
        if len(picked) == n:
            break
    return picked


# --------------------------------------------------------------------------- #
# Часть А. Ошибка предсказания шума
# --------------------------------------------------------------------------- #
@torch.no_grad()
def noise_error(
    diffusion: GaussianDiffusion, model: torch.nn.Module, x0: torch.Tensor, timesteps: list[int],
    batch_size: int, seed: int, amp_dtype: torch.dtype | None,
) -> list[dict[str, Any]]:
    """Для каждого t усредняет MSE(ε, ε_θ) по картинкам и оценивает 95%-й доверительный интервал."""
    rows = []
    for t in timesteps:
        noise = fixed_noise(x0.shape, seed + t, x0.device)
        err_eps = []
        for i in range(0, x0.shape[0], batch_size):
            x0_b, noise_b = x0[i:i + batch_size], noise[i:i + batch_size]
            x_t = diffusion.q_sample(x0_b, t, noise=noise_b)
            with autocast(x0.device, amp_dtype):
                eps = model(x_t, t)
            err_eps.append((eps.float() - noise_b).pow(2).flatten(1).mean(1))
        eps_mean, eps_ci = mean_ci(torch.cat(err_eps))
        rows.append({"t": t, "alpha_bar": diffusion.alphas_cumprod[t].item(),
                     "mse_eps": eps_mean, "mse_eps_ci": eps_ci})
    return rows


def plot_noise_error(rows: list[dict[str, Any]], path: Path) -> None:
    """Показывает среднюю ошибку предсказания шума и доверительный интервал."""
    t = np.array([r["t"] for r in rows])
    y = np.array([r["mse_eps"] for r in rows])
    ci = np.array([r["mse_eps_ci"] for r in rows])
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.fill_between(t, np.maximum(y - ci, 1e-12), y + ci, color=COLORS["blue"], alpha=0.18, linewidth=0,
                    label="95%-й доверительный интервал")
    ax.plot(t, y, "o-", color=COLORS["blue"], markersize=4)
    ax.set_yscale("log")
    ax.set(title="Ошибка предсказания шума на тестовых картинках", xlabel="Шаг зашумления t",
           ylabel=r"MSE$(\varepsilon,\ \varepsilon_\theta)$, лог. шкала",
           xlim=(0, max(t) * 1.02))
    ax.legend()
    save_figure(fig, path)


# --------------------------------------------------------------------------- #
# Часть Б. Восстановление
# --------------------------------------------------------------------------- #
def reconstruction_images(
    diffusion: GaussianDiffusion, model: torch.nn.Module, x0: torch.Tensor, timesteps: list[int],
    batch_size: int, seed: int, amp_dtype: torch.dtype | None, sampling: dict[str, Any], logger: Logger,
) -> Iterator[tuple[int, dict[str, torch.Tensor]]]:
    """Возвращает одну общую x_t и её полное восстановление для каждого шага зашумления."""
    for t in timesteps:
        started = time.perf_counter()
        x_t_all = diffusion.q_sample(x0, t, noise=fixed_noise(x0.shape, seed + 1000 + t, x0.device))
        gen = make_generator(seed + 2000 + t, x0.device)
        full = []
        for i in range(0, x0.shape[0], batch_size):
            x_t = x_t_all[i:i + batch_size]
            full.append(diffusion.p_sample_loop(model, x_start=x_t, t_start=t, generator=gen,
                                                variance=sampling["variance"], clip_x0=sampling["clip_x0"],
                                                autocast_dtype=amp_dtype).images)
        logger.info("  t=%4d: полный обратный процесс завершён (%.0f с)", t, time.perf_counter() - started)
        yield t, {"noisy": x_t_all, "full": torch.cat(full)}


@torch.no_grad()
def measure_images(
    images_by_step: ImagesByStep, x0: torch.Tensor, keep: list[int], logger: Logger,
) -> tuple[Metrics, Examples]:
    """Считает метрики каждой картинки относительно оригинала и сохраняет примеры для сеток."""
    ref = to_unit_range(x0)
    metrics: Metrics = {}
    examples: Examples = {}
    for t, images in images_by_step:
        metrics[t] = {}
        for name, img in images.items():
            unit = to_unit_range(img)
            metrics[t][name] = (psnr(unit, ref).cpu(), ssim(unit, ref).cpu())
        examples[t] = {name: img[keep].cpu() for name, img in images.items()}
        logger.info("  t=%4d: PSNR, дБ | %s", t, " | ".join(
            f"{name}: {p.mean():.2f}" for name, (p, _) in metrics[t].items()
        ))
    return metrics, examples


def reconstruction_rows(metrics: Metrics, diffusion: GaussianDiffusion) -> list[dict[str, Any]]:
    """Сводит покартинные метрики зашумления и восстановления к среднему и полуширине 95%-го ДИ."""
    rows = []
    for t, by_method in metrics.items():
        for name, (p, s) in by_method.items():
            if name not in METHODS:
                continue
            p_mean, p_ci = mean_ci(p)
            s_mean, s_ci = mean_ci(s)
            rows.append({"t": t, "alpha_bar": diffusion.alphas_cumprod[t].item(), "method": name,
                         "psnr": p_mean, "psnr_ci": p_ci, "ssim": s_mean, "ssim_ci": s_ci, "n": p.numel()})
    return rows


def plot_psnr_ssim(rows: list[dict[str, Any]], path: Path) -> None:
    """Рисует PSNR и SSIM с общей легендой и полосами 95%-х доверительных интервалов."""
    fig, (ax_p, ax_s) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.subplots_adjust(bottom=0.13, top=0.70, wspace=0.26)
    for name, label in METHODS.items():
        sel = [r for r in rows if r["method"] == name]
        t = np.array([r["t"] for r in sel])
        style = METHOD_STYLE[name]
        for ax, key in [(ax_p, "psnr"), (ax_s, "ssim")]:
            y = np.array([r[key] for r in sel])
            ci = np.array([r[key + "_ci"] for r in sel])
            ax.fill_between(t, y - ci, y + ci, color=style["color"], alpha=0.23, linewidth=0)
            ax.plot(t, y, label=label, markersize=4, **style)
    ax_p.set(title="(а) PSNR относительно исходной картинки", xlabel="Шаг зашумления t", ylabel="PSNR, дБ",
             xlim=(0, max(t) * 1.02))
    ax_s.set(title="(б) SSIM относительно исходной картинки", xlabel="Шаг зашумления t", ylabel="SSIM",
             xlim=(0, max(t) * 1.02))
    handles, labels = ax_p.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncols=2, fontsize=12)
    fig.text(0.5, 0.80, "Полупрозрачные полосы показывают 95%-е доверительные интервалы.",
             ha="center", fontsize=10)
    fig.suptitle("Качество восстановления в зависимости от шага зашумления", fontweight="bold", y=0.98)
    save_figure(fig, path)


def plot_examples(
    x0_keep: torch.Tensor, labels_keep: torch.Tensor, examples: Examples, grid_timesteps: list[int], path: Path,
) -> None:
    """Сетка с оригиналом и парами «зашумлённая картинка — полное восстановление» для каждого t."""
    columns = [x0_keep]
    col_labels = ["Оригинал\nt = 0"]
    for t in grid_timesteps:
        for name, short in [("noisy", "Зашумление"), ("full", "Восстановление")]:
            columns.append(examples[t][name])
            col_labels.append(f"{short}\nt = {t}")
    grid = torch.stack(columns, dim=1)
    fig = show_image_grid(grid, row_labels=[CIFAR10_CLASSES_RU[int(c)] for c in labels_keep], col_labels=col_labels,
                          title="Зашумление и восстановление полным обратным процессом", cell_size=1.2)
    save_figure(fig, path)


@torch.no_grad()
def plot_stochastic(
    diffusion: GaussianDiffusion, model: torch.nn.Module, x0: torch.Tensor, labels: torch.Tensor, t: int,
    n_samples: int, seed: int, amp_dtype: torch.dtype | None, sampling: dict[str, Any], path: Path,
) -> None:
    """Показывает, как шум обратного процесса меняет результат для одной и той же x_t."""
    device = x0.device
    x_t = diffusion.q_sample(x0, t, noise=fixed_noise(x0.shape, seed + 3000, device))
    out = diffusion.p_sample_loop(model, x_start=x_t.repeat_interleave(n_samples, dim=0), t_start=t,
                                  generator=make_generator(seed + 4000, device), variance=sampling["variance"],
                                  clip_x0=sampling["clip_x0"], autocast_dtype=amp_dtype)
    samples = out.images.reshape(x0.shape[0], n_samples, *x0.shape[1:])
    grid = torch.cat([x0[:, None], x_t[:, None], samples], dim=1).cpu()
    col_labels = ["Оригинал\nt = 0", f"Зашумление\nt = {t}"]
    col_labels.extend(f"Восстановление {k + 1}\nt = {t}" for k in range(n_samples))
    fig = show_image_grid(grid, row_labels=[CIFAR10_CLASSES_RU[int(c)] for c in labels], col_labels=col_labels,
                          title="Варианты полного обратного процесса для одной и той же зашумлённой картинки",
                          cell_size=1.24)
    save_figure(fig, path)


# --------------------------------------------------------------------------- #
# Запуск
# --------------------------------------------------------------------------- #
def main() -> None:
    """Пересчитывает эксперимент и при необходимости сравнение с простыми методами."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml", help="путь к конфигу")
    parser.add_argument("--checkpoint", default=None, help="веса модели вместо experiment2.checkpoint")
    parser.add_argument("--with-baselines", action="store_true",
                        help="сравнить также с простыми методами за один прогон")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"]
    set_seed(seed)
    ecfg = cfg["experiment2"]
    grid_keys = ["grid_timesteps", "baseline_grid_timesteps"] if args.with_baselines else ["grid_timesteps"]
    for key in grid_keys:
        missing = set(ecfg[key]) - set(ecfg["timesteps"])
        if missing:
            raise SystemExit(f"{key} должны входить в timesteps, лишние: {sorted(missing)}")
    paths = cfg["paths"]
    logger = get_logger("exp2", log_file=resolve_path(paths["logs_dir"]) / "exp2_reconstruction.log")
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
    batch_size = ecfg["batch_size"]
    logger.info("Веса: %s; устройство: %s; смешанная точность: %s", checkpoint.name, device, amp_dtype or "нет")

    splits = load_cifar10_from_config(cfg)

    logger.info("Часть А: ошибка предсказания шума на %d картинках", ecfg["error_images"])
    x_err, _ = fixed_examples(splits.test, n=ecfg["error_images"], seed=seed + 4, one_per_class=False)
    error_rows = noise_error(diffusion, model, x_err.to(device), ecfg["error_timesteps"], batch_size, seed, amp_dtype)
    write_csv(error_rows, results_dir / "exp2_noise_error.csv")
    plot_noise_error(error_rows, figures_dir / "exp2_noise_error.png")
    for r in error_rows:
        logger.info("  t=%4d: MSE шума %.4f", r["t"], r["mse_eps"])

    logger.info("Часть Б: восстановление %d картинок с шагов %s", ecfg["n_images"], ecfg["timesteps"])
    x0, labels = fixed_examples(splits.test, n=ecfg["n_images"], seed=seed + 5, one_per_class=False)
    x0 = x0.to(device)
    keep = pick_distinct_classes(labels, ecfg["grid_images"])
    images_by_step = reconstruction_images(diffusion, model, x0, ecfg["timesteps"], batch_size, seed, amp_dtype,
                                           cfg["sampling"], logger)
    if args.with_baselines:
        from scripts.exp2_baselines import add_baselines, save_comparison

        x_tune, _ = fixed_examples(splits.val, n=ecfg["blur_tune_images"], seed=seed + 6, one_per_class=False)
        chosen: dict[int, float] = {}
        images_by_step = add_baselines(images_by_step, diffusion, x_tune.to(device), ecfg["blur_sigmas"], seed, chosen)
    metrics, examples = measure_images(images_by_step, x0, keep, logger)
    if args.with_baselines:
        save_comparison(metrics, examples, chosen, x0[keep].cpu(), labels[keep], len(x_tune),
                        ecfg["baseline_grid_timesteps"], results_dir, figures_dir)
    rows = reconstruction_rows(metrics, diffusion)
    write_csv(rows, results_dir / "exp2_reconstruction.csv")
    plot_psnr_ssim(rows, figures_dir / "exp2_psnr_ssim.png")

    logger.info("Часть В: примеры")
    plot_examples(x0[keep].cpu(), labels[keep], examples, ecfg["grid_timesteps"],
                  figures_dir / "exp2_reconstruction_grid.png")
    k = ecfg["stochastic_images"]
    plot_stochastic(diffusion, model, x0[keep[:k]], labels[keep[:k]], ecfg["stochastic_t"],
                    ecfg["stochastic_samples"], seed, amp_dtype, cfg["sampling"], figures_dir / "exp2_stochastic.png")

    by_t: dict[str, dict[str, dict[str, float]]] = {}
    for row in rows:
        by_t.setdefault(str(row["t"]), {})[row["method"]] = {
            "psnr": round(row["psnr"], 3), "psnr_ci": round(row["psnr_ci"], 3),
            "ssim": round(row["ssim"], 4), "ssim_ci": round(row["ssim_ci"], 4),
        }
    save_json({
        "checkpoint": checkpoint.name,
        "n_images": ecfg["n_images"],
        "reconstruction": by_t,
        "noise_error": {str(r["t"]): {"mse_eps": round(r["mse_eps"], 5), "mse_eps_ci": round(r["mse_eps_ci"], 5)}
                        for r in error_rows},
    }, results_dir / "exp2_summary.json")
    logger.info("Готово. Рисунки: %s, таблицы: %s", figures_dir, results_dir)


if __name__ == "__main__":
    main()
