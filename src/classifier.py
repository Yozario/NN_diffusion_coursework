"""ResNet-18 для CIFAR-10 с доступом к признакам до линейной головы."""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
from torchvision.models.resnet import BasicBlock, ResNet

from src.data import NUM_CLASSES
from src.training import load_checkpoint


class CifarResNet18(ResNet):
    """Принимает RGB в шкале DDPM и возвращает 512 признаков после average pooling."""

    def __init__(self) -> None:
        """Адаптирует вход стандартной ResNet-18 к RGB-изображениям 32×32.

        Первая свёртка имеет ядро 3×3 и шаг 1. Начальный max pooling убран,
        чтобы сразу не уменьшать разрешение. Голова выдаёт 10 логитов CIFAR-10.
        """
        super().__init__(BasicBlock, [2, 2, 2, 2], num_classes=NUM_CLASSES)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")
        self.maxpool = nn.Identity()

    def features(self, images: torch.Tensor) -> torch.Tensor:
        """Возвращает признаки формы [B, 512] после глобального усреднения.

        Вход формы [B, 3, 32, 32] использует шкалу DDPM. Зашумлённые состояния
        подаются напрямую, включая значения за пределами [−1, 1].
        """
        x = self.relu(self.bn1(self.conv1(images)))
        x = self.layer2(self.layer1(x))
        x = self.layer4(self.layer3(x))
        return self.avgpool(x).flatten(1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Применяет линейную голову к признакам и возвращает [B, 10] логитов.

        Кросс-энтропия внутри PyTorch принимает логиты напрямую. На инференсе
        метка выбирается по максимальному логиту.
        """
        return self.fc(self.features(images))


def load_classifier(path: Path, device: torch.device) -> CifarResNet18:
    """Загружает сохранённый state_dict под ключом classifier.

    Веса могут быть получены из эксперимента или из прототипа в ноутбуке.
    Возвращает модель на заданном устройстве в режиме eval.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path}. Запустите python -m scripts.exp4 train.")
    model = CifarResNet18()
    model.load_state_dict(load_checkpoint(path)["classifier"])
    return model.to(device).eval()


def classifier_fingerprint(path: Path) -> str:
    """Возвращает SHA-256 файла весов, прочитанного порциями.

    Хеш позволяет обнаружить замену чекпойнта по тому же пути после расчёта
    центроидов и избежать сравнения признаков разных версий сети.
    """
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
