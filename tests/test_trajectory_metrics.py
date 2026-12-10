import numpy as np
import torch

from src.classifier import CifarResNet18
from scripts.exp4 import stability_onset, wilson


def test_stability_uses_last_uninterrupted_run_in_reverse_time():
    """Проверяет начало последней серии с учётом временных смен метки."""
    steps = np.array([100, 50, 20, 1, 0])
    labels = np.array([[1, 0, 1, 1, 1], [1, 1, 1, 1, 2], [3, 3, 3, 3, 3]])
    np.testing.assert_array_equal(stability_onset(labels, steps), [20, 0, 100])


def test_wilson_covers_boundary_cases():
    """Проверяет интервал при долях ноль и единица."""
    lo, hi = wilson(np.array([0, 8]), 8)
    np.testing.assert_allclose([lo[0], hi[1]], [0, 1])
    assert hi[0] > 0 and lo[1] < 1


def test_classifier_features_and_logits():
    """Проверяет формы и применение головы к предпоследнему слою."""
    model = CifarResNet18().eval()
    with torch.inference_mode():
        images = torch.zeros(2, 3, 32, 32)
        features = model.features(images)
        assert features.shape == (2, 512)
        assert model(images).shape == (2, 10)
        torch.testing.assert_close(model(images), model.fc(features))


def test_classifier_initialization_reproduces_weights():
    """Проверяет совпадение весов после повторной установки seed."""
    torch.manual_seed(42)
    first = CifarResNet18()
    torch.manual_seed(42)
    second = CifarResNet18()
    for a, b in zip(first.parameters(), second.parameters()):
        torch.testing.assert_close(a, b)
