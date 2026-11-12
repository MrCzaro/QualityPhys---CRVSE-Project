"""PhysNet's estimator end to end on random weights: the checkpoint, the windows, the readout
and the gates run where the trained weights are not available."""
import numpy as np
import pytest
import torch

from app.live_vitals.config import CLIP_LEN, TARGET_SIZE, WINDOW_STRIDE
from app.live_vitals.estimators.hr_physnet import HRPhysNet
from app.live_vitals.models.architectures.physnet import PhysNet

FPS = 30.0


def random_checkpoint(path, seed=0):
    torch.manual_seed(seed)
    torch.save(PhysNet(frames=CLIP_LEN).state_dict(), path)
    return path


def pulsing_crops(n, rate_hz=1.2, seed=0):
    """Face-crop-sized frames whose brightness pulses, with noise."""
    rng = np.random.default_rng(seed)
    pulse = 6 * np.sin(2 * np.pi * rate_hz * np.arange(n) / FPS)[:, None, None, None]
    frames = 120 + pulse + rng.normal(0, 3, size=(n, TARGET_SIZE, TARGET_SIZE, 3))
    return np.clip(frames, 0, 255).astype(np.uint8)


def test_random_weights_run_through_the_estimators_own_path(tmp_path):
    estimator = HRPhysNet(checkpoint=random_checkpoint(tmp_path / "random.pt"))
    assert estimator.is_available()
    frames = pulsing_crops(CLIP_LEN + 2 * WINDOW_STRIDE)
    result = estimator.estimate(frames, FPS)
    assert (result.vital, result.unit) == ("heart_rate", "bpm")
    assert 0 <= result.detail["n_windows"] <= 3
    # The same weights read the same frames the same way.
    again = estimator.estimate(frames, FPS)
    assert again.status == result.status
    assert again.value == result.value or (np.isnan(again.value) and np.isnan(result.value))


def test_too_few_frames_is_not_a_reading(tmp_path):
    estimator = HRPhysNet(checkpoint=random_checkpoint(tmp_path / "random.pt"))
    result = estimator.estimate(pulsing_crops(CLIP_LEN - 1), FPS)
    assert result.status == "insufficient_frames"
    assert np.isnan(result.value)
    assert result.detail == dict(n_frames=CLIP_LEN - 1, need=CLIP_LEN)


def test_a_missing_checkpoint_is_not_available(tmp_path):
    assert not HRPhysNet(checkpoint=tmp_path / "absent.zip").is_available()


def test_weights_of_another_shape_are_refused(tmp_path):
    torch.save({"conv.weight": torch.zeros(1)}, tmp_path / "other.pt")
    with pytest.raises(RuntimeError):
        HRPhysNet(checkpoint=tmp_path / "other.pt").estimate(pulsing_crops(CLIP_LEN), FPS)