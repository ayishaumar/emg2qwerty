import numpy as np
import torch

from emg2qwerty.transforms import Downsample


def _tone(freq_hz, num_samples=10000, rate_hz=2000):
    t = np.arange(num_samples) / rate_hz
    wave = torch.tensor(np.sin(2 * np.pi * freq_hz * t), dtype=torch.float32)
    return wave[:, None, None].repeat(1, 2, 16)  # (T, bands, channels)


def test_factor_one_changes_nothing():
    x = torch.randn(1000, 2, 16)
    assert torch.equal(Downsample(factor=1)(x), x)


def test_output_length():
    x = torch.randn(10000, 2, 16)
    for factor in (2, 4, 8):
        assert Downsample(factor=factor)(x).shape == (10000 // factor, 2, 16)


def test_keeps_low_frequencies():
    out = Downsample(factor=4)(_tone(100))
    assert out[100:-100].abs().max() > 0.9


def test_removes_frequencies_above_new_nyquist():
    # 900 Hz is above the 250 Hz limit for a 500 Hz signal
    out = Downsample(factor=4)(_tone(900))
    assert out[100:-100].abs().max() < 0.01
