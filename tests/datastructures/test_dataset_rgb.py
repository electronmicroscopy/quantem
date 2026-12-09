"""Tests for DatasetRGB: construction, indexing, channel normalization and show_2d."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from quantem.core.datastructures import Dataset2d, Dataset3d, DatasetRGB
from quantem.core.visualization import show_2d


@pytest.fixture
def photo():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(6, 8, 3), dtype=np.uint8)


def test_from_array_layout_and_calibration(photo):
    channels_last = DatasetRGB.from_array(photo, sampling=0.5, units="nm")
    channels_first = DatasetRGB.from_array(np.moveaxis(photo, -1, 0), sampling=(0.5, 0.5))
    np.testing.assert_array_equal(channels_last.array, channels_first.array)
    assert channels_last.array[1, 2, 3] == photo[2, 3, 1]
    np.testing.assert_allclose(channels_last.sampling, [1.0, 0.5, 0.5])
    assert channels_last.units == ["channel", "nm", "nm"]
    with pytest.raises(ValueError, match="3 channels"):
        DatasetRGB.from_array(np.zeros((6, 8, 4)))


def test_indexing_keeps_rgb_only_with_all_channels(photo):
    rgb = DatasetRGB.from_array(photo, sampling=0.5, units="nm", channel_names=("a", "b", "c"))
    crop = rgb[:, 2:, ::2]
    assert type(crop) is DatasetRGB
    np.testing.assert_allclose(crop.sampling, [1.0, 0.5, 1.0])
    np.testing.assert_allclose(crop.origin, [0.0, 1.0, 0.0])
    assert crop.channel_names == ("a", "b", "c")
    assert rgb[::-1].channel_names == ("red", "green", "blue"), "reordered channels lose names"
    assert type(rgb.green) is Dataset2d
    np.testing.assert_array_equal(rgb.green.array, photo[..., 1])
    assert type(rgb[:2]) is Dataset3d


def test_operations_keep_three_channels(photo):
    rgb = DatasetRGB.from_array(photo)
    assert rgb.bin(2).shape == (3, 3, 4), "bin defaults to the image axes"
    with pytest.raises(ValueError, match=r"shape \(3, height, width\)"):
        rgb.pad(1)


def test_from_channels_calibration():
    fe = Dataset2d.from_array(np.ones((4, 5)), sampling=[0.2, 0.2], units=["Å", "Å"])
    rgb = DatasetRGB.from_channels(fe, np.zeros((4, 5)), np.zeros((4, 5)))
    np.testing.assert_allclose(rgb.sampling, [1.0, 0.2, 0.2])
    assert rgb.units == ["channel", "Å", "Å"]
    other = Dataset2d.from_array(np.ones((4, 5)), sampling=[0.3, 0.3], units=["Å", "Å"])
    with pytest.raises(ValueError, match="different calibrations"):
        DatasetRGB.from_channels(fe, other, fe)


def test_to_rgb_normalization(photo):
    np.testing.assert_allclose(DatasetRGB.from_array(photo).to_rgb(), photo / 255, atol=1e-6)

    ramp = np.linspace(0, 1, 100).reshape(10, 10)
    rgb = DatasetRGB.from_channels(10 * ramp, ramp, ramp)
    per_channel = rgb.to_rgb(lower_quantile=0, upper_quantile=1)
    shared = rgb.to_rgb(same_scale=True, lower_quantile=0, upper_quantile=1)
    assert per_channel[..., 1].max() == pytest.approx(1.0)
    assert shared[..., 1].max() == pytest.approx(0.1), "same_scale keeps channel ratios"

    manual = {"interval_type": "manual", "vmin": 0, "vmax": 2}
    mixed = rgb.to_rgb(norm=[None, manual, None], lower_quantile=0, upper_quantile=1)
    assert mixed[..., 1].max() == pytest.approx(0.5), "per-channel norm"

    rgb.display_norm = manual
    assert rgb.to_rgb()[..., 0].max() == pytest.approx(1.0), "display_norm used by default"
    assert rgb.to_rgb()[..., 1].max() == pytest.approx(0.5), "display_norm used by default"
    assert rgb[:, :5].display_norm == manual, "display_norm kept by indexing"
    assert rgb.to_rgb(lower_quantile=0, upper_quantile=1)[..., 1].max() == pytest.approx(1.0)


def test_show_2d_scalebar_uses_calibration(photo):
    rgb = DatasetRGB.from_array(photo, sampling=2.0, units="nm")
    fig, axs = show_2d([rgb, photo[..., 0]], scalebar=True)
    labels = [[t.get_text() for a in ax.artists for t in a.findobj(plt.Text)] for ax in axs]
    assert labels[0] != labels[1] and any("nm" in t for t in labels[0]), labels
    np.testing.assert_allclose(axs[0].get_images()[0].get_array(), photo / 255, atol=1e-6)
    plt.close(fig)
