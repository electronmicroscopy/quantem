"""CPU INR reconstruction smoke test.

The GPU INR tests (``test_tomography_inr.py``) are gated behind ``requires_gpu``, so on
CPU-only CI the entire learned-reconstruction loop in ``Tomography.reconstruct`` is never
exercised. This runs a tiny INR reconstruction on CPU with ``num_workers=0`` -- valid since
``DDPMixin.setup_dataloader`` now only sets ``multiprocessing_context`` when
``num_workers > 0`` -- so that path is covered in CI.

It is skipped when CUDA is present: object models that go through ``setup_distributed`` must
be built on CUDA when a CUDA device exists (the CPU path is only valid with no CUDA device),
and on GPU machines the ``requires_gpu`` tests already cover this path. It takes under a
second, so it is not marked ``slow``.
"""

import numpy as np
import pytest
import torch

from quantem.core.ml.inr import HSiren
from quantem.tomography.tomography_lite import TomographyLiteINR

pytestmark = [
    pytest.mark.skipif(
        torch.cuda.is_available(),
        reason="CPU INR path is only valid without CUDA; GPU machines use the requires_gpu tests",
    ),
]


def test_cpu_inr_reconstruct_reduces_loss():
    # HSiren init and the loader shuffle use the global torch RNG. Seed 43 is one of the ~5% of
    # inits that started negative everywhere before from_dataset set a positive final bias, so
    # the positivity clamp passed no gradient and the loss never moved.
    torch.manual_seed(43)
    rng = np.random.default_rng(0)
    n = 12
    series = (rng.random((5, n, n)) * 10).astype(np.float32)
    angles = np.linspace(-60, 60, 5).astype(np.float32)

    tomo = TomographyLiteINR.from_dataset(tilt_series=series, tilt_angles=angles, device="cpu")
    tomo.reconstruct(num_iter=2, num_workers=0, batch_size=64, learn_pose=True)

    losses = tomo.epoch_losses
    assert len(losses) == 2
    assert losses[-1] < 0.9 * losses[0], f"loss did not drop: {losses}"
    view = tomo.obj_model.obj_view
    assert view.shape == (1, n, n, n)
    assert np.isfinite(view).all()

    # The WINNER noise comes from its own seeded generator, not the global torch RNG.
    noise = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        base = HSiren(hidden_layers=1, hidden_features=8).net[0].linear.weight
        torch.manual_seed(seed)
        winner = HSiren(hidden_layers=1, hidden_features=8, winner_initialization=72)
        noise.append(winner.net[0].linear.weight - base)
    assert torch.allclose(noise[0], noise[1], atol=1e-6), "WINNER noise follows the torch seed"
