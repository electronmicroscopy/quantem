"""Optional fused CUDA path for the tilted K-Planes feature lookup.

``quantem-cuda`` (package ``quantem.cuda``) ships a fused kernel for the TILTED K-Planes feature
interpolation: one CUDA op per multiscale level instead of the rotate / grid_sample / product
chain of :func:`quantem.core.ml.models.kplanes.interpolate_ms_features_tilted`. It gives the same
features up to fp32 rounding, uses much less activation memory, and is several times faster.

- ``kplanes_tilted_fuse`` handles a level stored as one stacked ``(3T, C, H, W)`` tensor.
- ``kplanes_tilted_fuse3`` handles a level stored as three per-plane tensors (per-axis planes).
  It is on the ``ptycho-tomography`` branch of electronmicroscopy/quantem-cuda.

Everything here is optional: without ``quantem.cuda``, or for inputs not on a CUDA device, the
pure-torch function from core is used. A build without ``kplanes_tilted_fuse3`` runs per-axis
levels on the torch path and warns once.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable
from warnings import warn

import torch

from quantem.core.ml.models.kplanes import interpolate_ms_features_tilted


class _Kernels:
    """Looked-up ``quantem.cuda`` ops (looked up once, on first use)."""

    looked_up: bool = False
    fuse: Callable[..., torch.Tensor] | None = None
    fuse3: Callable[..., torch.Tensor] | None = None
    warned_no_fuse3: bool = False


def _lookup() -> type[_Kernels]:
    if not _Kernels.looked_up:
        _Kernels.looked_up = True
        try:
            module = importlib.import_module("quantem.cuda.core.ml")
        except ImportError:
            return _Kernels
        _Kernels.fuse = getattr(module, "kplanes_tilted_fuse", None)
        _Kernels.fuse3 = getattr(module, "kplanes_tilted_fuse3", None)
    return _Kernels


def fused_kernel_available() -> bool:
    """True when ``quantem.cuda`` with the tilted K-Planes kernel is installed."""
    return _lookup().fuse is not None


def fused_kernel_has_per_axis() -> bool:
    """True when the installed ``quantem.cuda`` also has the per-axis kernel."""
    return _lookup().fuse3 is not None


def _warn_no_fuse3() -> None:
    if not _Kernels.warned_no_fuse3:
        _Kernels.warned_no_fuse3 = True
        warn(
            "the installed quantem.cuda has no kplanes_tilted_fuse3: per-axis K-Planes levels "
            + "run on the pure-torch path (slower, same result)",
            stacklevel=3,
        )


def interpolate_ms_features_tilted_fused(
    pts: torch.Tensor,
    ms_grids: list[Any],  # pyright: ignore[reportExplicitAny] -- stacked tensors or triples
    rotation_matrices: torch.Tensor,
) -> torch.Tensor:
    """Drop-in for core's ``interpolate_ms_features_tilted`` that uses the fused kernel.

    Same arguments and output ``(N, T*C*num_levels)``. Each level is dispatched on its own, so
    stacked and per-axis levels can be mixed. Falls back to the torch function for the whole
    call when the kernel is missing or ``pts`` is not on a CUDA device.
    """
    kernels = _lookup()
    fuse, fuse3 = kernels.fuse, kernels.fuse3
    if fuse is None or not pts.is_cuda:
        return interpolate_ms_features_tilted(
            pts=pts, ms_grids=ms_grids, rotation_matrices=rotation_matrices
        )
    per_level: list[torch.Tensor] = []
    for level in ms_grids:
        if isinstance(level, (tuple, list)):
            plane0, plane1, plane2 = level
            if fuse3 is not None:
                per_level.append(fuse3(pts, rotation_matrices, plane0, plane1, plane2))
            else:
                _warn_no_fuse3()
                per_level.append(
                    interpolate_ms_features_tilted(
                        pts=pts,
                        ms_grids=[(plane0, plane1, plane2)],
                        rotation_matrices=rotation_matrices,
                    )
                )
        else:
            per_level.append(fuse(pts, rotation_matrices, level))
    return torch.cat(per_level, dim=-1)
