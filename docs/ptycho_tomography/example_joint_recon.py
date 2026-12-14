"""A tiny joint ptychographic-tomography reconstruction, end to end.

Simulates a 4D-STEM tilt series of a small 3D object (three Gaussian blobs) with the library's
own forward model, then reconstructs the volume from it with a K-Planes object. Runs in a few
minutes on one GPU (slowly on a CPU).

    python example_joint_recon.py                 # K-Planes, first GPU if there is one
    python example_joint_recon.py --backend voxel
    python example_joint_recon.py --iters 40 --out ./example_out

The parts that matter for real data are marked "REAL DATA" below.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from quantem.core import config
from quantem.core.datastructures.dataset4dstem import Dataset4dstem
from quantem.core.ml import OptimizerParams
from quantem.core.utils.utils import electron_wavelength_angstrom
from quantem.diffractive_imaging.detector_models import DetectorPixelated
from quantem.diffractive_imaging.probe_models import ProbePixelated
from quantem.ptycho_tomography import (
    ObjectKPlanesTomo,
    ObjectVoxelTomo,
    PtychoTomoDatasetRaster,
    PtychoTomography,
)

# --- experiment (small on purpose) ---
ENERGY_EV = 300e3
N_DET = 32  # detector pixels per side
Q_MAX = 0.5  # 1/Å at the detector edge -> 1.0 Å object pixels
SEMIANGLE_Q = Q_MAX / 2  # probe aperture in 1/Å
C10_A = 30.0  # defocus, Å
SCAN_STEP_A = 2.0
SCAN_GPTS = (8, 8)
TILTS_DEG = [-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0]
THICKNESS_A = 12.0
NUM_SLICES = 6
BOX_A = (THICKNESS_A, 28.0, 28.0)  # (z, y, x) specimen box, Å


def probe_array() -> np.ndarray:
    """Defocused probe on the detector grid, unit total intensity."""
    real_sampling = 1 / Q_MAX / 2
    recip_sampling = 2 * Q_MAX / N_DET
    q1 = np.fft.fftfreq(N_DET, real_sampling)
    q = np.sqrt(q1[:, None] ** 2 + q1[None, :] ** 2)
    aperture = np.sqrt(np.clip((SEMIANGLE_Q - q) / recip_sampling + 0.5, 0, 1))
    chi = np.pi * electron_wavelength_angstrom(ENERGY_EV) * C10_A * q**2
    pf = aperture * np.exp(-1j * chi)
    pf /= np.sqrt(np.sum(np.abs(pf) ** 2))
    return (np.fft.ifft2(pf) * N_DET).astype(np.complex64)


def make_probe() -> ProbePixelated:
    semiangle_mrad = electron_wavelength_angstrom(ENERGY_EV) * SEMIANGLE_Q * 1e3
    return ProbePixelated.from_array(
        num_probes=1,
        probe_params={"energy": ENERGY_EV, "C10": C10_A, "semiangle_cutoff": semiangle_mrad},
        probe_array=probe_array(),
    )


def make_dataset(arrays: list[np.ndarray]) -> PtychoTomoDatasetRaster:
    """REAL DATA: one Dataset4dstem per tilt (scan_y, scan_x, k_y, k_x), all with the same
    detector grid, plus the tilt angles in degrees. Scan grids may differ between tilts."""
    recip = 2 * Q_MAX / N_DET
    dsets = [
        Dataset4dstem.from_array(
            array=a.astype(np.float32),
            sampling=(SCAN_STEP_A, SCAN_STEP_A, recip, recip),
            units=("A", "A", "A^-1", "A^-1"),
        )
        for a in arrays
    ]
    return PtychoTomoDatasetRaster.from_dataset4dstem_list(dsets, TILTS_DEG, verbose=0)


def simulate(device: str) -> list[np.ndarray]:
    """Diffraction intensities of a three-blob object, using the reconstruction's own forward
    model (a voxel object holding the true density)."""
    blank = [np.ones((*SCAN_GPTS, N_DET, N_DET), np.float32) for _ in TILTS_DEG]
    truth = ObjectVoxelTomo.from_uniform(
        thickness_A=THICKNESS_A, num_slices=NUM_SLICES, num_z_voxels=NUM_SLICES, rng=0
    )
    pt = PtychoTomography.from_models(
        dset=make_dataset(blank),
        obj_model=truth,
        probe_model=make_probe(),
        detector_model=DetectorPixelated(),
        device=device,
        rng=0,
        verbose=False,
    )
    pt.preprocess(specimen_box_A=BOX_A)
    d, h, w = truth.volume_shape
    hz, hy, hx = truth._box_half_extents  # pyright: ignore[reportPrivateUsage]
    z, y, x = torch.meshgrid(
        torch.linspace(-hz, hz, d),
        torch.linspace(-hy, hy, h),
        torch.linspace(-hx, hx, w),
        indexing="ij",
    )
    centres = torch.tensor([[-2.5, 1.5, 3.0], [2.0, -2.5, -1.0], [3.5, 3.0, -3.0]])
    r2 = ((torch.stack([z, y, x], -1)[..., None, :] - centres) ** 2).sum(-1)
    truth.set_volume((torch.tensor([0.4, 0.3, 0.5]) * torch.exp(-r2 / 6.5)).sum(-1))

    out = []
    with torch.no_grad():
        n = pt.dset.num_gpts
        for start in range(0, n, 128):
            idx = torch.arange(start, min(start + 128, n))
            payload, _pos, frac, descan = pt.dset.forward(idx, pt.obj_padding_px)
            patches = pt.obj_model.forward(payload)
            _, exit_waves = pt.forward_operator(patches, pt.probe_model.forward(frac), descan)
            out.append(pt.detector_model.forward(exit_waves).cpu())
    data = torch.cat(out).numpy()
    per_tilt = int(np.prod(SCAN_GPTS))
    return [
        data[i * per_tilt : (i + 1) * per_tilt].reshape(*SCAN_GPTS, N_DET, N_DET)
        for i in range(len(TILTS_DEG))
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Tiny joint ptycho-tomography reconstruction")
    ap.add_argument("--backend", choices=("kplanes", "voxel"), default="kplanes")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--device", default="gpu" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=Path("ptycho_tomo_example_out"))
    args = ap.parse_args()
    config.set_device(args.device)
    device = "cuda:0" if args.device == "gpu" else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)

    arrays = simulate(device)

    # REAL DATA: build the dataset from your per-tilt 4D-STEM arrays instead.
    dset = make_dataset(arrays)
    if args.backend == "kplanes":
        # A tilted K-Planes field. Uses the fused quantem-cuda kernel when it is installed
        # (obj.use_fused_kernel = False forces the pure-torch path).
        obj = ObjectKPlanesTomo.from_uniform(
            thickness_A=THICKNESS_A,
            num_slices=NUM_SLICES,
            num_z_voxels=NUM_SLICES,
            M_features=8,
            resolution=(16, 32, 32),
            multiscale_res_multipliers=(0.5, 1.0),
            tilted=True,
            T=2,
            rng=0,
        )
        optimizer_params = {
            "object": {
                "grids": OptimizerParams.Adam(lr=1e-2),
                "sigma_net": OptimizerParams.Adam(lr=1e-3),
                "so3": OptimizerParams.Adam(lr=1e-3),
            }
        }
        print(f"fused K-Planes kernel: {obj.fused_kernel_active}")
    else:
        obj = ObjectVoxelTomo.from_uniform(
            thickness_A=THICKNESS_A, num_slices=NUM_SLICES, num_z_voxels=NUM_SLICES, rng=0
        )
        optimizer_params = {"object": OptimizerParams.Adam(lr=1e-2)}
    # REAL DATA, thick or light-element samples: obj.absorption_kappa = 0.03 adds an
    # absorption proportional to the phase (transmission exp((i - kappa) * phase)).

    pt = PtychoTomography.from_models(
        dset=dset,
        obj_model=obj,
        probe_model=make_probe(),
        detector_model=DetectorPixelated(),
        device=device,
        rng=0,
        verbose=False,
    )
    # REAL DATA: specimen_box_A is the physical box to reconstruct (Å); force_com_rotation is the
    # detector-to-scan rotation in degrees, shared by all tilts; low_memory=True keeps only the reconstruction targets (use it for large series);
    # normalize_pattern_totals=True scales every pattern of a tilt to the same total.
    pt.preprocess(specimen_box_A=BOX_A, low_memory=True)

    half = args.iters // 2
    pt.reconstruct(num_iters=half, optimizer_params=optimizer_params, batch_size=64)
    # A run can be split: write a checkpoint, and continue it later in a new process by
    # building the same objects, calling reconstruct(num_iters=0, reset=True, <same settings>),
    # then load_checkpoint(path) and reconstruct(reset=False, ...).
    pt.save_checkpoint(args.out / "run.ckpt")
    pt.reconstruct(num_iters=args.iters - half, batch_size=64)

    losses = pt.iter_losses
    print(f"loss {losses[0]:.4g} -> {losses[-1]:.4g} over {len(losses)} iterations")
    np.save(args.out / "volume.npy", pt.volume)
    pt.save(args.out / "recon.zip", mode="o")  # full result; raw data excluded by default
    print(f"volume {pt.volume.shape} written to {args.out}")


if __name__ == "__main__":
    main()
