"""Multi-tilt 4D-STEM dataset model for joint ptycho-tomography.

``PtychoTomoDatasetRaster`` aggregates a tilt series of per-tilt ``PtychographyDatasetRaster``
instances into the flat ``(tilt x scan position)`` index space the ptychography reconstruction
loop expects, by subclassing the same base and concatenating into the *inherited* storage
(targets, scan-position / descan parameters, amplitudes). Mixed-tilt shuffled batches, the
DataLoader protocol, multi-GPU samplers, and ``error_estimate`` then work unchanged.

Per-tilt geometry (tilt angle + pose-correction slots) lives here, mirroring the tomography
module's design. Phase 1 of pose refinement (2026-08) makes the per-tilt beam-frame SHIFTS a
learned quantity (``set_learn_pose_shifts``), phase 2 the tilt-axis angles z1 / z3
(``set_learn_pose_angles``), and task 2 (2026-09) a per-dataset probe DEFOCUS offset
(``set_learn_defocus``; it moves only the probe, through the reconstruction loop's probe
pre-propagation, never the object query; unlike the shifts and the angles it has NO pinned
reference row -- every dataset's offset is learned, decision 2026-09-07). ``forward`` returns a :class:`PtychoTomoPatchData`
payload carrying beam-frame patch coordinates, per-element beam->specimen rotation matrices and
(when active) per-element beam-frame shifts, which the rotation-aware object models consume.
Only implicit (coordinate-queried) object models are supported — there is no integer
patch-index path through a rotated volume.
"""

import warnings
from dataclasses import replace
from typing import Any, Literal, Sequence, cast

import numpy as np
import torch
import torch.nn as nn

from quantem.core import config
from quantem.core.datastructures.dataset3d import Dataset3d
from quantem.core.datastructures.dataset4dstem import Dataset4dstem
from quantem.core.ml.optimizer_mixin import OptimizerMixin, OptimizerParams
from quantem.diffractive_imaging.dataset_models import (
    DatasetConstraints,
    PtychographyDatasetRaster,
)
from quantem.ptycho_tomography.geometry import (
    PtychoTomoPatchData,
    PtychoTomoStackPatchData,
    rot_beam_to_spec,
    whole_pixel_patch_indices,
)


def _normalize_pattern_totals(ds: PtychographyDatasetRaster, target: float | None) -> None:
    """Scale every centred pattern of one preprocessed tilt to the same total intensity
    (``target``, or the tilt's mean total when None), in place."""
    amps = ds.centered_amplitudes
    totals = amps.square().sum(dim=(-2, -1)).double()
    goal = float(totals.mean()) if target is None else float(target)
    factor = goal / torch.clamp(totals, min=1e-3 * goal)
    amps.mul_(factor.sqrt().to(amps.dtype).view(-1, 1, 1))
    ratio = float((factor * totals).mean() / totals.mean())
    ds.mean_diffraction_intensity = ds.mean_diffraction_intensity * ratio
    amp_sums = amps.sum(dim=(-2, -1)).double()
    amp_ratio = float(amp_sums.mean() / (amp_sums / factor.sqrt()).mean())
    ds.mean_diffraction_amplitude = ds.mean_diffraction_amplitude * amp_ratio
    ds._amplitudes = None
    ds._intensities = None
    ds._centered_intensities = None


class PtychoTomoDatasetRaster(DatasetConstraints):
    """Tilt series of raster 4D-STEM scans presented as one flat ptychography dataset.

    Construction wraps each tilt in a :class:`PtychographyDatasetRaster` (kept in
    ``self.tilt_datasets`` as preprocessing containers); the concatenated diffraction stack backs
    the inherited storage, so ``num_gpts = sum(per-tilt scan points)`` and all per-position
    parameters/targets are flat-indexed. ``_tilt_offsets`` maps flat indices to tilts.

    Scope: known tilt angles, no descan learning. Per-scan-position correction (2026-11) is
    opt-in: ``set_scan_positions_init`` loads measured positions per dataset and
    ``set_learn_scan_positions`` learns them (see the scan-position region). Every tilt must share the
    detector geometry (``roi_shape``, ``detector_sampling``); the scan grid (``gpts``,
    ``scan_sampling``) MAY differ per tilt (2026-09-09, plan-view step 02: the scan across the
    layers widens with tilt). ASSUMPTION BAKED IN: the object grid, the lateral FOV and the scan
    centre (rotation pivot) are taken from the REFERENCE tilt = the dataset with the smallest
    |tilt| (``ref_tilt_index``), and every other tilt's scan is centred on that pivot
    (``_set_initial_scan_positions_px``). Pose refinement: the per-tilt beam-frame shift ``_pose_shifts`` (phase 1) and the
    per-tilt tilt-axis Euler angles ``_pose_z1`` / ``_pose_z3`` (phase 2) are learnable
    (``set_learn_pose_shifts`` / ``set_learn_pose_angles``, each gauge-fixed by pinning the
    reference tilt — see the pose refinement region), as is the per-dataset probe defocus
    offset ``_defocus_offset_A`` (task 2, ``set_learn_defocus``; NOT gauge-fixed: the
    pixelated probe keeps its own focus, so every row, the reference's included, is learned
    absolutely); ``_pose_dtheta``
    (the tilt-angle offset) exists but stays frozen. Per-tilt CoM rotation is forced to zero —
    solving it per tilt would scramble the cross-tilt geometry.
    """

    # registered buffer / parameter types (mirrors the base's _patch_indices declaration)
    _tilt_offsets: torch.Tensor
    _tilt_angles_deg: torch.Tensor
    _slab_window_flag: torch.Tensor
    # transient per-batch stash: the offset (Å along the beam) the PROBE must be Fresnel
    # pre-propagated by for each batch element -- the slab-window offset minus the per-dataset
    # defocus offset. Consumed once by PtychoTomography.forward_operator, never serialized
    # non-None. (The payload's ``window_dz_A``, which moves the OBJECT query, is separate.)
    _last_probe_dz_A: torch.Tensor | None = None
    _scan_center_px: torch.Tensor
    _pose_z1: nn.Parameter
    _pose_dtheta: nn.Parameter
    _pose_z3: nn.Parameter
    _pose_shifts: nn.Parameter
    _pose_shifts_init: torch.Tensor
    _pose_shifts_accum: torch.Tensor
    _pose_z1_init: torch.Tensor
    _pose_z3_init: torch.Tensor
    _pose_z1_accum: torch.Tensor
    _pose_z3_accum: torch.Tensor
    _defocus_offset_A: nn.Parameter
    _defocus_offset_init_A: torch.Tensor
    _defocus_offset_accum: torch.Tensor
    # lazily registered buffers (2026-11; see _ensure_pose_tilt_state /
    # _ensure_scan_position_state / set_intensity_scale)
    _pose_dtheta_init: torch.Tensor
    _pose_dtheta_accum: torch.Tensor
    _scan_pos_load_A: torch.Tensor
    _scan_pos_loaded: torch.Tensor
    _intensity_scale: torch.Tensor
    # class-level defaults so a wrapper deserialized from a pre-defocus cache (which bypasses
    # ``__init__``) reads them in ``forward`` without any per-call guard; the parameter and
    # buffers themselves are materialised lazily by ``_ensure_defocus_state``
    _learn_defocus: bool = False
    _defocus_active: bool = False
    # per-scan-position correction (2026-11), same lazy pattern: the load buffers
    # (``_scan_pos_load_A`` / ``_scan_pos_loaded``) exist only once positions were loaded, and
    # the plain geometry attributes below are rebuilt by every ``_set_initial_scan_positions_px``
    _scan_pos_remove_mean: bool = True
    _scan_pos_max_disp_A: float | None = None
    # (num_tilts, 2) px: where each dataset's Å origin (its nominal anchor) sits in the flat grid
    _scan_block_origin_px: torch.Tensor | None = None
    # (num_gpts, 2) px: the regular (nominal) grid after centring -- the pivot is taken from it
    _scan_nominal_px: torch.Tensor | None = None
    # learnable small-tilt offset ``_pose_dtheta`` (2026-11, stack backend); lazy like the above
    _learn_pose_tilt: bool = False
    # stack backend (whole-pixel gathers + tilted propagator) instead of the rotated query
    _whole_pixel_object: bool = False
    # transient per-batch stashes for PtychoTomography.forward_operator (consumed once, like
    # ``_last_probe_dz_A``): the per-pattern small-tilt vector ``(tan_r, tan_c)`` of the stack
    # backend and the per-pattern probe amplitude factor sqrt(intensity scale)
    _last_tilt_tan: torch.Tensor | None = None
    _last_amp_scale: torch.Tensor | None = None
    _stack_tilt_active: bool | None = None  # None = recompute on the next stack forward
    _intensity_scale_active: bool = False
    _pose_last_tilt_grad_max: float = 0.0

    def __init__(
        self,
        tilt_datasets: list[PtychographyDatasetRaster],
        tilt_angles_deg: "np.ndarray | torch.Tensor | list[float]",
        detector_mask: torch.Tensor | np.ndarray | None = None,
        verbose: int | bool = 1,
        _token: object | None = None,
    ):
        if len(tilt_datasets) < 1:
            raise ValueError("tilt_datasets must contain at least one dataset")
        angles = np.atleast_1d(np.asarray(tilt_angles_deg, dtype=float))
        if len(angles) != len(tilt_datasets):
            raise ValueError(
                f"got {len(angles)} tilt angles for {len(tilt_datasets)} tilt datasets"
            )
        # reference tilt = smallest |tilt| (tilt 0 in every live series): its scan grid defines
        # the object grid / FOV / scan centre for the whole series (class docstring)
        ref_index = int(np.argmin(np.abs(angles)))
        ref = tilt_datasets[ref_index]
        grids_differ = False
        for i, ds in enumerate(tilt_datasets):
            if not isinstance(ds, PtychographyDatasetRaster):
                raise TypeError(
                    f"tilt_datasets[{i}] must be a PtychographyDatasetRaster, got {type(ds)}"
                )
            same_detector = np.array_equal(ds.roi_shape, ref.roi_shape) and np.allclose(
                ds.detector_sampling, ref.detector_sampling
            )
            if not same_detector:
                raise ValueError(
                    f"tilt_datasets[{i}] detector geometry (roi_shape / detector_sampling) "
                    f"differs from the reference tilt {ref_index}; every tilt must share it"
                )
            if len(ds.gpts) != len(ref.gpts):
                raise ValueError(
                    f"tilt_datasets[{i}] scan dimensionality {len(ds.gpts)} != {len(ref.gpts)}"
                )
            if not (
                np.array_equal(ds.gpts, ref.gpts)
                and np.allclose(ds.scan_sampling, ref.scan_sampling)
            ):
                grids_differ = True
        if grids_differ and verbose:
            print(
                "per-tilt scan grids differ (gpts x sampling): "
                + ", ".join(
                    f"{float(a):+.0f}deg {tuple(int(g) for g in ds.gpts)}x"
                    f"{tuple(round(float(v), 4) for v in ds.scan_sampling)}"
                    for a, ds in zip(angles, tilt_datasets)
                )
                + f"; object grid / pivot from the reference tilt {ref_index}",
                flush=True,
            )

        arrays = [self._tilt_array_3d(ds) for ds in tilt_datasets]
        concat = Dataset3d.from_array(
            array=np.concatenate(arrays, axis=0),
            name="ptycho_tomo_tilt_series",
            origin=ref.dset.origin,
            sampling=ref.dset.sampling,
            units=ref.dset.units,
        )
        self.tilt_datasets = tilt_datasets  # plain list: not registered as submodules
        self._ref_tilt_index = ref_index
        super().__init__(
            dset=concat,
            detector_mask=detector_mask,
            verbose=verbose,
            learn_descan=False,
            learn_scan_positions=False,
            _token=_token,
        )
        # implicit-object only: drop the (num_gpts, *roi) int32 patch-index buffer (the rotated
        # forward never gathers integer patches; for a 5-tilt series this saves >1 GB)
        self._patch_indices = torch.empty(0, dtype=torch.int32)

        real_dtype = getattr(torch, config.get("dtype_real"))
        counts = [int(ds.num_gpts) for ds in tilt_datasets]
        self.register_buffer(
            "_tilt_offsets", torch.tensor(np.concatenate([[0], np.cumsum(counts)])).long()
        )
        self.register_buffer("_tilt_angles_deg", torch.as_tensor(angles, dtype=real_dtype))
        # Per-tilt pose-correction slots (tomography convention: z1 / x-tilt offset / z3 Euler
        # angles + beam-frame shifts). All frozen at construction; ``set_learn_pose_shifts``
        # flips the shift slot (an optimizer group + requires_grad, not an interface change).
        num_tilts = len(tilt_datasets)
        self._pose_z1 = nn.Parameter(torch.zeros(num_tilts, dtype=real_dtype), requires_grad=False)
        self._pose_dtheta = nn.Parameter(
            torch.zeros(num_tilts, dtype=real_dtype), requires_grad=False
        )
        self._pose_z3 = nn.Parameter(torch.zeros(num_tilts, dtype=real_dtype), requires_grad=False)
        self._pose_shifts = nn.Parameter(
            torch.zeros(num_tilts, 2, dtype=real_dtype), requires_grad=False
        )
        # Pose-refinement state (phase 1: shifts). ``_pose_shifts_init`` is the baseline
        # ``reset()`` returns to and the value the reference tilt is pinned at; the reference
        # tilt (argmin |tilt|) is the translation gauge -- a constant added to every tilt's shift
        # is exactly an object translation, so its row never moves. ``_pose_shifts_accum``
        # accumulates the (rank-averaged) gradient over M batches for one pose step.
        self.register_buffer("_pose_shifts_init", torch.zeros(num_tilts, 2, dtype=real_dtype))
        self.register_buffer("_pose_shifts_accum", torch.zeros(num_tilts, 2, dtype=real_dtype))
        # Phase 2: the same baseline / accumulator pair for the tilt-axis angles z1 and z3 (deg).
        # The reference tilt's angle rows are the rotation gauge (a global object rotation
        # would change the reference matrix), pinned exactly like the shift row.
        self.register_buffer("_pose_z1_init", torch.zeros(num_tilts, dtype=real_dtype))
        self.register_buffer("_pose_z3_init", torch.zeros(num_tilts, dtype=real_dtype))
        self.register_buffer("_pose_z1_accum", torch.zeros(num_tilts, dtype=real_dtype))
        self.register_buffer("_pose_z3_accum", torch.zeros(num_tilts, dtype=real_dtype))
        # Task 2: per-DATASET probe defocus offset (Å) with the same baseline / accumulator pair.
        # One row per entry of ``tilt_datasets``, indexed by ``tilt_index_of`` like every pose
        # row -- never keyed by the tilt-angle value, so a defocus series (several datasets
        # sharing one angle) reuses it unchanged; the reference row is the reference DATASET.
        # ``effective defocus of dataset t = probe-model defocus + _defocus_offset_A[t]``; the
        # forward realises it by pre-propagating the probe by ``-offset`` (see ``forward``).
        # No gauge pin on this slot (decision 2026-09-07 after task 2 D5): the pixelated probe
        # keeps its nominal focus, so a defocus offset is absolute, not relative to the
        # reference dataset -- pinning the reference row only denies that dataset its
        # correction. Every row is learned; ``reference_tilt_idx`` does not touch it.
        self._defocus_offset_A = nn.Parameter(
            torch.zeros(num_tilts, dtype=real_dtype), requires_grad=False
        )
        self.register_buffer("_defocus_offset_init_A", torch.zeros(num_tilts, dtype=real_dtype))
        self.register_buffer("_defocus_offset_accum", torch.zeros(num_tilts, dtype=real_dtype))
        self._learn_pose_shifts: bool = False
        self._learn_pose_angles: bool = False
        self._learn_defocus = False  # (annotated once, at class level)
        self._pose_shifts_active: bool = False  # gather shifts_A in forward (learning or nonzero)
        self._defocus_active = False  # gather the defocus offset in forward (same rule)
        self._reference_tilt_idx: int = int(np.argmin(np.abs(angles)))
        self._pose_steps_per_iter: int = 0  # 0 = per-batch steps (M = 1)
        self._pose_accum_steps: int = 1  # M: batches accumulated per pose step
        self._pose_accum_count: int = 0
        self._pose_step_count: int = 0
        self._pose_lr_hold: int = 0
        self._pose_lr_decay: float = 1.0
        self._pose_lr_floor: float = 0.0
        self._pose_angle_lr_floor: float = 0.0  # deg/step floor for the ``pose_angles`` group
        self._pose_defocus_lr_floor: float = 0.0  # Å/step floor for the ``pose_defocus`` group
        self._pose_lr_warmup: int = 0
        # LR of every pose group at the first pose step (warm-up target), keyed by group name
        self._pose_lr_base: dict[str, float] | None = None
        # diagnostics of the last pose step: rms / max |grad| over the non-reference rows (the
        # gradient that Adam saw, i.e. after accumulation), for the per-iteration history
        self._pose_last_grad_rms: float = 0.0
        self._pose_last_grad_max: float = 0.0
        self._pose_last_angle_grad_rms: float = 0.0
        self._pose_last_angle_grad_max: float = 0.0
        self._pose_last_defocus_grad_rms: float = 0.0
        self._pose_last_defocus_grad_max: float = 0.0
        # Beam-frame coordinate origin in scan-grid pixels (set at preprocess): the center of
        # the scan grid, anchored to the specimen-box center. Coordinates are emitted in Å
        # relative to this point (see PtychoTomoPatchData).
        self.register_buffer("_scan_center_px", torch.full((2,), torch.nan, dtype=real_dtype))

    @staticmethod
    def _tilt_array_3d(ds: PtychographyDatasetRaster) -> np.ndarray:
        arr = ds.dset.array if ds.dset.array is not None else ds.dset.tensor.cpu().numpy()
        return np.asarray(arr)

    # region --- factories ---
    @classmethod
    def from_datasets(
        cls,
        tilt_datasets: list[PtychographyDatasetRaster],
        tilt_angles_deg: "np.ndarray | torch.Tensor | list[float]",
        detector_mask: torch.Tensor | np.ndarray | None = None,
        verbose: int | bool = 1,
    ) -> "PtychoTomoDatasetRaster":
        return cls(
            tilt_datasets=tilt_datasets,
            tilt_angles_deg=tilt_angles_deg,
            detector_mask=detector_mask,
            verbose=verbose,
            _token=cls._token,
        )

    @classmethod
    def from_dataset4dstem_list(
        cls,
        dsets: list[Dataset4dstem],
        tilt_angles_deg: "np.ndarray | torch.Tensor | list[float]",
        detector_mask: torch.Tensor | np.ndarray | None = None,
        verbose: int | bool = 1,
    ) -> "PtychoTomoDatasetRaster":
        """Wrap a list of per-tilt ``Dataset4dstem`` (ordered like ``tilt_angles_deg``)."""
        tilt_datasets = [
            PtychographyDatasetRaster.from_dataset4dstem(
                d, verbose=False, learn_descan=False, learn_scan_positions=False
            )
            for d in dsets
        ]
        return cls.from_datasets(
            tilt_datasets=tilt_datasets,
            tilt_angles_deg=tilt_angles_deg,
            detector_mask=detector_mask,
            verbose=verbose,
        )

    # endregion --- factories ---

    # region --- tilt geometry ---
    @property
    def num_tilts(self) -> int:
        return len(self.tilt_datasets)

    @property
    def tilt_angles_deg(self) -> torch.Tensor:
        return self._tilt_angles_deg

    @property
    def tilt_offsets(self) -> torch.Tensor:
        """Flat-index offsets of each tilt, shape ``(num_tilts + 1,)``."""
        return self._tilt_offsets

    def tilt_index_of(self, batch_indices: torch.Tensor) -> torch.Tensor:
        """Map flat scan indices to tilt indices, shape-preserving."""
        return torch.bucketize(batch_indices, self._tilt_offsets[1:], right=True)

    def rotations(self) -> torch.Tensor:
        """Current beam->specimen rotation matrices per tilt, ``(num_tilts, 3, 3)``."""
        return rot_beam_to_spec(
            self._pose_z1,
            self._tilt_angles_deg + self._pose_dtheta,
            self._pose_z3,
            device=self._tilt_angles_deg.device,
            dtype=self._tilt_angles_deg.dtype,
        )

    # endregion --- tilt geometry ---

    # region --- pose refinement (phase 1: per-tilt beam-frame shifts; phase 2: z1 / z3) ---
    # Convention: ``_pose_shifts[t] = (dy, dx)`` in Å, beam frame, SUBTRACTED from the patch
    # coordinates before rotation (object_models.ObjectPtychoTomoBase.forward); a specimen
    # physically displaced by +d in the beam frame is recovered as shift = +d. Angles:
    # ``rotations() = rot_beam_to_spec(_pose_z1, tilt + _pose_dtheta, _pose_z3)`` (degrees,
    # geometry.py) -- the beam->specimen matrix the object is queried with; a series whose tilt
    # axis is rotated in-plane by +phi is recovered as z1 = +phi, z3 = -phi. Defocus:
    # ``_defocus_offset_A[t]`` (Å) is ADDED to the probe model's defocus for dataset t, realised
    # by propagating the probe by ``-offset`` (the probe is ``A(k) exp(+i pi lambda k^2 f)``,
    # C10 = -f, and propagation by dz multiplies by ``exp(-i pi lambda k^2 dz)``, so propagating
    # by dz LOWERS the defocus by dz -- pinned by test_ptycho_tomography.py::TestPoseDefocus);
    # data taken with the probe at f + d are recovered as offset = +d. Gauge: the reference
    # tilt's shift and angle rows are pinned to their baselines (gradient masked after the DDP
    # all-reduce, value re-copied after every optimizer step); the defocus row is NOT pinned.
    @property
    def learn_pose_shifts(self) -> bool:
        return self._learn_pose_shifts

    def set_learn_pose_shifts(self, enabled: bool) -> None:
        """Make the per-tilt shifts learnable (adds the ``pose_shifts`` optimizer group).

        ``_pose_dtheta`` is owned by ``set_learn_pose_tilt`` (frozen unless that is on); the
        z1 / z3 slots are owned by ``set_learn_pose_angles``. Disabling with an optimizer attached removes it when
        nothing else is learned, otherwise the dataset optimizer is rebuilt without the group
        (a learned table stays applied either way).
        """
        enabled = bool(enabled)
        changed = enabled != self._learn_pose_shifts
        self._learn_pose_shifts = enabled
        self._pose_shifts.requires_grad_(enabled)
        self._pose_dtheta.requires_grad_(self.learn_pose_tilt)
        self._refresh_pose_shifts_active()
        self._sync_pose_optimizer(changed)

    @property
    def learn_pose_angles(self) -> bool:
        return getattr(self, "_learn_pose_angles", False)

    def set_learn_pose_angles(self, enabled: bool) -> None:
        """Make the per-tilt tilt-axis angles z1 and z3 learnable (one ``pose_angles`` optimizer
        group, LR in deg/step). ``_pose_dtheta`` is left to ``set_learn_pose_tilt``. The angle
        path needs no forward change: ``rotations()`` already feeds both parameters into
        ``rot_beam_to_spec``, and the autograd graph through it is only built while
        ``requires_grad`` is set (the no-pose path stays bit-identical)."""
        self._ensure_pose_angle_state()
        enabled = bool(enabled)
        changed = enabled != self._learn_pose_angles
        self._learn_pose_angles = enabled
        self._pose_z1.requires_grad_(enabled)
        self._pose_z3.requires_grad_(enabled)
        self._pose_dtheta.requires_grad_(self.learn_pose_tilt)
        self._stack_tilt_active = None
        self._sync_pose_optimizer(changed)

    @property
    def learn_defocus(self) -> bool:
        return self._learn_defocus

    def set_learn_defocus(self, enabled: bool) -> None:
        """Make the per-dataset probe defocus offset learnable (one ``pose_defocus`` optimizer
        group, LR in Å/step). The forward gathers the offset only while it is learned or
        nonzero (``_defocus_active``, refreshed here with one device sync -- never per
        forward), so the no-defocus path stays bit-identical."""
        self._ensure_defocus_state()
        enabled = bool(enabled)
        changed = enabled != self._learn_defocus
        self._learn_defocus = enabled
        self._defocus_offset_A.requires_grad_(enabled)
        self._refresh_defocus_active()
        self._sync_pose_optimizer(changed)

    @property
    def learn_pose_tilt(self) -> bool:
        return bool(getattr(self, "_learn_pose_tilt", False))

    def set_learn_pose_tilt(self, enabled: bool) -> None:
        """Make the per-dataset tilt-angle offset ``_pose_dtheta`` learnable (one ``pose_tilt``
        optimizer group, LR in deg/step; 2026-11, written for the stack backend, where it sets
        the size of the per-slice wave shift). ``rotations()`` already adds it to the tilt
        angle, so it also works with the rotating backends. The reference dataset's row is the
        gauge (a common tilt of every dataset is a shear of the object) and is pinned like the
        shift and angle rows. Independent of ``set_learn_pose_angles`` (z1 / z3)."""
        self._ensure_pose_tilt_state()
        enabled = bool(enabled)
        changed = enabled != self.learn_pose_tilt
        self._learn_pose_tilt = enabled
        self._pose_dtheta.requires_grad_(enabled)
        self._stack_tilt_active = None
        self._sync_pose_optimizer(changed)

    def _has_pose_tilt_state(self) -> bool:
        return "_pose_dtheta_init" in self._buffers

    def _ensure_pose_tilt_state(self) -> None:
        """Materialise the tilt-offset baseline / accumulator buffers (zeros = today's state:
        ``_pose_dtheta`` frozen at zero). Lazy so that wrappers that never learn the tilt keep
        exactly their old state dict."""
        if self._has_pose_tilt_state():
            return
        ref = self._pose_dtheta.detach()
        self.register_buffer("_pose_dtheta_init", torch.zeros_like(ref))
        self.register_buffer("_pose_dtheta_accum", torch.zeros_like(ref))

    def _zero_pose_tilt_accum(self) -> None:
        if self._has_pose_tilt_state():
            self._pose_dtheta_accum.zero_()

    def set_pose_tilt_init(
        self, dtheta_deg: "float | np.ndarray | torch.Tensor | list[Any]"
    ) -> None:
        """Set the per-dataset tilt-offset baseline ``(num_tilts,)`` in degrees (a scalar
        broadcasts) and start ``_pose_dtheta`` there; ``reset()`` returns to it. The reference
        dataset's entry is forced to zero (gauge)."""
        self._ensure_pose_tilt_state()
        p = self._pose_dtheta
        t = torch.as_tensor(np.asarray(dtheta_deg, dtype=float), dtype=p.dtype, device=p.device)
        if t.ndim == 0:
            t = t.expand(self.num_tilts).clone()
        if t.shape != (self.num_tilts,):
            raise ValueError(
                f"dtheta_deg must be a scalar or have shape ({self.num_tilts},), got "
                f"{tuple(t.shape)}"
            )
        ref = self._reference_tilt_idx
        if bool((t[ref] != 0).item()):
            warnings.warn(
                f"reference tilt {ref} tilt-offset init {float(t[ref])} deg ignored (gauge: "
                "zeroed)",
                stacklevel=2,
            )
            t = t.clone()
            t[ref] = 0.0
        with torch.no_grad():
            self._pose_dtheta_init.copy_(t)
            p.copy_(t)
            self._pose_shifts_accum.zero_()
            self._zero_pose_angle_accum()
            self._zero_defocus_accum()
            self._zero_pose_tilt_accum()
        self._pose_accum_count = 0
        self._stack_tilt_active = None

    @property
    def pose_dtheta_deg(self) -> torch.Tensor:
        """Detached copy of the live per-dataset tilt offset, ``(num_tilts,)`` degrees."""
        return self._pose_dtheta.detach().clone()

    @property
    def pose_dtheta_init_deg(self) -> torch.Tensor:
        self._ensure_pose_tilt_state()
        return self._pose_dtheta_init.detach().clone()

    def _sync_pose_optimizer(self, changed: bool) -> None:
        """Keep an attached dataset optimizer consistent with the learn flags.

        No optimizer / no change: nothing. Nothing learnable any more: remove it (phase-1
        behaviour). Otherwise rebuild it from the stored per-group specs so the torch param
        groups match ``get_optimization_parameters()`` again (the LR helpers index the two by
        position); a newly enabled group with no stored spec cannot be built -- warn, remove,
        and let the caller ``set_optimizer`` with a spec for it.
        """
        if not changed or not self.has_optimizer():
            return
        learnable = list(self.get_optimization_parameters())
        if not learnable:
            self.remove_optimizer()
            return
        specs = {k: v for k, v in self._optimizer_params.items() if k in learnable}
        if set(specs) != set(learnable):
            warnings.warn(
                f"{type(self).__name__}: pose group(s) {sorted(set(learnable) - set(specs))} "
                "have no optimizer spec; the dataset optimizer was removed -- call "
                "set_optimizer(...) with a spec for every learnable group",
                stacklevel=3,
            )
            self.remove_optimizer()
            return
        self._pose_lr_base = None
        self.set_optimizer(specs)

    def _has_pose_angle_state(self) -> bool:
        return "_pose_z1_init" in self._buffers

    def _ensure_pose_angle_state(self) -> None:
        """Materialise the phase-2 angle buffers on a wrapper deserialized from a phase-1 cache
        (zeros = the phase-1 state: angles frozen at zero)."""
        if self._has_pose_angle_state():
            return
        ref = self._pose_z1.detach()
        for name in ("_pose_z1_init", "_pose_z3_init", "_pose_z1_accum", "_pose_z3_accum"):
            self.register_buffer(name, torch.zeros_like(ref))
        self._learn_pose_angles = False

    def _pose_angle_slots(self) -> "tuple[tuple[nn.Parameter, torch.Tensor, torch.Tensor], ...]":
        """``((param, init, accum), ...)`` for z1 and z3, in the ``pose_angles`` group order."""
        return (
            (self._pose_z1, self._pose_z1_init, self._pose_z1_accum),
            (self._pose_z3, self._pose_z3_init, self._pose_z3_accum),
        )

    def _has_defocus_state(self) -> bool:
        return "_defocus_offset_A" in self._parameters

    def _ensure_defocus_state(self) -> None:
        """Materialise the task-2 defocus parameter and buffers on a wrapper deserialized from
        a phase-1/2 cache (zeros = that state: no defocus offset, frozen). Called by every
        defocus entry point and by ``reset()``."""
        if self._has_defocus_state():
            return
        ref = self._pose_z1.detach()
        self._defocus_offset_A = nn.Parameter(torch.zeros_like(ref), requires_grad=False)
        self.register_buffer("_defocus_offset_init_A", torch.zeros_like(ref))
        self.register_buffer("_defocus_offset_accum", torch.zeros_like(ref))
        self._learn_defocus = False
        self._defocus_active = False

    def _refresh_pose_shifts_active(self) -> None:
        # one device sync per call (never per forward): the gather is only skipped when nothing
        # could change the payload, which keeps the no-pose path bit-identical
        self._pose_shifts_active = self._learn_pose_shifts or bool(
            (self._pose_shifts.detach() != 0).any().item()
        )

    def _refresh_defocus_active(self) -> None:
        # same rule as the shifts: the probe pre-propagation is only skipped when nothing could
        # change it (keeps the no-defocus path bit-identical and FFT-free)
        self._defocus_active = self._learn_defocus or bool(
            (self._defocus_offset_A.detach() != 0).any().item()
        )

    def _zero_defocus_accum(self) -> None:
        if self._has_defocus_state():
            self._defocus_offset_accum.zero_()

    @property
    def reference_tilt_idx(self) -> int:
        """Index of the gauge tilt whose shift never moves (default ``argmin |tilt|``)."""
        return self._reference_tilt_idx

    @reference_tilt_idx.setter
    def reference_tilt_idx(self, idx: int) -> None:
        idx = int(idx)
        if not 0 <= idx < self.num_tilts:
            raise ValueError(f"reference_tilt_idx {idx} out of range for {self.num_tilts} tilts")
        self._reference_tilt_idx = idx
        if bool((self._pose_shifts_init[idx] != 0).any().item()):
            warnings.warn(
                f"reference tilt {idx} has a nonzero shift baseline "
                f"{self._pose_shifts_init[idx].tolist()} Å; it is pinned there (gauge) and will "
                "not be learned",
                stacklevel=2,
            )
        if self._has_pose_angle_state() and bool(
            (self._pose_z1_init[idx] != 0).item() or (self._pose_z3_init[idx] != 0).item()
        ):
            warnings.warn(
                f"reference tilt {idx} has a nonzero angle baseline (z1, z3) = "
                f"({float(self._pose_z1_init[idx])}, {float(self._pose_z3_init[idx])}) deg; it "
                "is pinned there (gauge) and will not be learned",
                stacklevel=2,
            )

    def set_pose_shift_init(self, shifts_A: "np.ndarray | torch.Tensor | list[Any]") -> None:
        """Set the per-tilt shift baseline ``(num_tilts, 2)`` in Å and start the live table there.

        This is both the "start the search here" knob (an external initialisation) and the
        deliberate-perturbation knob (recovery tests). The reference tilt's row is forced to
        zero (gauge). ``reset()`` returns to this baseline, not to zero.
        """
        t = torch.as_tensor(
            np.asarray(shifts_A, dtype=float),
            dtype=self._pose_shifts.dtype,
            device=self._pose_shifts.device,
        )
        if t.shape != (self.num_tilts, 2):
            raise ValueError(
                f"shifts_A must have shape ({self.num_tilts}, 2), got {tuple(t.shape)}"
            )
        ref = self._reference_tilt_idx
        if bool((t[ref] != 0).any().item()):
            warnings.warn(
                f"reference tilt {ref} shift init {t[ref].tolist()} Å ignored (gauge: zeroed)",
                stacklevel=2,
            )
            t = t.clone()
            t[ref] = 0.0
        with torch.no_grad():
            self._pose_shifts_init.copy_(t)
            self._pose_shifts.copy_(t)
            self._pose_shifts_accum.zero_()
            self._zero_pose_angle_accum()
            self._zero_defocus_accum()
            self._zero_pose_tilt_accum()
        self._pose_accum_count = 0
        self._refresh_pose_shifts_active()

    @property
    def pose_shifts_A(self) -> torch.Tensor:
        """Detached copy of the live per-tilt shift table, ``(num_tilts, 2)`` Å."""
        return self._pose_shifts.detach().clone()

    @property
    def pose_shifts_init_A(self) -> torch.Tensor:
        return self._pose_shifts_init.detach().clone()

    def _zero_pose_angle_accum(self) -> None:
        if self._has_pose_angle_state():
            self._pose_z1_accum.zero_()
            self._pose_z3_accum.zero_()

    def set_pose_angle_init(
        self,
        z1_deg: "np.ndarray | torch.Tensor | list[Any]",
        z3_deg: "np.ndarray | torch.Tensor | list[Any]",
    ) -> None:
        """Set the per-tilt tilt-axis angle baselines ``(num_tilts,)`` each, in degrees, and
        start the live parameters there (the angle twin of ``set_pose_shift_init``: the
        "start here" knob and the deliberate-perturbation knob). The reference tilt's entries
        are forced to zero (gauge: at the 0 deg tilt only z1 + z3 is even defined).
        ``reset()`` returns to this baseline."""
        self._ensure_pose_angle_state()
        vals = []
        for name, v in (("z1_deg", z1_deg), ("z3_deg", z3_deg)):
            t = torch.as_tensor(
                np.asarray(v, dtype=float), dtype=self._pose_z1.dtype, device=self._pose_z1.device
            )
            if t.shape != (self.num_tilts,):
                raise ValueError(
                    f"{name} must have shape ({self.num_tilts},), got {tuple(t.shape)}"
                )
            vals.append(t)
        z1, z3 = vals
        ref = self._reference_tilt_idx
        if bool((z1[ref] != 0).item() or (z3[ref] != 0).item()):
            warnings.warn(
                f"reference tilt {ref} angle init (z1, z3) = ({float(z1[ref])}, "
                f"{float(z3[ref])}) deg ignored (gauge: zeroed)",
                stacklevel=2,
            )
            z1, z3 = z1.clone(), z3.clone()
            z1[ref] = 0.0
            z3[ref] = 0.0
        with torch.no_grad():
            self._pose_z1_init.copy_(z1)
            self._pose_z3_init.copy_(z3)
            self._pose_z1.copy_(z1)
            self._pose_z3.copy_(z3)
            self._pose_shifts_accum.zero_()
            self._zero_pose_angle_accum()
            self._zero_defocus_accum()
            self._zero_pose_tilt_accum()
        self._pose_accum_count = 0
        self._stack_tilt_active = None

    def set_defocus_init(self, offsets_A: "float | np.ndarray | torch.Tensor | list[Any]") -> None:
        """Set the per-dataset defocus-offset baseline ``(num_tilts,)`` in Å (a scalar
        broadcasts to every dataset) and start the live parameter there -- the defocus twin of
        ``set_pose_shift_init``: the "start here" knob and the deliberate-perturbation knob.
        Every entry is kept, the reference dataset's included (there is no gauge on this slot).
        ``reset()`` returns to this baseline."""
        self._ensure_defocus_state()
        p = self._defocus_offset_A
        t = torch.as_tensor(np.asarray(offsets_A, dtype=float), dtype=p.dtype, device=p.device)
        if t.ndim == 0:
            t = t.expand(self.num_tilts).clone()
        if t.shape != (self.num_tilts,):
            raise ValueError(
                f"offsets_A must be a scalar or have shape ({self.num_tilts},), got "
                f"{tuple(t.shape)}"
            )
        with torch.no_grad():
            self._defocus_offset_init_A.copy_(t)
            p.copy_(t)
            self._pose_shifts_accum.zero_()
            self._zero_pose_angle_accum()
            self._zero_defocus_accum()
            self._zero_pose_tilt_accum()
        self._pose_accum_count = 0
        self._refresh_defocus_active()

    @property
    def defocus_offset_A(self) -> torch.Tensor:
        """Detached copy of the live per-dataset defocus-offset table, ``(num_tilts,)`` Å."""
        self._ensure_defocus_state()
        return self._defocus_offset_A.detach().clone()

    @property
    def defocus_offset_init_A(self) -> torch.Tensor:
        self._ensure_defocus_state()
        return self._defocus_offset_init_A.detach().clone()

    @property
    def pose_z1_deg(self) -> torch.Tensor:
        """Detached copy of the live per-tilt z1 table, ``(num_tilts,)`` degrees."""
        return self._pose_z1.detach().clone()

    @property
    def pose_z3_deg(self) -> torch.Tensor:
        """Detached copy of the live per-tilt z3 table, ``(num_tilts,)`` degrees."""
        return self._pose_z3.detach().clone()

    @property
    def pose_z1_init_deg(self) -> torch.Tensor:
        self._ensure_pose_angle_state()
        return self._pose_z1_init.detach().clone()

    @property
    def pose_z3_init_deg(self) -> torch.Tensor:
        self._ensure_pose_angle_state()
        return self._pose_z3_init.detach().clone()

    def set_pose_accum(self, steps_per_iter: int, batches_per_epoch: int | None = None) -> None:
        """Accumulate the shift gradient over ``M`` batches per pose step.

        ``steps_per_iter == 0`` steps every batch (``M = 1``). ``steps_per_iter >= 1`` takes that
        many pose steps per epoch: ``M = ceil(batches_per_epoch / steps_per_iter)``, and the
        epoch-end ``flush_pose_accum()`` takes the last (possibly shorter) step. The dataset
        cannot know the loader length, so ``batches_per_epoch`` is REQUIRED in that mode — a
        silent fallback here ran a whole campaign at the wrong setting once.
        """
        steps = int(steps_per_iter)
        if steps < 0:
            raise ValueError("steps_per_iter must be >= 0")
        if steps == 0:
            m = 1
        else:
            if batches_per_epoch is None:
                raise ValueError(
                    f"set_pose_accum(steps_per_iter={steps}) needs batches_per_epoch (the "
                    "per-rank training loader length); pass steps_per_iter=0 for per-batch steps"
                )
            b = int(batches_per_epoch)
            if b < 1:
                raise ValueError("batches_per_epoch must be >= 1")
            m = max(1, -(-b // steps))
        self._pose_steps_per_iter = steps
        self._pose_accum_steps = m
        self._pose_accum_count = 0
        with torch.no_grad():
            self._pose_shifts_accum.zero_()
            self._zero_pose_angle_accum()
            self._zero_defocus_accum()
            self._zero_pose_tilt_accum()

    @property
    def pose_accum_steps(self) -> int:
        """Batches accumulated per pose step (``M``)."""
        return self._pose_accum_steps

    @property
    def pose_step_count(self) -> int:
        """Pose steps taken since the last ``reset()``."""
        return self._pose_step_count

    @property
    def pose_last_grad_stats(self) -> tuple[float, float]:
        """``(rms, max)`` of the shift gradient used by the most recent pose step (Å⁻¹ units of
        the loss). Adam's step is ~lr only while this is large against its ``eps`` (1e-8)."""
        return self._pose_last_grad_rms, self._pose_last_grad_max

    @property
    def pose_last_angle_grad_stats(self) -> tuple[float, float]:
        """``(rms, max)`` of the z1 / z3 gradient used by the most recent pose step (deg⁻¹ units
        of the loss), over the non-reference rows of both angles."""
        return self._pose_last_angle_grad_rms, self._pose_last_angle_grad_max

    @property
    def pose_last_defocus_grad_stats(self) -> tuple[float, float]:
        """``(rms, max)`` of the defocus-offset gradient used by the most recent pose step
        (Å⁻¹ units of the loss), over the non-reference rows."""
        return self._pose_last_defocus_grad_rms, self._pose_last_defocus_grad_max

    def set_pose_lr_schedule(
        self,
        hold_steps: int = 0,
        decay: float = 1.0,
        floor: float = 0.0,
        warmup_steps: int = 0,
        angle_floor: float = 0.0,
        defocus_floor: float = 0.0,
    ) -> None:
        """Per-pose-step LR schedule: ramp linearly from ``lr / warmup_steps`` to the optimizer's
        LR over the first ``warmup_steps`` steps (so the first Adam steps cannot outrun a small
        gradient — the unfreeze kick of 2026-08-27), hold ``hold_steps`` steps, then multiply by
        ``decay`` after every step down to ``floor``. Dataset-owned because the model schedulers
        step per epoch and Adam's step is ~lr regardless of the gradient, so the LR is a travel
        budget in Å. The schedule is shared by every pose group (one pose step steps them all);
        each group ramps from and decays toward its own LR, with ``floor`` for ``pose_shifts``
        (Å/step), ``angle_floor`` for ``pose_angles`` (deg/step) and ``defocus_floor`` for
        ``pose_defocus`` (Å/step)."""
        if not 0.0 < float(decay) <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        if int(warmup_steps) < 0:
            raise ValueError("warmup_steps must be >= 0")
        self._pose_lr_hold = int(hold_steps)
        self._pose_lr_decay = float(decay)
        self._pose_lr_floor = float(floor)
        self._pose_angle_lr_floor = float(angle_floor)
        self._pose_defocus_lr_floor = float(defocus_floor)
        self._pose_lr_warmup = int(warmup_steps)
        self._pose_lr_base = None

    def _pose_param_groups(self) -> "list[tuple[str, dict[str, Any]]]":
        """``(group name, torch param group)`` pairs. ``set_optimizer`` builds the torch groups in
        ``get_optimization_parameters()`` order and ``reconnect_optimizer_to_parameters`` keeps
        it, so the two line up by position."""
        if self._optimizer is None:
            return []
        names = list(self.get_optimization_parameters())
        groups = list(self._optimizer.param_groups)
        if len(names) != len(groups):
            raise RuntimeError(
                f"dataset optimizer has {len(groups)} param groups but "
                f"get_optimization_parameters() names {names}"
            )
        return list(zip(names, groups))

    def pose_group_lr(self, key: str) -> float:
        """Current LR of one pose optimizer group (``0.0`` if absent)."""
        for name, pg in self._pose_param_groups():
            if name == key:
                return float(pg["lr"])
        return 0.0

    # dataset groups that are not pose groups: they step with the normal per-batch optimizer
    # step and are left out of the pose LR schedule (warm-up / hold / decay)
    _NON_POSE_GROUPS: tuple[str, ...] = ("descan", "scan_positions")

    def _pose_lr_before_step(self) -> None:
        """Warm-up: LR for pose step k (1-based) = base * min(1, k / warmup), per group."""
        if self._optimizer is None or self._pose_lr_warmup <= 0:
            return
        if self._pose_lr_base is None:
            self._pose_lr_base = {name: float(pg["lr"]) for name, pg in self._pose_param_groups()}
        k = self._pose_step_count + 1
        if k <= self._pose_lr_warmup:
            for name, pg in self._pose_param_groups():
                if name in self._NON_POSE_GROUPS:
                    continue
                pg["lr"] = self._pose_lr_base[name] * k / float(self._pose_lr_warmup)

    def _pose_lr_step(self) -> None:
        if self._optimizer is None or self._pose_lr_decay >= 1.0:
            return
        if self._pose_step_count <= self._pose_lr_hold + self._pose_lr_warmup:
            return
        floors = {
            "pose_angles": self._pose_angle_lr_floor,
            "pose_tilt": self._pose_angle_lr_floor,  # deg/step like the angles
            "pose_defocus": getattr(self, "_pose_defocus_lr_floor", 0.0),
        }
        for name, pg in self._pose_param_groups():
            if name in self._NON_POSE_GROUPS:
                continue
            floor = floors.get(name, self._pose_lr_floor)
            pg["lr"] = max(floor, float(pg["lr"]) * self._pose_lr_decay)

    def _learning_pose(self) -> bool:
        return (
            self._learn_pose_shifts
            or self.learn_pose_angles
            or self.learn_defocus
            or self.learn_pose_tilt
        )

    def step_optimizer(self) -> None:
        """Optimizer step with optional gradient accumulation and the reference-tilt gauge.

        Called once per batch AFTER the DDP all-reduce, so every rank accumulates the identical
        rank-averaged gradient and takes the identical step (no extra collective needed).
        Learned scan positions (``set_learn_scan_positions``) are NOT accumulated: each batch
        holds the gradient of its own positions only, so they take the normal step on every
        batch (between pose steps the pose gradients are set aside so only the positions
        move), followed by the scan-position projection (``_project_scan_positions``).
        """
        if self._optimizer is None:
            return
        if not self._learning_pose() or self._pose_accum_steps <= 1:
            self._pose_step(mean_of=None)
            self._project_scan_positions()
            return
        g = self._pose_shifts.grad
        if g is not None:
            with torch.no_grad():
                self._pose_shifts_accum.add_(g)
        if self.learn_pose_angles:
            with torch.no_grad():
                for p, _init, acc in self._pose_angle_slots():
                    if p.grad is not None:
                        acc.add_(p.grad)
        if self.learn_defocus and self._defocus_offset_A.grad is not None:
            with torch.no_grad():
                self._defocus_offset_accum.add_(self._defocus_offset_A.grad)
        if self.learn_pose_tilt and self._pose_dtheta.grad is not None:
            with torch.no_grad():
                self._pose_dtheta_accum.add_(self._pose_dtheta.grad)
        self._pose_accum_count += 1
        if self._pose_accum_count >= self._pose_accum_steps:
            self._pose_step(mean_of=self._pose_accum_count)
        elif self.learn_scan_positions:
            # positions-only step: optimizers skip parameters whose grad is None, so the pose
            # slots (already accumulated above) stay put and keep their Adam state
            for p in self._pose_parameters():
                p.grad = None
            self._optimizer.step()
        self._project_scan_positions()

    def _pose_parameters(self) -> list[nn.Parameter]:
        params = [self._pose_shifts, self._pose_z1, self._pose_z3, self._pose_dtheta]
        if self._has_defocus_state():
            params.append(self._defocus_offset_A)
        return params

    def _pose_step(self, mean_of: int | None) -> None:
        if self._optimizer is None:
            return
        angles = self.learn_pose_angles
        defocus = self.learn_defocus
        tilt = self.learn_pose_tilt
        learning = self._learning_pose()
        if mean_of is not None:
            self._pose_shifts.grad = self._pose_shifts_accum / float(max(1, mean_of))
            if angles:
                for p, _init, acc in self._pose_angle_slots():
                    p.grad = acc / float(max(1, mean_of))
            if defocus:
                self._defocus_offset_A.grad = self._defocus_offset_accum / float(max(1, mean_of))
            if tilt:
                self._pose_dtheta.grad = self._pose_dtheta_accum / float(max(1, mean_of))
        ref = self._reference_tilt_idx
        if self._learn_pose_shifts and self._pose_shifts.grad is not None:
            self._pose_shifts.grad[ref] = 0.0  # gauge: after the all-reduce, before the step
            g = self._pose_shifts.grad.detach()
            n = max(1, int(g.shape[0]) - 1)
            self._pose_last_grad_rms = float((g.square().sum() / (2 * n)).sqrt().item())
            self._pose_last_grad_max = float(g.abs().max().item())
        if angles:
            gs = []
            for p, _init, _acc in self._pose_angle_slots():
                if p.grad is not None:
                    p.grad[ref] = 0.0  # same gauge mask for the angle rows
                    gs.append(p.grad.detach())
            if gs:
                ga = torch.stack(gs)
                n = max(1, int(ga.shape[1]) - 1)
                self._pose_last_angle_grad_rms = float(
                    (ga.square().sum() / (ga.shape[0] * n)).sqrt().item()
                )
                self._pose_last_angle_grad_max = float(ga.abs().max().item())
        if defocus and self._defocus_offset_A.grad is not None:
            # no gauge mask: the defocus row is learned on every dataset (stats over all rows)
            gd = self._defocus_offset_A.grad.detach()
            n = max(1, int(gd.shape[0]))
            self._pose_last_defocus_grad_rms = float((gd.square().sum() / n).sqrt().item())
            self._pose_last_defocus_grad_max = float(gd.abs().max().item())
        if tilt and self._pose_dtheta.grad is not None:
            self._pose_dtheta.grad[ref] = 0.0  # same gauge mask as the angle rows
            self._pose_last_tilt_grad_max = float(self._pose_dtheta.grad.abs().max().item())
        if learning:
            self._pose_lr_before_step()
        self._optimizer.step()
        if self._learn_pose_shifts:
            with torch.no_grad():
                self._pose_shifts[ref] = self._pose_shifts_init[ref]  # re-pin (decay/momentum)
        if angles:
            with torch.no_grad():
                for p, init, _acc in self._pose_angle_slots():
                    p[ref] = init[ref]  # re-pin the reference angle rows
        if tilt:
            with torch.no_grad():
                self._pose_dtheta[ref] = self._pose_dtheta_init[ref]
            self._stack_tilt_active = None
        if learning:
            self._pose_step_count += 1
            self._pose_lr_step()
        if mean_of is not None:
            with torch.no_grad():
                self._pose_shifts_accum.zero_()
                self._zero_pose_angle_accum()
                self._zero_defocus_accum()
                self._zero_pose_tilt_accum()
            self._pose_accum_count = 0

    def flush_pose_accum(self) -> None:
        """Take the pose step on whatever has accumulated (call at every epoch boundary).

        With ``steps_per_iter >= 1`` this is the last step of the epoch. A residual much smaller
        than ``M`` means the ``batches_per_epoch`` given to ``set_pose_accum`` does not match
        the loader -- reported loudly, not absorbed.
        """
        if self._optimizer is None or self._pose_accum_count == 0:
            return
        if self._pose_steps_per_iter >= 1 and self._pose_accum_count < self._pose_accum_steps // 2:
            warnings.warn(
                f"flush_pose_accum: only {self._pose_accum_count} of M={self._pose_accum_steps} "
                "batches accumulated at the epoch boundary -- batches_per_epoch passed to "
                "set_pose_accum does not match the training loader",
                stacklevel=2,
            )
        self._pose_step(mean_of=self._pose_accum_count)

    def get_optimization_parameters(self) -> "dict[str, list[torch.Tensor]]":
        """Learnable dataset groups: the base descan / scan-position groups plus ``pose_shifts``
        (shifts), ``pose_angles`` (z1, z3), ``pose_defocus`` (per-dataset defocus offset) and
        ``pose_tilt`` (per-dataset tilt offset) when learned. This dict is also the DDP surface (broadcast + all-reduce iterate it), so
        adding a group here is the whole multi-GPU integration."""
        groups = super().get_optimization_parameters()
        if self._learn_pose_shifts:
            groups["pose_shifts"] = [self._pose_shifts]
        if self.learn_pose_angles:
            groups["pose_angles"] = [self._pose_z1, self._pose_z3]
        if self.learn_defocus:
            groups["pose_defocus"] = [self._defocus_offset_A]
        if self.learn_pose_tilt:
            groups["pose_tilt"] = [self._pose_dtheta]
        return groups

    def _normalize_optimizer_params(self, params):
        """Fan a single optimizer spec out to every learnable group (incl. ``pose_shifts``,
        ``pose_angles`` and ``pose_defocus`` -- note a single spec then shares one LR between
        Å/step and deg/step; use the PPLR dict form for independent LRs); an explicit PPLR dict
        passes through and is key-checked by ``set_optimizer``."""
        norm = OptimizerMixin._normalize_optimizer_params(self, params)
        if set(norm) == {self.DEFAULT_OPTIMIZER_KEY}:
            spec = norm[self.DEFAULT_OPTIMIZER_KEY]
            learnable = [
                key
                for key, on in (
                    ("descan", self.learn_descan),
                    ("scan_positions", self.learn_scan_positions),
                    ("pose_shifts", getattr(self, "_learn_pose_shifts", False)),
                    ("pose_angles", getattr(self, "_learn_pose_angles", False)),
                    ("pose_defocus", self.learn_defocus),
                    ("pose_tilt", self.learn_pose_tilt),
                )
                if on
            ]
            if not learnable and not isinstance(spec, OptimizerParams.NoneOptimizer):
                warnings.warn(
                    f"{type(self).__name__}: an optimizer was requested but nothing is learnable "
                    "(learn_descan, learn_scan_positions, learn_pose_shifts, learn_pose_angles, "
                    "learn_defocus and learn_pose_tilt are all False); the optimizer will be "
                    "removed.",
                    stacklevel=2,
                )
            return {key: replace(spec) for key in learnable} if learnable else {}
        return norm

    # endregion --- pose refinement ---

    # region --- per-tilt scan geometry (reference-tilt properties; grids may differ per tilt) ---
    @property
    def ref_tilt_index(self) -> int:
        """Index of the reference tilt (smallest |tilt|): its scan grid defines the object grid,
        the FOV and the scan centre for the whole series (baked-in assumption, see the class
        docstring)."""
        return int(getattr(self, "_ref_tilt_index", 0))

    @property
    def gpts(self) -> np.ndarray:
        """Scan grid of the REFERENCE tilt (the 2-D raster shape, not a count). Grids may differ
        per tilt (``gpts_per_tilt``); the total position count is ``num_gpts`` =
        ``sum(prod(g) for g in gpts_per_tilt)``."""
        return self.tilt_datasets[self.ref_tilt_index].gpts

    @property
    def gpts_per_tilt(self) -> list[np.ndarray]:
        """Scan grid ``(rows, cols)`` of every tilt, in tilt order."""
        return [ds.gpts for ds in self.tilt_datasets]

    @property
    def scan_sampling(self) -> np.ndarray:
        """Scan step (Å) of the REFERENCE tilt; see ``scan_sampling_per_tilt``."""
        return self.tilt_datasets[self.ref_tilt_index].scan_sampling

    @property
    def scan_sampling_per_tilt(self) -> list[np.ndarray]:
        return [ds.scan_sampling for ds in self.tilt_datasets]

    @property
    def scan_units(self) -> list[str]:
        return self.tilt_datasets[self.ref_tilt_index].scan_units

    @property
    def fov(self) -> np.ndarray:
        """Lateral field of view (Å) of the REFERENCE tilt's scan (sets the object grid)."""
        return self.scan_sampling * (self.gpts - 1)

    @property
    def fov_per_tilt(self) -> list[np.ndarray]:
        return [ds.scan_sampling * (ds.gpts - 1) for ds in self.tilt_datasets]

    # endregion --- per-tilt scan geometry ---

    def preprocess(
        self,
        com_fit_function: Literal["none", "plane", "parabola", "constant", "no_shift"] = (
            "constant"
        ),
        force_com_rotation: float = 0.0,
        force_com_transpose: bool = False,
        bilinear: bool = False,
        obj_padding_px: tuple[int, int] | np.ndarray = (0, 0),
        probe_energy: float | None = None,
        free_per_tilt_arrays: bool = True,
        vectorized: bool = True,
        low_memory: bool = False,
        normalize_pattern_totals: bool | Sequence[float] = False,
    ) -> None:
        """Preprocess every tilt and aggregate into the flat inherited storage.

        ``force_com_rotation`` / ``force_com_transpose`` default to 0 / False and are applied to
        every tilt: per-tilt *solved* CoM rotations would scramble the cross-tilt geometry, so a
        common (usually zero, for simulated data) diffraction-frame rotation is required.
        ``mean_diffraction_intensity`` is the position-weighted global mean — batches mix tilts
        and the loss normalization must be one scalar.

        ``free_per_tilt_arrays`` drops each tilt's large arrays (raw 4D copy, amplitudes,
        targets, patch indices) after aggregation, keeping only geometry/CoM metadata; rebuilding
        requires re-wrapping the original ``Dataset4dstem`` objects.

        ``low_memory`` keeps only the centred amplitudes (the reconstruction targets) and does
        not build the concatenated uncentred amplitudes / intensities or the centred intensities
        (the intensity properties are then computed on demand). Each tilt's arrays are freed as
        soon as they are concatenated. Use it for large series, where the default holds four
        copies of the whole stack at once.

        ``normalize_pattern_totals`` scales every pattern so that its total intensity is the
        same within a tilt: ``True`` uses the tilt's mean total as the target, a sequence gives
        one target total per tilt (in the order of ``tilt_datasets``). Totals are measured on
        the centred patterns the loss sees. This takes out intensity that a pure-phase object
        cannot remove (e.g. electrons lost to high angles or inelastic scattering), which acts
        like an absorption that is constant across the probe. The mean diffraction intensity is
        rescaled to match.
        """
        num_tilts = len(self.tilt_datasets)
        pattern_targets: list[float | None] | None = None
        if normalize_pattern_totals is True:
            pattern_targets = [None for _ in range(num_tilts)]
        elif normalize_pattern_totals is not False:
            given = [float(t) for t in normalize_pattern_totals]
            if len(given) != num_tilts:
                raise ValueError(
                    f"normalize_pattern_totals has {len(given)} entries for {num_tilts} tilts"
                )
            if not all(np.isfinite(t) and t > 0 for t in given):
                raise ValueError("normalize_pattern_totals targets must be finite and > 0")
            pattern_targets = list[float | None](given)
        self._preprocessing_params = {
            "com_fit_function": com_fit_function,
            "force_com_rotation": force_com_rotation,
            "force_com_transpose": force_com_transpose,
            "bilinear": bilinear,
            "obj_padding_px": tuple(int(p) for p in np.asarray(obj_padding_px).ravel()),
            "probe_energy": probe_energy,
            "free_per_tilt_arrays": free_per_tilt_arrays,
            "vectorized": vectorized,
            "low_memory": low_memory,
            "normalize_pattern_totals": (
                normalize_pattern_totals
                if isinstance(normalize_pattern_totals, bool)
                else [float(t) for t in normalize_pattern_totals]
            ),
        }
        if force_com_rotation is None or force_com_transpose is None:
            raise ValueError(
                "force_com_rotation / force_com_transpose must be explicit for a tilt series "
                "(per-tilt solved rotations would break the shared geometry); use 0.0 / False "
                "for simulated data."
            )
        for i, ds in enumerate(self.tilt_datasets):
            ds.preprocess(
                com_fit_function=com_fit_function,
                force_com_rotation=force_com_rotation,
                force_com_transpose=force_com_transpose,
                bilinear=bilinear,
                obj_padding_px=obj_padding_px,
                plot_rotation=False,
                plot_com=False,
                vectorized=vectorized,
                probe_energy=probe_energy,
            )
            if pattern_targets is not None:
                _normalize_pattern_totals(ds, pattern_targets[i])
            if low_memory:
                # the per-tilt datasets compute these lazily; drop any cached copy now
                ds._amplitudes = None
                ds._intensities = None
                ds._centered_intensities = None

        if probe_energy is not None:
            self.probe_energy = probe_energy
        self.centered_amplitudes = torch.cat([ds.centered_amplitudes for ds in self.tilt_datasets])
        if low_memory:
            for ds in self.tilt_datasets:
                ds._centered_amplitudes = torch.empty(0)
                ds._targets = torch.empty(0)
            self._amplitudes = None
            self._intensities = None
            self._centered_intensities = None
        else:
            self.amplitudes = torch.cat([ds.amplitudes for ds in self.tilt_datasets])
            self.intensities = torch.cat([ds.intensities for ds in self.tilt_datasets])
            self.centered_intensities = torch.cat(
                [ds.centered_intensities for ds in self.tilt_datasets]
            )
        descan = torch.cat([ds.descan_shifts.data for ds in self.tilt_datasets])
        self.descan_shifts = descan
        self.initial_descan_shifts = descan.clone()

        counts = np.array([ds.num_gpts for ds in self.tilt_datasets], dtype=float)
        self.mean_diffraction_intensity = float(
            np.average(
                [ds.mean_diffraction_intensity for ds in self.tilt_datasets], weights=counts
            )
        )
        self.mean_diffraction_amplitude = float(
            np.average(
                [ds.mean_diffraction_amplitude for ds in self.tilt_datasets], weights=counts
            )
        )
        ref = self.tilt_datasets[0]
        self._pattern_crop_mask = ref._pattern_crop_mask
        self._pattern_crop_mask_shape = ref._pattern_crop_mask_shape
        # force_com_rotation is in DEGREES (as for the per-tilt datasets above, which convert
        # with np.deg2rad); the wrapper's object-grid shape and obj_cropped read this in radians
        self.com_rotation_rad = float(np.deg2rad(force_com_rotation))
        self.com_transpose = bool(force_com_transpose)

        self._set_initial_scan_positions_px(obj_padding_px)
        self._set_scan_center(obj_padding_px)
        self._set_targets("amplitude")
        if free_per_tilt_arrays:
            self._free_per_tilt_arrays()
        self._preprocessed = True

    def _set_initial_scan_positions_px(
        self,
        obj_padding_px: np.ndarray | tuple[int, ...] | None,
        positions_mask: np.ndarray | None = None,
    ) -> None:
        """Delegate per tilt, add any loaded positions, centre every tilt's block on the
        reference tilt's scan centre, then concatenate into the inherited flat parameters.

        The base raster class anchors each tilt's positions at its own top-left corner (min ->
        0 + padding), so tilts with different scan extents would sit off the rotation pivot by
        half the extent difference. Every simulated tilt is centred on the pivot (CONVENTIONS
        §Geometry), so each block is shifted by ``centre_ref - centre_i`` (px, per axis; the
        centre is the midpoint of the block's extent). The shift is exactly zero when all grids
        are equal, so equal-grid series are unchanged.

        Loaded positions (``set_scan_positions_init``) are added to the regular grid as the
        displacement ``(loaded - nominal) / sampling`` BEFORE the centring, and the centring
        uses the NOMINAL (regular-grid) centres, so a few moved positions never move the pivot
        and loading the regular grid itself gives the very same floats as loading nothing.
        Runs again whenever the padding changes (the ``obj_padding_px`` setter) and the loaded
        positions are re-applied each time; learned positions are replaced by the initial ones.
        """
        for ds in self.tilt_datasets:
            ds._set_initial_scan_positions_px(obj_padding_px, positions_mask)
        blocks = [ds.scan_positions_px.data.detach().cpu() for ds in self.tilt_datasets]
        pad = torch.as_tensor(
            np.zeros(2) if obj_padding_px is None else np.asarray(obj_padding_px, dtype=float),
            dtype=blocks[0].dtype,
        )
        samp = torch.as_tensor(self._px_sampling(), dtype=blocks[0].dtype)

        def _centre(b: torch.Tensor) -> torch.Tensor:
            return (b.min(dim=0).values + b.max(dim=0).values) / 2.0

        c_ref = _centre(blocks[self.ref_tilt_index])
        shifts = [c_ref - _centre(b) for b in blocks]
        # the regular grid in the documented Å convention (anchor = the dataset's first /
        # min-corner position), kept so the accessors and the load use identical floats
        self._scan_nominal_A = [(b - pad) * samp for b in blocks]
        loaded = self._loaded_scan_positions_A()
        moved = []
        for i, b in enumerate(blocks):
            p = loaded[i]
            if p is not None:
                mask = self.tilt_datasets[i].positions_mask.detach().cpu().reshape(-1)
                if not bool(mask.all()):
                    p = p[mask]
                b = b + (p - self._scan_nominal_A[i]) / samp
            moved.append(b + shifts[i])
        positions = torch.cat(moved)
        self._scan_block_origin_px = torch.stack([pad + sh for sh in shifts]).to(torch.float64)
        self._scan_pivot_px = c_ref.clone()
        self.scan_positions_px = positions
        self.initial_scan_positions_px = self.scan_positions_px.data.clone()
        if any(p is not None for p in loaded) and self.constraints.clip_scan_positions:
            full2d = torch.as_tensor(
                np.asarray(self._obj_shape_full_2d(pad.numpy()), dtype=float),
                dtype=positions.dtype,
            )
            if bool(((positions < 0) | (positions > full2d - 1)).any()):
                warnings.warn(
                    "some loaded scan positions fall outside the padded object grid and will "
                    "be clamped by the dataset constraint clip_scan_positions (on by default); "
                    "add object padding or set constraints={'dataset': "
                    "{'clip_scan_positions': False}}",
                    stacklevel=2,
                )

    # region --- per-scan-position correction (2026-11) ---
    # Units and origin (the one convention every method below uses): positions are (row, col)
    # in Å, in the beam frame of the object query (after any common CoM rotation / transpose),
    # measured from the dataset's OWN anchor -- the corner the regular grid is anchored at,
    # i.e. that dataset's first scan position. ``nominal_scan_positions_A[t]`` is the regular
    # grid in this convention; with zero CoM rotation and no transpose it is simply
    # ``(i * step_row, j * step_col)``. Rows follow the raster order of the diffraction
    # patterns. The convention is independent of the padding and of the centring onto the
    # reference scan centre (both are added on top). From a single-scan reconstruction with
    # the same scan grid, rotation and transpose, ``(scan_positions_px - obj_padding_px) *
    # obj_sampling`` is already in this convention.
    _scan_nominal_A: "list[torch.Tensor] | None" = None
    _scan_pivot_px: torch.Tensor | None = None

    def _px_sampling(self) -> np.ndarray:
        """Å per position pixel, ``(row, col)``, as the base raster class divides by it."""
        samp = np.asarray(self.obj_sampling, dtype=float)
        return samp[::-1].copy() if self.com_transpose else samp

    def _has_scan_position_state(self) -> bool:
        return "_scan_pos_load_A" in self._buffers

    def _ensure_scan_position_state(self) -> None:
        """Materialise the loaded-position buffers (lazy: a wrapper that never loads positions
        keeps exactly its old state dict)."""
        if self._has_scan_position_state():
            return
        real_dtype = self._pose_shifts.dtype
        dev = self._pose_shifts.device
        self.register_buffer(
            "_scan_pos_load_A", torch.zeros(self.num_gpts, 2, dtype=real_dtype, device=dev)
        )
        self.register_buffer(
            "_scan_pos_loaded", torch.zeros(self.num_tilts, dtype=torch.bool, device=dev)
        )

    def _loaded_scan_positions_A(self) -> "list[torch.Tensor | None]":
        """Per dataset: the loaded ``(N_t, 2)`` Å positions (CPU), or None (regular grid)."""
        if not self._has_scan_position_state():
            return [None] * self.num_tilts
        load = self._scan_pos_load_A.detach().cpu()
        flags = self._scan_pos_loaded.detach().cpu().tolist()
        offs = self._tilt_offsets.detach().cpu().tolist()
        return [
            load[offs[i] : offs[i + 1]].clone() if flags[i] else None
            for i in range(self.num_tilts)
        ]

    def set_scan_positions_init(
        self, positions_A: "Sequence[np.ndarray | torch.Tensor | None]"
    ) -> None:
        """Load measured scan positions, one ``(N_t, 2)`` array per dataset (or None to keep
        that dataset's regular grid), in Å in the convention of this region's comment (beam
        frame, measured from the dataset's own first scan position; ``N_t = prod(gpts)``, raster
        order). They become the initial positions: the live positions start there and
        ``reset()`` returns there. The pivot stays on the regular grid's centre. Passing a list
        of Nones clears the load. Survives the re-derivation of the positions when the padding
        changes. If the wrapper is already preprocessed the positions are rebuilt at once (any
        learned positions are replaced)."""
        vals = list(positions_A)
        if len(vals) != self.num_tilts:
            raise ValueError(f"got {len(vals)} position arrays for {self.num_tilts} datasets")
        self._ensure_scan_position_state()
        load = torch.zeros_like(self._scan_pos_load_A, device="cpu")
        flags = torch.zeros(self.num_tilts, dtype=torch.bool)
        offs = self._tilt_offsets.detach().cpu().tolist()
        for i, v in enumerate(vals):
            if v is None:
                continue
            arr = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
            t = torch.as_tensor(np.asarray(arr, dtype=float), dtype=load.dtype)
            n_i = offs[i + 1] - offs[i]
            if t.shape != (n_i, 2):
                raise ValueError(
                    f"positions_A[{i}] must have shape ({n_i}, 2) (prod(gpts), row/col Å), got "
                    f"{tuple(t.shape)}"
                )
            if not bool(torch.isfinite(t).all()):
                raise ValueError(f"positions_A[{i}] contains non-finite values")
            load[offs[i] : offs[i + 1]] = t
            flags[i] = True
        with torch.no_grad():
            self._scan_pos_load_A.copy_(load.to(self._scan_pos_load_A.device))
            self._scan_pos_loaded.copy_(flags.to(self._scan_pos_loaded.device))
        if self.preprocessed:
            pad = self._preprocessing_params.get("obj_padding_px", (0, 0))
            self._set_initial_scan_positions_px(np.asarray(pad))

    @property
    def scan_positions_loaded(self) -> list[bool]:
        """Per dataset: whether measured positions were loaded (``set_scan_positions_init``)."""
        if not self._has_scan_position_state():
            return [False] * self.num_tilts
        return [bool(v) for v in self._scan_pos_loaded.detach().cpu().tolist()]

    def _positions_to_A(self, flat_px: torch.Tensor) -> list[torch.Tensor]:
        origin = self._scan_block_origin_px
        if origin is None:
            raise RuntimeError("scan positions not built yet; run preprocess() first")
        samp = torch.as_tensor(self._px_sampling(), dtype=torch.float64)
        flat = flat_px.detach().cpu().to(torch.float64)
        offs = self._tilt_offsets.detach().cpu().tolist()
        return [
            ((flat[offs[i] : offs[i + 1]] - origin[i]) * samp).to(flat_px.dtype)
            for i in range(self.num_tilts)
        ]

    @property
    def scan_positions_A(self) -> list[torch.Tensor]:
        """Live positions per dataset, ``(N_t, 2)`` Å in the loading convention (CPU copies)."""
        return self._positions_to_A(self.scan_positions_px)

    @property
    def scan_positions_init_A(self) -> list[torch.Tensor]:
        """Initial positions per dataset (loaded, else the regular grid), Å, loading convention."""
        return self._positions_to_A(self.initial_scan_positions_px)

    @property
    def nominal_scan_positions_A(self) -> list[torch.Tensor]:
        """The regular grid per dataset in the loading convention (Å). Loading exactly these
        arrays reproduces the no-load positions bit for bit."""
        if self._scan_nominal_A is None:
            raise RuntimeError("scan positions not built yet; run preprocess() first")
        return [t.clone() for t in self._scan_nominal_A]

    @property
    def scan_displacements_A(self) -> list[torch.Tensor]:
        """Live minus initial positions per dataset, ``(N_t, 2)`` Å (CPU copies)."""
        samp = torch.as_tensor(self._px_sampling(), dtype=torch.float64)
        d = (
            self.scan_positions_px.detach().cpu().to(torch.float64)
            - self.initial_scan_positions_px.detach().cpu().to(torch.float64)
        ) * samp
        offs = self._tilt_offsets.detach().cpu().tolist()
        return [
            d[offs[i] : offs[i + 1]].to(self.scan_positions_px.dtype)
            for i in range(self.num_tilts)
        ]

    def set_learn_scan_positions(
        self,
        enabled: bool,
        remove_mean_displacement: bool = True,
        max_displacement_A: float | None = None,
    ) -> None:
        """Learn every scan position (the base ``scan_positions`` optimizer group, LR in
        px/step; wired like ``set_learn_pose_shifts``).

        The positions step with the normal per-batch optimizer step, never through the pose
        accumulation (``set_pose_accum``): each batch only carries the gradient of its own
        positions. After every step the positions are projected (``_project_scan_positions``):
        with ``remove_mean_displacement`` (default) each dataset's mean displacement from its
        initial positions is removed, so a rigid shift of a whole scan stays in that dataset's
        pose shift (``_pose_shifts``) instead of drifting into the positions; with
        ``max_displacement_A`` every displacement is first clipped to that length (Å, radial;
        the clip comes before the mean removal, so the mean is exactly zero and the bound holds
        up to the mean of the clipped displacements). The gauge is relative to the INITIAL
        positions: if the loaded positions carry a common offset error, learn the pose shift
        too, so the offset has somewhere to go.
        The DDP path needs nothing extra: the group is part of ``get_optimization_parameters``
        (broadcast + all-reduce, like every other dataset group) and the projection is the
        same deterministic operation on every rank.
        """
        enabled = bool(enabled)
        if max_displacement_A is not None and not float(max_displacement_A) > 0:
            raise ValueError(f"max_displacement_A must be > 0 Å or None, got {max_displacement_A}")
        changed = enabled != self.learn_scan_positions
        self.learn_scan_positions = enabled
        self._scan_positions_px.requires_grad_(enabled)
        self._scan_pos_remove_mean = bool(remove_mean_displacement)
        self._scan_pos_max_disp_A = (
            None if max_displacement_A is None else float(max_displacement_A)
        )
        self._sync_pose_optimizer(changed)

    @property
    def scan_position_constraints(self) -> dict[str, Any]:
        """``{"remove_mean_displacement": bool, "max_displacement_A": float | None}``."""
        return {
            "remove_mean_displacement": bool(self._scan_pos_remove_mean),
            "max_displacement_A": self._scan_pos_max_disp_A,
        }

    def _project_scan_positions(self) -> None:
        """Post-step projection of learned positions (see ``set_learn_scan_positions``)."""
        if not self.learn_scan_positions:
            return
        remove = bool(self._scan_pos_remove_mean)
        max_d = self._scan_pos_max_disp_A
        if not remove and max_d is None:
            return
        with torch.no_grad():
            pos = self._scan_positions_px
            init = self.initial_scan_positions_px.to(device=pos.device, dtype=pos.dtype)
            samp = torch.as_tensor(self._px_sampling(), dtype=pos.dtype, device=pos.device)
            disp = (pos - init) * samp  # Å
            if max_d is not None:
                r = disp.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                disp = disp * torch.clamp(max_d / r, max=1.0)
            if remove:
                offs = self._tilt_offsets.detach().cpu().tolist()
                for i in range(self.num_tilts):
                    blk = disp[offs[i] : offs[i + 1]]
                    blk -= blk.mean(dim=0, keepdim=True)
            pos.copy_(init + disp / samp)

    # endregion --- per-scan-position correction ---

    # scan-centre (rotation pivot) definition; class-level default so a wrapper deserialized
    # from an older cache (bypasses __init__) reads the current default
    _scan_center_mode: str = "positions"

    def set_scan_center_mode(self, mode: str) -> None:
        """``"positions"`` (default since 2026-09-09): the pivot is the exact centre of the
        reference tilt's scan positions. ``"grid"``: the pre-2026-09-09 definition
        ``(object grid - 1)/2``, which sits up to half an object pixel short of the true scan
        centre (0.77 px = 0.13 Å on the plan-view series) -- kept only to reproduce old records.
        Call before ``preprocess``."""
        if mode not in ("positions", "grid"):
            raise ValueError(f"scan_center_mode must be 'positions' or 'grid', got {mode!r}")
        self._scan_center_mode = mode

    @property
    def scan_center_mode(self) -> str:
        return str(getattr(self, "_scan_center_mode", "positions"))

    def scan_center_px_for_mode(
        self, mode: str, obj_padding_px: "np.ndarray | tuple[int, int] | None" = None
    ) -> torch.Tensor:
        """The pivot (px, padded grid) that ``mode`` implies for the CURRENT scan positions.

        ``"positions"``: the midpoint of the reference tilt's block of the regular-grid
        positions (equal to the block of ``scan_positions_px`` unless positions were loaded or
        learned);
        ``"grid"``: the legacy ``(full object grid - 1)/2`` at ``obj_padding_px`` (default: the
        padding recorded by ``preprocess``). This is the arithmetic of ``_set_scan_center`` made
        available without side effects, so a wrapper loaded from a cache can be VERIFIED against
        it (``verify_scan_center``, 2026-09-09).
        """
        if mode not in ("positions", "grid"):
            raise ValueError(f"scan_center_mode must be 'positions' or 'grid', got {mode!r}")
        if mode == "grid":
            pad_px: "np.ndarray | tuple[int, ...]"
            if obj_padding_px is None:
                pad = self._preprocessing_params["obj_padding_px"]
                assert isinstance(pad, tuple), "preprocess() records obj_padding_px as a tuple"
                pad_px = pad
            else:
                pad_px = obj_padding_px
            full2d = self._obj_shape_full_2d(pad_px)
            centre = [(int(full2d[0]) - 1) / 2.0, (int(full2d[1]) - 1) / 2.0]
        elif self._scan_pivot_px is not None:
            # the regular grid's centre (stored by ``_set_initial_scan_positions_px``): equal to
            # the centre of the positions themselves unless positions were loaded or learned,
            # which must never move the pivot
            centre = self._scan_pivot_px.tolist()
        else:  # wrappers deserialized from caches older than 2026-11
            i0, i1 = (
                int(self._tilt_offsets[self.ref_tilt_index]),
                int(self._tilt_offsets[self.ref_tilt_index + 1]),
            )
            block = self.scan_positions_px.data[i0:i1].detach().cpu()
            centre = ((block.min(dim=0).values + block.max(dim=0).values) / 2.0).tolist()
        return torch.tensor([float(centre[0]), float(centre[1])], dtype=torch.float64)

    def verify_scan_center(
        self,
        mode: str,
        obj_padding_px: "np.ndarray | tuple[int, int] | None" = None,
        tol_px: float = 1e-3,
    ) -> None:
        """Raise ``ValueError`` unless the stored pivot ``_scan_center_px`` is the one ``mode``
        implies for the stored positions (``scan_center_px_for_mode``).

        Why (2026-09-09): a wrapper cache written before the ``scan_center_mode`` attribute
        existed has no such attribute, so after loading it REPORTS the class default
        ``"positions"`` although the pivot it stores is the old grid point (0.77 px short on the
        plan-view series). Recomputing the pivot from the positions themselves catches that, and
        any other stale pivot, regardless of what the cache says about itself.
        """
        if not torch.isfinite(self._scan_center_px).all():
            raise ValueError("scan center not set; run preprocess() first")
        expected = self.scan_center_px_for_mode(mode, obj_padding_px)
        stored = self._scan_center_px.detach().cpu().to(torch.float64)
        gap = (stored - expected).abs().max().item()
        if gap > tol_px:
            raise ValueError(
                f"scan centre (rotation pivot) mismatch: stored {stored.tolist()} px, but "
                f"scan_center_mode={mode!r} implies {expected.tolist()} px for the stored "
                f"positions (gap {gap:.4f} px). A cache written before 2026-09-09 carries the old "
                "grid-point pivot and reports the default mode; rebuild it under a new "
                "--cache-wrap path, or pass --legacy-scan-center to reproduce the old pivot."
            )

    def _set_scan_center(self, obj_padding_px: "np.ndarray | tuple[int, int]") -> None:
        """Set the beam-frame coordinate origin (the rotation pivot) at this padding.

        ``scan_center_mode == "positions"``: the midpoint of the reference tilt's scan
        positions (every tilt's block is centred there by ``_set_initial_scan_positions_px``).
        ``"grid"``: the legacy ``(full object grid - 1)/2``. Positions carry the same padding
        offset, so the origin is padding-invariant in Å. Must be re-called if positions are
        re-derived at a different padding (the base ``obj_padding_px`` setter path does this via
        ``PtychoTomography.preprocess``).
        """
        centre = self.scan_center_px_for_mode(self.scan_center_mode, obj_padding_px)
        self._scan_center_px = torch.tensor(
            [float(centre[0]), float(centre[1])],
            dtype=self._scan_center_px.dtype,
            device=self._scan_center_px.device,
        )

    def _set_patch_indices(self, obj_padding_px: np.ndarray | tuple[int, ...]) -> None:
        """No-op: only implicit (coordinate-queried) object models are supported."""
        return

    def patch_indices_need_update(self) -> bool:
        return False

    def _free_per_tilt_arrays(self) -> None:
        """Drop per-tilt heavy arrays after aggregation (geometry/CoM metadata retained)."""
        for ds in self.tilt_datasets:
            ds._intensities_4d = np.empty((0, 0, 0, 0), dtype=np.float32)
            # ``_amplitudes`` is lazy upstream (recomputed from centered_amplitudes on demand),
            # so None -- not an empty tensor, which the property would hand back as real data.
            ds._amplitudes = None
            ds._centered_amplitudes = torch.empty(0)
            ds._intensities = torch.empty(0)
            ds._centered_intensities = torch.empty(0)
            ds._targets = torch.empty(0)
            ds._patch_indices = torch.empty(0, dtype=torch.int32)

    def forward(  # pyright: ignore[reportIncompatibleMethodOverride] -- intentional payload seam
        self,
        batch_indices: np.ndarray | torch.Tensor,
        obj_padding_px: np.ndarray | tuple[int, ...],
    ) -> tuple[PtychoTomoPatchData, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Build the rotation-carrying object-query payload for a mixed-tilt batch.

        Returns the same 4-tuple as the single-scan dataset: ``(payload, positions_px,
        positions_px_fractional, descan_shifts)`` with zeroed fractional positions (baked into the
        coordinates, as for any implicit object) and ``descan_shifts=None`` (frozen in v1; the
        targets are descan-centered). The first element is the opaque object-query payload the
        reconstruction loop forwards to the (rotation-aware) object model; it carries the
        per-position beam-frame pose shift (``shifts_A``) whenever one is active. The per-batch
        probe z-offset (slab-window offset minus the per-dataset defocus offset) is stashed in
        ``_last_probe_dz_A`` for ``PtychoTomography.forward_operator``, which consumes it once;
        the defocus never enters the payload (it moves the probe, not the object query).

        With a stack backend (``gathers_whole_pixels``) see ``_forward_whole_pixels`` instead.
        """
        if self.gathers_whole_pixels:
            # payload seam: the stack backend gets a PtychoTomoStackPatchData (same 4-tuple)
            return cast("Any", self._forward_whole_pixels(batch_indices, obj_padding_px))
        if not self._implicit_object:
            raise RuntimeError(
                "PtychoTomoDatasetRaster requires an implicit (coordinate-queried) object model "
                "or a stack backend; pair it with an ObjectPtychoTomoBase subclass."
            )
        self.apply_hard_constraints(obj_padding_px)
        bidx = torch.as_tensor(batch_indices).to(self._tilt_offsets.device)
        positions_px = self.scan_positions_px[bidx]
        coords_A = self._scan_coords_A(bidx)
        tilt_idx = self.tilt_index_of(bidx)
        rotations = self.rotations()[tilt_idx]
        # per-tilt -> per-position gather of the beam-frame shift; None (bit-identical to the
        # pre-pose path) unless shifts are being learned or a nonzero table is loaded
        shifts_A = self._pose_shifts[tilt_idx] if self._pose_shifts_active else None
        window_dz = self._window_dz_A(bidx, rotations, shifts_A) if self.slab_window else None
        # per-tilt -> per-position gather of the defocus offset (Å); None unless it is being
        # learned or a nonzero table is loaded. Propagating the probe by dz LOWERS its defocus
        # by dz (see the region comment), so an extra defocus of +offset is propagation by
        # -offset. The slab-window offset follows the shifted specimen and also moves the
        # object query (payload.window_dz_A); the defocus moves ONLY the probe.
        offset = self._defocus_offset_A[tilt_idx] if self._defocus_active else None
        if offset is None:
            probe_dz = window_dz  # today's path: the very same tensor (or None)
        elif window_dz is None:
            probe_dz = -offset
        else:
            probe_dz = window_dz - offset
        # transient per-batch stash for the reconstruction loop's probe pre-propagation
        # (PtychoTomography.forward_operator consumes it exactly once and clears it)
        self._last_probe_dz_A = probe_dz
        self._stash_amp_scale(tilt_idx)
        payload = PtychoTomoPatchData(
            coords_yx_A=coords_A,
            rotations=rotations,
            tilt_indices=tilt_idx,
            shifts_A=shifts_A,
            window_dz_A=window_dz,
        )
        return payload, positions_px, torch.zeros_like(positions_px), None

    # region --- stack backend (2026-11): whole-pixel gathers + tilted propagator ---
    @property
    def gathers_whole_pixels(self) -> bool:
        """Whether the paired object is a stack backend (``ObjectStackTomo``): ``forward`` then
        returns rounded positions for an integer patch gather and the true fractional part for
        the probe shift, and stashes the per-pattern small-tilt vector. Set by the
        ``PtychoTomography`` wiring from the object model, like ``implicit_object``."""
        return bool(getattr(self, "_whole_pixel_object", False))

    @gathers_whole_pixels.setter
    def gathers_whole_pixels(self, val: bool) -> None:
        self._whole_pixel_object = bool(val)

    @staticmethod
    def small_tilt_tan(rotations: torch.Tensor) -> torch.Tensor:
        """Small-tilt vector ``(tan_r, tan_c)`` ``(..., 2)`` from beam->specimen matrices.

        The beam direction (beam-frame ``z``) seen in the specimen frame is the first column
        ``R[:, 0] = (R_zz, R_yz, R_xz)``; per Å of specimen depth the beam moves laterally by
        ``(R_yz, R_xz) / R_zz`` (rows, cols). That is the lateral slope the rotating backends
        sample the volume along (first order in the tilt), so the stack backend and
        ``ObjectVoxelTomo`` agree on the shear of a given ``(z1, tilt, z3)``. For a pure tilt
        about x (scan columns), ``(tan_r, tan_c) = (-tan(tilt), 0)``: at a positive tilt the beam
        moves toward NEGATIVE rows as it goes deeper. Only ``z1`` and the tilt enter (``z3`` is
        an in-plane turn of the scan frame, which the stack does not model).
        """
        return rotations[..., 1:, 0] / rotations[..., 0:1, 0]

    def _refresh_stack_tilt_active(self) -> bool:
        active = (
            self.learn_pose_tilt
            or self.learn_pose_angles
            or bool((self.small_tilt_tan(self.rotations().detach()) != 0).any().item())
        )
        self._stack_tilt_active = active
        return active

    def _forward_whole_pixels(
        self,
        batch_indices: np.ndarray | torch.Tensor,
        obj_padding_px: np.ndarray | tuple[int, ...],
    ) -> tuple["PtychoTomoStackPatchData", torch.Tensor, torch.Tensor, None]:
        """Stack-backend forward: whole-pixel gather positions + sub-pixel probe shift.

        The position of pattern ``b`` on the object grid is
        ``pos = scan_positions_px - pose_shift / sampling`` (px): the pose shift is subtracted
        exactly as the rotating backends subtract ``shifts_A`` from the query coordinates, so
        the same shift table means the same specimen displacement for every backend. The
        payload carries ``round(pos)`` for the integer patch gather; the returned fractional
        positions ``pos - round(pos)`` go to the probe shift, so gradients reach the scan
        positions and the pose shifts through the probe. The per-pattern small-tilt vector
        (``small_tilt_tan`` of ``rotations()``) is stashed in ``_last_tilt_tan`` (None while
        every tilt is zero and no angle is learned: the plain multislice path) and the
        defocus offset in ``_last_probe_dz_A``, both consumed once by
        ``PtychoTomography.forward_operator``.
        """
        if self.slab_window:
            raise RuntimeError("slab-window mode is not supported with a stack backend")
        self.apply_hard_constraints(obj_padding_px)
        bidx = torch.as_tensor(batch_indices).to(self._tilt_offsets.device)
        positions_px = self.scan_positions_px[bidx]
        tilt_idx = self.tilt_index_of(bidx)
        pos = positions_px
        if self._pose_shifts_active:
            samp = torch.as_tensor(self._px_sampling(), dtype=pos.dtype, device=pos.device)
            pos = pos - self._pose_shifts[tilt_idx] / samp
        rounded = torch.round(pos.detach())
        frac = pos - rounded
        active = self._stack_tilt_active
        if active is None:
            active = self._refresh_stack_tilt_active()
        tilt_tan = self.small_tilt_tan(self.rotations()[tilt_idx]) if active else None
        self._last_tilt_tan = tilt_tan
        offset = self._defocus_offset_A[tilt_idx] if self._defocus_active else None
        self._last_probe_dz_A = None if offset is None else -offset
        self._stash_amp_scale(tilt_idx)
        payload = PtychoTomoStackPatchData(
            positions_px=rounded.long(),
            tilt_indices=tilt_idx,
            roi_shape=(int(self.roi_shape[0]), int(self.roi_shape[1])),
            tilt_tan=tilt_tan,
        )
        return payload, positions_px, frac, None

    def whole_pixel_patch_indices(
        self, batch_indices: torch.Tensor, obj_shape_2d: "tuple[int, int] | np.ndarray"
    ) -> torch.Tensor:
        """``(B, Hroi, Wroi)`` flat object-grid indices at the rounded (pose-shifted) positions
        of a batch, the gather the stack backend uses (for the probe-overlap / FOV mask)."""
        bidx = torch.as_tensor(batch_indices).to(self._tilt_offsets.device)
        pos = self.scan_positions_px[bidx].detach()
        if self._pose_shifts_active:
            samp = torch.as_tensor(self._px_sampling(), dtype=pos.dtype, device=pos.device)
            pos = pos - self._pose_shifts.detach()[self.tilt_index_of(bidx)] / samp
        return whole_pixel_patch_indices(
            torch.round(pos).long(),
            (int(self.roi_shape[0]), int(self.roi_shape[1])),
            (int(obj_shape_2d[0]), int(obj_shape_2d[1])),
        )

    # endregion --- stack backend ---

    # region --- per-dataset intensity scale (2026-11) ---
    def set_intensity_scale(
        self, values: "str | float | np.ndarray | torch.Tensor | list[Any]"
    ) -> None:
        """Fixed per-dataset intensity scale ``(num_tilts,)``: the probe amplitude of every
        pattern of dataset ``t`` is multiplied by ``sqrt(values[t])``, for datasets recorded
        with different dose (e.g. 3 ms vs 1 ms dwell). The default (never called, or all ones)
        is today's model, bit for bit. Why it is needed: the patterns are not normalised per
        dataset -- the probe intensity is set from ONE global mean (``mean_diffraction_intensity``,
        the position-weighted mean over all datasets), so a dataset with 3x the dose is
        otherwise fit with a 3x too weak probe. ``"auto"`` sets ``values[t] = (mean intensity of
        dataset t) / (global mean)``; a scalar broadcasts. Not learned."""
        dev = self._pose_shifts.device
        real_dtype = self._pose_shifts.dtype
        if isinstance(values, str):
            if values != "auto":
                raise ValueError(f"values must be 'auto' or numbers, got {values!r}")
            if not self.preprocessed:
                raise RuntimeError("set_intensity_scale('auto') needs a preprocessed wrapper")
            glob = float(self.mean_diffraction_intensity)
            vals = np.array(
                [float(ds.mean_diffraction_intensity) / glob for ds in self.tilt_datasets]
            )
        else:
            vals = np.asarray(values, dtype=float)
            if vals.ndim == 0:
                vals = np.full(self.num_tilts, float(vals))
        if vals.shape != (self.num_tilts,):
            raise ValueError(f"values must have shape ({self.num_tilts},), got {vals.shape}")
        if not np.all(np.isfinite(vals)) or np.any(vals <= 0):
            raise ValueError(f"intensity scales must be finite and > 0, got {vals}")
        t = torch.as_tensor(vals, dtype=real_dtype, device=dev)
        if "_intensity_scale" not in self._buffers:
            self.register_buffer("_intensity_scale", torch.ones_like(t))
        with torch.no_grad():
            self._intensity_scale.copy_(t)
        self._intensity_scale_active = bool(np.any(vals != 1.0))

    @property
    def intensity_scale(self) -> torch.Tensor:
        """Per-dataset intensity scale ``(num_tilts,)`` (ones unless ``set_intensity_scale``)."""
        buf = self._buffers.get("_intensity_scale")
        if buf is None:
            return torch.ones(self.num_tilts, dtype=self._pose_shifts.dtype)
        return buf.detach().clone()

    def _stash_amp_scale(self, tilt_idx: torch.Tensor) -> None:
        if not getattr(self, "_intensity_scale_active", False):
            self._last_amp_scale = None
            return
        self._last_amp_scale = torch.sqrt(self._intensity_scale)[tilt_idx]

    # endregion --- per-dataset intensity scale ---

    @property
    def slab_window(self) -> bool:
        """Slab-window mode flag (plan-view, 2026-07-16): per-scan-position slab-stack offsets.

        Opt-in via :meth:`set_slab_window`; must be paired with the object model's
        ``set_slab_extent_A`` and the reconstruction loop's probe pre-propagation.
        """
        buf = self._buffers.get("_slab_window_flag")
        return bool(buf.item()) if buf is not None else False

    def set_slab_window(self, enabled: bool) -> None:
        """Enable/disable per-scan-position slab-window offsets (survives ``reset()``)."""
        if "_slab_window_flag" not in self._buffers:
            self.register_buffer(
                "_slab_window_flag", torch.zeros((), dtype=torch.bool, device=self.device)
            )
        with torch.no_grad():
            self._slab_window_flag.fill_(bool(enabled))

    def _window_dz_A(
        self,
        batch_indices: torch.Tensor,
        rotations: torch.Tensor,
        shifts_A: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Per-batch slab-window offset along the beam, ``(B,)`` in Å.

        Places the window center on the specimen mid-plane (``z_spec = 0``) at each scan
        position: with beam→specimen rotation ``r``, the beam-frame z of that plane under the
        beam center ``(y_c, x_c)`` solves ``r00·z + r01·y_c + r02·x_c = 0``. Convention-free
        (no tilt-sign special case) and exact for any pose; requires ``|r00| = |cos(tilt)|``
        bounded away from 0 (asserts tilt < ~84°). ``shifts_A`` ``(B, 2)`` is the per-position
        beam-frame pose shift, subtracted from the beam center exactly as the object model
        subtracts it from the patch coordinates, so the window follows the shifted specimen.
        """
        center = self._scan_center_px
        samp = self.obj_sampling
        positions = self.scan_positions_px[batch_indices]  # (B, 2) un-rounded px
        y_c = (positions[:, 0] - center[0]) * float(samp[0])
        x_c = (positions[:, 1] - center[1]) * float(samp[1])
        if shifts_A is not None:
            y_c = y_c - shifts_A[:, 0]
            x_c = x_c - shifts_A[:, 1]
        r = rotations.to(device=y_c.device, dtype=y_c.dtype)
        r00 = r[:, 0, 0]
        assert bool((r00.abs() > 0.1).all()), (
            "slab-window mode needs |cos(tilt)| > 0.1 (tilt < ~84°); got a near-grazing pose"
        )
        return -(r[:, 0, 1] * y_c + r[:, 0, 2] * x_c) / r00

    def _scan_coords_A(self, batch_indices: torch.Tensor) -> torch.Tensor:
        """Physical beam-frame ``(row, col)`` patch coordinates in Å, ``(B, Hroi, Wroi, 2)``.

        Same construction as the base ``_scan_coords`` (un-rounded positions + fftfreq ROI
        offsets, no wrap) but emitted in Å relative to ``_scan_center_px`` (the scan-grid
        center == specimen-box center) instead of normalized over a padded pixel grid — the
        object model owns the Å -> [-1, 1] support normalization.
        """
        center = self._scan_center_px
        if bool(torch.isnan(center).any()):
            raise RuntimeError("scan center not set; run preprocess() first")
        positions = self.scan_positions_px[batch_indices]  # (batch, 2), un-rounded px
        hroi, wroi = int(self.roi_shape[0]), int(self.roi_shape[1])
        r_ind = torch.fft.fftfreq(hroi, d=1 / hroi).to(self.device)
        c_ind = torch.fft.fftfreq(wroi, d=1 / wroi).to(self.device)
        rows = positions[:, 0][:, None, None] + r_ind[None, :, None]  # (batch, Hroi, 1)
        cols = positions[:, 1][:, None, None] + c_ind[None, None, :]  # (batch, 1, Wroi)
        rows = rows.expand(-1, -1, wroi)
        cols = cols.expand(-1, hroi, -1)
        samp = self.obj_sampling
        rows_A = (rows - center[0]) * float(samp[0])
        cols_A = (cols - center[1]) * float(samp[1])
        return torch.stack([rows_A, cols_A], dim=-1)  # (batch, Hroi, Wroi, 2), Å

    def reset(self) -> None:
        """Restore positions (to the loaded ones, if any) and descan, and return the shifts,
        the z1 / z3 angles, the tilt offset ``_pose_dtheta`` and the defocus offsets to their
        baselines (``set_pose_shift_init`` / ``set_pose_angle_init`` / ``set_pose_tilt_init`` /
        ``set_defocus_init``, zeros by default). The learn flags, reference tilt, accumulation,
        LR-schedule and scan-position constraint settings survive, like ``set_slab_window``."""
        super().reset()
        self._ensure_pose_angle_state()
        self._ensure_defocus_state()
        with torch.no_grad():
            self._pose_z1.copy_(self._pose_z1_init)
            if self._has_pose_tilt_state():
                self._pose_dtheta.copy_(self._pose_dtheta_init)
            else:
                self._pose_dtheta.zero_()
            self._pose_z3.copy_(self._pose_z3_init)
            self._pose_shifts.copy_(self._pose_shifts_init)
            self._defocus_offset_A.copy_(self._defocus_offset_init_A)
            self._pose_shifts_accum.zero_()
            self._zero_pose_angle_accum()
            self._zero_defocus_accum()
            self._zero_pose_tilt_accum()
        self._pose_accum_count = 0
        self._pose_step_count = 0
        self._pose_lr_base = None
        self._refresh_pose_shifts_active()
        self._refresh_defocus_active()
        self._stack_tilt_active = None


PtychoTomoDatasetType = PtychoTomoDatasetRaster
