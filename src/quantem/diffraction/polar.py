from __future__ import annotations

from collections.abc import Iterable
from typing import Literal, Self

import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy.typing import NDArray

from quantem.core.datastructures.dataset2d import Dataset2d
from quantem.core.datastructures.dataset4dstem import Dataset4dstem
from quantem.core.datastructures.polar4dstem import Polar4dstem
from quantem.core.io.serialize import AutoSerialize
from quantem.core.utils.filter import gaussian_filter_1d, gaussian_kernel_1d
from quantem.core.utils.utils import to_numpy
from quantem.diffraction.polar_transform import (
    find_origin_angular_descent,
    find_origin_angular_grid,
    polar_transform,
)

# TODO: beamstop mask support (mask diffraction-space pixels before azimuthal averaging)


class PairDistributionFunction(AutoSerialize):
    """Compute the pair distribution function from 4D-STEM diffuse scattering

    The pair distribution function g(r) gives the probability of finding
    pairs of atoms at separation r, and is the standard tool for
    characterizing local atomic structure in amorphous materials where
    Bragg diffraction is unavailable. This class implements the standard
    extraction pipeline from a 4D-STEM scan (or a single averaged
    diffraction pattern):

    - polar transform of the diffraction patterns
    - azimuthal averaging to obtain I(k)
    - parametric background fit B(k) (by default a constant plus a power law)
    - reduced structure factor F(k) = 2π · k · [S(k) − 1]
    - windowed sine transform of F(k) to recover the reduced PDF G(r)
    - optional low-r correction of S(k) for a known density (Kaplow 1965 /
      Yoshimoto–Omote 2022), which forces G(r) onto −4π·ρ₀·r on [0, r_cut]
    - normalization to g(r) = 1 + G(r) / (4π · r · ρ₀)

    Diffraction data is held in two complementary forms. ``Dataset4dstem``
    holds the input scan with each DP in Cartesian coordinates, indexed as
    ``(scan_row, scan_col, n_row, n_col)``. ``Polar4dstem`` holds the
    result of rebinning each DP to polar coordinates ``(phi, r_pix)``.
    The polar transform is expensive and irreversible, so its result is
    cached as a first-class dataset on ``self.polar`` rather than
    recomputed on demand. ``from_data`` runs the polar transform (and
    optional origin finding) once.

    Attributes
    ----------
    polar : Polar4dstem
        Polar-transformed diffraction data wrapped by this instance.
    input_data : Dataset4dstem or None
        Original input dataset that was polar-transformed to produce
        ``self.polar``. A ``Dataset2d`` input to ``from_data`` is wrapped
        as a 1×1 ``Dataset4dstem`` before being stored here.
    device : str
        Torch device used for computation.
    Ik : torch.Tensor or None
        Azimuthally averaged intensity I(k), set by ``calculate_radial_mean``.
    bg : torch.Tensor or None
        Fitted background B(k), set by ``fit_bg``.
    f : torch.Tensor or None
        Empirical approximation of the mean-squared atomic scattering factor
        ⟨f(k)⟩². Set by ``fit_bg``.
    Sk : torch.Tensor or None
        Structure factor S(k) = 1 + [I(k) − B(k)] / f(k). Set by ``calculate_Gr``.
    Fk : torch.Tensor or None
        Reduced structure factor F(k) = 2π · k · [S(k) − 1]. The 2π factor is
        explicitly included (py4dstem omits it). Set by ``calculate_Gr``.
    Fk_masked : torch.Tensor or None
        F(k) after the k window. Set by ``calculate_Gr``.
    Fk_damped : torch.Tensor or None
        F(k) after the low-r correction, set by ``damp_origin_oscillations``.
    reduced_pdf_damped : torch.Tensor or None
        G(r) recomputed from the corrected F(k), set by ``damp_origin_oscillations``.
    rho0 : float or None
        Atomic number density ρ₀ (atoms/Å³), used for the low-rcorrection and for g(r).
    Ik_map, bg_map : torch.Tensor or None
        I(k) and the fitted B(k) at every probe position, shape
        (scan_row, scan_col, Nk). Set by ``calculate_Gr_map``.

    Exposed as read-only numpy-valued properties:

    r : NDArray or None
        Real-space radial axis in Å.
    reduced_pdf : NDArray or None
        Reduced pair distribution function G(r), obtained by windowed sine
        transform of F(k):
        G(r) = (2/π) ∫ F(k) · sin(2π · k · r) dk.
    reduced_pdf_map : NDArray or None
        G(r) at every probe position, shape (scan_row, scan_col, Nr). Set by
        ``calculate_Gr_map``.
    pdf : NDArray or None
        Pair distribution function g(r) = 1 + G(r) / (4π · r · ρ₀).

    Examples
    --------
    Construct from a 4D-STEM scan and run the standard pipeline:

    >>> import quantem as em
    >>> ds = em.core.io.read_4dstem("scan.h5", file_type="arina")
    >>> rdf = em.diffraction.PairDistributionFunction.from_data(ds)
    >>> rdf.calculate_Gr(k_min_fit=0.05, k_max_window=2.0, r_max=10.0)
    >>> rdf.calculate_gr(density=0.05, set_pdf_positive=True)

    Inspect intermediate results:

    >>> rdf.plot_pdf_results(["background_fits", "reduced_sf", "reduced_pdf", "pdf"])

    Restrict the radial average to a real-space region of interest:

    >>> mask = np.zeros(ds.array.shape[:2], dtype=bool)
    >>> mask[300:, 300:] = True
    >>> rdf.calculate_Gr(k_min_fit=0.05, k_max_window=2.0, mask_realspace=mask)
    """

    _token = object()

    def __init__(
        self,
        polar: Polar4dstem,
        input_data: Dataset4dstem | None = None,
        device: str = "cpu",
        _token: object | None = None,
    ):
        if _token is not self._token:
            raise RuntimeError(
                "Direct instantiation of PairDistributionFunction is not allowed. "
                "Use PairDistributionFunction.from_data() to instantiate this class."
            )

        super().__init__()
        self.polar = polar
        self.input_data = input_data
        self.device = device

        self._r: torch.Tensor | None = None
        self._reduced_pdf: torch.Tensor | None = None
        self._pdf: torch.Tensor | None = None
        self.Ik: torch.Tensor | None = None
        self.Sk: torch.Tensor | None = None
        self.Fk: torch.Tensor | None = None
        self.bg: torch.Tensor | None = None
        self.f: torch.Tensor | None = None
        self.Fk_masked: torch.Tensor | None = None
        self._Ik_mask: NDArray | None = None
        self.Fk_damped: torch.Tensor | None = None
        self.reduced_pdf_damped: torch.Tensor | None = None
        self.rho0: float | None = None
        self.Ik_map: torch.Tensor | None = None
        self.bg_map: torch.Tensor | None = None
        self._reduced_pdf_map: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_data(
        cls,
        data: Dataset2d | Dataset4dstem,
        *,
        find_origin: bool = True,
        origin_method: str = "grid",
        origin_row: float | None = None,
        origin_col: float | None = None,
        origin_array: NDArray | None = None,
        ellipse_params: tuple[float, float, float] | None = None,
        num_annular_bins: int = 180,
        radial_min: float = 0.0,
        radial_max: float | None = None,
        radial_step: float = 1.0,
        two_fold_rotation_symmetry: bool = False,
        device: str | None = None,
    ) -> Self:
        """Create a PairDistributionFunction from a dataset.

        Parameters
        ----------
        data : Dataset4dstem or Dataset2d
            - ``Dataset4dstem``: triggers origin finding (optional) and polar
              transform.
            - ``Dataset2d``: single averaged diffraction pattern (e.g. SAED
              or a pre-averaged 4DSTEM result); wrapped as a 1x1 scan
              internally.
        find_origin : bool
            If True, find the diffraction origin at each scan position (method chosen
            by ``origin_method``). If False, use ``origin_row`` / ``origin_col`` (or
            the image center if those are None).
        origin_method : {"grid", "descent"}
            Origin finder used when ``find_origin=True``. ``"grid"`` (default) is the
            global angular-variance search (:func:`find_origin_angular_grid`);
            ``"descent"`` is the COM-anchored local descent
            (:func:`find_origin_angular_descent`), better on small detectors.
        origin_row, origin_col : float or None
            Fixed diffraction-space origin in pixels, used only when
            ``find_origin=False`` and ``origin_array`` is None. Defaults to
            the center of the diffraction pattern.
        origin_array : ndarray or None
            Pre-computed per-DP origins of shape ``(scan_row, scan_col, 2)``.
            When provided, ``find_origin_angular_grid`` is skipped and these origins
            are used directly. Takes precedence over ``find_origin`` and
            ``origin_row``/``origin_col``.
        ellipse_params : tuple of (float, float, float) or None
            Elliptical distortion parameters ``(a, b, theta_deg)`` applied
            during origin finding and polar transform.
        num_annular_bins : int
            Number of angular bins in the polar transform.
        radial_min, radial_max : float or None
            Radial range of the polar transform, in pixels.
        radial_step : float
            Radial step size in pixels.
        two_fold_rotation_symmetry : bool
            If True, sample only ``[0, pi)`` in the angular axis.
        device : str or None
            Torch device used for computation. If None (default), it is
            inferred from the input.

        Returns
        -------
        PairDistributionFunction
        """
        if device is None:
            device = data.device if data.array is None else "cpu"

        # Dataset2d input: wrap as a trivial 4D-STEM (1x1 scan) and fall through
        if isinstance(data, Dataset2d):
            # Dataset2d is numpy-only on dev for now
            arr2d = data.array
            if arr2d.ndim != 2:
                raise ValueError(
                    f"Found array with shape: {arr2d.shape}. "
                    "Dataset2d for PairDistributionFunction must be 2D."
                )
            arr4 = arr2d[None, None, ...]  # (1, 1, n_row, n_col)

            data = Dataset4dstem.from_array(
                array=arr4,
                name=f"{data.name}_as4dstem"
                if getattr(data, "name", None)
                else "rdf_4dstem_from_2d",
                origin=np.concatenate(
                    [np.zeros(2, dtype=float), np.asarray(data.origin, dtype=float)]
                ),
                sampling=np.concatenate(
                    [np.ones(2, dtype=float), np.asarray(data.sampling, dtype=float)]
                ),
                units=["pixels", "pixels"] + list(data.units),
                signal_units=data.signal_units,
            )

        # Dataset4dstem input: polar-transform it
        if isinstance(data, Dataset4dstem):
            scan_row, scan_col, n_row, n_col = data.shape
            if origin_array is not None:
                origin_array = np.asarray(origin_array, dtype=float)
                if origin_array.shape != (scan_row, scan_col, 2):
                    raise ValueError(
                        f"origin_array has shape {origin_array.shape}, expected "
                        f"({scan_row}, {scan_col}, 2)."
                    )
            elif find_origin:
                if origin_method == "descent":
                    origin_array = find_origin_angular_descent(
                        data,
                        ellipse_params=ellipse_params,
                        radial_min=radial_min,
                        radial_max=radial_max,
                        radial_step=radial_step,
                        device=device,
                    )
                elif origin_method == "grid":
                    origin_array = find_origin_angular_grid(
                        data,
                        ellipse_params=ellipse_params,
                        num_annular_bins=num_annular_bins,
                        radial_min=radial_min,
                        radial_max=radial_max,
                        radial_step=radial_step,
                        two_fold_rotation_symmetry=two_fold_rotation_symmetry,
                        device=device,
                    )
                else:
                    raise ValueError(
                        f"origin_method must be 'grid' or 'descent', got {origin_method!r}."
                    )
            else:
                if origin_row is None:
                    origin_row = (n_row - 1) / 2.0
                if origin_col is None:
                    origin_col = (n_col - 1) / 2.0
                origin_array = np.zeros((scan_row, scan_col, 2), dtype=float)
                origin_array[..., 0] = origin_row
                origin_array[..., 1] = origin_col

            polar = polar_transform(
                data,
                origin_array=origin_array,
                ellipse_params=ellipse_params,
                num_annular_bins=num_annular_bins,
                radial_min=radial_min,
                radial_max=radial_max,
                radial_step=radial_step,
                two_fold_rotation_symmetry=two_fold_rotation_symmetry,
                device=device,
            )
            return cls(polar=polar, input_data=data, device=device, _token=cls._token)

        raise TypeError(
            f"Got {type(data).__name__}. PairDistributionFunction.from_data "
            "accepts Dataset4dstem or Dataset2d. Wrap numpy arrays with "
            "Dataset4dstem.from_array or Dataset2d.from_array first."
        )

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------
    @property
    def qq(self) -> NDArray:
        """
        Scattering vector coordinate array along the radial dimension of `self.polar`,
        in physical units (using Polar4dstem.sampling and origin).
        """
        # Polar4dstem dims: (scan_row, scan_col, phi, r_pix)
        # radial axis is 3
        # origin[3] is the physical q-value at bin 0 (radial_min * pixel_size),
        # sampling[3] is the physical step per bin (radial_step * pixel_size).
        n = self.polar.shape[3]
        origin_r = float(np.asarray(self.polar.origin)[3])
        sampling_r = float(np.asarray(self.polar.sampling)[3])
        return np.arange(n, dtype=float) * sampling_r + origin_r

    @property
    def r(self) -> NDArray | None:
        """Real-space radial grid as a numpy array."""
        if self._r is None:
            return None
        return to_numpy(self._r)

    @property
    def reduced_pdf(self) -> NDArray | None:
        """Reduced pair distribution function G(r) as a numpy array."""
        if self._reduced_pdf is None:
            return None
        return to_numpy(self._reduced_pdf)

    @property
    def reduced_pdf_map(self) -> NDArray | None:
        """G(r) at every probe position as a numpy array, (scan_row, scan_col, Nr)."""
        if self._reduced_pdf_map is None:
            return None
        return to_numpy(self._reduced_pdf_map)

    @property
    def pdf(self) -> NDArray | None:
        """Pair distribution function g(r) as a numpy array."""
        if self._pdf is None:
            return None
        return to_numpy(self._pdf)

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------

    # TODO: add beamstop mask support (mask diffraction-space pixels before
    #       azimuthal averaging, e.g. to exclude a beam stop shadow)

    def calculate_radial_mean(
        self,
        mask_realspace: NDArray | None = None,
        returnval: bool = False,
    ) -> torch.Tensor | None:
        """
        Calculate the radial mean intensity from the Polar4dSTEM dataset.

        The polar array is assumed to have shape (scan_row, scan_col, phi, k).
        This method computes, for each scan position, the mean over the azimuthal
        axis (phi), then averages across scan positions to produce a single 1D
        radial curve. This result is stored in ``self.Ik``.

        If a real-space mask is provided, only the selected scan positions are
        used in the scan-position average. The computation streams chunks through torch to keep peak
        memory low.

        Parameters
        ----------
        mask_realspace : NDArray or None, optional
            Boolean mask in real space used to select probe positions.
            If ``None``, all probe positions are used.
            Must have shape (scan_row, scan_col) where True means "include".
        returnval : bool, optional
            If True, return the computed 1D radial mean tensor.

        Returns
        -------
        radial_mean : torch.Tensor or None
            If `returnval=True`, returns the 1D radial mean intensity (Nk,).
            Otherwise returns None.
        """
        polar_data = (
            self.polar.tensor
            if self.polar.array is None
            else torch.from_numpy(np.ascontiguousarray(self.polar.array))
        )  # (scan_row, scan_col, phi, k)
        scan_row, scan_col, n_phi, n_k = polar_data.shape
        intensity_sum = torch.zeros(n_k, device=self.device, dtype=torch.float64)
        n_valid = 0
        chunk_row = 16  # number of scan rows to process at a time
        for row0 in range(0, scan_row, chunk_row):
            row1 = min(row0 + chunk_row, scan_row)
            chunk = polar_data[row0:row1].to(self.device)
            # mean over phi first -> (chunk, scan_col, k)
            radial_mean = chunk.mean(dim=2)
            if mask_realspace is not None:
                mask_chunk = torch.from_numpy(mask_realspace[row0:row1]).to(self.device)
                n_chunk = int(mask_chunk.sum())
                if n_chunk == 0:
                    continue
                # sum unmasked intensities in chunk and count for normalization later
                intensity_sum += radial_mean[mask_chunk].sum(dim=0)
                n_valid += n_chunk
            else:
                # sum all intensities in chunk and count for normalization later
                intensity_sum += radial_mean.sum(dim=(0, 1))
                n_valid += (row1 - row0) * scan_col
        if n_valid == 0:
            raise ValueError(
                "No valid scan positions selected. The real-space mask is "
                "all False or the dataset is empty."
            )
        self.Ik = (intensity_sum / n_valid).float()
        self._Ik_mask = None if mask_realspace is None else np.array(mask_realspace, dtype=bool)

        if returnval:
            return self.Ik
        else:
            return None

    def fit_bg(
        self,
        Ik: torch.Tensor,
        kmin: float | None = None,
        kmax: float | None = None,
        bg_model: str = "power",
        num_power_laws: int = 1,
        fk: NDArray | None = None,
        bg_shape: NDArray | torch.Tensor | None = None,
        bg_weight: str = "k/I",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Fit a smooth background B(k) to a radial intensity curve I(k).

        The default background model is a constant plus a power law,

            B(k) = c + a * (1 + k^2 / s^2)^(-p),

        with every parameter positive, so f(k) = B(k) - c is positive and
        decreases monotonically. B(k) is later subtracted from I(k) to isolate
        the diffuse signal, and f(k) is used as the denominator in the
        structure factor S(k) = 1 + [I(k) − B(k)] / f(k). A second power law,
        the py4DSTEM Gaussian model, tabulated scattering factors or a fixed
        shape can be chosen with bg_model (see :meth:`fit_bg_batched`).

        The parameters are fit by weighted least squares over k in [kmin, kmax].
        By default each residual is weighted by k / I(k), the error in F(k), times
        a sin² low-k taper that downweights the central beam. This is the
        single-curve convenience over
        :meth:`fit_bg_batched`, which holds the torch-native Levenberg-Marquardt solver.

        Parameters
        ----------
        Ik
            1D radial intensity tensor (Nk,). Produced by
            :meth:`calculate_radial_mean`.
        kmin, kmax
            Restrict the fit to k in [kmin, kmax]. The returned B(k) is
            still evaluated over the full k axis. If None, the full k
            range is used.
        bg_model, num_power_laws, fk, bg_shape, bg_weight
            Background model and fit weighting, see :meth:`fit_bg_batched`.

        Returns
        -------
        bg : torch.Tensor
            Fitted background curve B(k), shape (Nk,).
        f : torch.Tensor
            Background minus the constant offset, f(k) = B(k) - c, or functionally
            similar to <f>^2(k). Used later to compute the reduced structure factor F(k).
        """
        # A single curve is just a batch of one
        Ik_row = torch.as_tensor(Ik)[None, :]
        bg_stack, f_stack = self.fit_bg_batched(
            Ik_row,
            kmin=kmin,
            kmax=kmax,
            bg_model=bg_model,
            num_power_laws=num_power_laws,
            fk=fk,
            bg_shape=bg_shape,
            bg_weight=bg_weight,
        )
        self.bg, self.f = bg_stack[0], f_stack[0]
        return self.bg, self.f

    def fit_bg_batched(
        self,
        Ik_stack: torch.Tensor,
        kmin: float | None = None,
        kmax: float | None = None,
        bg_model: str = "power",
        num_power_laws: int = 1,
        fk: NDArray | None = None,
        bg_shape: NDArray | torch.Tensor | None = None,
        bg_weight: str = "k/I",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fit B(k) for a stack of N radial curves at once.

        The fit minimises ``sum_k [w(k) * (B(k) - I(k))]^2`` over k in
        [kmin, kmax], by batched Levenberg-Marquardt on the log of the
        (positive) parameters, or by linear least squares for "known" and
        "shape". All N curves are fit together.

        Parameters
        ----------
        Ik_stack
            (N, Nk) radial means, one row per curve.
        kmin, kmax
            Fit range.
        bg_model
            "power" (default): B(k) = c + sum_i a_i (1 + k^2 / s_i^2)^(-p_i), with
            num_power_laws (1 or 2) terms. Every parameter is positive, so the
            single-scattering term f(k) = B(k) - c is positive and decreases
            monotonically, and it falls off as a power of k like the atomic
            scattering factors rather than exponentially.
            "known": B(k) = N fk(k)^2 + c, the standard normalization by the
            composition-averaged scattering factor, for a known composition.
            Only N >= 0 and c >= 0 are fit.
            "shape": B(k) = N bg_shape(k) + c, a fixed shape, e.g. f(k) fitted to
            the mean I(k) of a region. Only the height N >= 0 and the constant
            c >= 0 are fit; how fast B(k) falls off with k is set by bg_shape.
            With bg_weight="k" the fit is linear in I(k) while c > 0, so for
            curves fit with the same shape the background of a mixed pattern is
            the same mix of its parts' backgrounds, and its G(r) is a weighted
            sum of theirs. Its main use is removing a support membrane from a
            G(r) map; see :meth:`calculate_Gr_map`.
            "gaussian": B(k) = c + i0 exp(-k^2 / 2 s0^2) + i1 exp(-k^4 / 2 s1^4),
            the py4DSTEM model, which falls off too fast to follow the atomic
            scattering factors at high k.
        fk
            Mean atomic scattering factor <f(k)> on the k axis of the polar
            data, or a function of k (1/A), required for bg_model="known".
            For several elements pass sqrt(<f^2>).
        bg_shape
            Background shape (Nk,) on the k axis of the polar data, required for
            bg_model="shape", e.g. the f returned by :meth:`fit_bg`.
        bg_weight
            Residual weight w(k), always times a sin² taper that rises from 0 at
            kmin to 1 at kmin + 0.25 1/A to suppress the central-beam tail.
            "k/I" (default): k / I(k), the error in F(k) = k [I(k) - B(k)] / f(k)
            for B close to I; I(k) is floored at 1e-3 of its median so empty
            bins (e.g. a beam stop) cannot dominate. "k": k.
            "py4dstem": 1 / (k_end - 0.9 k + dk), with k_end the end of the fit range.

        Returns
        -------
        bg_stack, f_stack
            Each (N, Nk) float32: fitted background and f(k) = B(k) - c per row.
        """
        k = torch.as_tensor(self.qq, dtype=torch.float64, device=self.device)
        kmin = float(k.min()) if kmin is None else kmin
        kmax = float(k.max()) if kmax is None else kmax
        fit_mask = (k >= kmin) & (k <= kmax)
        k_fit = k[fit_mask]
        Ik = torch.as_tensor(Ik_stack, dtype=torch.float64, device=self.device)
        Ik_fit = Ik[:, fit_mask].clamp(min=1e-10)  # (N, Nf)

        taper = torch.sin(0.5 * torch.pi * torch.clamp((k_fit - kmin) / 0.25, 0.0, 1.0)) ** 2
        taper = torch.where(taper > 1e-4, taper, 0.0)
        if bg_weight == "k/I":
            floor = 1e-3 * Ik_fit.median(dim=1, keepdim=True).values
            weights = taper * k_fit / torch.maximum(Ik_fit, floor)
        elif bg_weight == "k":
            weights = (taper * k_fit).expand_as(Ik_fit)
        elif bg_weight == "py4dstem":
            weights = (taper / (k_fit[-1] - 0.9 * k_fit + (k[1] - k[0]))).expand_as(Ik_fit)
        else:
            raise ValueError(f"bg_weight must be 'k/I', 'k' or 'py4dstem', got {bg_weight!r}")
        weights = weights / weights.amax(dim=1, keepdim=True)  # (N, Nf), one row per curve

        if bg_model in ("known", "shape"):
            # a fixed shape, fk^2 or bg_shape: only its height and the constant are fit
            if bg_model == "known":
                if fk is None:
                    raise ValueError(
                        "bg_model='known' needs fk, the scattering factor on the k axis"
                    )
                fk = fk(np.asarray(self.qq, dtype=float)) if callable(fk) else fk
                fk = torch.as_tensor(np.asarray(fk), dtype=torch.float64, device=self.device)
                shape = fk**2
            else:
                if bg_shape is None:
                    raise ValueError(
                        "bg_model='shape' needs bg_shape, the background shape on the k axis"
                    )
                shape = torch.as_tensor(bg_shape, dtype=torch.float64, device=self.device)
                if shape.shape != k.shape:
                    raise ValueError(
                        f"bg_shape needs one value per k bin, shape {tuple(k.shape)}, "
                        f"got {tuple(shape.shape)}"
                    )
            basis = torch.stack([shape[fit_mask], torch.ones_like(k_fit)], dim=1)  # (Nf, 2)
            coef = torch.linalg.lstsq(
                basis[None] * weights[:, :, None], (Ik_fit * weights)[:, :, None]
            ).solution[:, :, 0]  # (N, 2)
            c = coef[:, 1].clamp(min=0.0)
            # refit the scale alone where the constant was clamped to zero
            w2f = weights**2 * shape[fit_mask]
            scale = torch.where(
                coef[:, 1] < 0, (Ik_fit * w2f).sum(1) / (w2f * shape[fit_mask]).sum(1), coef[:, 0]
            ).clamp(min=1e-30)
            f = scale[:, None] * shape[None, :]
            return (f + c[:, None]).to(dtype=torch.float32), f.to(dtype=torch.float32)

        c0 = Ik_fit.amin(dim=1).clamp(min=1e-10)
        if bg_model == "power":
            if num_power_laws not in (1, 2):
                raise ValueError("num_power_laws must be 1 or 2")
            amp = (Ik_fit[:, 0] - c0).clamp(min=1e-10)
            cols = [c0]  # a steep term near the central beam and a slower tail
            for s0, p0 in [(0.3, 2.0), (1.0, 1.0)][:num_power_laws]:
                cols += [amp / num_power_laws, torch.full_like(c0, s0), torch.full_like(c0, p0)]

            def model(theta, kk):
                par = torch.exp(theta)  # [c, a_1, s_1, p_1, (a_2, s_2, p_2)]
                B = par[0] + 0 * kk
                for i in range(num_power_laws):
                    B = B + par[1 + 3 * i] * (1.0 + kk**2 / par[2 + 3 * i] ** 2) ** (
                        -par[3 + 3 * i]
                    )
                return B

        elif bg_model == "gaussian":
            amp = (Ik_fit.median(dim=1).values - c0).clamp(min=1e-10)
            sig = torch.full_like(c0, max(float(k.mean()), 1e-3))
            cols = [c0, amp, sig, amp, sig]

            def model(theta, kk):
                c, i0, s0, i1, s1 = torch.exp(theta)
                E0 = torch.exp(torch.clamp(-(kk**2) / (2.0 * s0**2), min=-100.0, max=0.0))
                E1 = torch.exp(torch.clamp(-(kk**4) / (2.0 * s1**4), min=-100.0, max=0.0))
                return c + i0 * E0 + i1 * E1

        else:
            raise ValueError(
                f"bg_model must be 'power', 'known', 'shape' or 'gaussian', got {bg_model!r}"
            )

        theta = _levenberg_marquardt(
            lambda th, I_row, w_row: (model(th, k_fit) - I_row) * w_row,
            torch.log(torch.stack(cols, dim=1)),
            Ik_fit,
            weights,
        )
        with torch.no_grad():
            bg = torch.stack([model(th, k) for th in theta])  # (N, Nk)
            f = (bg - torch.exp(theta[:, :1])).clamp(min=1e-10 * bg.amax(dim=1, keepdim=True))
        return bg.to(dtype=torch.float32), f.to(dtype=torch.float32)

    def calculate_Gr(
        self,
        k_min_fit: float | None = None,
        k_max_fit: float | None = None,
        k_min_window: float | None = None,
        k_max_window: float | None = None,
        k_lowpass: float | None = None,
        k_highpass: float | None = None,
        r_max: float = 20.0,
        r_step: float = 0.02,
        mask_realspace: NDArray | None = None,
        damp_origin_oscillations: bool = False,
        density: float | None = None,
        r_cut: float = 0.8,
        max_iter: int = 6,
        returnval: bool = False,
        bg_model: str = "power",
        num_power_laws: int = 1,
        fk: NDArray | None = None,
        bg_shape: NDArray | torch.Tensor | None = None,
        bg_weight: str = "k/I",
    ) -> list[NDArray] | None:
        """
        Calculate the reduced pair distribution function G(r) from a 4D-STEM dataset.

        This routine:
        * Computes the radial mean intensity I(k) from self.polar (optionally
            restricted to a real-space mask).
        * Fits a smooth background B(k) and associated f(k) using :meth:`fit_bg`.
        * Constructs the reduced structure factor F(k) with optional low/highpass filtering.
        * Applies the k window.
        * Computes the reduced PDF using a discrete sine transform:
           G(r) = sum_k sin(2*pi*k*r) * F_windowed(k)

        If ``damp_origin_oscillations=True``, :meth:`damp_origin_oscillations` is
        called with ``density`` and the corrected F(k)/G(r) are stored as
        ``self.Fk_damped`` and ``self.reduced_pdf_damped``. The density is cached in
        ``self.rho0``.

        Stored attributes:
        * self.Ik, self.bg, self.Fk, self.Fk_masked
        * self.Sk, self.r, self.reduced_pdf
        * self.rho0, self.Fk_damped, self.reduced_pdf_damped (if damping)

        Parameters
        ----------
        k_min_fit : float, optional
            Minimum k (A^-1) for the background fit.
        k_max_fit : float or None, optional
            Maximum k (A^-1) for the background fit.
        k_min_window : float or None, optional
            k (A^-1) at which the low-k taper of the window starts. If None, falls back
            to ``k_min_fit``.
        k_max_window : float or None, optional
            Maximum k (A^-1) of the window. The taper reaches zero there.
            If None, falls back to ``k_max_fit``.
        k_lowpass : float or None, optional
            Low-pass Gaussian filter sigma in k-space.
        k_highpass : float or None, optional
            High-pass Gaussian filter sigma in k-space.
        r_max : float, optional
            Maximum r (A) for the real-space grid.
        r_step : float, optional
            Step size in r (A) for the real-space grid.
        mask_realspace : NDArray or None, optional
            Boolean real-space mask selecting probe positions.
        damp_origin_oscillations : bool, optional
            If True, run :meth:`damp_origin_oscillations` with ``density`` and store
            the corrected F(k)/G(r).
        density : float or None, optional
            Number density (atoms/A^3). Required when
            ``damp_origin_oscillations=True``.
        r_cut : float, optional
            Upper end (A) of the low-r correction: G(r) is corrected on [0, r_cut].
            Set it below the nearest-neighbour distance. Forwarded to
            :meth:`damp_origin_oscillations`.
        max_iter : int, optional
            Maximum number of iterations of the low-r correction. Forwarded to
            :meth:`damp_origin_oscillations`.
        returnval : bool, optional
            If True, return ``[r, G(r)]`` as numpy arrays.
        bg_model, num_power_laws, fk, bg_shape, bg_weight : optional
            Background model: "power" with 1 (default) or 2 power laws,
            "gaussian", "known" with the scattering factor fk, or "shape" with a
            fixed shape bg_shape; see :meth:`fit_bg_batched`. bg_weight sets the
            fit weighting.

        Returns
        -------
        list[np.ndarray] or None
        """
        # clear results from any previous run so stale state doesn't leak
        self._pdf = None
        self.Fk_damped = None
        self.reduced_pdf_damped = None
        self.rho0 = None
        # this is missing a 2pi term that we add back during the pdf calc later
        k_np = np.asarray(self.qq)
        k = torch.from_numpy(k_np.astype(np.float32)).to(device=self.device)
        dk = k[1] - k[0]
        # small epsilon to avoid division by very small k values
        k_safe = torch.clamp(k, min=1e-10)
        self.kmax_fit = k_max_fit if k_max_fit is not None else float(k.max())
        self.kmin_fit = k_min_fit if k_min_fit is not None else float(k.min())
        # window range defaults to bg-fit range when not specified
        self.kmin_window = k_min_window if k_min_window is not None else self.kmin_fit
        self.kmax_window = k_max_window if k_max_window is not None else self.kmax_fit

        # Validate the real-space mask, if provided, before using it downstream
        mask_bool = None
        if mask_realspace is not None:
            scan_row, scan_col = self.polar.shape[:2]
            mask_realspace = np.asarray(mask_realspace)
            if mask_realspace.dtype == bool and mask_realspace.shape == (scan_row, scan_col):
                mask_bool = mask_realspace
            else:
                raise ValueError(
                    f"Got shape {mask_realspace.shape}. "
                    "mask_realspace must be boolean array of shape "
                    f"({scan_row}, {scan_col})."
                )
        # reuse the cached radial mean only if it was computed with the same
        # real-space mask, otherwise recompute
        cached_mask = getattr(self, "_Ik_mask", None)
        same_mask = (mask_bool is None and cached_mask is None) or (
            mask_bool is not None
            and cached_mask is not None
            and np.array_equal(mask_bool, cached_mask)
        )
        if self.Ik is not None and same_mask:
            Ik = self.Ik
        else:
            Ik = self.calculate_radial_mean(mask_realspace=mask_bool, returnval=True)
        # always refit the background fit bc it is cheap
        bg, f = self.fit_bg(
            Ik,
            self.kmin_fit,
            self.kmax_fit,
            bg_model=bg_model,
            num_power_laws=num_power_laws,
            fk=fk,
            bg_shape=bg_shape,
            bg_weight=bg_weight,
        )
        # prevent division by near-zero values which cause NaNs at high k
        f_safe = torch.clamp(f, min=1e-10 * f.max())

        # below is the standard definition of F(k) used in PDF analysis, except for missing 2pi factor
        Fk = (Ik - bg) * k_safe / f_safe
        # apply optional frequency filtering for noise reduction
        Fk = self._frequency_filtering(Fk, k_lowpass, k_highpass, dk)
        wk = self._k_window(k, self.kmin_window, self.kmax_window)
        # Compute Sk from Fk BEFORE applying the 2pi scaling,
        # so that the low-r correction is on the same scale
        self.Sk = torch.ones_like(k)
        mask = k > 0
        self.Sk = torch.where(mask, 1.0 + (Fk / k_safe), self.Sk)
        # apply that missing 2pi factor
        Fk = Fk * 2 * torch.pi
        Fk_win = Fk * wk

        # build r in float64 and convert
        r = torch.arange(0.0, r_max, r_step, dtype=torch.float64).to(
            device=self.device, dtype=torch.float32
        )
        ka, ra = torch.meshgrid(k, r, indexing="ij")
        # compute reduced PDF using discrete sine transform
        reduced_pdf = (
            (2 / torch.pi)
            * dk
            * 2
            * torch.pi
            * torch.sum(
                torch.sin(2 * torch.pi * ra * ka) * Fk_win[:, None],
                dim=0,
            )
        )
        reduced_pdf[0] = 0  # physically must be at 0 when r = 0

        self.Ik = Ik
        self.bg = bg
        self.Fk = Fk
        self.Fk_masked = Fk_win
        self._r = r
        self._reduced_pdf = reduced_pdf

        # optionally correct the unphysical oscillations near the origin for a known density
        if damp_origin_oscillations:
            if density is None:
                raise ValueError("damp_origin_oscillations=True requires `density` (atoms/A^3). ")
            self._apply_low_r_correction(float(density), r_cut, max_iter)

        if returnval:
            Gr = (
                self.reduced_pdf_damped
                if self.reduced_pdf_damped is not None
                else self._reduced_pdf
            )
            return [to_numpy(self._r), to_numpy(Gr)]
        return None

    def calculate_Gr_map(
        self,
        k_min_fit: float | None = None,
        k_max_fit: float | None = None,
        k_min_window: float | None = None,
        k_max_window: float | None = None,
        r_max: float = 20.0,
        r_step: float = 0.02,
        chunk_size: int = 16384,
        returnval: bool = False,
        bg_model: str = "power",
        num_power_laws: int = 1,
        fk: NDArray | None = None,
        bg_shape: NDArray | torch.Tensor | None = None,
        bg_weight: str = "k/I",
    ) -> list[NDArray] | None:
        """
        Calculate the reduced PDF G(r) at every probe position.

        Each position's I(k) goes through the same steps as in :meth:`calculate_Gr`:
        background fit, F(k), k window and sine transform. The optional low/highpass
        filtering and low-r correction (``damp_origin_oscillations``) of
        :meth:`calculate_Gr` are not applied, so each G(r) is what :meth:`calculate_Gr`
        gives with them off. Reference curves for unmixing must be processed the same
        way, e.g. taken as region means of this map.

        The G(r) map is the input for :class:`~quantem.diffraction.PDFUnmixing`. The
        background map is kept as well: its level at each position follows the total
        scattering there, from which ``PDFUnmixing.fit_membrane`` sets a support
        membrane's weight.

        By default each position gets its own background fit. The fit to a mixed
        pattern is then not the same mix of the fits to its parts, so its G(r) is not
        exactly a weighted sum of theirs. This matters mainly for removing a support
        membrane (``PDFUnmixing.fit_membrane``): the scattering of a membrane of light
        atoms, such as carbon, falls off with k much faster than that of a sample of
        heavier atoms. For that, fit one background to the mean I(k) of the
        sample-rich positions with :meth:`fit_bg` and pass its f(k) as ``bg_shape``,
        with ``bg_model="shape", bg_weight="k"``: every position then gets that shape
        with its own height and constant, and the G(r) of mixed patterns add up
        exactly. Otherwise keep the default. Where the components' scattering falls
        off alike with k, such as AlOx and TiOx, one shape changes the unmixing little
        and fits the data slightly worse.

        Stored attributes:
        * self.Ik_map, self.bg_map: (scan_row, scan_col, Nk)
        * self.r, self.reduced_pdf_map: (Nr,) and (scan_row, scan_col, Nr)
        * self.kmin_fit, self.kmax_fit, self.kmin_window, self.kmax_window

        Parameters
        ----------
        k_min_fit, k_max_fit, k_min_window, k_max_window, r_max, r_step
            As in :meth:`calculate_Gr`.
        chunk_size : int, optional
            Number of positions whose backgrounds are fitted together, to limit memory.
        returnval : bool, optional
            If True, return ``[r, G(r) map]`` as numpy arrays.
        bg_model, num_power_laws, fk, bg_shape, bg_weight : optional
            Background model and fit weighting, as in :meth:`calculate_Gr`.

        Returns
        -------
        list[np.ndarray] or None
        """
        k = torch.as_tensor(self.qq, dtype=torch.float32, device=self.device)
        dk = k[1] - k[0]
        self.kmin_fit = float(k.min()) if k_min_fit is None else k_min_fit
        self.kmax_fit = float(k.max()) if k_max_fit is None else k_max_fit
        self.kmin_window = self.kmin_fit if k_min_window is None else k_min_window
        self.kmax_window = self.kmax_fit if k_max_window is None else k_max_window

        polar_data = (
            self.polar.tensor
            if self.polar.array is None
            else torch.from_numpy(np.ascontiguousarray(self.polar.array))
        )  # (scan_row, scan_col, phi, k)
        scan_row, scan_col, _, n_k = polar_data.shape
        # azimuthal mean at every position, 16 scan rows at a time
        Ik = torch.cat(
            [
                polar_data[row0 : row0 + 16].to(self.device).mean(dim=2)
                for row0 in range(0, scan_row, 16)
            ]
        ).reshape(-1, n_k)  # (N, Nk)
        fits = [
            self.fit_bg_batched(
                Ik[i : i + chunk_size],
                self.kmin_fit,
                self.kmax_fit,
                bg_model=bg_model,
                num_power_laws=num_power_laws,
                fk=fk,
                bg_shape=bg_shape,
                bg_weight=bg_weight,
            )
            for i in range(0, len(Ik), chunk_size)
        ]
        bg, f = (torch.cat(parts) for parts in zip(*fits))  # each (N, Nk)
        f_safe = torch.maximum(f, 1e-10 * f.amax(dim=1, keepdim=True))

        # F(k), window and sine transform as in calculate_Gr, for all positions at once
        Fk = 2 * torch.pi * (Ik - bg) * torch.clamp(k, min=1e-10) / f_safe
        Fk_win = Fk * self._k_window(k, self.kmin_window, self.kmax_window)
        r = torch.arange(0.0, r_max, r_step, dtype=torch.float64).to(
            device=self.device, dtype=torch.float32
        )
        sine = (2 / torch.pi) * dk * 2 * torch.pi * torch.sin(2 * torch.pi * r * k[:, None])
        Gr = Fk_win @ sine  # (N, Nr)

        self.Ik_map = Ik.reshape(scan_row, scan_col, n_k)
        self.bg_map = bg.reshape(scan_row, scan_col, n_k)
        self._r = r
        self._reduced_pdf_map = Gr.reshape(scan_row, scan_col, -1)
        if returnval:
            return [to_numpy(r), to_numpy(self._reduced_pdf_map)]
        return None

    def calculate_gr(
        self,
        density: float | None = None,
        r_cut: float = 0.8,
        max_iter: int = 6,
        set_pdf_positive: bool = False,
        returnval: bool = False,
    ) -> list[NDArray] | None:
        """
        Calculate the pair distribution function g(r) from G(r).

        Requires :meth:`calculate_Gr` to have been run first. The density rho0 is
        the ``density`` argument, or, if None, the value cached by
        ``calculate_Gr(damp_origin_oscillations=True, density=...)``.

        The G(r) used is ``self.reduced_pdf_damped`` if it exists (i.e. the user
        chose damping in :meth:`calculate_Gr`), otherwise ``self.reduced_pdf``. If a
        ``density`` different from the one used for the damping is given, the damping
        is redone with the new ``density``.

        Parameters
        ----------
        density : float or None, optional
            Number density (atoms/A^3). If None, uses cached if available and raises if there is none.
        r_cut : float, optional
            Upper end (A) of the low-r correction interval [0, r_cut], used only if
            the damping is redone with a new density.
        max_iter : int, optional
            Maximum number of iterations of the low-r correction, used only if the
            damping is redone with a new density.
        set_pdf_positive : bool, optional
            If True, clamp negative g(r) values to 0.
        returnval : bool, optional
            If True, return ``[r, g(r)]`` as numpy arrays.

        Returns
        -------
        list[np.ndarray] or None
        """
        if self._reduced_pdf is None or self._r is None:
            raise RuntimeError(
                "Reduced PDF not computed."
                "Run PairDistributionFunction.calculate_Gr() before calculate_gr()."
            )

        # Determine density
        if density is None:
            if self.rho0 is None:
                raise ValueError(
                    "calculate_gr needs the number density (atoms/A^3): pass `density`, or run "
                    "calculate_Gr(damp_origin_oscillations=True, density=...)."
                )
            rho0 = self.rho0
        else:
            rho0 = density
            # if G(r) was damped with a different density, redo the correction
            if self.reduced_pdf_damped is not None and self.rho0 != rho0:
                self._apply_low_r_correction(rho0, r_cut, max_iter)

        # Use damped G(r) if the user opted into damping, otherwise undamped
        Gr = self.reduced_pdf_damped if self.reduced_pdf_damped is not None else self._reduced_pdf
        Gr = Gr.clone()

        r = self._r
        mask = r > 0
        pdf = torch.ones_like(Gr)
        # the formula for g(r) from G(r) is: g(r) = 1 + G(r) / (4 * pi * r * rho0)
        pdf = torch.where(mask, 1 + Gr / (4 * torch.pi * r * rho0), torch.zeros_like(pdf))
        if set_pdf_positive:  # negative values are unphysical
            pdf = torch.maximum(pdf, torch.zeros_like(pdf))

        self._pdf = pdf
        if returnval:
            return [to_numpy(self._r), to_numpy(self._pdf)]
        return None

    def _apply_low_r_correction(self, density: float, r_cut: float, max_iter: int) -> None:
        """Run :meth:`damp_origin_oscillations` and store its results on the object."""
        Fk_damped, G_damped = self.damp_origin_oscillations(
            density=density, r_cut=r_cut, max_iter=max_iter
        )
        self.rho0 = density
        self.Fk_damped = Fk_damped
        self.reduced_pdf_damped = G_damped

    def damp_origin_oscillations(
        self,
        density: float,
        r_cut: float = 0.8,
        max_iter: int = 6,
        tolerance: float = 1e-3,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Correct S(k) so that G(r) follows -4*pi*rho0*r on [0, r_cut].

        Iterative low-r correction of Kaplow, Strong & Averbach (1965) in the form
        given by Yoshimoto & Omote (2022). The deviation of G(r) from the ideal line
        -4*pi*rho0*r on [0, r_cut] is transformed back to k-space and subtracted from
        S(k), and the transform is repeated until the correction stops changing. The
        density must be supplied.

        This method requires that :meth:`calculate_Gr` has already been run,
        because it depends on ``self.reduced_pdf``, ``self.r`` and the
        k-window bounds).

        Parameters
        ----------
        density : float
            Number density rho0 (atoms/A^3).
        r_cut : float, optional
            Upper end (A) of the correction interval [0, r_cut]. Set it below the
            nearest-neighbour distance, where g(r) is zero.
        max_iter : int, optional
            Maximum number of iterations. Keep this small: with more iterations, the
            correction can absorb background errors into S(k) rather than just the
            origin oscillations.
        tolerance : float, optional
            Stop when the largest change of the S(k) correction between two
            iterations is below ``tolerance`` (in S(k) units).

        Returns
        -------
        Fk_win_damped : torch.Tensor
            Windowed corrected reduced structure function used for the transform.
        G_cor : torch.Tensor
            Reduced PDF G(r) with the oscillations near the origin corrected.
        """
        if self.Sk is None or self._reduced_pdf is None or self._r is None:
            raise RuntimeError(
                "This method depends on Sk, reduced_pdf, and r from calculate_Gr. "
                "Run PairDistributionFunction.calculate_Gr() before damp_origin_oscillations()."
            )
        rho0 = float(density)

        k = torch.from_numpy(np.asarray(self.qq).astype(np.float32)).to(device=self.device)
        dk = k[1] - k[0]
        k_fit_mask = (k >= self.kmin_fit) & (k <= self.kmax_window)
        k_fit = k[k_fit_mask]
        ka, ra = torch.meshgrid(k, self._r, indexing="ij")

        # Restrict r to [0, r_cut] for the correction
        r_mask = (self._r >= 0.0) & (self._r <= r_cut)
        r_short = self._r[r_mask]
        k_fit_scaled = k_fit * 2 * torch.pi
        k2d_fit, r2d_fit = torch.meshgrid(k_fit_scaled, r_short, indexing="ij")

        Sk_cor = self.Sk.clone()
        # the window does not change during the iteration
        wk = self._k_window(k, self.kmin_window, self.kmax_window)
        # windowed G(r) for the iteration
        Fk_win = k * (Sk_cor - 1.0) * wk * 2 * torch.pi
        G_iter = (
            (2.0 / torch.pi)
            * dk
            * 2
            * torch.pi
            * torch.sum(torch.sin(2 * torch.pi * ka * ra) * Fk_win[:, None], dim=0)
        )
        G_iter[0] = 0.0
        beta_prev = None
        for _ in range(max_iter):
            # alpha and beta are the ideal and actual contributions to G(r) in the short-r range
            # from the current S(k) and G(r)
            alpha, beta = self._compute_alpha_beta(k2d_fit, r2d_fit, G_iter[r_mask], r_short)
            # converge on the S(k) correction magnitude
            if beta_prev is not None:
                delta = float(torch.max(torch.abs(beta - beta_prev)))
                if delta < tolerance:
                    break
            beta_prev = beta.clone()
            # Update S_cor(k) and G_cor
            Sk_cor[k_fit_mask] = Sk_cor[k_fit_mask] - beta + rho0 * alpha
            Fk_win = k * (Sk_cor - 1.0) * wk * 2 * torch.pi
            G_iter = (
                (2.0 / torch.pi)
                * dk
                * 2
                * torch.pi
                * torch.sum(torch.sin(2 * torch.pi * ka * ra) * Fk_win[:, None], dim=0)
            )
            G_iter[0] = 0.0
        return Fk_win, G_iter

    # ------------------------------------------------------------------
    # Plotting functions
    # ------------------------------------------------------------------

    PlotName = Literal[
        "radial_mean",
        "background_fits",
        "reduced_sf",
        "reduced_pdf",
        "pdf",
        "oscillation_damping",
    ]

    def plot_pdf_results(
        self,
        which: Iterable[PlotName] = ("reduced_pdf",),
        *,
        qmin: float | None = None,
        qmax: float | None = None,
        rmin: float | None = None,
        rmax: float | None = None,
        figsize: tuple[float, float] = (6, 4),
        returnfigs: bool = False,
    ):
        """
        Convenience plotting dispatcher.

        Examples
        --------
        pdfc.calculate_Gr(...)
        pdfc.plot(["radial_mean", "background", "reduced_pdf"])
        """
        mapping = {
            "radial_mean": self.plot_radial_mean,
            "background_fits": self.plot_background_fits,
            "reduced_sf": self.plot_reduced_sf,
            "reduced_pdf": self.plot_reduced_pdf,
            "pdf": self.plot_pdf,
            "oscillation_damping": self.plot_oscillation_damping,
        }

        figs = []
        for name in which:
            if name not in mapping:
                raise ValueError(f"Unknown plot '{name}'. Options: {tuple(mapping)}")
            fig = mapping[name](
                qmin=qmin, qmax=qmax, rmin=rmin, rmax=rmax, figsize=figsize, returnfig=returnfigs
            )
            if returnfigs:
                figs.append(fig)

        return figs if returnfigs else None

    def plot_radial_mean(
        self,
        qmin: float | None = None,
        qmax: float | None = None,
        rmin: float | None = None,  # accepted for dispatcher compatibility, unused
        rmax: float | None = None,  # accepted for dispatcher compatibility, unused
        figsize: tuple[float, float] = (8, 4),
        returnfig: bool = False,
    ):
        """
        Plotting radial mean intensity vs scattering vector.
        """

        if self.Ik is None:
            raise RuntimeError(
                "Radial mean intensity has not been calculated yet."
                "Run PairDistributionFunction.calculate_Gr() or PairDistributionFunction.calculate_radial_mean() before plotting."
            )

        x = np.asarray(self.qq)
        y = to_numpy(self.Ik)
        x, y = self._apply_xrange(x, y, qmin, qmax)

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(x, y, label="Radial Mean Intensity I(k)")
        ax.set_xlabel("Scattering Vector q (1/Å)")
        ax.set_ylabel("Intensity (a.u.)")
        ax.set_title("Radial Mean Intensity vs Scattering Vector")
        ax.legend()
        ax.set_yscale("log")
        plt.tight_layout()

        if returnfig:
            return fig
        else:
            plt.show()

    def plot_background_fits(
        self,
        qmin: float | None = None,
        qmax: float | None = None,
        rmin: float | None = None,  # accepted for dispatcher compatibility, unused
        rmax: float | None = None,  # accepted for dispatcher compatibility, unused
        figsize: tuple[float, float] = (8, 4),
        returnfig: bool = False,
    ):
        """
        Plotting background fit vs radial mean intensity.
        """
        if self.Ik is None or self.bg is None:
            raise RuntimeError(
                "Radial mean intensity or background has not been calculated yet."
                "Run PairDistributionFunction.calculate_Gr() or both calculate_radial_mean() and calculate_background() before plotting."
            )

        x = np.asarray(self.qq)
        y1 = to_numpy(self.Ik)
        x, y1 = self._apply_xrange(x, y1, qmin, qmax)
        x = np.asarray(self.qq)
        y2 = to_numpy(self.bg)
        x, y2 = self._apply_xrange(x, y2, qmin, qmax)

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(x, y1, label="Radial Mean Intensity I(k)")
        ax.plot(x, y2, label="Background B(k)", linestyle="--")
        ax.set_xlabel("Scattering Vector q (1/Å)")
        ax.set_ylabel("Intensity (a.u.)")
        ax.set_title("Radial Mean Intensity and Background Fit")
        ax.legend()
        ax.set_yscale("log")
        plt.tight_layout()

        if returnfig:
            return fig
        else:
            plt.show()

    def plot_reduced_sf(
        self,
        qmin: float | None = None,
        qmax: float | None = None,
        rmin: float | None = None,  # accepted for dispatcher compatibility, unused
        rmax: float | None = None,  # accepted for dispatcher compatibility, unused
        figsize: tuple[float, float] = (8, 4),
        returnfig: bool = False,
    ):
        """
        Plotting reduced structure factor F(k).
        """
        if self.Fk_masked is None:
            raise RuntimeError(
                "Reduced structure factor F(k) has not been calculated yet."
                "Run PairDistributionFunction.calculate_Gr() before plotting."
            )

        Fk = getattr(self, "Fk_damped", None)
        if Fk is None:
            Fk = self.Fk_masked

        x = np.asarray(self.qq)
        y = to_numpy(Fk)
        x, y = self._apply_xrange(x, y, qmin, qmax)

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(x, y, label="Reduced Structure Factor F(k)")
        ax.set_xlabel("Scattering Vector q (1/Å)")
        ax.set_ylabel("Reduced Structure Factor F(k)")
        plt.tight_layout()

        if returnfig:
            return fig
        else:
            plt.show()

    def plot_reduced_pdf(
        self,
        qmin: float | None = None,  # accepted for dispatcher compatibility, unused
        qmax: float | None = None,  # accepted for dispatcher compatibility, unused
        rmin: float | None = None,
        rmax: float | None = None,
        padding_frac: float = 0.1,
        figsize: tuple[float, float] = (8, 4),
        returnfig: bool = False,
    ):
        """
        Plotting reduced PDF g(r).
        """
        if self._reduced_pdf is None:
            raise RuntimeError(
                "Reduced PDF has not been calculated yet."
                "Run PairDistributionFunction.calculate_Gr() before plotting."
            )
        Gr = self.reduced_pdf_damped if self.reduced_pdf_damped is not None else self._reduced_pdf

        x = to_numpy(self._r)
        y = to_numpy(Gr)
        x, y = self._apply_xrange(x, y, rmin, rmax)

        # Filter out NaN and Inf values to avoid plot errors
        valid_mask = np.isfinite(y)
        if np.any(valid_mask):
            y_valid = y[valid_mask]
            y_max = np.max(y_valid)
            y_min = np.min(y_valid)
        else:
            # Fallback if all values are invalid
            y_max = 1.0
            y_min = -1.0
        yrange = y_max - y_min
        pad = padding_frac * yrange

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(x, y, label="Reduced Pair Distribution Function G(r)")
        ax.set_xlabel("Radial Distance r (Å)")
        ax.set_ylabel("Reduced Pair Distribution Function G(r)")
        ax.set_ylim(y_min - pad, y_max + pad)
        plt.tight_layout()

        if returnfig:
            return fig
        else:
            plt.show()

    def plot_pdf(
        self,
        qmin: float | None = None,  # accepted for dispatcher compatibility, unused
        qmax: float | None = None,  # accepted for dispatcher compatibility, unused
        rmin: float | None = None,
        rmax: float | None = None,
        padding_frac: float = 0.1,
        figsize: tuple[float, float] = (8, 4),
        returnfig: bool = False,
    ):
        """
        Plotting pair distribution function g(r).
        """
        if self._reduced_pdf is None or self._pdf is None:
            raise RuntimeError(
                "PDF has not been calculated yet."
                "Run PairDistributionFunction.calculate_gr() before plotting."
            )

        x = to_numpy(self._r)
        y = to_numpy(self._pdf)
        x, y = self._apply_xrange(x, y, rmin, rmax)

        # Filter out NaN and Inf values to avoid plot errors
        valid_mask = np.isfinite(y)
        if np.any(valid_mask):
            y_valid = y[valid_mask]
            y_max = np.max(y_valid)
            y_min = np.min(y_valid)
        else:
            # Fallback if all values are invalid
            y_max = 1.0
            y_min = -1.0
        yrange = y_max - y_min
        pad = padding_frac * yrange

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(x, y, label="Pair Distribution Function g(r)")
        ax.set_xlabel("Radial Distance r (Å)")
        ax.set_ylabel("Pair Distribution Function g(r)")
        ax.set_ylim(y_min - pad, y_max + pad)
        plt.tight_layout()

        if returnfig:
            return fig
        else:
            plt.show()

    def plot_oscillation_damping(
        self,
        qmin: float | None = None,  # accepted for dispatcher compatibility, unused
        qmax: float | None = None,  # accepted for dispatcher compatibility, unused
        rmin: float | None = None,
        rmax: float | None = None,
        padding_frac: float = 0.1,
        figsize: tuple[float, float] = (8, 4),
        returnfig: bool = False,
    ):
        if self.Fk_masked is None or self.Fk_damped is None or self.reduced_pdf_damped is None:
            raise RuntimeError(
                "Oscillation damping data not available. "
                "Run calculate_Gr(damp_origin_oscillations=True) first."
            )

        k = np.asarray(self.qq)

        # Convert torch tensors to numpy for plotting
        Fk_masked = to_numpy(self.Fk_masked)
        Fk_damped = to_numpy(self.Fk_damped)
        r = to_numpy(self._r)
        reduced_pdf = to_numpy(self._reduced_pdf)
        reduced_pdf_damped = to_numpy(self.reduced_pdf_damped)

        fig, axes = plt.subplots(2, 2, figsize=figsize)

        # F(k)
        axS_top = axes[0, 0]
        axS_res = axes[1, 0]
        axS_top.plot(k, Fk_masked, label="F_obs(k)", color="gray")
        axS_top.plot(k, Fk_damped, label="F_cor(k)", color="red")
        axS_top.set_xlabel("k (A$^{-1}$)")
        axS_top.set_ylabel("F(k)")
        axS_top.legend()

        axS_res.plot(k, Fk_damped - Fk_masked, color="blue")
        axS_res.set_xlabel("k (A$^{-1}$)")
        axS_res.set_ylabel("F_cor - F_obs")

        # G(r)
        axG_top = axes[0, 1]
        axG_res = axes[1, 1]
        axG_top.plot(r, reduced_pdf, label="G_obs(r)", color="gray")
        axG_top.plot(r, reduced_pdf_damped, label="G_cor(r)", color="red")
        axG_top.set_xlabel("r (A)")
        axG_top.set_ylabel("G(r)")
        axG_top.legend()

        axG_res.plot(r, reduced_pdf_damped - reduced_pdf, color="blue")
        axG_res.set_xlabel("r (A)")
        axG_res.set_ylabel("G_cor - G_obs")

        fig.tight_layout()

        if returnfig:
            return fig
        else:
            plt.show()

    # ------------------------------------------------------------------
    # Helper functions
    # ------------------------------------------------------------------

    def _frequency_filtering(
        self,
        Fk: torch.Tensor,
        k_lowpass: float | None,
        k_highpass: float | None,
        dk: torch.Tensor,
    ) -> torch.Tensor:
        """Band pass filtering using torch"""
        if (
            k_lowpass is not None
            and k_lowpass > 0.0
            and k_highpass is not None
            and k_highpass > 0.0
        ):
            if k_highpass > k_lowpass:
                raise ValueError(
                    "k_highpass is greater than k_lowpass."
                    "Gaussian band-pass filtering requires k_highpass < k_lowpass."
                )
            low_kernel = gaussian_kernel_1d(k_lowpass / dk.item()).to(self.device)
            high_kernel = gaussian_kernel_1d(k_highpass / dk.item()).to(self.device)
            Fk_low = gaussian_filter_1d(Fk, low_kernel)
            Fk_high = gaussian_filter_1d(Fk, high_kernel)
            Fk = Fk_high - Fk_low
        elif k_lowpass is not None and k_lowpass > 0.0:
            low_kernel = gaussian_kernel_1d(k_lowpass / dk.item()).to(self.device)
            Fk = gaussian_filter_1d(Fk, low_kernel)
        elif k_highpass is not None and k_highpass > 0.0:
            high_kernel = gaussian_kernel_1d(k_highpass / dk.item()).to(self.device)
            Fk_high = gaussian_filter_1d(Fk, high_kernel)
            Fk = Fk - Fk_high
        return Fk

    def _k_window(self, k: torch.Tensor, kmin: float, kmax: float) -> torch.Tensor:
        """
        Combined low-q taper and high-q Lorch window.

        - zero outside [kmin, kmax]
        - smoothly rises from 0->1 near kmin using a sin^2 ramp over 10% of the band
        - applies a Lorch-style sinc factor over the full in-band region:
            sin(pi * k/kmax) / (pi * k/kmax)
        """
        edge_width_low = 0.1 * (kmax - kmin)
        low = (k >= kmin) & (k < kmin + edge_width_low)
        t = (k - kmin) / edge_width_low
        wk = torch.ones_like(k)
        wk = torch.where(low, torch.sin(0.5 * torch.pi * t) ** 2, wk)
        wk = torch.where((k < kmin) | (k > kmax), torch.zeros_like(wk), wk)
        x = k / kmax
        inband = (k >= kmin) & (k <= kmax)
        sinc_val = torch.where(
            x == 0, torch.ones_like(x), torch.sin(torch.pi * x) / (torch.pi * x)
        )
        return wk * torch.where(inband, sinc_val, torch.zeros_like(k))

    def _compute_alpha_beta(
        self,
        Q2d: torch.Tensor,
        r2d: torch.Tensor,
        G_beta: torch.Tensor,
        r_1d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Yoshimoto-Omote alpha(Q) and beta(Q) integrals used for the low-r correction.
        """
        Qsafe = torch.where(
            Q2d == 0.0,
            torch.tensor(1e-12, device=self.device, dtype=torch.float32),
            Q2d,
        )
        alpha_int = -4 * torch.pi * r2d * torch.sin(Qsafe * r2d) / Qsafe
        beta_int = G_beta.unsqueeze(0) * torch.sin(Qsafe * r2d) / Qsafe
        alpha = torch.trapezoid(alpha_int, x=r_1d, dim=1)
        beta = torch.trapezoid(beta_int, x=r_1d, dim=1)
        return alpha, beta

    def _apply_xrange(
        self,
        x: NDArray,
        y: NDArray,
        xmin: float | None,
        xmax: float | None,
    ) -> tuple[NDArray, NDArray]:
        if xmin is None and xmax is None:
            return x, y
        xmin_eff = x.min() if xmin is None else xmin
        xmax_eff = x.max() if xmax is None else xmax
        if xmax_eff <= xmin_eff:
            raise ValueError(f"xmax must be > xmin (got xmin={xmin_eff}, xmax={xmax_eff}).")
        m = (x >= xmin_eff) & (x <= xmax_eff)
        # avoid empty plots
        if not np.any(m):
            raise ValueError("Requested plot range contains no data.")
        return x[m], y[m]


def _levenberg_marquardt(residual, theta, data, weights, max_iter: int = 200, tol: float = 1e-9):
    """
    Batched Levenberg-Marquardt. residual(theta_row, data_row, weight_row)
    returns one curve's weighted residual; theta is (N, P), one parameter row
    per curve. The Jacobian comes from autodiff. Each curve keeps its own
    damping, which falls toward Gauss-Newton when a step lowers its loss and
    rises toward gradient descent when it does not; converged curves stop
    moving.
    """
    res_fn = torch.func.vmap(residual)
    jac_fn = torch.func.vmap(torch.func.jacrev(residual))
    n, n_par = theta.shape

    def loss_fn(th):
        r = res_fn(th, data, weights)
        return (r * r).sum(dim=1)

    lam = torch.ones(n, dtype=theta.dtype, device=theta.device)
    loss = loss_fn(theta)
    eye = 1e-12 * torch.eye(n_par, dtype=theta.dtype, device=theta.device)
    for _ in range(max_iter):
        r = res_fn(theta, data, weights)
        jac = jac_fn(theta, data, weights)  # (N, Nf, P)
        JtJ = torch.einsum("nki,nkj->nij", jac, jac)
        Jtr = torch.einsum("nki,nk->ni", jac, r)
        diag = torch.diagonal(JtJ, dim1=1, dim2=2).clamp(min=1e-12)
        theta_base, prev_loss = theta, loss
        accepted = torch.zeros(n, dtype=torch.bool, device=theta.device)
        for _ in range(30):  # per-curve damping search
            delta = torch.linalg.solve(
                JtJ + lam[:, None, None] * torch.diag_embed(diag) + eye, Jtr
            )
            # limit the largest log-parameter step to 1
            step = (1.0 / delta.abs().amax(dim=1).clamp(min=1e-30)).clamp(max=1.0)
            theta_trial = theta_base - delta * step[:, None]
            loss_trial = loss_fn(theta_trial)
            improved = torch.isfinite(loss_trial) & (loss_trial < loss) & (~accepted)
            theta = torch.where(improved[:, None], theta_trial, theta)
            loss = torch.where(improved, loss_trial, loss)
            accepted = accepted | improved
            lam = torch.where(
                improved,
                (lam * 0.3).clamp(min=1e-12),
                torch.where(~accepted, (lam * 3.0).clamp(max=1e12), lam),
            )
            if bool(accepted.all()):
                break
        if not bool(accepted.any()):
            break  # no curve found a downhill step
        if float(((prev_loss - loss) / (prev_loss + 1e-30)).max()) < tol:
            break
    return theta
