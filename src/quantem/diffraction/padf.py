"""
Pair angle distribution function (PADF) of diffraction patterns.

A diffraction pattern samples the 3D intensity I(q) of the illuminated volume,
the Fourier transform of its pair-vector distribution (the Patterson function),
on the Ewald sphere. The PADF is the correlation of pairs of these pair vectors,
by their lengths r and r' and the angle between them. We measure the mean and
the second moment of the circular harmonics of many patterns,

    M_n(k)     = < I_n(k) >
    S_n(k, k') = < conj(I_n(k)) I_n(k') >,

where I_n(k) is the coefficient of exp(i n phi) on the detector ring of radius k,
and maps them to real-space pair-vector distributions and correlations with one
of three rotation models:

    "sphere"  every 3D orientation is equally likely (liquids, amorphous solids,
              randomly oriented nanocrystals): the 3D PADF Theta(r, r', theta).
    "beam"    the sample only rotates about the beam (2D materials, fiber texture
              along the beam): the correlation of the projected pair vectors,
              Theta(r, r', dphi), over 0 to 360 deg.
    "none"    a single orientation: the mean pattern gives the directional
              Patterson function of the projection.

Every second moment splits into the part carried by the mean pattern,
conj(M_n(k)) M_n(k'), which is order shared by all patterns, and the fluctuations
about it. Anything identical in every pattern (the bright-field disk and its
pixelation, ellipticity or miscentering, a static detector pattern) sits in the
mean part, so the fluctuation part removes it exactly. For randomly oriented
samples the mean pattern is isotropic and both parts carry the same structure,
which is why the sphere model uses the fluctuation part by default. The
moments add over patterns and every solve is linear, so averaging the outputs
of subsets of patterns equals solving their summed moments.

Every pair vector also correlates with itself and with its reverse, a spike at
theta = 0 and 180 deg on r = r' whose size follows the pair distribution. It
adds the same radial function to every order, times 2l + 1 (sphere) or 1 and
(-1)^n (beam), so it is fitted and removed from Theta, which leaves the
correlation of distinct pair vectors. The fitted term is kept in Theta_self,
with its l = 0 part, which the solve cannot measure, restored, and
plot_correlation can add it back. The mean pattern holds the same two-body
information (pair_distribution). A Gaussian damping of the radial weight keeps
the ringing of sharp features below 1%.

order_parameter measures the crystalline ordering from the data alone: how
much of the angular variance of Theta comes from distinct pair vectors rather
than from the self term, over distance. Omega is near 1 for ordered regions as
large as the illuminated volume and near 0.2 for a liquid. Its noise bias and confidence
interval come from independent groups of patterns, and an r_eff bin whose
angular variance is not significant over the groups is reported as not
measurable rather than as a value.

Experimental patterns need two more corrections. Descan moves the direct beam
across the detector during the scan, so every pattern needs its own origin:
descan_origins finds the direct beam of each pattern and fits a plane over
the scan. On a counting detector one electron gives counts on several
neighboring pixels, a correlation that split_counts cannot remove and that
looks like speckle: detector_clusters measures these events in the data, and
passed to the constructor, their bias is estimated from noise-only copies of
the patterns and subtracted.

The radial detector coordinate is |q| (1/A, no 2 pi). On the Ewald sphere the
scattering vector makes the polar angle beta = 90 deg + asin(lambda |q| / 2)
with the beam. With the spherical harmonic coefficients I_lm(q) of the 3D
intensity, a sample in orientation R gives

    I_n(k) = sum_l Y_ln(beta(k), 0) sum_m D^l_nm(R) I_lm(|q|),

so for the sphere model, exactly,

    S_n(k, k') = sum_l 4 pi / (2l + 1) Y_ln(beta, 0) Y_ln(beta', 0) B_l(q, q'),

with B_l the rotational invariants of the 3D intensity. Summed over n, this is
the angular correlation of the two rings, C(psi) = sum_l B_l P_l(cos gamma),
with gamma the angle between the two scattering vectors. For each radius pair,
B_l is fitted to C(psi) with the solid-angle weight d(cos gamma), in which the
P_l are orthogonal, and an l = 0 term takes the uncorrelated background. Every
harmonic n also holds all orders l >= n, which run to about 2 pi q times the
cluster diameter, far above l_max; with this weight they do not fold into the
fitted orders. The output is a density per unit volume squared and per unit
cos(theta), so it carries no |sin(theta)| factor.

correlation(method="martin") instead follows the original PADF algorithm
(Martin, IUCrJ 4, 24 (2017); pypadf), as rewritten in quantem by K. Ehrhardt:
the angular correlation of the rings on a flat Ewald sphere, minus its median
over angle, is inverted for the even orders l <= l_max by a truncated SVD with
a sin(theta) weight, transformed to real space without damping, and summed
over orders times |sin(theta)|. It has no self-term removal and is kept for
comparison; the solid-angle fit is the default.
"""

import warnings
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle
from matplotlib.transforms import ScaledTranslation
from scipy.special import jv, spherical_jn, stdtrit

from quantem.core.datastructures.dataset4dstem import Dataset4dstem
from quantem.core.datastructures.polar4dstem import Polar4dstem
from quantem.core.utils.utils import electron_wavelength_angstrom
from quantem.diffraction.polar_transform import (
    _build_polar_sampling_offsets,
    _sample_polar,
    _shared_radial_max,
    as_dataset4dstem,
)


class PairAngleDistributionFunction:
    """
    Pair angle distribution function (PADF) from many diffraction patterns.

    Parameters
    ----------
    data : Dataset4dstem, Polar4dstem, or a list / generator of them
        Diffraction patterns. 2D patterns and 3D stacks are wrapped as 4D-STEM
        data. A list or generator is accumulated one item at a time, for more
        patterns than fit in memory; all items need the same radial axis.
    energy : float or None
        Beam energy (eV), which sets the Ewald sphere curvature. None treats the
        Ewald sphere as flat.
    origin : (row, col), (scan_row, scan_col, 2) or None
        Pixel of q = 0, one for all patterns or one per pattern. By default it is
        read from the dataset calibration, or, when the calibration has no
        offset, measured from the direct beam with a plane fit for the descan
        (descan_origins). Remove hot and masked pixels first.
    ellipse_params : (a, b, theta_deg) or None
        Elliptical distortion, corrected in the polar transform.
    n_phi : int
        Angular bins of the polar transform; harmonics up to n_phi // 2 - 1 are
        kept. The transform samples n_phi points on each ring, so too few bins
        skip pixels at large radii and waste counts; 360 bins use most pixels
        of a 256-pixel pattern.
    fq : callable, array or None
        Mean atomic scattering factor f(q), or a function of |q| (1/A). Patterns
        are divided by f(q)^2.
    k_min, k_max : float or None
        Radial range (1/A). By default k_min is two radial bins outside the
        bright-field disk, whose radius is measured from the mean pattern
        (bright_field_radius), and k_max is the largest radius.
    taper : (float, float)
        Widths (1/A) of the cosine ramps of the radial window at k_min and k_max.
        The window applies in the real-space transforms only; each radius pair is
        solved on its own, so the window never mixes radii.
    damping : float or None
        Width of a Gaussian damping exp(-(q / (damping k_max))^2) of the radial
        weight, as a fraction of k_max, which keeps sidelobes below 1% for a
        resolution in r of about 0.5 / (damping k_max). None turns it off.
    batch_size : int
        Largest number of patterns per chunk when accumulating the moments.
    max_memory_gb : float
        Memory budget (GB) of the working arrays of one chunk. The patterns of
        each dataset are copied, split and transformed one chunk at a time, so
        the memory used does not grow with the number of patterns.
    split_counts : bool
        The patterns are electron counts: split the electrons of each pattern
        at random into two halves, whose shot noise is independent, and
        estimate the second moment from their cross products. This removes the
        shot-noise bias of the second moment exactly.
    seed : int
        Random seed for split_counts and detector_clusters.
    detector_clusters : DetectorClusters or None
        Electron events of a counting detector, from detector_clusters(). One
        electron gives counts on a few neighboring pixels, and split_counts
        cannot separate them, so their correlation biases the second moment.
        With detector_clusters every pattern is also redrawn as noise only:
        electrons are drawn (Poisson) from its counts divided by the mean counts
        per electron, and each gets the pixels and counts of a random measured
        event. These patterns go through the same steps, and the second moment
        of their noise, about their known mean, is subtracted. The bias is kept
        in detector_bias, and its size relative to the measured fluctuations,
        with n >= 1 inside the window, in detector_bias_fraction: near 1, the
        fluctuations are all detector noise.

    The moments are normalized by the mean intensity where the radial window is
    1, or by its window-weighted mean when the tapers leave no such plateau.
    Inside the bright-field disk the scattered wave interferes with the
    unscattered beam, so a k_min inside the disk warns. A mean pattern with a
    strong n = 1 harmonic near k_min warns: kinematic patterns are
    centrosymmetric, so it points to a miscentered pattern or a bright-field
    disk edge leaking into the window.
    """

    def __init__(
        self,
        data,
        energy: float | None = None,
        origin=None,
        ellipse_params=None,
        n_phi: int = 360,
        fq=None,
        k_min: float | None = None,
        k_max: float | None = None,
        taper: tuple[float, float] = (0.1, 0.25),
        damping: float | None = 0.6,
        batch_size: int = 512,
        max_memory_gb: float = 2.0,
        split_counts: bool = False,
        seed: int = 0,
        detector_clusters: "DetectorClusters | None" = None,
        detector_bias_mode: str = "analytic",
    ):
        if detector_bias_mode not in ("analytic", "mc"):
            raise ValueError(
                f"detector_bias_mode must be 'analytic' or 'mc', got {detector_bias_mode!r}"
            )
        self.energy = energy
        self.wavelength = electron_wavelength_angstrom(energy) if energy else 0.0
        items = list(data) if isinstance(data, (list, tuple)) else data
        if isinstance(data, (Dataset4dstem, Polar4dstem)) or hasattr(data, "array"):
            items = [data]

        use_analytic_bias = detector_clusters is not None and detector_bias_mode == "analytic"
        mc_clusters = None if use_analytic_bias else detector_clusters
        gen = torch.Generator().manual_seed(seed)
        sum_M = sum_S = sum_B = None
        sum_raw = None
        sum_origin = np.zeros(2, dtype=np.float64)
        analytic_offsets = None
        self.n_patterns = 0
        for item in items:
            patterns = _PolarPatterns(
                item, origin, ellipse_params, n_phi, split_counts, mc_clusters,
                track_mean=use_analytic_bias,
            )
            if sum_M is None:
                self._set_geometry(patterns.n_phi, patterns.q, fq)
                if use_analytic_bias:
                    if patterns.offsets is None:
                        raise ValueError(
                            "detector_clusters needs detector counts, not polar data"
                        )
                    analytic_offsets = patterns.offsets
            elif patterns.q.size != self.q.size:
                raise ValueError("all datasets need the same radial axis")
            size = int(max_memory_gb * 1e9 / patterns.bytes_per_pattern)
            size = max(1, min(batch_size, size))
            for start in range(0, patterns.n_patterns, size):
                polars, noise, expected = patterns.chunk(start, start + size, gen)
                F = [self._harmonics(x) for x in polars]
                del polars
                M, S = _moment_sums(F)
                sum_M = M if sum_M is None else sum_M + M
                sum_S = S if sum_S is None else sum_S + S
                self.n_patterns += F[0].shape[0]
                del F, M, S
                if noise is not None:  # second moment of the noise alone, about its known mean
                    mu = self._harmonics(expected) / len(noise)
                    B = _moment_sums([self._harmonics(x) - mu for x in noise])[1]
                    sum_B = B if sum_B is None else sum_B + B
                    del noise, expected, mu, B
            if use_analytic_bias and patterns.sum_raw is not None:
                sum_raw = patterns.sum_raw if sum_raw is None else sum_raw + patterns.sum_raw
                sum_origin += patterns.origins.double().sum(dim=0).numpy()

        if self.n_patterns == 0:
            raise ValueError("data contains no diffraction patterns")
        M = sum_M / self.n_patterns
        S = sum_S / self.n_patterns
        self.mean_intensity = (M[0].real * self._f2).numpy()  # azimuthal mean of the patterns
        self.bright_field_radius = _bright_field_radius(self.q, self.mean_intensity)
        if k_min is None:
            k_min = self.bright_field_radius + 2 * (self.q[1] - self.q[0])
        elif k_min < self.bright_field_radius:
            warnings.warn(
                f"k_min = {k_min:.3f} 1/A is inside the bright-field disk "
                f"(radius {self.bright_field_radius:.3f} 1/A), where the scattered wave "
                "interferes with the unscattered beam."
            )
        self.k_min, self.k_max = k_min, self.q[-1] if k_max is None else k_max
        if self.k_max <= self.k_min:
            raise ValueError(
                f"k_max ({self.k_max:.4g}) must be greater than k_min ({self.k_min:.4g})"
            )
        self.window = _radial_window(self.q, self.k_min, self.k_max, taper)
        if not (self.window > 0).any():
            raise ValueError(
                f"radial window [{self.k_min:.4g}, {self.k_max:.4g}] contains no q bins"
            )
        if use_analytic_bias and sum_raw is not None:
            mean_origin = sum_origin / self.n_patterns
            sum_B = self.n_patterns * _analytic_cluster_bias(
                sum_raw / self.n_patterns,
                mean_origin,
                analytic_offsets,
                self._f2,
                self.n_phi,
                self.n_max,
                detector_clusters,
                split_counts=split_counts,
                k_active=np.flatnonzero(self.window > 0),
            )
        self.damping = damping
        self.weight = self.window * (
            np.exp(-((self.q / (damping * self.k_max)) ** 2)) if damping else 1.0
        )  # radial weight of the real-space transforms
        m0, plateau = M[0].real.numpy(), self.window == 1
        scale = float(  # flat part of the window, clear of the bright-field edge
            m0[plateau].mean() if plateau.any() else (m0 * self.window).sum() / self.window.sum()
        )
        self.mean_harmonics = (M / scale).numpy()  # (n, k)
        self.second_moment = (S / scale**2).numpy()  # (n, k, k')
        self.detector_bias = self.detector_bias_fraction = None
        if sum_B is not None:
            self.detector_bias = (sum_B / (self.n_patterns * scale**2)).numpy()
            if self.n_patterns > 1:
                w = self.window**2
                fluctuation = (
                    np.diagonal(self._part("fluctuation")[1:], axis1=1, axis2=2).real * w[None]
                ).sum()
                bias = (
                    np.diagonal(self.detector_bias[1:], axis1=1, axis2=2).real * w[None]
                ).sum()
                self.detector_bias_fraction = (
                    float(bias / fluctuation) if fluctuation > 0 else float("nan")
                )
            self.second_moment = self.second_moment - self.detector_bias
        self._check_centering()

    # ------------------------------------------------------------------ moments

    def _set_geometry(self, n_phi, q, fq):
        n_q = q.size
        self.n_phi = n_phi
        self.n_max = self.n_phi // 2 - 1
        self.q = q
        half_angle = np.arcsin(np.clip(self.wavelength * self.q / 2, 0, 1))
        self.beta = np.pi / 2 + half_angle  # polar angle of q from the beam axis
        self.q_perp = self.q * np.cos(half_angle)  # component of q perpendicular to the beam
        self.dq = np.gradient(self.q)
        self.dq_perp = np.gradient(self.q_perp)
        fq = fq(self.q) if callable(fq) else fq
        f2 = (
            np.ones(n_q)
            if fq is None
            else np.broadcast_to(np.asarray(fq, dtype=np.float64), (n_q,)) ** 2
        )
        self._f2 = torch.from_numpy(np.ascontiguousarray(f2))

    def _harmonics(self, patterns):
        """Circular harmonics (B, n_max + 1, Nk), complex128, of a stack of polar
        patterns (B, n_phi, Nk), which are divided by f(q)^2 in float64."""
        F = torch.fft.rfft(patterns / self._f2[None, None, :], dim=1)
        F /= self.n_phi
        return F[:, : self.n_max + 1, :]

    def _check_centering(self, threshold: float = 0.05):
        """Warn when the mean pattern has an n = 1 harmonic near k_min larger than
        threshold times the mean intensity in the window (the moments are normalized
        so that this mean is 1)."""
        near = (self.window > 0) & (self.q < self.q[self.window > 0].min() + 0.5)
        band = near & (self.window < 1)
        band = band if band.any() else near  # a zero lower taper has no ramp
        self.n1_near_k_min = float(np.abs(self.mean_harmonics[1, band]).max())
        if self.n1_near_k_min > threshold:
            warnings.warn(
                f"The mean pattern has an n = 1 harmonic of {self.n1_near_k_min:.0%} of the mean intensity near k_min. "
                "Kinematic patterns are centrosymmetric, so check the origin and ellipticity, "
                "or raise k_min so the bright-field disk edge stays out of the window."
            )

    def _part(self, part: str):
        M = self.mean_harmonics
        mean = np.conj(M)[:, :, None] * M[:, None, :]
        if part == "total":
            return self.second_moment
        if part == "mean":
            return mean
        if part == "fluctuation":
            if self.n_patterns == 1:
                raise ValueError(
                    "the fluctuation part needs more than one pattern; for a single pattern "
                    "it is zero apart from rounding, so use part='total'"
                )
            return self.second_moment - mean
        raise ValueError(f"part must be 'total', 'mean' or 'fluctuation', got {part!r}")

    def mean_fraction(self) -> float:
        """
        Share of the second moment (harmonics n >= 1, radii in the window)
        carried by the mean pattern: about 0 for liquids, amorphous solids and
        randomly oriented domains, and 1 for a single orientation.
        """
        w = np.outer(self.window, self.window)[None]
        mean = np.abs(self._part("mean")[1:]) * w
        return float(mean.sum() / (np.abs(self.second_moment[1:]) * w).sum())

    def odd_fraction(self, part: str | None = None, by_q: bool = False):
        """
        Share of the anisotropic angular variance (harmonics n >= 1 on the
        diagonal k = k') carried by odd circular harmonics (n = 1, 3, 5, ...).

        Under kinematic scattering on a flat Ewald sphere Friedel's law gives
        I(q) = I(-q), so odd harmonics vanish and odd_fraction is 0. Positive
        values quantify Friedel-law breakdown on the detector from Ewald-sphere
        curvature at finite thickness, dynamical multiple scattering, or
        miscentering / asymmetric illumination (check part="mean" to isolate
        static asymmetry). Uses Re S_n(k, k) so shot-noise bias stays zero
        when split_counts=True.

        part : "fluctuation" (default for > 1 pattern), "total", or "mean".
        by_q : if True, return (q, fraction_q) per radial bin inside the window
            (0 outside the window) instead of the window-weighted scalar.
        """
        if part is None:
            part = "fluctuation" if self.n_patterns > 1 else "total"
        S = self._part(part)
        diag = np.diagonal(S, axis1=1, axis2=2).real  # (n_max + 1, Nk)
        odd_q = np.maximum(diag[1::2].sum(axis=0), 0.0)
        even_q = np.maximum(diag[2::2].sum(axis=0), 0.0)
        tot_q = odd_q + even_q
        if by_q:
            frac_q = np.where(
                (self.window > 0) & (tot_q > 0), odd_q / np.where(tot_q > 0, tot_q, 1.0), 0.0
            )
            return self.q, frac_q
        w = self.window
        denom = float((tot_q * w).sum())
        return 0.0 if denom == 0.0 else float((odd_q * w).sum() / denom)

    # ------------------------------------------------------------------ solvers

    def correlation(
        self,
        model: str = "sphere",
        method: str = "moments",
        part: str | None = None,
        l_max: int = 60,
        n_max: int | None = None,
        r_max: float = 8.0,
        r_step: float = 0.05,
        order_taper: bool = True,
        sv_cutoff: float = 0.05,
        remove_self: bool | None = None,
        angular_psf: bool | tuple[float, float] = False,
        nonneg_self: bool = False,
    ):
        """
        PADF Theta(r, r', theta) in real space.

        model : "sphere" (3D, theta from 0 to 180 deg) or "beam" (projected,
            dphi from 0 to 360 deg); see the module docstring.
        method : "moments", the solid-angle fit of the second moments with the
            self term removed by default; or "martin", the original PADF algorithm
            of Martin et al. (see the module docstring), for the sphere model only.
            By default its Theta keeps the self term and carries a |sin(theta)|
            factor, and Theta_self is None.
        part : "total", "mean" or "fluctuation" second moment; by default
            "fluctuation" for the sphere model and "total" for the beam model,
            which is often applied to single patterns, for a single pattern,
            whose fluctuation part is zero, and for the Martin PADF.
        l_max : largest (even) spherical harmonic order, for the sphere model.
        n_max : largest circular harmonic order, for the beam model.
        r_max, r_step : real-space grid (A), including r_max.
        order_taper : weight the orders by a cos^2 taper to zero just past the
            largest order, which suppresses ringing in theta.
        sv_cutoff : for the Martin PADF, singular values below this fraction
            of the largest are left out of the inversion.
        remove_self : fit and subtract the self term (each pair vector correlated
            with itself and its reverse). Defaults to True for method="moments"
            and False for method="martin"; set explicitly to compare either method
            with and without self-term subtraction.

        Returns theta_deg (Ntheta,) and Theta (Nr, Nr, Ntheta); also stored on the
        object (r, theta_deg, Theta, and the order coefficients G of the orders
        l_values or n_values) with the settings for model_correlation. When
        remove_self is True, the self term is stored in Theta_self (orders G_self,
        and G0_self for l = 0 or n = 0), and its radial amplitude, which follows
        the pair distribution, in self_amplitude as (u, h).
        """
        if method not in ("moments", "martin"):
            raise ValueError(f"method must be 'moments' or 'martin', got {method!r}")
        if method == "martin" and model != "sphere":
            raise ValueError("the Martin PADF is defined for the sphere model only")
        if model not in ("sphere", "beam"):
            raise ValueError(f"model must be 'sphere' or 'beam', got {model!r}")
        if part is None:
            moments_sphere = model == "sphere" and method == "moments"
            part = "fluctuation" if moments_sphere and self.n_patterns > 1 else "total"
        if remove_self is None:
            remove_self = method != "martin"
        self.r = np.arange(0, r_max + 0.5 * r_step, r_step)
        self.model, self.method, self.part = model, method, part
        self.order_taper, self.remove_self = order_taper, bool(remove_self)
        S = self._part(part)
        if model == "sphere":
            if l_max > self.n_max:
                warnings.warn(
                    f"l_max = {l_max} exceeds the largest measured circular harmonic "
                    f"n_max = {self.n_max} (n_phi = {self.n_phi}); orders above {self.n_max} "
                    "are underdetermined."
                )
            self.l_values = np.arange(2, l_max + 1, 2)
            if method == "martin":
                self.B = _solve_martin(S.real, self.l_values, sv_cutoff, self.n_phi)
                G = self._real_space_martin(self.B)
            else:
                self.B = _solve_sphere(S.real, self.beta, self.l_values)
                G = self._real_space_sphere(self.B)
        else:
            self.n_values = np.arange(1, (self.n_max if n_max is None else n_max) + 1)
            G = self._real_space_beam(S[self.n_values])
        if self.remove_self:
            G_self, G0_self, u, h = self._self_term(
                G, angular_psf=angular_psf, nonneg=nonneg_self
            )
            G = G - G_self
            self.G, self.G_self, self.G0_self = G.numpy(), G_self.numpy(), G0_self.numpy()
            self.self_amplitude = (u, h)
            self.theta_deg, self.Theta = self._angular_sum(G)
            self.Theta_self = self._angular_sum(G_self, self.G0_self)[1]
        else:
            self.G, self.G_self, self.G0_self, self.self_amplitude = G.numpy(), None, None, None
            self.theta_deg, self.Theta = self._angular_sum(G)
            self.Theta_self = None
        return self.theta_deg, self.Theta

    def _angular_sum(self, G, G0=None):
        """Theta from the order coefficients G and an optional order-0 part G0 (Nr, Nr)."""
        if self.model == "sphere":
            theta = np.arange(0, 181, 1.0)
            out = _legendre_sum(G, self.l_values, theta, self.order_taper)
            if self.method == "martin":  # per unit theta rather than per unit cos(theta)
                out = out * np.abs(np.sin(np.deg2rad(theta)))[None, None, :]
        else:
            theta = np.arange(0, 361, 1.0)
            out = _harmonic_sum(G, self.n_values, theta, self.order_taper)
        return theta, out if G0 is None else out + G0[:, :, None]

    def angular_transfer(
        self,
        k_alpha: float | None = None,
        sigma_det: float = 0.0,
        orders=None,
    ) -> np.ndarray:
        """
        Angular transfer function T_m(q) of a finite bright-field disk (radius
        k_alpha, 1/A; default self.bright_field_radius) and detector PSF
        (Gaussian width sigma_det, 1/A) on ring harmonics of order m:

            T_m(q) = [2 J_1(m k_alpha / q) / (m k_alpha / q)]
                     * exp(-0.5 * (m sigma_det / q)^2).

        Returns (len(orders), n_q) float64 array.
        """
        ka = float(self.bright_field_radius if k_alpha is None else k_alpha)
        sd = float(sigma_det)
        if orders is None:
            orders = np.arange(self.n_max + 1)
        orders = np.asarray(orders, dtype=np.float64)
        q = np.maximum(self.q, 1e-12)
        x = orders[:, None] * ka / q[None, :]
        jinc = np.where(x > 1e-8, 2.0 * jv(1, x) / np.where(x > 1e-8, x, 1.0), 1.0)
        gauss = np.exp(-0.5 * (orders[:, None] * sd / q[None, :]) ** 2) if sd > 0 else 1.0
        return jinc * gauss

    def _length_image(self, order, u, radial_transfer=None):
        """(Nr, Nu) band-limited image in r of pair vectors of each length u, for one order."""
        du = u[1] - u[0]
        t_q = 1.0 if radial_transfer is None else np.asarray(radial_transfer, dtype=np.float64)[:, None]
        if self.model == "sphere":
            Kr = spherical_jn(order, 2 * np.pi * np.outer(self.q, u)) * (u**2 * du)[None, :] * t_q
            K = (
                self._kernel_martin(order)
                if self.method == "martin"
                else self._kernel_sphere(order)
            )
            return K @ torch.from_numpy(Kr)
        Kr = jv(order, 2 * np.pi * np.outer(self.q_perp, u)) * (u * du)[None, :] * t_q
        return self._kernel_beam(order) @ torch.from_numpy(Kr)

    def _self_term(
        self,
        G,
        band: float = 0.5,
        u_step: float = 0.1,
        ridge: float = 1e-2,
        angular_psf: bool | tuple[float, float] = False,
        nonneg: bool = False,
    ):
        """
        Fit the self term of the order coefficients G. A pair vector of length u
        adds c_k A_k(r, u) A_k(r', u) to order k, with A_k the band-limited image
        of the length u and c_k = 2l + 1 (sphere, where both directions add
        alike) or 1 and (-1)^n (beam, one amplitude per direction). The
        amplitudes h(u) are fitted to G where |r - r'| <= band (A), by least
        squares with a ridge of `ridge` times the mean diagonal.

        angular_psf : if True, weights each order by angular_transfer() using
            self.bright_field_radius; if (k_alpha, sigma_det), uses those values
            (in 1/A).
        nonneg : if True, enforces h(u) >= 0 via projected active-set NNLS.

        Returns G_self (like G), its order-0 part G0_self (Nr, Nr), u (Nu,) and
        h (directions, Nu).
        """
        u = np.arange(0.5 * u_step, self.r[-1] + 1.0, u_step)
        ir, jr = (
            torch.as_tensor(x)
            for x in np.nonzero(np.abs(np.subtract.outer(self.r, self.r)) <= band)
        )
        orders = self.l_values if self.model == "sphere" else self.n_values
        signs = (
            [2.0 * orders + 1]
            if self.model == "sphere"
            else [np.ones(orders.size), (-1.0) ** orders]
        )
        if angular_psf:
            ka, sd = (None, 0.0) if angular_psf is True else angular_psf
            T_ord = self.angular_transfer(k_alpha=ka, sigma_det=sd, orders=orders)
            images = [self._length_image(int(o), u, T_ord[k]) for k, o in enumerate(orders)]
        else:
            images = [self._length_image(int(o), u) for o in orders]
        n_h = len(signs) * u.size
        AtA = torch.zeros((n_h, n_h), dtype=torch.float64)
        Atb = torch.zeros(n_h, dtype=torch.float64)
        for k, A in enumerate(images):
            rows = torch.cat([float(c[k]) * A[ir] * A[jr] for c in signs], dim=1)
            AtA += rows.T @ rows
            Atb += rows.T @ G[k].real[ir, jr]
        damp = ridge * torch.trace(AtA) / n_h * torch.eye(n_h, dtype=torch.float64)
        Q_mat = AtA + damp
        if nonneg:
            h_flat = _nnls_solve(Q_mat.numpy(), Atb.numpy())
            h = torch.from_numpy(h_flat).reshape(len(signs), u.size)
        else:
            h = torch.linalg.solve(Q_mat, Atb).reshape(len(signs), u.size)
        G_self = torch.stack(
            [
                sum(float(c[k]) * (A * hc) @ A.T for c, hc in zip(signs, h))
                for k, A in enumerate(images)
            ]
        )
        A0 = self._length_image(0, u)
        G0_self = sum((A0 * hc) @ A0.T for hc in h)  # every direction adds 1 at order 0
        return G_self.to(G.dtype), G0_self, u, h.numpy()

    def _kernel_sphere(self, ell, r=None):
        """(Nr, Nk) spherical Bessel transform q -> r with the radial weight."""
        r = self.r if r is None else r
        w = self.q**2 * self.dq * self.weight
        return torch.from_numpy(spherical_jn(ell, 2 * np.pi * np.outer(r, self.q)) * w[None, :])

    def _kernel_beam(self, n, r=None):
        """(Nr, Nk) Hankel transform of order n, q_perp -> r, with the radial weight."""
        r = self.r if r is None else r
        w = self.q_perp * self.dq_perp * self.weight
        return torch.from_numpy(jv(n, 2 * np.pi * np.outer(r, self.q_perp)) * w[None, :])

    def _kernel_martin(self, ell):
        """(Nr, Nk) spherical Bessel transform of the Martin PADF: the q range
        [k_min, k_max] with a hard edge, no damping, and the measure
        (q / q_max)^2 d(q / q_max), which keeps the output dimensionless."""
        inside = (self.q >= self.k_min) & (self.q <= self.k_max)
        q_max = self.q[inside][-1]
        w = np.where(inside, 4 * np.pi * self.q**2 * self.dq / q_max**3, 0.0)
        return torch.from_numpy(
            spherical_jn(ell, 2 * np.pi * np.outer(self.r, self.q)) * w[None, :]
        )

    def _real_space_martin(self, B):
        G = torch.zeros((len(self.l_values), self.r.size, self.r.size), dtype=torch.float64)
        for k, ell in enumerate(self.l_values):
            K = self._kernel_martin(int(ell))
            G[k] = 2 * np.pi * K @ torch.from_numpy(np.ascontiguousarray(B[k])) @ K.T
        return G

    def _real_space_sphere(self, B):
        G = torch.zeros((len(self.l_values), self.r.size, self.r.size), dtype=torch.float64)
        for k, ell in enumerate(self.l_values):
            K = self._kernel_sphere(int(ell))
            G[k] = 2 * np.pi * (4 * np.pi) ** 3 * K @ torch.from_numpy(B[k]) @ K.T
        return G

    def _real_space_beam(self, S):
        G = torch.zeros((len(self.n_values), self.r.size, self.r.size), dtype=torch.complex128)
        for k, n in enumerate(self.n_values):
            K = self._kernel_beam(int(n)).to(torch.complex128)
            G[k] = (2 * np.pi) ** 2 * K @ torch.from_numpy(np.ascontiguousarray(S[k])) @ K.T
        return G

    def patterson(
        self,
        r_max: float = 8.0,
        r_step: float = 0.05,
        include_isotropic: bool = False,
        order_taper: bool = True,
    ):
        """
        Directional Patterson function P(row, col) of the projection, from the
        mean pattern (the "none" rotation model), on a square grid of half-width
        r_max (A). By default the isotropic n = 0 part is left out, so the map
        shows the directional pair vectors.

        Returns the (N, N) image and its pixel size (A).
        """
        r = np.arange(0, np.sqrt(2) * r_max + r_step, r_step)
        n_values = np.arange(0 if include_isotropic else 1, self.n_max + 1)
        taper = _order_taper(n_values, self.n_max + 1) if order_taper else np.ones(n_values.size)
        P_n = np.stack(
            [
                2
                * np.pi
                * (1j**n)
                * (self._kernel_beam(int(n), r).numpy() @ self.mean_harmonics[n])
                for n in n_values
            ]
        )  # (Nn, Nr)
        x = np.arange(-r_max, r_max + 0.5 * r_step, r_step)
        row, col = np.meshgrid(x, x, indexing="ij")
        rho, phi = np.hypot(row, col), np.arctan2(row, col)
        image = np.zeros(rho.shape)
        for t, n, p in zip(taper, n_values, P_n):
            p_rho = np.interp(rho, r, p.real) + 1j * np.interp(rho, r, p.imag)
            image += t * (p_rho * np.exp(1j * n * phi)).real * (1 if n == 0 else 2)
        return image, r_step

    # ------------------------------------------------------------------ model

    def _transform_model_power(self, H, r_model):
        """Band-limit cluster power H to the measured q grid and transform to self.r."""
        dr = r_model[1] - r_model[0]
        if self.model == "sphere":
            G = torch.zeros((len(self.l_values), self.r.size, self.r.size), dtype=torch.float64)
            for k, ell in enumerate(self.l_values):
                Kr = torch.from_numpy(
                    spherical_jn(int(ell), 2 * np.pi * np.outer(self.q, r_model))
                    * (r_model**2 * dr)[None, :]
                )
                B = 4 * np.pi * Kr @ H[k] @ Kr.T  # band-limited to the measured q
                if self.method == "martin":
                    K = self._kernel_martin(int(ell))
                    G[k] = 2 * np.pi * K @ B @ K.T
                else:
                    K = self._kernel_sphere(int(ell))
                    G[k] = 2 * np.pi * (4 * np.pi) ** 3 * K @ B @ K.T
            return G
        G = torch.zeros((len(self.n_values), self.r.size, self.r.size), dtype=torch.complex128)
        for k, n in enumerate(self.n_values):
            Kr = torch.from_numpy(
                jv(int(n), 2 * np.pi * np.outer(self.q_perp, r_model)) * (r_model * dr)[None, :]
            ).to(torch.complex128)
            S = (2 * np.pi) ** 2 * Kr @ H[k] @ Kr.T
            K = self._kernel_beam(int(n)).to(torch.complex128)
            G[k] = (2 * np.pi) ** 2 * K @ S @ K.T
        return G

    def model_correlation(self, clusters, return_self: bool = False):
        """
        PADF of atomic models, processed like the last correlation() call:
        same model, method, grid, q range, radial weight, order taper and
        self-term removal. The correlation of all interatomic vectors within each cluster is
        summed over clusters, so it holds two-, three- and four-body terms, as
        the diffraction correlation does. For the beam model the positions are
        projected along the beam (the last coordinate).

        clusters : iterable of (N, 3) arrays of positions (A), (row, col, beam).
        return_self : also return the self term of the model, like Theta_self.
        Returns Theta on the stored (r, theta_deg) grid.
        """
        r_model = np.arange(0, self.r[-1] + 2.0, self.r[1] - self.r[0])
        if self.model == "sphere":
            H = _cluster_power_sphere(clusters, r_model, self.l_values)  # sum_m conj(P_lm) P_lm
        else:
            H = _cluster_power_beam(clusters, r_model, self.n_values)
        G = self._transform_model_power(H, r_model)
        if not self.remove_self:
            if return_self:
                raise ValueError(
                    "return_self requires remove_self=True in the last correlation() call"
                )
            return self._angular_sum(G)[1]
        return self._model_output(G, return_self)

    def model_body_terms(self, clusters) -> "BodyTerms":
        """
        Exact decomposition of an atomic-model PADF into two-body (self),
        three-body (shared-atom), and four-body (disjoint-pair) terms,
        processed like the last correlation() call (same model, method, grid,
        q range, radial weight, and order taper):

            total = two_body + three_body + four_body.

        No fitted self term is subtracted and order 0 is not restored, so
        two_body is the exact self-correlation across the solved orders and
        three_body + four_body is the exact correlation of distinct pair vectors.

        clusters : iterable of (N, 3) arrays of positions (A), (row, col, beam).
        """
        r_model = np.arange(0, self.r[-1] + 2.0, self.r[1] - self.r[0])
        if self.model == "sphere":
            powers = _cluster_body_power_sphere(clusters, r_model, self.l_values)
        else:
            powers = _cluster_body_power_beam(clusters, r_model, self.n_values)
        return BodyTerms(
            *(self._angular_sum(self._transform_model_power(H, r_model))[1] for H in powers)
        )

    def _model_output(self, G, return_self):
        G_self, G0_self, _, _ = self._self_term(G)
        Theta = self._angular_sum(G - G_self)[1]
        if return_self:
            return Theta, self._angular_sum(G_self, G0_self.numpy())[1]
        return Theta

    def pair_distribution(self):
        """
        Pair distribution of the mean pattern (the first moment) on the r grid of
        the last correlation() call, with the same rotation model and radial
        weight: the density of pair vectors at each length relative to its
        mean, rho (g(r) - 1) up to a scale, in 3D (sphere) or projected (beam).
        This is the two-body information the self term would repeat in Theta.
        """
        return self._radial_transform(self.mean_harmonics[0].real - 1.0)

    def neighbor_shell(self, n: int = 1, g2=None, min_fraction: float = 0.3):
        """
        (r_lo, r_hi) of the n-th neighbor shell (A): around the n-th peak of the
        pair distribution weighted by r^2 (sphere) or r (beam), out to where it
        falls to the mean pair density or to a minimum, whichever comes first.
        Peaks count where the unweighted pair distribution is above
        min_fraction of its largest value beyond 1 A.

        g2 : pair distribution on the r grid; by default pair_distribution().
        """
        g2 = self.pair_distribution() if g2 is None else np.asarray(g2, dtype=np.float64)
        y = g2 * self.r ** (1.0 if self.model == "beam" else 2.0)
        floor = min_fraction * g2[self.r > 1.0].max()
        peaks = [
            k
            for k in range(1, y.size - 1)
            if self.r[k] > 1.0 and g2[k] > floor and y[k] > y[k - 1] and y[k] >= y[k + 1]
        ]
        if len(peaks) < n:
            raise ValueError(f"the pair distribution has {len(peaks)} shells, fewer than {n}")
        lo = hi = peaks[n - 1]
        while lo > 0 and y[lo] > 0 and y[lo - 1] < y[lo]:
            lo -= 1
        while hi < y.size - 1 and y[hi] > 0 and y[hi + 1] < y[hi]:
            hi += 1
        return float(self.r[lo]), float(self.r[hi])

    def model_pair_distribution(self, clusters):
        """
        pair_distribution of atomic models: the mean intensity of all their
        interatomic distances (Debye sum; projected along the beam for the
        beam model), band-limited like the data.

        clusters : iterable of (N, 3) arrays of positions (A), (row, col, beam).
        """
        bin_width = 0.01
        counts = torch.zeros(0, dtype=torch.float64)
        for pos in clusters:
            pos = torch.as_tensor(np.asarray(pos), dtype=torch.float64)
            pos = pos[:, :2] if self.model == "beam" else pos
            n = pos.shape[0]
            block = max(1, 2**22 // max(n, 1))  # rows of atoms per block of pairs
            for start in range(0, n - 1, block):
                rows = torch.arange(start, min(start + block, n))
                dist = torch.linalg.norm(pos[None, :, :] - pos[rows, None, :], dim=-1)
                dist = dist[torch.arange(n)[None, :] > rows[:, None]]  # each pair once
                index = torch.round(dist / bin_width).long()
                grow = int(index.max()) + 1 - counts.numel()
                if grow > 0:
                    counts = torch.cat([counts, torch.zeros(grow, dtype=torch.float64)])
                counts.index_add_(0, index, torch.ones_like(index, dtype=torch.float64))
        u = np.arange(counts.numel()) * bin_width
        if self.model == "sphere":
            pairs = np.sinc(2 * np.outer(self.q, u))  # j0(2 pi q u)
        else:
            pairs = jv(0, 2 * np.pi * np.outer(self.q_perp, u))
        return self._radial_transform(pairs @ counts.numpy())

    def _radial_transform(self, intensity):
        """Isotropic (order 0) transform of a radial intensity to the r grid."""
        if self.model == "sphere":
            return 4 * np.pi * self._kernel_sphere(0).numpy() @ intensity
        return 2 * np.pi * self._kernel_beam(0).numpy() @ intensity

    # ------------------------------------------------------------------ plotting

    def plot_correlation(
        self,
        Theta=None,
        r_fixed=None,
        r_shell=None,
        marks=None,
        title=None,
        r_display_power: float | None = None,
        r_max_display: float | None = None,
        subtract_median: bool | None = None,
        g2=None,
        self_term=None,
        mark_radius: float = 0.15,
        axsize: tuple[float, float] = (4.5, 3.5),
        returnfig: bool = False,
    ):
        """
        Maps of Theta against angle (y-axis) and r (x-axis), one panel per volume
        in a single row: the r = r' diagonal; Theta(r_fixed, r', theta) when
        r_fixed is given; or Theta integrated over r in a shell when r_shell is
        given, such as the first-neighbor shell from neighbor_shell(). The
        display is weighted by (r r')^p, or by r^(2p) dr over the shell and r'^p,
        with p = r_display_power (default 1 for the sphere model, 0.5 for beam).
        subtract_median (default on for beam) subtracts the median over the
        interior angles at each r. Color limits use 15-165 deg and
        r <= r_max_display.

        Theta : (Nr, Nr, Ntheta) array, a list of them, or None for self.Theta.
        r_fixed : r (A), shared or one per panel.
        r_shell : (r_lo, r_hi) (A), shared, or a list with one per panel.
        marks : (r', angle) points (A, deg) circled with dashed lines, such as
            the output of pair_vector_marks, shared or one list per panel.
        g2 : (Nr,) pair distribution drawn below each map on the same r axis,
            weighted by r^(2p) and scaled to 1, with the shell or r_fixed
            highlighted, such as pair_distribution() or
            model_pair_distribution(); shared or one per panel.
        self_term : self term added to the maps for display, each pair vector
            correlated with itself and its reverse: True for Theta_self when
            Theta is None, or Theta_self and the second output of
            model_correlation(..., return_self=True), one per panel.
        mark_radius : radius of the circles (inches).
        """
        vols = (
            [self.Theta]
            if Theta is None
            else (list(Theta) if isinstance(Theta, (list, tuple)) else [Theta])
        )
        n = len(vols)
        beam = self.model == "beam"
        power = (0.5 if beam else 1.0) if r_display_power is None else r_display_power
        subtract = beam if subtract_median is None else subtract_median
        titles = _per_panel(title, n)
        r_fixeds = list(r_fixed) if isinstance(r_fixed, (list, tuple)) else [r_fixed] * n
        shells = (
            list(r_shell)
            if isinstance(r_shell, list)
            else [None if r_shell is None else tuple(r_shell)] * n
        )
        markss = _per_panel(marks, n, nested=True, depth=2)
        g2s = _per_panel(g2, n, nested=True, depth=1)
        if self_term is True:
            self_term = self.Theta_self
        if self_term is not None and self_term is not False:
            selfs = list(self_term) if isinstance(self_term, (list, tuple)) else [self_term] * n
            vols = [np.asarray(v) + np.asarray(t) for v, t in zip(vols, selfs)]
        r, theta = self.r, self.theta_deg
        dr = r[1] - r[0]
        rs = r <= (r[-1] if r_max_display is None else r_max_display)
        interior = (theta % 180 > 15) & (theta % 180 < 165)
        rp = "r'" if power == 1 else rf"r'^{{{power:g}}}"  # radial display weight
        rrp = "r r'" if power == 1 else rf"(r r')^{{{power:g}}}"
        theta_max = theta[-1]

        fig, axs = plt.subplots(
            1 if g2 is None else 2,
            n,
            figsize=(axsize[0] * n, axsize[1] * (1 if g2 is None else 1.4)),
            squeeze=False,
            sharex="col",
            height_ratios=[1] if g2 is None else [2.5, 1],
            constrained_layout=True,
        )
        for k, (ax, vol, t, r0, shell, panel_marks) in enumerate(
            zip(axs[0], vols, titles, r_fixeds, shells, markss)
        ):
            vol = vol.numpy() if isinstance(vol, torch.Tensor) else np.asarray(vol)
            if shell is not None:
                inside = (r >= shell[0]) & (r <= shell[1])
                w = r[inside] ** (2 * power) * dr
                m = np.tensordot(w, vol[inside], axes=(0, 0))[rs] * (r[rs] ** power)[:, None]
                xlabel = f"r' (Å), r from {shell[0]:.2f} to {shell[1]:.2f} Å"
                label = rf"$\int \Theta \, r^{{{2 * power:g}}} dr \cdot {rp}$"
            elif r0 is not None:
                i0 = int(np.argmin(np.abs(r - r0)))
                m = vol[i0][rs] * ((r[i0] * r[rs]) ** power)[:, None]
                xlabel = f"r' (Å), r = {r[i0]:.2f} Å"
                label = rf"$\Theta \cdot {rrp}$"
            else:
                m = np.einsum("iik->ik", vol)[rs] * (r[rs] ** (2 * power))[:, None]
                xlabel = "r = r' (Å)"
                label = rf"$\Theta \cdot {rrp}$"
            if subtract:
                m = m - np.median(m[:, interior], axis=1, keepdims=True)
            vmax = np.abs(m[:, interior]).max()
            im = ax.pcolormesh(
                r[rs], theta, m.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto"
            )
            for rm, th in panel_marks if panel_marks is not None else []:
                ax.add_patch(  # fixed size on screen, centered on the data point
                    Circle(
                        (0, 0),
                        mark_radius,
                        transform=fig.dpi_scale_trans + ScaledTranslation(rm, th, ax.transData),
                        fill=False,
                        ec="k",
                        ls="--",
                        lw=1,
                    )
                )
            ax.set_xlim(r[rs][0], r[rs][-1])
            ax.set_ylabel(r"$\Delta\phi$ (deg)" if beam else r"angle $\phi$ (deg)")
            ax.set_ylim(0, theta_max)
            ax.set_yticks(np.arange(0, theta_max + 1, 30 if theta_max <= 180 else 60))
            fig.colorbar(im, ax=ax, label=label)
            if t is not None:
                ax.set_title(t)
            bottom = ax
            if g2 is not None:
                bottom = axs[1, k]
                y = np.asarray(g2s[k], dtype=np.float64)[rs] * r[rs] ** (2 * power)
                if shell is not None:
                    bottom.axvspan(*shell, color="tab:orange", alpha=0.3, lw=0)
                elif r0 is not None:
                    bottom.axvline(r[int(np.argmin(np.abs(r - r0)))], color="tab:orange", lw=2)
                bottom.plot(r[rs], y / np.abs(y).max(), color="k", lw=1.5)
                bottom.axhline(0, color="0.6", lw=0.8)
                bottom.set_ylabel(rf"$g_2 \cdot r^{{{2 * power:g}}}$")
                fig.colorbar(im, ax=bottom).ax.set_visible(False)  # keeps the r axes aligned
            bottom.set_xlabel(xlabel)
        if returnfig:
            return fig, axs[0]
        plt.show()


def pair_vector_marks(
    positions,
    r_fixed: float,
    r_max: float,
    model: str = "sphere",
    tol: float = 0.05,
    min_fraction: float = 0.45,
    n_shells: int | None = None,
    n_centers: int = 64,
):
    """
    Expected peaks (r', angle) of the PADF of an ordered
    structure with one vector of length r_fixed: the angles between its pair
    vectors of length r_fixed and its pair vectors of each length up to r_max,
    for the marks of plot_correlation.

    positions : (N, 2) or (N, 3) atom positions (A) of a patch that extends
        more than r_max beyond the atoms near its center.
    model : "sphere" (3D angles, 0 to 180 deg) or "beam" (positions projected
        along the last axis, angles from 0 to 360 deg).
    tol : distance tolerance (A) of a shell.
    min_fraction : shells and angles rarer than this fraction of the
        nearest-neighbor shell, or of the most frequent angle in their shell,
        are left out.
    n_shells : keep only this many shells, starting from the shortest.

    Angles within 5 deg of the axis limits, and the 180 deg between a vector and
    its reverse at r' = r_fixed, are left out. Returns a list of (r', angle).
    """
    pos = np.asarray(positions, dtype=np.float64)
    pos = pos[:, :2] if model == "beam" else pos
    theta_max = 360.0 if model == "beam" else 180.0
    d_center = np.linalg.norm(pos - pos.mean(0), axis=1)
    inner = np.flatnonzero(d_center < 0.5 * np.ptp(pos, axis=0).min() - r_max - tol)
    if inner.size == 0:
        raise ValueError("positions must extend more than r_max around their center")
    centers = inner[np.argsort(d_center[inner])[:n_centers]]
    vec = (pos[None, :, :] - pos[centers][:, None, :]).reshape(-1, pos.shape[1])
    length = np.linalg.norm(vec, axis=1)
    keep = (length > tol) & (length < r_max + tol)
    vec, length = vec[keep], length[keep]
    # distinct vectors (to 0.01 tol) and how often they occur
    _, first, count = np.unique(
        np.round(vec / (0.01 * tol)), axis=0, return_index=True, return_counts=True
    )
    vec, length = vec[first], length[first]
    order = np.argsort(length)
    vec, count, length = vec[order], count[order], length[order]
    shell_id = np.concatenate([[0], np.cumsum(np.diff(length) > tol)])
    shell_r = np.array([length[shell_id == s].mean() for s in range(shell_id[-1] + 1)])
    shell_n = np.array([count[shell_id == s].sum() for s in range(shell_id[-1] + 1)])
    fixed = int(np.argmin(np.abs(shell_r - r_fixed)))
    a, wa = vec[shell_id == fixed], count[shell_id == fixed]

    marks = []
    for s in np.flatnonzero(shell_n >= min_fraction * shell_n[fixed])[:n_shells]:
        b, wb = vec[shell_id == s], count[shell_id == s]
        if model == "beam":
            ang = (
                np.degrees(
                    np.arctan2(b[None, :, 1], b[None, :, 0])
                    - np.arctan2(a[:, None, 1], a[:, None, 0])
                )
                % 360
            )
        else:
            cos = (a @ b.T) / np.outer(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
            ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        ang, w = ang.ravel(), np.outer(wa, wb).ravel()
        bins = np.round(ang).astype(int)
        hist = np.bincount(bins, weights=w, minlength=int(theta_max) + 1)
        strong = np.flatnonzero(hist >= min_fraction * hist.max())
        for run in np.split(
            strong, np.flatnonzero(np.diff(strong) > 1) + 1
        ):  # merge adjacent degrees
            inside = np.isin(bins, run)
            deg = round(float(np.average(ang[inside], weights=w[inside])), 1)
            same_shell_reverse = s == fixed and abs(deg - 180) < 5
            if 5 <= deg <= theta_max - 5 and not same_shell_reverse:
                marks.append((round(float(shell_r[s]), 2), float(deg)))
    return marks


class BodyTerms(NamedTuple):
    """Exact two-, three-, and four-body decomposition of an atomic-model PADF:
    total = two_body + three_body + four_body."""

    two_body: np.ndarray
    three_body: np.ndarray
    four_body: np.ndarray
    total: np.ndarray


class OrderParameter(NamedTuple):
    """Result of order_parameter: the crystalline ordering Omega, its standard
    error and confidence interval (by default the 10th to 90th percentile), the
    ordering rho_b in each r_eff bin (nan where not measurable), the
    significance of the total angular variance D_b + S_b of each bin, and the
    significance of the distinct-pair variance D_b alone, in jackknife
    standard errors."""

    value: float
    standard_error: float
    interval: tuple[float, float]
    r_eff: np.ndarray
    profile: np.ndarray
    significance: np.ndarray
    distinct_significance: np.ndarray | None = None


def order_parameter(
    Theta_groups,
    Theta_self_groups,
    r,
    theta_deg,
    r_range: tuple[float, float] = (5.0, 10.0),
    r_min: float = 2.0,
    r_bin: float = 1.0,
    confidence: float = 0.8,
    z_min: float = 3.0,
) -> OrderParameter:
    """
    Crystalline ordering Omega from the data alone: the fraction of the angular
    variance of the PADF that comes from correlations between distinct pair
    vectors, rather than from each pair vector correlated with itself.

    Each point (r, r', theta) correlates two pair vectors, and r_eff =
    max(r, r') is the distance over which it tests the order. The points are
    sorted into bins of r_eff, and in each bin

        rho_b = D_b / (D_b + S_b),

    where D_b and S_b are the variances of Theta (distinct pair vectors) and of
    Theta_self over the bin, about their means, with each angle weighted by its
    solid angle, sin(theta) (beam maps, from 0 to 360 deg, are weighted
    uniformly). Omega is the mean of rho_b over the bins. It is near 1 when the
    sample keeps the orientation of its pair vectors over r_eff, as a crystal
    does, and near 0.2 for a liquid. The default r_range starts beyond the
    first few neighbor shells, at about twice the nearest-neighbor distance of
    Si: closer in, each pair vector has few distinct partners, and even a
    perfect crystal keeps much of its variance in the self term (rho_b of 0.3
    to 0.8 for Si from 2 to 5 A). Only points where both pair vectors are at
    least r_min long are used, since shorter than the nearest-neighbor distance
    the maps hold only noise. Bins narrower than the spacing of the neighbor
    shells alternate between bins that hold a shell and bins between shells;
    with 1 A bins every bin of Si holds a shell.

    Noise adds variance that looks like order. The patterns are therefore split
    into K independent groups (contiguous blocks of the scan larger than the
    grains), each solved by correlation() with the same settings, and D_b and
    S_b are averaged over the products of different groups, whose noise is
    independent. Negative values of D_b and S_b, from noise, are set to 0, so
    that rho_b stays between 0 and 1. Leaving out one group
    at a time (jackknife) gives the standard error, and the interval uses
    Student's t with K - 1 degrees of freedom, clipped to [0, 1]. A wide
    interval means the data cannot measure Omega at that dose and number of
    patterns.

    When the patterns hold no angular signal, D_b and S_b are both noise about
    0, and after clipping rho_b scatters about 0.5, which looks like a value. A
    bin is therefore measurable only when D_b + S_b is at least z_min jackknife
    standard errors above 0. Other bins have rho_b = nan, Omega is the mean over
    the measurable bins, and with none it is nan. Detector noise that is the
    same in every group, such as the correlated counts of one electron on a
    counting detector, passes this test; remove it first (detector_clusters).

    Theta_groups, Theta_self_groups : K >= 3 maps (Nr, Nr, Ntheta) each, the
        Theta and Theta_self of correlation() for each group.
    r, theta_deg : grids of the maps.
    r_range, r_bin : bins of r_eff (A); r_range[1] must fit inside the
        illuminated volume and the r grid of the maps.
    r_min : shortest pair vector used (A), about the nearest-neighbor distance.
    confidence : of the interval, 0.8 for the 10th to 90th percentile.
    z_min : significance of D_b + S_b (jackknife standard errors) below which a
        bin is not measurable.

    Example, with 16 blocks of a 256 x 256 scan ds:

        blocks = [ds[i : i + 64, j : j + 64] for i in range(0, 256, 64) for j in range(0, 256, 64)]
        groups = [PairAngleDistributionFunction(b, fq=f, k_min=0.1, split_counts=True) for b in blocks]
        maps = [g.correlation("sphere", r_max=10.0)[1] for g in groups]
        omega = order_parameter(maps, [g.Theta_self for g in groups], groups[0].r, groups[0].theta_deg)
    """
    T_list, S_list = list(Theta_groups), list(Theta_self_groups)
    if any(x is None for x in S_list):
        raise ValueError(
            "order_parameter requires Theta_self for every group; "
            "run correlation() with remove_self=True"
        )
    T, S = ([np.asarray(x) for x in maps] for maps in (T_list, S_list))
    K = len(T)
    if K < 3:
        raise ValueError(f"order_parameter needs at least 3 groups, got {K}")
    if len(S) != K or any(x.shape != T[0].shape for x in T + S):
        raise ValueError(
            f"Theta and Theta_self need {K} maps each of one shape, got "
            f"{[x.shape for x in T]} and {[x.shape for x in S]}"
        )
    theta = torch.as_tensor(np.asarray(theta_deg), dtype=torch.float64)
    if theta.max() <= 180:
        weight = torch.sin(torch.deg2rad(theta)).clamp(min=0)  # solid angle on the sphere
    else:
        weight = torch.ones_like(theta)  # angles around the beam
    root = torch.sqrt(weight / weight.mean())

    def centered(maps, inside):
        """Values of one bin (K, n, Ntheta) of the maps, taken one bin at a time,
        minus their weighted mean, times sqrt(weight)."""
        x = torch.as_tensor(np.stack([m[inside] for m in maps]), dtype=torch.float64)
        mean = (x * weight).sum((-2, -1), keepdim=True) / (weight.sum() * x.shape[-2])
        return ((x - mean) * root).reshape(K, -1)

    r = torch.as_tensor(np.asarray(r), dtype=torch.float64)
    if r_range[1] > float(r[-1]) + 1e-9:
        raise ValueError(
            f"r_range[1] ({r_range[1]:g} A) exceeds the map r_max ({float(r[-1]):g} A); "
            f"pass r_max >= {r_range[1]:g} to correlation() or adjust r_range"
        )
    r_eff = torch.maximum(r[:, None], r[None, :])
    r_short = torch.minimum(r[:, None], r[None, :])
    n_bins = int(round((r_range[1] - r_range[0]) / r_bin))
    edges = r_range[0] + r_bin * np.arange(n_bins + 1)
    grams = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (r_eff >= lo) & (r_eff < hi) & (r_short >= r_min)
        if not inside.any():
            raise ValueError(f"the r_eff bin from {lo:g} to {hi:g} A holds no points of the maps")
        g, s = centered(T, inside.numpy()), centered(S, inside.numpy())
        grams.append((g @ g.T, s @ s.T))

    def cross(w):
        """D_b and S_b (n_bins, 2) from the groups with weights w (0 leaves a
        group out)."""
        W = torch.outer(w, w)
        W.fill_diagonal_(0.0)  # products of different groups only
        return (
            torch.stack([torch.stack([(W * G).sum(), (W * Sg).sum()]) for G, Sg in grams])
            / W.sum()
        )

    def rho(ds):
        """rho_b of D_b and S_b, each clipped at 0."""
        d, s = ds.clamp(min=0.0).unbind(-1)
        return torch.where(d + s > 0, d / torch.where(d + s > 0, d + s, 1.0), 0.0)

    def jackknife_se(x):
        return torch.sqrt((K - 1) / K * ((x - x.mean(0)) ** 2).sum(0))

    full = cross(torch.ones(K, dtype=torch.float64))
    jack = torch.stack([cross((torch.arange(K) != i).to(torch.float64)) for i in range(K)])
    total, se_total = full.sum(-1), jackknife_se(jack.sum(-1))
    significance = torch.where(
        se_total > 0, total / torch.where(se_total > 0, se_total, 1.0), torch.inf * total.sign()
    )
    distinct, se_distinct = full[:, 0], jackknife_se(jack[:, :, 0])
    distinct_sig = torch.where(
        se_distinct > 0,
        distinct / torch.where(se_distinct > 0, se_distinct, 1.0),
        torch.inf * distinct.sign(),
    )
    measurable = significance >= z_min
    r_eff = 0.5 * (edges[:-1] + edges[1:])
    profile = torch.where(measurable, rho(full), torch.nan).numpy()
    if not measurable.any():
        nan = float("nan")
        return OrderParameter(
            nan, nan, (nan, nan), r_eff, profile, significance.numpy(), distinct_sig.numpy()
        )
    value = float(rho(full)[measurable].mean())
    se = float(jackknife_se(torch.stack([rho(j)[measurable].mean() for j in jack])))
    t = float(stdtrit(K - 1, 0.5 + 0.5 * confidence))
    interval = (max(value - t * se, 0.0), min(value + t * se, 1.0))
    return OrderParameter(
        value, se, interval, r_eff, profile, significance.numpy(), distinct_sig.numpy()
    )


class _PolarPatterns:
    """
    Polar patterns of one dataset, made a chunk of scan positions at a time, so
    that only one chunk is ever copied. The origins and the radial axis are set
    from the whole dataset, so every chunk shares one q axis. With split_counts,
    the electrons of each pattern are split at random into two halves (binomial
    thinning), both transformed about the origins of the full counts. With
    detector clusters, each chunk also gives noise-only patterns redrawn from its
    counts (_ElectronRedraw) and their expected counts.
    """

    def __init__(
        self,
        item,
        origin,
        ellipse_params,
        n_phi,
        split_counts,
        clusters=None,
        track_mean: bool = False,
    ):
        self.split_counts = split_counts
        self.redraw = None if clusters is None else _ElectronRedraw(clusters)
        self.track_mean = bool(track_mean)
        self.sum_raw = None
        if isinstance(item, Polar4dstem):
            if split_counts or clusters is not None or track_mean:
                raise ValueError(
                    "split_counts and detector_clusters need the detector counts, not polar data"
                )
            self.offsets = None
            self.n_phi, n_q = item.shape[-2:]
            q0, dq = float(np.asarray(item.origin)[3]), float(np.asarray(item.sampling)[3])
        else:
            item = as_dataset4dstem(item)
            scan_row, scan_col, n_row, n_col = item.shape
            origins = np.broadcast_to(
                np.asarray(_pattern_origin(item, origin), dtype=float), (scan_row, scan_col, 2)
            )
            radial_max = _shared_radial_max(origins, n_row, n_col, ellipse_params, 0.0, 1.0)
            offset_row, offset_col, _, radial_bins = _build_polar_sampling_offsets(
                ellipse_params, n_phi, 0.0, radial_max, 1.0, False
            )
            self.offsets = (offset_row, offset_col)
            self.origins = torch.from_numpy(
                np.ascontiguousarray(origins.reshape(-1, 2), dtype=np.float32)
            )
            self.n_phi, n_q = n_phi, radial_bins.numel()
            q0, dq = 0.0, float(np.asarray(item.sampling)[-1])
        self.q = q0 + np.arange(n_q) * dq
        self.data = item.array if item.array is not None else item.tensor
        self.n_patterns = int(np.prod(self.data.shape[:-2]))
        # working bytes per pattern: the copied counts, their halves and float32
        # copies, and per half the polar pattern, its float64 harmonics and the
        # copies of the moment products
        n_pixels, n_polar = int(np.prod(self.data.shape[-2:])), self.n_phi * n_q
        raw = self.data.itemsize + (0 if self.offsets is None else 24 if split_counts else 4)
        polar = 40 + 16 * (1 + split_counts)
        if self.redraw is not None:  # rates, electrons, noise and its halves, expected counts
            raw, polar = raw + 48, 2 * polar + 40
        self.bytes_per_pattern = n_pixels * raw + n_polar * polar

    def chunk(self, start, end, gen):
        """Polar patterns (B, n_phi, Nk) of the patterns start to end in scan
        order: a list of one stack, or of one per half of the counts with
        split_counts. With detector clusters also the same list for noise-only
        patterns and the polar patterns of their expected counts, else None."""
        flat = np.arange(start, min(end, self.n_patterns))
        index = np.unravel_index(flat, self.data.shape[:-2])
        if isinstance(self.data, torch.Tensor):
            index = tuple(torch.from_numpy(i) for i in index)
        raw = torch.as_tensor(self.data[index]).cpu()  # a copy of this chunk only
        if self.offsets is None:
            return [raw], None, None
        origins = self.origins[start : start + flat.size]

        def polar(x):
            return _sample_polar(x, origins, *self.offsets)

        if not (self.split_counts or self.redraw is not None or self.track_mean):
            return [polar(raw)], None, None
        counts = raw.to(torch.float64)
        del raw
        if counts.min() < 0 or not torch.equal(counts, torch.round(counts)):
            raise ValueError("split_counts and detector_clusters need non-negative integer counts")
        if self.track_mean:
            s = counts.sum(dim=0)
            self.sum_raw = s if self.sum_raw is None else self.sum_raw + s
        halves = self._halves(counts, gen, inplace=self.redraw is None)
        out = [polar(h) for h in halves]
        del halves
        if self.redraw is None:
            return out, None, None
        noise, expected = self.redraw(counts, gen)
        del counts
        expected = polar(expected)
        return out, [polar(h) for h in self._halves(noise, gen, inplace=True)], expected

    def _halves(self, counts, gen, inplace):
        """The counts, or with split_counts two binomial halves of them."""
        if not self.split_counts:
            return [counts]
        p = torch.tensor(0.5, dtype=torch.float64).expand_as(counts)
        half = torch.binomial(counts, p, generator=gen)
        return [half, counts.sub_(half) if inplace else counts - half]


def _nnls_solve(Q: np.ndarray, c: np.ndarray, n_iter: int = 500) -> np.ndarray:
    """Active-set non-negative least squares minimizing 0.5 a^T Q a - c^T a, a >= 0."""
    n = c.size
    a, P = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=bool)
    tol = 1e-12 * max(float(np.abs(c).max()), 1e-300)
    for _ in range(n_iter):
        w = c - Q @ a
        if P.all() or float(np.where(P, -np.inf, w).max()) <= tol:
            break
        P[int(np.argmax(np.where(P, -np.inf, w)))] = True
        while True:
            z = np.zeros(n, dtype=np.float64)
            z[P] = np.linalg.solve(Q[np.ix_(P, P)], c[P])
            if np.all(z[P] > 0):
                a = z
                break
            neg = P & (z <= 0)
            a = a + float(np.min(a[neg] / (a[neg] - z[neg]))) * (z - a)
            P &= a > 1e-15
            a[~P] = 0.0
    return a


def _analytic_cluster_bias(
    mean_counts,
    origin,
    offsets_polar,
    f2: torch.Tensor,
    n_phi: int,
    n_max: int,
    clusters: "DetectorClusters",
    split_counts: bool = True,
    k_active=None,
    max_shift: int = 6,
) -> torch.Tensor:
    """
    Exact analytic second-moment bias B_n(k, k') of a compound Poisson counting
    detector with mean pattern `mean_counts` (H, W) and isolated events
    `clusters`, under the exact bilinear polar transform at `origin` = (r0, c0).

    For each electron arriving with rate lambda(u) = mean_counts(u) / gain and
    stamping an event E(p), the exact cross-covariance between detector pixels
    x and x + s (times 4 for 50/50 split counts, matching _moment_sums) is
    W_s(x) = sum_u lambda(u) (E[E(x-u) E(x+s-u)] - split * delta_{s,0} E[E(x-u)]).
    """
    rate = torch.as_tensor(mean_counts, dtype=torch.float64) / clusters.counts_per_electron
    H, W = rate.shape
    off_np = np.asarray(clusters.offsets, dtype=np.int64)
    cnt_np = np.asarray(clusters.counts, dtype=np.float64)
    sizes_np = np.asarray(clusters.sizes, dtype=np.int64)
    n_ev = sizes_np.size
    rad = min(int(np.abs(off_np).max()) if off_np.size else 0, max_shift)
    w = 2 * rad + 1
    s_max = min(2 * rad, max_shift)
    sw = 2 * s_max + 1

    # Vectorized accumulation of event-pair second-moment kernels h[sr, sc, r1, c1]
    h_np = np.zeros((sw, sw, w, w), dtype=np.float64)
    starts = np.cumsum(sizes_np) - sizes_np
    for sz in np.unique(sizes_np):
        sel_ev = np.flatnonzero(sizes_np == sz)
        idx = starts[sel_ev, None] + np.arange(sz)[None, :]  # (Nev_s, sz)
        o = off_np[idx]  # (Nev_s, sz, 2)
        c = cnt_np[idx]  # (Nev_s, sz)
        r1 = o[:, :, 0]
        c1 = o[:, :, 1]
        sr = o[:, None, :, 0] - r1[:, :, None]
        sc = o[:, None, :, 1] - c1[:, :, None]
        val = c[:, :, None] * c[:, None, :]
        if split_counts:
            diag = np.eye(sz, dtype=bool)[None]
            val = val - np.where(diag, c[:, :, None], 0.0)
        ok = (
            (np.abs(r1[:, :, None]) <= rad)
            & (np.abs(c1[:, :, None]) <= rad)
            & (np.abs(sr) <= s_max)
            & (np.abs(sc) <= s_max)
        )
        r1_b = np.broadcast_to(r1[:, :, None], ok.shape)[ok] + rad
        c1_b = np.broadcast_to(c1[:, :, None], ok.shape)[ok] + rad
        np.add.at(h_np, (sr[ok] + s_max, sc[ok] + s_max, r1_b, c1_b), val[ok])
    h_np /= n_ev

    # Prune negligible shift offsets to bound memory and runtime
    shift_strength = np.abs(h_np).sum(axis=(2, 3))
    thresh = 1e-4 * float(shift_strength.max()) if shift_strength.size else 0.0
    nz_s = np.argwhere(shift_strength > max(thresh, 0.0))
    if nz_s.size > 0:
        eff_s_max = int(np.max(np.abs(nz_s - s_max)))
    else:
        eff_s_max = 0
    eff_sw = 2 * eff_s_max + 1
    W_lut = torch.zeros((eff_sw, eff_sw, H, W), dtype=torch.float64)
    if nz_s.size > 0:
        kernels = torch.stack(
            [torch.from_numpy(h_np[sr_i, sc_i]).flip(0, 1) for sr_i, sc_i in nz_s], dim=0
        )[:, None]
        W_all = torch.nn.functional.conv2d(rate[None, None], kernels, padding=rad)[0]
        for idx, (sr_i, sc_i) in enumerate(nz_s):
            W_lut[sr_i - s_max + eff_s_max, sc_i - s_max + eff_s_max] = W_all[idx]

    offset_row, offset_col = offsets_polar
    r_pos = float(origin[0]) + offset_row.double()
    c_pos = float(origin[1]) + offset_col.double()
    r0 = torch.floor(r_pos).long()
    c0 = torch.floor(c_pos).long()
    fr, fc = r_pos - r0, c_pos - c0
    cr = torch.stack([r0, r0, r0 + 1, r0 + 1], dim=0)
    cc = torch.stack([c0, c0 + 1, c0, c0 + 1], dim=0)
    cw = torch.stack([(1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc], dim=0)
    in_b = (cr >= 0) & (cr < H) & (cc >= 0) & (cc < W)
    cw = torch.where(in_b, cw, torch.zeros_like(cw))
    cr = cr.clamp(0, H - 1)
    cc = cc.clamp(0, W - 1)

    n_k = offset_row.shape[1]
    k_lo_act = 0 if k_active is None or len(k_active) == 0 else int(np.min(k_active))
    k_hi_act = n_k - 1 if k_active is None or len(k_active) == 0 else int(np.max(k_active))
    max_dk = eff_s_max + 2
    C_pol = torch.zeros((n_phi, n_k, n_k), dtype=torch.float64)

    # Exploit C_pol[dphi, k, k'] = C_pol[-dphi, k', k] so only dk >= 0 is computed
    # And skip k outside [k_lo_act, k_hi_act] (cuts inner-ring dphi wrap-around!)
    dphi_max_global = (
        n_phi // 2
        if k_lo_act <= eff_s_max + 2
        else min(n_phi // 2, int(np.ceil((eff_s_max + 3.0) / (k_lo_act * 2.0 * np.pi / n_phi))) + 1)
    )
    for dk in range(0, min(max_dk + 1, n_k)):
        ks = torch.arange(k_lo_act, min(k_hi_act + 1, n_k - dk))
        if ks.numel() == 0:
            continue
        kp = ks + dk
        r1_k, c1_k = r_pos[:, ks], c_pos[:, ks]
        r2_k, c2_k = r_pos[:, kp], c_pos[:, kp]
        cr1, cc1, cw1 = cr[:, :, ks], cc[:, :, ks], cw[:, :, ks]
        cr2, cc2, cw2 = cr[:, :, kp], cc[:, :, kp], cw[:, :, kp]
        if dk == 0:
            dphi_list = list(range(0, dphi_max_global + 1))
        else:
            dphi_list = sorted(
                set(range(0, dphi_max_global + 1)) | set(range(max(0, n_phi - dphi_max_global), n_phi))
            )
        for dphi in dphi_list:
            dr_approx = (torch.roll(r2_k, -dphi, dims=0) - r1_k).abs()
            dc_approx = (torch.roll(c2_k, -dphi, dims=0) - c1_k).abs()
            active_k = ((dr_approx <= eff_s_max + 2) & (dc_approx <= eff_s_max + 2)).any(dim=0)
            if not active_k.any():
                continue
            ak = torch.nonzero(active_k, as_tuple=True)[0]
            r1a, c1a, w1a = cr1[:, :, ak], cc1[:, :, ak], cw1[:, :, ak]
            r2a = torch.roll(cr2[:, :, ak], -dphi, dims=1)
            c2a = torch.roll(cc2[:, :, ak], -dphi, dims=1)
            w2a = torch.roll(cw2[:, :, ak], -dphi, dims=1)
            sr = r2a[None] - r1a[:, None]
            sc = c2a[None] - c1a[:, None]
            ok = (sr.abs() <= eff_s_max) & (sc.abs() <= eff_s_max)
            sr_c = (sr + eff_s_max).clamp(0, eff_sw - 1)
            sc_c = (sc + eff_s_max).clamp(0, eff_sw - 1)
            vals = torch.where(
                ok,
                W_lut[sr_c, sc_c, r1a[:, None].expand_as(sr), c1a[:, None].expand_as(sc)],
                torch.zeros(1, dtype=torch.float64),
            )
            contrib = (w1a[:, None] * w2a[None] * vals).sum(dim=(0, 1, 2))
            C_pol[dphi, ks[ak], kp[ak]] = contrib
            rev = (-dphi) % n_phi
            C_pol[rev, kp[ak], ks[ak]] = contrib

    B = torch.fft.rfft(C_pol, dim=0)[: n_max + 1] / (n_phi**2)
    return B / (f2[None, :, None] * f2[None, None, :])


def speckle_coherence(
    data,
    origin=None,
    ellipse_params=None,
    n_phi: int = 180,
    k_min: float | None = None,
    k_max: float | None = None,
    max_pairs: int = 2048,
    seed: int = 0,
) -> dict[str, float]:
    """
    Adjacent-scan-position correlation of angular-only fluctuations (n >= 1,
    after subtracting the scan mean pattern).

    When the scan step is smaller than the probe FWHM, coherent speckle produces
    a positive correlation between neighboring scan positions, whereas
    incoherent illumination (or pure shot/detector noise) gives ~0.
    Returns dict(row, col, mean, n_pairs).
    """
    ds = as_dataset4dstem(data)
    scan_row, scan_col, n_row, n_col = ds.shape
    if scan_row < 2 and scan_col < 2:
        raise ValueError("speckle_coherence needs a scan with at least 2 adjacent positions")
    origins = np.broadcast_to(
        np.asarray(_pattern_origin(ds, origin), dtype=float), (scan_row, scan_col, 2)
    )
    radial_max = _shared_radial_max(origins, n_row, n_col, ellipse_params, 0.0, 1.0)
    offset_row, offset_col, _, radial_bins = _build_polar_sampling_offsets(
        ellipse_params, n_phi, 0.0, radial_max, 1.0, False
    )
    dq = float(np.asarray(ds.sampling)[-1])
    q = np.arange(radial_bins.numel(), dtype=np.float64) * dq
    arr = _pattern_array(ds)
    rng = np.random.default_rng(seed)

    def sample_polar_at(coords):
        raw = torch.stack(
            [torch.as_tensor(arr[int(r), int(c)], dtype=torch.float64) for r, c in coords], dim=0
        )
        ori = torch.as_tensor(
            np.array([origins[int(r), int(c)] for r, c in coords], dtype=np.float32)
        )
        return _sample_polar(raw, ori, offset_row, offset_col)

    # Estimate mean pattern from a random subset to center fluctuations
    n_tot = scan_row * scan_col
    pick = rng.choice(n_tot, size=min(256, n_tot), replace=False)
    mean_pol = sample_polar_at([(p // scan_col, p % scan_col) for p in pick]).mean(dim=0)
    m0 = mean_pol.mean(dim=0).numpy()
    bf = _bright_field_radius(q, m0)
    k0 = (bf + 2 * dq) if k_min is None else float(k_min)
    k1 = float(q[-1]) if k_max is None else float(k_max)
    sel = torch.from_numpy((q >= k0) & (q <= k1))
    if not sel.any():
        raise ValueError(f"no q bins in [{k0}, {k1}]")

    def axis_corr(pairs):
        if not pairs:
            return float("nan"), 0
        if len(pairs) > max_pairs:
            idx = rng.choice(len(pairs), size=max_pairs, replace=False)
            pairs = [pairs[i] for i in idx]
        pa = sample_polar_at([a for a, _ in pairs]) - mean_pol[None]
        pb = sample_polar_at([b for _, b in pairs]) - mean_pol[None]
        # Remove n = 0 (azimuthal mean per ring) so only angular fluctuations remain
        pa = (pa - pa.mean(dim=1, keepdim=True))[:, :, sel]
        pb = (pb - pb.mean(dim=1, keepdim=True))[:, :, sel]
        num = float((pa * pb).sum())
        den = float(torch.sqrt((pa * pa).sum() * (pb * pb).sum()).clamp(min=1e-30))
        return num / den, len(pairs)

    row_pairs = [((r, c), (r + 1, c)) for r in range(scan_row - 1) for c in range(scan_col)]
    col_pairs = [((r, c), (r, c + 1)) for r in range(scan_row) for c in range(scan_col - 1)]
    c_row, n_row_p = axis_corr(row_pairs)
    c_col, n_col_p = axis_corr(col_pairs)
    vals = [v for v in (c_row, c_col) if np.isfinite(v)]
    return dict(
        row=c_row,
        col=c_col,
        mean=float(np.mean(vals)) if vals else float("nan"),
        n_pairs=n_row_p + n_col_p,
    )


def _pattern_array(data):
    """The (scan_row, scan_col, n_row, n_col) array or tensor of a dataset or array
    of patterns, without a copy."""
    if isinstance(data, (np.ndarray, torch.Tensor)):
        return data.reshape((1,) * (4 - data.ndim) + tuple(data.shape)) if data.ndim < 4 else data
    ds = as_dataset4dstem(data)
    return ds.array if ds.array is not None else ds.tensor


def _moment_sums(F):
    """Sums over a chunk of the first and second moments of the harmonics F: one
    stack, or two halves of the counts, which carry half the intensity each and
    independent shot noise, so that their cross products have no shot-noise bias."""
    if len(F) == 2:
        M = (F[0] + F[1]).sum(dim=0)
        S = 2 * torch.einsum("bnk,bnj->nkj", F[0].conj(), F[1])
        return M, S + S.conj().transpose(1, 2)
    return F[0].sum(dim=0), torch.einsum("bnk,bnj->nkj", F[0].conj(), F[0])


class DetectorClusters(NamedTuple):
    """Isolated electron events of a counting detector, from detector_clusters:
    the offsets (row, col) of the pixels of each event from its brightest pixel
    and their counts, one event after another, and the number of pixels of each
    event."""

    offsets: np.ndarray
    counts: np.ndarray
    sizes: np.ndarray

    @property
    def counts_per_electron(self) -> float:
        return float(self.counts.sum() / self.sizes.size)


def detector_clusters(
    data,
    occupancy_max: float = 0.02,
    n_patterns: int = 128,
    max_size: int = 12,
    seed: int = 0,
) -> DetectorClusters:
    """
    Electron events of a counting detector, measured in the data. On a
    hybrid-pixel detector one electron gives counts on a few neighboring pixels
    (charge sharing), and often more than one count. Where counts are sparse,
    each connected group of counted pixels (8 neighbors) is one electron. The
    groups are taken from n_patterns random patterns, only from pixels where
    fewer than occupancy_max of these patterns have counts (averaged over 15 x 15
    pixels), and only if they do
    not touch a counted pixel outside them or the detector edge. Groups of more
    than max_size pixels are left out. Two electrons that land next to each
    other count as one event (about 10 times the occupancy of the events), which
    overestimates the bias of the detector by a few percent, and events far from
    the beam, where background hits on single pixels are more common, can be
    smaller than those near it.

    data : Dataset4dstem or array of patterns of integer counts, hot and masked
        pixels removed.
    """
    arr = _pattern_array(data)
    n_total = int(np.prod(arr.shape[:-2]))
    pick = np.sort(
        np.random.default_rng(seed).choice(n_total, size=min(n_patterns, n_total), replace=False)
    )
    index = np.unravel_index(pick, arr.shape[:-2])
    if isinstance(arr, torch.Tensor):
        index = tuple(torch.from_numpy(i) for i in index)
    counts = torch.as_tensor(arr[index]).cpu().to(torch.float64)
    if counts.min() < 0 or not torch.equal(counts, torch.round(counts)):
        raise ValueError("detector_clusters needs non-negative integer counts")
    n_row, n_col = counts.shape[-2:]
    hit = counts > 0
    occupancy = torch.nn.functional.avg_pool2d(
        hit.to(torch.float64).mean(0)[None, None], 15, stride=1, padding=7, count_include_pad=False
    )[0, 0]  # averaged over 15 x 15 pixels, so that noise leaves no holes in the region
    region = occupancy < occupancy_max
    region[0], region[-1], region[:, 0], region[:, -1] = False, False, False, False
    inside = hit & region

    def grow(x):
        return torch.nn.functional.max_pool2d(x[:, None], 3, stride=1, padding=1)[:, 0]

    touches = grow((hit & ~region).to(torch.float64)) > 0
    # connected groups: every pixel takes the largest label of its group
    label = torch.where(inside, torch.arange(1.0, inside.numel() + 1).reshape(inside.shape), 0.0)
    for _ in range(n_row + n_col):
        grown = grow(label) * inside
        if torch.equal(grown, label):
            break
        label = grown
    pix = torch.nonzero(label.reshape(-1)).squeeze(1)
    if pix.numel() == 0:
        raise ValueError("no counts where the occupancy is below occupancy_max")
    _, event = torch.unique(label.reshape(-1)[pix], return_inverse=True)
    sizes = torch.bincount(event)
    bad = torch.zeros(sizes.numel(), dtype=torch.bool)
    bad[event[touches.reshape(-1)[pix]]] = True
    keep = ~bad & (sizes <= max_size)
    if not keep.any():
        raise ValueError("no isolated electron events; raise occupancy_max or n_patterns")
    c = counts.reshape(-1)[pix]
    order = torch.argsort(c, descending=True, stable=True)
    order = order[torch.argsort(event[order], stable=True)]  # by event, brightest first
    pix, event, c = pix[order], event[order], c[order]
    rows, cols = (pix % (n_row * n_col)) // n_col, pix % n_col
    first = torch.cumsum(sizes, 0) - sizes
    offsets = torch.stack([rows - rows[first][event], cols - cols[first][event]], 1)
    kept = keep[event]
    return DetectorClusters(
        offsets[kept].numpy(), c[kept].to(torch.int64).numpy(), sizes[keep].numpy()
    )


class _ElectronRedraw:
    """
    Noise-only copies of counted patterns. Electrons are drawn (Poisson) from the
    counts divided by the mean counts per electron, and each gets the pixels and
    counts of a random measured event. Counts that fall off the detector are
    lost. The expected counts of a copy are the rates convolved with the mean
    event, so the noise of the copies is known exactly about their mean; the
    rates carry the speckle of the data, but the bias of the noise is linear in
    the rates, so its average over patterns is that of the data.
    """

    def __init__(self, clusters, max_electrons: int = 2**22):
        self.offsets = torch.as_tensor(np.asarray(clusters.offsets), dtype=torch.long)
        self.counts = torch.as_tensor(np.asarray(clusters.counts), dtype=torch.float64)
        self.sizes = torch.as_tensor(np.asarray(clusters.sizes), dtype=torch.long)
        self.starts = torch.cumsum(self.sizes, 0) - self.sizes
        self.per_electron = clusters.counts_per_electron
        self.radius = int(self.offsets.abs().max())
        width = 2 * self.radius + 1
        mean_event = torch.zeros((width, width), dtype=torch.float64)
        mean_event.index_put_(tuple((self.offsets + self.radius).T), self.counts, accumulate=True)
        self.kernel = (mean_event / self.sizes.numel()).flip(0, 1)[None, None]
        self.max_electrons = max_electrons

    def __call__(self, counts, gen):
        """Noise-only counts (B, H, W) and their expected value, for counts (B, H, W)."""
        rate = counts / self.per_electron
        expected = torch.nn.functional.conv2d(rate[:, None], self.kernel, padding=self.radius)
        electrons = torch.poisson(rate, generator=gen)
        del rate
        noise = torch.zeros_like(counts)
        at = torch.nonzero(electrons)
        number = electrons[tuple(at.T)].long()
        del electrons
        n_row, n_col = counts.shape[-2:]
        last = torch.cumsum(number, 0)
        start = 0
        while start < at.shape[0]:  # blocks of at most max_electrons electrons
            stop = int(torch.searchsorted(last, last[start] - number[start] + self.max_electrons))
            stop = min(at.shape[0], max(stop, start + 1))
            e = torch.repeat_interleave(at[start:stop], number[start:stop], dim=0)
            pick = torch.randint(self.sizes.numel(), (e.shape[0],), generator=gen)
            size = self.sizes[pick]
            owner = torch.repeat_interleave(torch.arange(e.shape[0]), size)
            first = torch.repeat_interleave(torch.cumsum(size, 0) - size, size)
            p = self.starts[pick][owner] + torch.arange(owner.numel()) - first
            row, col = e[owner, 1] + self.offsets[p, 0], e[owner, 2] + self.offsets[p, 1]
            ok = (row >= 0) & (row < n_row) & (col >= 0) & (col < n_col)
            noise.index_put_(
                (e[owner, 0][ok], row[ok], col[ok]), self.counts[p][ok], accumulate=True
            )
            start = stop
        return noise, expected[:, 0]


def descan_origins(data, half_width: int = 4, tolerance: float = 1.5, max_memory_gb: float = 2.0):
    """
    Origins (scan_row, scan_col, 2) of the patterns, in pixels (row, col), with
    the descan fitted by a plane over the scan. The direct beam of each pattern
    is its brightest pixel, refined by the center of mass of the
    (2 half_width + 1)^2 pixels around it. Descan moves the beam linearly with
    the scan position, so a plane fit holds it and averages out the error of
    each pattern. Patterns farther from the plane than tolerance pixels, or 3
    times the median distance if larger, are left out of the fit, twice.

    data : Dataset4dstem or array of patterns with the direct beam, hot and
        masked pixels removed.
    """
    arr = _pattern_array(data)
    scan_row, scan_col, n_row, n_col = arr.shape
    n = scan_row * scan_col
    per = max(1, int(max_memory_gb * 1e9 / (16 * n_row * n_col)))
    h = half_width
    off = torch.arange(-h, h + 1, dtype=torch.float64)
    measured = np.zeros((n, 2))
    for start in range(0, n, per):
        index = np.unravel_index(np.arange(start, min(start + per, n)), (scan_row, scan_col))
        if isinstance(arr, torch.Tensor):
            index = tuple(torch.from_numpy(i) for i in index)
        x = torch.as_tensor(arr[index]).cpu().to(torch.float64)
        peak = x.reshape(x.shape[0], -1).argmax(1)
        r0 = (peak // n_col).clamp(h, n_row - 1 - h)
        c0 = (peak % n_col).clamp(h, n_col - 1 - h)
        rows = (r0[:, None] + off.long())[:, :, None]
        cols = (c0[:, None] + off.long())[:, None, :]
        w = x[torch.arange(x.shape[0])[:, None, None], rows, cols]
        total = w.sum((1, 2)).clamp(min=1e-30)
        measured[start : start + x.shape[0], 0] = (
            r0 + (w * off[:, None]).sum((1, 2)) / total
        ).numpy()
        measured[start : start + x.shape[0], 1] = (
            c0 + (w * off[None, :]).sum((1, 2)) / total
        ).numpy()
    yy, xx = np.mgrid[:scan_row, :scan_col]
    A = np.stack([np.ones(n), yy.ravel(), xx.ravel()], 1)
    keep = np.ones(n, dtype=bool)
    for _ in range(3):
        coef = np.linalg.lstsq(A[keep], measured[keep], rcond=None)[0]
        distance = np.hypot(*(measured - A @ coef).T)
        keep = distance < max(tolerance, 3 * float(np.median(distance)))
    if keep.mean() < 0.5:
        warnings.warn(
            f"only {keep.mean():.0%} of the patterns have their brightest pixel within "
            f"{max(tolerance, 3 * float(np.median(distance))):.2g} px of the descan plane; "
            "check for hot pixels or a missing direct beam."
        )
    return (A @ coef).reshape(scan_row, scan_col, 2)


def _pattern_origin(ds, origin):
    """Pixel of q = 0: origin if given, else from the calibration, else measured
    from the direct beam with a plane fit for the descan when the calibration
    has no offset."""
    if origin is not None:
        return origin
    offset = np.asarray(ds.origin, dtype=float)[-2:]
    sampling = np.asarray(ds.sampling, dtype=float)[-2:]
    return -offset / sampling if np.any(offset != 0) else descan_origins(ds)


def _bright_field_radius(q, intensity):
    """
    Radius of the bright-field disk: where the azimuthal mean intensity first
    falls halfway from its level inside the disk to the level just outside.
    With no disk, only the central beam, it is within a bin of q = 0.
    """
    below = np.flatnonzero(intensity < 0.5 * intensity[0])
    if below.size == 0:
        return 0.0
    j = int(below[0])
    level_in = np.median(intensity[: max(1, int(0.7 * j))])
    outside = intensity[j + 1 : j + 2 + max(1, j // 3)]
    level_out = np.median(outside) if outside.size else intensity[j]  # edge at the last bin
    half = 0.5 * (level_in + level_out)
    k = int(np.flatnonzero(intensity < half)[0])
    if k == 0:
        return 0.0
    frac = (intensity[k - 1] - half) / (intensity[k - 1] - intensity[k])
    return float(q[k - 1] + frac * (q[k] - q[k - 1]))


def _radial_window(q, k_min, k_max, taper):
    """1 inside [k_min + taper[0], k_max - taper[1]], cosine ramps to 0 at k_min and k_max."""
    lo, hi = taper
    w = np.ones_like(q, dtype=np.float64)
    w[(q < k_min) | (q > k_max)] = 0.0
    if lo > 0:
        ramp = (q >= k_min) & (q < k_min + lo)
        w[ramp] *= np.sin(0.5 * np.pi * (q[ramp] - k_min) / lo) ** 2
    if hi > 0:
        ramp = (q > k_max - hi) & (q <= k_max)
        w[ramp] *= np.cos(0.5 * np.pi * (q[ramp] - (k_max - hi)) / hi) ** 2
    return w


def _order_taper(orders, order_max):
    """cos^2 taper of harmonic orders, 1 at order 0 and 0 at order_max."""
    return np.cos(0.5 * np.pi * np.asarray(orders, dtype=np.float64) / order_max) ** 2


def _solve_sphere(S, beta, l_values):
    """
    Least-squares B_l(q, q') for each radius pair from the real second moment
    S (n, k, k'), n = 0 ... n_max. The angular correlation of the rings k and k',
    C(psi) = S_0 + 2 sum_n S_n cos(n psi), equals sum_l B_l P_l(cos gamma) with
    cos gamma = cos(beta) cos(beta') + sin(beta) sin(beta') cos(psi). The even
    orders up to n_max (or l_max, if larger) and l = 0 are fitted to C with the
    solid-angle weight d(cos gamma), on Gauss-Legendre nodes in cos(psi) that
    integrate every harmonic of S exactly, and the orders l_values are returned.
    The weight keeps orders above the fit from folding into the fitted ones (on
    a flat Ewald sphere the P_l are orthogonal), and the extra orders up to n_max
    absorb what the curved sphere, whose cones miss the angles near 180 deg,
    would otherwise leak.
    """
    l_values = np.asarray(l_values)
    n_max, n_k = S.shape[0] - 1, S.shape[1]
    l_top = max(int(l_values[-1]), n_max - n_max % 2)
    l_fit = np.arange(0, l_top + 1, 2)
    keep = torch.as_tensor(np.searchsorted(l_fit, l_values))
    t, w = np.polynomial.legendre.leggauss((n_max + l_top) // 2 + 2)
    t, root = torch.from_numpy(t), torch.from_numpy(np.sqrt(w))
    n = torch.arange(n_max + 1, dtype=torch.float64)
    T = torch.cos(n[None, :] * torch.arccos(t)[:, None]) * torch.where(n == 0, 1.0, 2.0)
    C = torch.einsum("jn,nkp->jkp", T, torch.from_numpy(np.ascontiguousarray(S)))  # (J, Nk, Nk)
    beta = torch.as_tensor(np.asarray(beta), dtype=torch.float64)
    cb, sb = torch.cos(beta), torch.sin(beta)
    B = torch.zeros((len(l_values), n_k, n_k), dtype=torch.float64)
    for k in range(n_k):
        x = cb[k] * cb[:, None] + sb[k] * sb[:, None] * t[None, :]  # (Nk', J) cos(gamma)
        P = [torch.ones_like(x), x]
        for ell in range(1, l_top):
            P.append(((2 * ell + 1) * x * P[ell] - ell * P[ell - 1]) / (ell + 1))
        A = torch.stack([P[int(ell)] for ell in l_fit], -1) * root[None, :, None]
        b = (C[:, k, :].T * root[None, :])[:, :, None]
        B[:, k, :] = torch.linalg.lstsq(A, b).solution[:, keep, 0].T
    return B.numpy()


def _solve_martin(S, l_values, sv_cutoff, n_phi):
    """
    B_l(q, q') of the original PADF algorithm from the real second moment S
    (n, k, k'): the angular correlation C(dphi) = S_0 + 2 sum_n S_n cos(n dphi)
    on n_phi angles, minus its median over angle, is fitted by P_l(cos dphi) for
    the even orders 0 ... l_max (a flat Ewald sphere) with the weight
    |sin(dphi)|, by an SVD that drops singular values below sv_cutoff times the
    largest. Returns the orders l_values.
    """
    l_values = np.asarray(l_values)
    n_k = S.shape[1]
    n = torch.arange(S.shape[0], dtype=torch.float64)
    dphi = 2 * np.pi * torch.arange(n_phi, dtype=torch.float64) / n_phi
    T = torch.cos(dphi[:, None] * n[None, :]) * torch.where(n == 0, 1.0, 2.0)
    C = torch.einsum("jn,nkp->jkp", T, torch.from_numpy(np.ascontiguousarray(S)))
    C = C - C.median(dim=0, keepdim=True).values
    l_fit = np.arange(0, int(l_values[-1]) + 1, 2)
    w = torch.sqrt(torch.abs(torch.sin(dphi)))
    A = (
        torch.special.legendre_polynomial_p(
            torch.cos(dphi)[:, None], torch.from_numpy(l_fit.astype(np.float64))[None, :]
        )
        * w[:, None]
    )
    U, s, Vh = torch.linalg.svd(A, full_matrices=False)
    s_inv = torch.where(s > sv_cutoff * s.max(), 1.0 / s, torch.zeros_like(s))
    B = Vh.T @ (s_inv[:, None] * (U.T @ (C.reshape(n_phi, -1) * w[:, None])))
    keep = torch.as_tensor(np.searchsorted(l_fit, l_values))
    return B.reshape(len(l_fit), n_k, n_k)[keep].numpy()


def _legendre_sum(G, l_values, theta_deg, order_taper):
    """Theta(r, r', theta) = sum_l taper_l G_l(r, r') P_l(cos theta)."""
    cos_t = torch.cos(torch.deg2rad(torch.as_tensor(theta_deg, dtype=torch.float64)))
    taper = (
        _order_taper(l_values, int(l_values[-1]) + 2) if order_taper else np.ones(len(l_values))
    )
    out = torch.zeros((G.shape[1], G.shape[2], cos_t.numel()), dtype=torch.float64)
    for k, ell in enumerate(l_values):
        out += (
            float(taper[k])
            * G[k][:, :, None]
            * torch.special.legendre_polynomial_p(cos_t, int(ell))[None, None, :]
        )
    return out.numpy()


def _harmonic_sum(G, n_values, theta_deg, order_taper):
    """Theta(r, r', dphi) = 2 Re sum_n taper_n G_n(r, r') exp(i n dphi), n >= 1."""
    phi = torch.deg2rad(torch.as_tensor(theta_deg, dtype=torch.float64))
    taper = (
        _order_taper(n_values, int(n_values[-1]) + 1) if order_taper else np.ones(len(n_values))
    )
    n_t = torch.from_numpy(n_values.astype(np.float64))
    E = torch.from_numpy(taper)[:, None] * torch.exp(
        1j * n_t[:, None] * phi[None, :]
    )  # (Nn, Ntheta)
    return (2 * torch.real(torch.einsum("nij,nt->ijt", G, E))).numpy()


def _bin_vectors(dist, r):
    """Linear binning of vector lengths onto the uniform grid r: (index, weight) for both neighbors."""
    dr = r[1] - r[0]
    x = (dist - float(r[0])) / dr
    i0 = torch.floor(x).long()
    f = x - i0
    return torch.cat([i0, i0 + 1]), torch.cat([1 - f, f])


def _pair_vectors(pos, r_cut, block=1024):
    """Pair vectors pos_j - pos_i with i < j and 0 < |d| < r_cut, (Npairs, 3)."""
    n = pos.shape[0]
    parts = [torch.zeros((0, 3), dtype=pos.dtype)]
    for start in range(0, n, block):
        rows = torch.arange(start, min(start + block, n))
        d = pos[None, :, :] - pos[rows, None, :]
        dist2 = (d**2).sum(-1)
        keep = (torch.arange(n)[None, :] > rows[:, None]) & (dist2 > 0) & (dist2 < r_cut**2)
        parts.append(d[keep])
    return torch.cat(parts)


def _unique_vectors(d, r_cut):
    """Merge pair vectors that repeat, as in a crystal: (mean, count) of each group."""
    quantum = r_cut / 2**19  # |d| < r_cut, so each quantized coordinate fits in 21 bits
    q = torch.round(d / quantum).long() + 2**20
    key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    key, inverse, count = torch.unique(key, return_inverse=True, return_counts=True)
    mean = torch.zeros((key.numel(), 3), dtype=d.dtype).index_add_(0, inverse, d)
    return mean / count[:, None], count.to(d.dtype)


def _cluster_power_sphere(clusters, r, l_values, memory=2**28, block=2048):
    """
    sum_m conj(P_lm(r)) P_lm(r') summed over clusters, P_lm per unit volume, as an
    (Nl, Nr, Nr) tensor, for even l. Since Y_lm(-v) = Y_lm(v) for even l, each pair
    adds one vector with twice the weight, and vectors that repeat within a
    cluster, as in a crystal, are evaluated once and weighted by their count.
    """
    l_values = np.asarray(l_values)
    if np.any(l_values % 2):
        raise ValueError("the cluster power is computed for even l only")
    r_t = torch.as_tensor(r, dtype=torch.float64)
    n_r, r0, r_cut = r.size, float(r_t[0]), float(r_t[-1])
    dr = float(r_t[1] - r_t[0])
    shell = torch.clamp(r_t, min=0.5 * dr) ** 2 * dr
    shell = torch.cat([shell, shell[-1:]])
    l_max = int(l_values[-1])

    # P_lm = a_lm (x P_l-1,m - b_lm P_l-2,m) for m <= l - 2, P_l,l-1 = sqrt(2l + 1) x P_l-1,l-1,
    # and P_mm = diag_m sin(beta) P_m-1,m-1
    ell = torch.arange(l_max + 1, dtype=torch.float64)[:, None]
    m = torch.arange(l_max + 1, dtype=torch.float64)
    low = m[None, :] <= ell - 2
    a = torch.where(low, (4 * ell**2 - 1) / torch.where(low, ell**2 - m**2, 1.0), 0.0).sqrt()
    b = (
        torch.where(low, ((ell - 1) ** 2 - m**2) / (4 * (ell - 1) ** 2 - 1), 0.0)
        .clamp(min=0)
        .sqrt()
    )
    a, b = a[:, :, None].contiguous(), b[:, :, None].contiguous()
    diag = -torch.sqrt((2 * m[1:] + 1) / (2 * m[1:]))
    sub = torch.sqrt(2 * m + 1)
    bounds = np.concatenate([[0], np.cumsum(l_values + 1)])
    column = {int(e): (int(bounds[k]), int(bounds[k + 1])) for k, e in enumerate(l_values)}
    m_weight = torch.cat([torch.ones(1), torch.full((l_max,), 2.0)]).to(torch.float64).sqrt()
    chunk = max(block, memory // (80 * (l_max + 1)))

    H = torch.zeros((len(l_values), n_r, n_r), dtype=torch.float64)
    for pos in clusters:
        d = _pair_vectors(torch.as_tensor(np.asarray(pos), dtype=torch.float64), r_cut)
        d = d[torch.linalg.norm(d, dim=1) >= r0]
        if d.shape[0] == 0:
            continue
        d, count = _unique_vectors(d, r_cut)
        dist = torch.linalg.norm(d, dim=1)
        order = torch.argsort(dist)  # so that each block of vectors covers a short range of r
        d, count, dist = d[order], count[order], dist[order]
        x = (dist - r0) / dr
        i0 = torch.floor(x).long()
        f = x - i0
        w0, w1 = 2 * count * (1 - f) / shell[i0], 2 * count * f / shell[i0 + 1]
        cos_t = torch.clamp(d[:, 2] / dist, -1, 1)  # polar angle from the beam axis
        sin_t = torch.sqrt(1 - cos_t**2)
        phi = torch.atan2(d[:, 0], d[:, 1])
        A = torch.zeros((2, int(bounds[-1]), n_r + 1), dtype=torch.float64)
        for s in range(0, dist.numel(), chunk):
            c = slice(s, s + chunk)
            n_c = dist[c].numel()
            # linear binning in r of each block of vectors, as a (vectors, bins) matrix
            bins = []
            for t in range(0, n_c, block):
                i = i0[c][t : t + block]
                lo = int(i[0])
                W = torch.zeros((i.numel(), int(i[-1]) + 2 - lo), dtype=torch.float64)
                rows = torch.arange(i.numel())
                W[rows, i - lo] = w0[c][t : t + block]
                W[rows, i + 1 - lo] += w1[c][t : t + block]
                bins.append((t, lo, W))
            x_c = cos_t[None, c]
            p_mm = torch.cumprod(
                torch.cat(
                    [
                        torch.full((1, n_c), (1 / (4 * np.pi)) ** 0.5, dtype=torch.float64),
                        diag[:, None] * sin_t[None, c],
                    ]
                ),
                0,
            )  # (M, n)
            mphi = m[:, None] * phi[None, c]
            trig = torch.stack([torch.cos(mphi), torch.sin(mphi)])  # (2, M, n)
            prev2 = prev1 = None
            for e in range(l_max + 1):
                cur = torch.empty((e + 1, n_c), dtype=torch.float64)
                if e >= 2:
                    body = cur[: e - 1]
                    torch.mul(prev1[: e - 1], x_c, out=body)
                    body.addcmul_(prev2, b[e, : e - 1], value=-1.0)
                    body.mul_(a[e, : e - 1])
                if e >= 1:
                    torch.mul(p_mm[e - 1], x_c[0], out=cur[e - 1]).mul_(sub[e])
                cur[e] = p_mm[e]
                if e in column:
                    lo_col, hi_col = column[e]
                    Y = (cur[None] * trig[:, : e + 1]).reshape(-1, n_c)  # real and imaginary parts
                    for t, lo, W in bins:
                        A[:, lo_col:hi_col, lo : lo + W.shape[1]] += (
                            Y[:, t : t + W.shape[0]] @ W
                        ).reshape(2, e + 1, -1)
                prev2, prev1 = prev1, cur
        for k, e in enumerate(l_values):
            lo, hi = column[int(e)]
            Ak = (A[:, lo:hi, :n_r] * m_weight[: e + 1, None]).reshape(-1, n_r)
            H[k] += Ak.T @ Ak
    return H


def _cluster_power_beam(clusters, r, n_values, memory=2**28):
    """conj(P_n(r)) P_n(r') of the projected positions summed over clusters, P_n
    per unit area, (Nn, Nr, Nr). The pair vectors are made a block of atoms at a
    time, about `memory` bytes of working arrays per block."""
    r_t = torch.as_tensor(r, dtype=torch.float64)
    dr = float(r_t[1] - r_t[0])
    ring = 2 * np.pi * torch.clamp(r_t, min=0.5 * dr) * dr
    ring = torch.cat([ring, ring[-1:]])
    n_t = torch.as_tensor(n_values, dtype=torch.float64)
    H = torch.zeros((len(n_values), r.size, r.size), dtype=torch.complex128)
    for pos in clusters:
        xy = torch.as_tensor(np.asarray(pos)[:, :2], dtype=torch.float64)
        n = xy.shape[0]
        block = max(1, memory // (128 * n * (len(n_values) + 1)))  # source atoms per block
        A = torch.zeros((r.size + 1, len(n_values)), dtype=torch.complex128)
        for start in range(0, n, block):
            d = (xy[None, :, :] - xy[start : start + block, None, :]).reshape(-1, 2)
            dist = torch.hypot(d[:, 0], d[:, 1])
            keep = (dist > 0) & (dist >= float(r_t[0])) & (dist < float(r_t[-1]))
            d, dist = d[keep], dist[keep]
            index, weight = _bin_vectors(dist, r)
            phi = torch.cat([torch.atan2(d[:, 0], d[:, 1])] * 2)
            E = (weight / ring[index])[:, None] * torch.exp(
                -1j * phi[:, None] * n_t[None, :]
            )  # (Nvec, Nn)
            A.index_add_(0, index, E)
        A = A[: r.size]
        H += torch.einsum("in,jn->nij", A.conj(), A)
    return H


def _cluster_body_power_sphere(clusters, r, l_values, atom_block=32):
    """
    Exact two-, three-, and four-body decomposition of the 3D cluster power
    H_l(r, r') = sum_m conj(P_lm(r)) P_lm(r') for even l, summed over clusters:

        H_total = H_2 + H_3 + H_4.

    Built in O(N_pair) from per-atom harmonics P^(a)_lm(r) of the pair vectors
    r_b - r_a around each atom a:
        H_2(l) = 2 * (2l + 1) / (4 pi) * sum_{a != b} w(r; r_ab) w(r'; r_ab),
        H_3(l) = 4 * sum_a sum_m conj(P^(a)_lm(r)) P^(a)_lm(r') - 2 * H_2(l),
        H_4(l) = H_total(l) - H_2(l) - H_3(l).
    """
    l_values = np.asarray(l_values)
    if np.any(l_values % 2):
        raise ValueError("the cluster power is computed for even l only")
    r_t = torch.as_tensor(r, dtype=torch.float64)
    n_r, r0, r_cut = r.size, float(r_t[0]), float(r_t[-1])
    dr = float(r_t[1] - r_t[0])
    shell = torch.clamp(r_t, min=0.5 * dr) ** 2 * dr
    shell = torch.cat([shell, shell[-1:]])
    l_max = int(l_values[-1])

    ell = torch.arange(l_max + 1, dtype=torch.float64)[:, None]
    m = torch.arange(l_max + 1, dtype=torch.float64)
    low = m[None, :] <= ell - 2
    a = torch.where(low, (4 * ell**2 - 1) / torch.where(low, ell**2 - m**2, 1.0), 0.0).sqrt()
    b = (
        torch.where(low, ((ell - 1) ** 2 - m**2) / (4 * (ell - 1) ** 2 - 1), 0.0)
        .clamp(min=0)
        .sqrt()
    )
    a, b = a[:, :, None].contiguous(), b[:, :, None].contiguous()
    diag = -torch.sqrt((2 * m[1:] + 1) / (2 * m[1:]))
    sub = torch.sqrt(2 * m + 1)
    l_to_idx = {int(e): k for k, e in enumerate(l_values)}
    m_weight = torch.cat([torch.ones(1), torch.full((l_max,), 2.0)]).to(torch.float64).sqrt()

    n_l = len(l_values)
    H2 = torch.zeros((n_l, n_r, n_r), dtype=torch.float64)
    H3 = torch.zeros((n_l, n_r, n_r), dtype=torch.float64)
    H4 = torch.zeros((n_l, n_r, n_r), dtype=torch.float64)
    Htot = torch.zeros((n_l, n_r, n_r), dtype=torch.float64)

    for pos in clusters:
        pos_t = torch.as_tensor(np.asarray(pos), dtype=torch.float64)
        n_atoms = pos_t.shape[0]
        if n_atoms < 2:
            continue
        A_total = [torch.zeros((2 * (int(e) + 1), n_r), dtype=torch.float64) for e in l_values]
        H_vertex = torch.zeros((n_l, n_r, n_r), dtype=torch.float64)
        S_pair = torch.zeros((n_r + 1, n_r + 1), dtype=torch.float64)

        for start in range(0, n_atoms, atom_block):
            end = min(start + atom_block, n_atoms)
            d_all = pos_t[None, :, :] - pos_t[start:end, None, :]  # (B, N, 3)
            dist_all = torch.linalg.norm(d_all, dim=-1)
            keep = (dist_all > 0) & (dist_all >= r0) & (dist_all < r_cut)
            counts = keep.sum(dim=1)
            n_c = int(counts.sum())
            if n_c == 0:
                continue
            d = d_all[keep]
            dist = dist_all[keep]
            offsets = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(counts, 0)])

            x = (dist - r0) / dr
            i0 = torch.floor(x).long()
            f = x - i0
            w0, w1 = (1 - f) / shell[i0], f / shell[i0 + 1]
            S_pair.index_put_((i0, i0), w0 * w0, accumulate=True)
            S_pair.index_put_((i0, i0 + 1), w0 * w1, accumulate=True)
            S_pair.index_put_((i0 + 1, i0), w1 * w0, accumulate=True)
            S_pair.index_put_((i0 + 1, i0 + 1), w1 * w1, accumulate=True)

            # Per-atom radial binning matrices (n_neighbors, n_r + 1) -> slice to :n_r
            atom_bins = []
            for u in range(end - start):
                s0, s1 = int(offsets[u]), int(offsets[u + 1])
                if s1 == s0:
                    continue
                iu = i0[s0:s1]
                W = torch.zeros((s1 - s0, n_r + 1), dtype=torch.float64)
                rows = torch.arange(s1 - s0)
                W[rows, iu] = w0[s0:s1]
                W[rows, iu + 1] += w1[s0:s1]
                atom_bins.append((s0, s1, W[:, :n_r]))

            cos_t = torch.clamp(d[:, 2] / dist, -1, 1)
            sin_t = torch.sqrt(1 - cos_t**2)
            phi = torch.atan2(d[:, 0], d[:, 1])
            x_c = cos_t[None, :]
            p_mm = torch.cumprod(
                torch.cat(
                    [
                        torch.full((1, n_c), (1 / (4 * np.pi)) ** 0.5, dtype=torch.float64),
                        diag[:, None] * sin_t[None, :],
                    ]
                ),
                0,
            )
            mphi = m[:, None] * phi[None, :]
            trig = torch.stack([torch.cos(mphi), torch.sin(mphi)])
            prev2 = prev1 = None
            for e in range(l_max + 1):
                cur = torch.empty((e + 1, n_c), dtype=torch.float64)
                if e >= 2:
                    body = cur[: e - 1]
                    torch.mul(prev1[: e - 1], x_c, out=body)
                    body.addcmul_(prev2, b[e, : e - 1], value=-1.0)
                    body.mul_(a[e, : e - 1])
                if e >= 1:
                    torch.mul(p_mm[e - 1], x_c[0], out=cur[e - 1]).mul_(sub[e])
                cur[e] = p_mm[e]
                if e in l_to_idx:
                    k = l_to_idx[e]
                    Y = (cur[None] * trig[:, : e + 1] * m_weight[None, : e + 1, None]).reshape(
                        -1, n_c
                    )
                    for s0, s1, W in atom_bins:
                        Au = Y[:, s0:s1] @ W  # (2*(e+1), n_r)
                        A_total[k] += Au
                        H_vertex[k] += Au.T @ Au
                prev2, prev1 = prev1, cur

        S_c = S_pair[:n_r, :n_r]
        for k, e in enumerate(l_values):
            ht = A_total[k].T @ A_total[k]
            h2 = (2.0 * (2 * int(e) + 1) / (4 * np.pi)) * S_c
            h3 = 4.0 * H_vertex[k] - 2.0 * h2
            H2[k] += h2
            H3[k] += h3
            H4[k] += ht - h2 - h3
            Htot[k] += ht
    return H2, H3, H4, Htot


def _cluster_body_power_beam(clusters, r, n_values, atom_block=64):
    """
    Exact two-, three- and four-body parts of the projected cluster power
    H_n(r, r') = conj(P_n(r)) P_n(r') (_cluster_power_beam), summed over
    clusters, as for the sphere model. A pair vector and its reverse cancel at
    odd n, so all four vanish there.
    """
    r_t = torch.as_tensor(r, dtype=torch.float64)
    n_r, r0, r_cut = r.size, float(r_t[0]), float(r_t[-1])
    dr = float(r_t[1] - r_t[0])
    ring = 2 * np.pi * torch.clamp(r_t, min=0.5 * dr) * dr
    ring = torch.cat([ring, ring[-1:]])
    n_t = torch.as_tensor(n_values, dtype=torch.float64)
    even = torch.as_tensor(np.asarray(n_values) % 2 == 0)[:, None, None]
    H2, H3, H4, Htot = (
        torch.zeros((len(n_values), n_r, n_r), dtype=torch.complex128) for _ in range(4)
    )
    for pos in clusters:
        xy = torch.as_tensor(np.asarray(pos)[:, :2], dtype=torch.float64)
        A_total = torch.zeros((n_r, len(n_values)), dtype=torch.complex128)
        H_vertex = torch.zeros_like(H2)
        S_pair = torch.zeros((n_r + 1, n_r + 1), dtype=torch.float64)
        for start in range(0, xy.shape[0], atom_block):
            d = xy[None, :, :] - xy[start : start + atom_block, None, :]  # (B, N, 2)
            dist = torch.hypot(d[..., 0], d[..., 1])
            keep = (dist > 0) & (dist >= r0) & (dist < r_cut)
            source = torch.nonzero(keep)[:, 0]  # atom of the block each vector starts at
            d, dist = d[keep], dist[keep]
            x = (dist - r0) / dr
            i0 = torch.floor(x).long()
            f = x - i0
            bins, w = (i0, i0 + 1), ((1 - f) / ring[i0], f / ring[i0 + 1])
            for i, wi in zip(bins, w):
                for j, wj in zip(bins, w):
                    S_pair.index_put_((i, j), wi * wj, accumulate=True)
            phase = torch.exp(-1j * torch.atan2(d[:, 0], d[:, 1])[:, None] * n_t[None, :])
            A = torch.zeros((keep.shape[0] * (n_r + 1), len(n_values)), dtype=torch.complex128)
            for i, wi in zip(bins, w):
                A.index_add_(0, source * (n_r + 1) + i, wi[:, None] * phase)
            A = A.reshape(keep.shape[0], n_r + 1, -1)[:, :n_r]  # harmonics around each atom
            A_total += A.sum(0)
            H_vertex += torch.einsum("bin,bjn->nij", A.conj(), A)
        zero = torch.zeros_like(H2)
        ht = torch.where(even, torch.einsum("in,jn->nij", A_total.conj(), A_total), zero)
        h2 = torch.where(even, 2.0 * S_pair[:n_r, :n_r].to(torch.complex128), zero)
        h3 = torch.where(even, 4.0 * H_vertex - 2.0 * h2, zero)
        H2 += h2
        H3 += h3
        H4 += ht - h2 - h3
        Htot += ht
    return H2, H3, H4, Htot


def _per_panel(value, n, nested=False, depth=1):
    """One entry per panel: a list with one item per panel is used as is, anything
    else is repeated. With nested=True only a list whose items are nested depth
    levels deep (or None) counts as per panel, so a shared list of marks is not
    split across panels."""

    def deep(v, d):
        return d == 0 or (
            isinstance(v, (list, tuple, np.ndarray)) and all(deep(u, d - 1) for u in v)
        )

    if isinstance(value, (list, tuple)) and len(value) == n:
        if not nested or all(v is None or deep(v, depth) for v in value):
            return list(value)
    return [value] * n
