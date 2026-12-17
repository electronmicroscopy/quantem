"""
Real-space 3D PDF and PADF from multislice ptychography and 3D atomic-resolution
volumes (e.g. atomic electron tomography).

Because real-space reconstructions retain the Fourier phase (signed potential),
they support three distinct operations that intensity-only diffraction cannot:

1. Coherent 3D (k_perp, q_z) missing-cone filtering before squaring or cubing:
   for multislice ptychography at semiangle alpha and wavelength lambda, signal
   lives inside |q_z| <= Q(k_perp) = k_perp (alpha - lambda k_perp / 2).
   Averaging over supported q_z modes removes the linear A(k) ~ Q(k) ramp and
   rejects missing-cone noise (cone_spectrum_3d, local_pdf_map_3d).

2. Root-windowed local Patterson ("Wigner virtual diffraction"): windowing only
   the root atom while keeping neighbors unwindowed out to an isotropic lag
   cutoff eliminates the aspect-ratio slab bias and k-space window blur of
   |FFT(W * V)|^2, feeding directly into quantem.diffraction.padf
   (wigner_virtual_diffraction).

3. Pure 3-body correlations g3 (3rd moment / bispectrum) separated from 4-body
   terms, with unfolded bond angles (both even and odd l: 109.5 deg != 70.5 deg),
   using 3D-cone-filtered, A3-corrected inverse-variance bicoherence plus an
   imaginary-part phase-closure diagnostic (volume_bispectrum_g3).

For isotropic 3D volumes (AET), volume_padf_3d extracts 3D spherical-harmonic
invariants B_l(q, q') directly on reciprocal shells (with optional missing-wedge
least-squares fitting) and transforms to Theta(r, r', theta) and D(r).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
from scipy.special import eval_legendre, sph_harm_y, spherical_jn

from quantem.core.datastructures.dataset4dstem import Dataset4dstem
from quantem.core.utils.utils import electron_wavelength_angstrom
from quantem.diffraction.padf import _cluster_power_sphere, _legendre_sum

# ------------------------------------------------------------------ 3D missing cone


def missing_cone_cutoff(k_perp, energy: float, semiangle_mrad: float):
    """
    Depth-frequency half-width Q(k_perp) = k_perp (alpha - lambda k_perp / 2)
    (1/A) of the ptychography double-overlap lens, clipped at 0.
    """
    k = np.asarray(k_perp, dtype=np.float64)
    alpha = float(semiangle_mrad) * 1e-3
    lam = float(electron_wavelength_angstrom(energy))
    return np.maximum(k * (alpha - 0.5 * lam * k), 0.0)


def double_overlap_chord(k_perp, q_z, energy: float, semiangle_mrad: float):
    """
    Normalized chord length D(k_perp, q_z) of the ptychography double-overlap
    lens (1 at q_z = 0, 0 outside |q_z| > Q(k_perp)).
    """
    k = np.maximum(np.asarray(k_perp, dtype=np.float64), 1e-12)
    qz = np.asarray(q_z, dtype=np.float64)
    lam = float(electron_wavelength_angstrom(energy))
    ka = float(semiangle_mrad) * 1e-3 / lam
    t = np.abs(qz) / (lam * k)
    num = np.maximum(ka**2 - (t + 0.5 * k) ** 2, 0.0)
    den = np.maximum(ka**2 - 0.25 * k**2, 1e-12)
    D = np.sqrt(num / den)
    return np.where(qz == 0.0, np.where(k < 2.0 * ka, 1.0, 0.0), D)


def _window_1d(n: int, kind: str | None) -> np.ndarray:
    if kind is None or kind == "none":
        w = np.ones(n, dtype=np.float64)
    elif kind == "hann":
        w = np.hanning(n).astype(np.float64)
    elif kind == "tukey":
        # 25% cosine taper on each end
        x = np.linspace(0.0, 1.0, n)
        w = np.ones(n, dtype=np.float64)
        a = 0.25
        lo = x < 0.5 * a
        hi = x > 1.0 - 0.5 * a
        w[lo] = 0.5 * (1.0 - np.cos(2.0 * np.pi * x[lo] / a))
        w[hi] = 0.5 * (1.0 - np.cos(2.0 * np.pi * (1.0 - x[hi]) / a))
    else:
        raise ValueError(f"unknown window {kind!r}; use 'hann', 'tukey', or None")
    return w / math.sqrt(float(np.mean(w**2)))


def _window_2d(ny: int, nx: int, kind: str | None) -> np.ndarray:
    if kind is None or kind == "none":
        w = np.ones((ny, nx), dtype=np.float64)
    elif kind == "hann":
        w = np.outer(np.hanning(ny), np.hanning(nx))
    elif kind == "round_hann":
        cy = (np.arange(ny) - 0.5 * (ny - 1)) / (0.5 * ny)
        cx = (np.arange(nx) - 0.5 * (nx - 1)) / (0.5 * nx)
        rr = np.hypot(cy[:, None], cx[None, :])
        w = np.where(rr < 1.0, np.cos(0.5 * np.pi * rr) ** 2, 0.0)
    else:
        raise ValueError(f"unknown xy window {kind!r}; use 'hann', 'round_hann', or None")
    return w / math.sqrt(float(np.mean(w**2)))


def filter_missing_cone_3d(
    volume,
    sampling_xy: float,
    sampling_z: float,
    energy: float,
    semiangle_mrad: float,
    z_window: str | None = "hann",
    qz_margin: float = 1.0,
    k_max: float | None = None,
    taper_width: float = 0.0,
):
    """
    Coherently filter a 3D multislice ptychography volume (nz, ny, nx) in 3D
    Fourier space, retaining only modes inside the physical double-overlap cone
    |q_z| <= qz_margin * Q(k_perp) (and optionally k_perp <= k_max).
    """
    vol = np.asarray(volume, dtype=np.float64)
    vol = vol - vol.mean(axis=(-2, -1), keepdims=True)
    nz, ny, nx = vol.shape[-3:]
    wz = _window_1d(nz, z_window)
    qz = np.fft.fftfreq(nz, d=sampling_z)
    ky = np.fft.fftfreq(ny, d=sampling_xy)
    kx = np.fft.fftfreq(nx, d=sampling_xy)
    kr = np.hypot(ky[:, None], kx[None, :])
    Q = qz_margin * missing_cone_cutoff(kr, energy, semiangle_mrad)
    mask = (np.abs(qz)[:, None, None] <= Q[None] + 1e-12).astype(np.float64)
    if k_max is not None:
        if taper_width > 0:
            t = np.clip((kr - (k_max - taper_width)) / taper_width, 0.0, 1.0)
            mask = mask * (np.cos(0.5 * np.pi * t) ** 2)[None]
        else:
            mask = mask * (kr <= k_max)[None]
    F3 = np.fft.fftn(vol * wz[:, None, None], axes=(-3, -2, -1))
    return np.fft.ifftn(F3 * mask, axes=(-3, -2, -1)).real


class ConeSpectrum3D(NamedTuple):
    """3D (k_perp, q_z) spectrum of a multislice volume."""

    k: np.ndarray
    qz: np.ndarray
    P_in: np.ndarray
    P_out: np.ndarray
    P_proj: np.ndarray
    P_slice: np.ndarray
    P_qz: np.ndarray
    n_modes_in: np.ndarray
    Q: np.ndarray


def cone_spectrum_3d(
    volume,
    sampling_xy: float,
    sampling_z: float,
    energy: float | None = None,
    semiangle_mrad: float | None = None,
    z_window: str | None = "hann",
    xy_window: str | None = "hann",
    qz_margin: float = 1.0,
    k_max: float | None = None,
    dk: float = 0.01,
    volume_b=None,
) -> ConeSpectrum3D:
    """
    3D (k_perp, q_z) power spectrum (or cross-spectrum with volume_b) of a
    3D volume (nz, ny, nx), separating modes inside the double-overlap cone
    |q_z| <= qz_margin * Q(k_perp) from missing-cone modes |q_z| > Q(k_perp).

    P_in(k) is the mean power per supported q_z mode (removing the linear
    A(k) ~ Q(k) factor of summed 2D slices and rejecting missing-cone noise).
    P_out(k) is the mean power in the missing cone (in-situ noise diagnostic).
    Units: rad^2 A^2 per slice equivalent.
    """
    va = np.asarray(volume, dtype=np.float64)
    va = va - va.mean(axis=(1, 2), keepdims=True)
    nz, ny, nx = va.shape
    wz = _window_1d(nz, z_window)
    wxy = _window_2d(ny, nx, xy_window)
    Fa = np.fft.fftn(va * wz[:, None, None] * wxy[None], axes=(0, 1, 2))
    if volume_b is not None:
        vb = np.asarray(volume_b, dtype=np.float64)
        vb = vb - vb.mean(axis=(1, 2), keepdims=True)
        Fb = np.fft.fftn(vb * wz[:, None, None] * wxy[None], axes=(0, 1, 2))
        P3 = np.real(np.conj(Fa) * Fb)
    else:
        P3 = np.abs(Fa) ** 2
    P3 = P3 / (ny * nx * nz) * (sampling_xy**2)

    qz = np.fft.fftfreq(nz, d=sampling_z)
    ky = np.fft.fftfreq(ny, d=sampling_xy)
    kx = np.fft.fftfreq(nx, d=sampling_xy)
    kr = np.hypot(ky[:, None], kx[None, :])
    k_lim = min(float(kr.max()), 0.5 / sampling_xy) if k_max is None else float(k_max)
    n_k = max(1, int(round(k_lim / dk)))
    edges = np.arange(n_k + 1, dtype=np.float64) * dk
    k_centers = 0.5 * (edges[:-1] + edges[1:])
    k_bin = np.floor(kr.ravel() / dk).astype(np.int64)
    valid = (k_bin >= 0) & (k_bin < n_k)
    kb = k_bin[valid]
    cnt_k = np.bincount(kb, minlength=n_k).astype(np.float64)
    cnt_safe = np.maximum(cnt_k, 1.0)

    # Radial average per q_z slice
    P_qz_full = np.zeros((nz, n_k), dtype=np.float64)
    P3_flat = P3.reshape(nz, -1)[:, valid]
    for iz in range(nz):
        P_qz_full[iz] = np.bincount(kb, weights=P3_flat[iz], minlength=n_k) / cnt_safe

    # Fold +- q_z
    n_fold = nz // 2 + 1
    qz_fold = np.arange(n_fold, dtype=np.float64) / (nz * sampling_z)
    P_qz_fold = np.zeros((n_fold, n_k), dtype=np.float64)
    P_qz_fold[0] = P_qz_full[0]
    for j in range(1, n_fold - (1 if nz % 2 == 0 else 0)):
        P_qz_fold[j] = 0.5 * (P_qz_full[j] + P_qz_full[nz - j])
    if nz % 2 == 0:
        P_qz_fold[-1] = P_qz_full[nz // 2]

    if energy is not None and semiangle_mrad is not None:
        Q = missing_cone_cutoff(k_centers, energy, semiangle_mrad)
    else:
        Q = np.full(n_k, np.inf)

    aqz = np.abs(qz)[:, None]
    in_mask = aqz <= (qz_margin * Q[None] + 1e-12)
    out_mask = aqz > (Q[None] + 1e-12)
    n_in = in_mask.sum(axis=0)
    n_out = out_mask.sum(axis=0)

    P_in = np.where(n_in > 0, (P_qz_full * in_mask).sum(axis=0) / np.maximum(n_in, 1), np.nan)
    P_out = np.where(n_out > 0, (P_qz_full * out_mask).sum(axis=0) / np.maximum(n_out, 1), np.nan)
    P_proj = P_qz_full[0]
    P_slice = P_qz_full.mean(axis=0)
    return ConeSpectrum3D(
        k=k_centers,
        qz=qz_fold,
        P_in=P_in,
        P_out=P_out,
        P_proj=P_proj,
        P_slice=P_slice,
        P_qz=P_qz_fold,
        n_modes_in=n_in,
        Q=Q,
    )


# ------------------------------------------------------------------ 3D PDF inversion


def lorch_matrix(r, k, k_c: float) -> np.ndarray:
    """(n_r, n_k) 3D inverse radial Fourier transform with Lorch window sinc(k / k_c)."""
    r = np.asarray(r, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    dk = float(k[1] - k[0])
    return np.sinc(2.0 * r[:, None] * k[None]) * (4.0 * np.pi * k**2 * dk * np.sinc(k / k_c))[None]


def screened_atom_envelope(k, k0: float = 0.25) -> np.ndarray:
    """Generic screened-Coulomb atom power falloff 1 / (1 + (k / k0)^2)^2."""
    k = np.asarray(k, dtype=np.float64)
    return 1.0 / (1.0 + (k / k0) ** 2) ** 2


def fit_smooth_envelope(
    P_mean,
    k,
    fit_band: tuple[float, float] = (0.4, 1.05),
    model: str = "screened",
    k0: float = 0.25,
) -> np.ndarray:
    """
    Fit a smooth atom+blur envelope to a radial mean spectrum over fit_band.

    model="screened": c / (1 + (k / k0)^2)^2 (1-parameter amplitude fit with
        fixed screened-Coulomb scale k0; cannot absorb S(k) oscillations on
        narrow bands such as k_c ~ 1.1 1/A).
    model="gaussian": c * exp(-b k^2) (2-parameter log-linear fit).
    model="screened_gaussian": c * exp(-b k^2) / (1 + (k / kappa)^2)^2
        (3-parameter fit; best when fit_band spans >= 1.0 1/A).
    """
    k = np.asarray(k, dtype=np.float64)
    P = np.asarray(P_mean, dtype=np.float64)
    m = (k >= fit_band[0]) & (k <= fit_band[1]) & np.isfinite(P) & (P > 0)
    if m.sum() < 4:
        raise ValueError(f"fewer than 4 positive k samples in fit_band={fit_band}")
    if model == "screened":
        shape = screened_atom_envelope(k, k0=k0)
        scale = float(np.median(P[m] / shape[m]))
        return scale * shape
    if model == "gaussian":
        c = np.polyfit(k[m] ** 2, np.log(P[m]), 1)
        return np.exp(min(c[0], 0.0) * k**2 + c[1])
    if model == "screened_gaussian":
        x = torch.as_tensor(k[m], dtype=torch.float64)
        y = torch.log(torch.as_tensor(P[m], dtype=torch.float64))
        p = torch.tensor([float(y[0]), 1.0, math.log(0.4)], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([p], max_iter=300, line_search_fn="strong_wolfe")

        def fn(q):
            return p[0] - torch.nn.functional.softplus(p[1]) * q**2 - 2.0 * torch.log1p(
                (q / torch.exp(p[2])) ** 2
            )

        def closure():
            opt.zero_grad()
            loss = ((fn(x) - y) ** 2).mean()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            return torch.exp(fn(torch.as_tensor(k, dtype=torch.float64))).numpy()
    raise ValueError(f"unknown envelope model {model!r}")


def invert_pdf_3d(
    P,
    k,
    k_c: float,
    r=None,
    k_min: float = 0.15,
    floor=0.0,
    envelope=None,
    envelope_fit_band: tuple[float, float] = (0.4, 1.05),
    method: str = "core",
    r_core: float = 1.0,
    norm_band: tuple[float, float] = (1.2, 6.0),
    detrend_deg: int = 1,
):
    """
    Invert a radial 3D (or Fourier-slice) spectrum P (..., n_k) to D(r) ~ n (g2(r) - 1).

    method="core": Lorch 3D sine transform + empty-core least-squares fit
        (D = -n for r < r_core, weighted by r^2), returning dict(r, D, x, n, envelope).
    method="blind": scale (P - floor)/envelope to unit mean on [k_min, k_c],
        subtract a degree-detrend_deg polynomial in k, Lorch transform, and
        scale to unit rms over norm_band.
    """
    P = np.asarray(P, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    if r is None:
        r = np.arange(0.05, 8.05, 0.05)
    r = np.asarray(r, dtype=np.float64)

    P_sub = P - np.asarray(floor, dtype=np.float64)
    if envelope is None:
        P_avg = P_sub.reshape(-1, k.size).mean(axis=0)
        env = fit_smooth_envelope(P_avg, k, fit_band=envelope_fit_band)
    else:
        env = np.asarray(envelope, dtype=np.float64)

    u = P_sub / np.maximum(env, 1e-300)
    L = lorch_matrix(r, k, k_c)

    if method == "core":
        band = (k <= k_c).astype(np.float64)
        i0 = int(np.argmax(k >= k_min))
        u_fill = np.concatenate(
            [np.repeat(u[..., i0 : i0 + 1], i0, axis=-1), u[..., i0:]], axis=-1
        )
        u_fill = np.nan_to_num(u_fill, nan=0.0) * band
        A = u_fill @ L.T
        one = L @ band
        core = r < r_core
        w = r[core] ** 2
        a, b = A[..., core], one[core]
        sw = w.sum()
        sa = (w * a).sum(axis=-1)
        saa = (w * a * a).sum(axis=-1)
        sb = (w * b).sum()
        sab = (w * a * b).sum(axis=-1)
        det = np.where(np.abs(saa * sw - sa**2) > 1e-30, saa * sw - sa**2, 1.0)
        x = (sab * sw - sa * sb) / det
        n = (saa * sb - sa * sab) / det
        D = x[..., None] * A - one
        return dict(r=r, D=D, x=x, n=n, envelope=env)

    if method == "blind":
        sel = (k >= k_min) & (k <= k_c) & np.isfinite(u.reshape(-1, k.size)[0])
        F = np.zeros_like(u)
        w = k[sel] ** 2
        u_s = np.nan_to_num(u[..., sel], nan=0.0)
        mean_u = (u_s * w).sum(axis=-1, keepdims=True) / np.maximum(w.sum(), 1e-30)
        u_s = u_s / np.where(np.abs(mean_u) > 1e-30, mean_u, 1.0)
        V = np.stack([k[sel] ** p for p in range(detrend_deg + 1)], axis=1)
        Vw = V * np.sqrt(w)[:, None]
        pinv = np.linalg.pinv(Vw)
        flat = u_s.reshape(-1, sel.sum())
        coef = (flat * np.sqrt(w)[None]) @ pinv.T
        flat = flat - coef @ V.T
        F[..., sel] = flat.reshape(u_s.shape)
        D = F @ L.T
        m_r = (r >= norm_band[0]) & (r <= norm_band[1])
        rms = np.sqrt(np.mean(D[..., m_r] ** 2, axis=-1, keepdims=True))
        D = D / np.where(rms > 1e-30, rms, 1.0)
        return dict(r=r, D=D, envelope=env)

    raise ValueError(f"method must be 'core' or 'blind', got {method!r}")


def pdf_peaks(D, r, r1_range: tuple[float, float] = (1.2, 2.6)):
    """
    First-neighbor peak r1 in r1_range, subsequent first minimum r_min, second
    peak r2, and triangle closure angle 2 arcsin(r2 / (2 r1)) (deg).
    Works on 1D or batched (..., n_r) arrays.
    """
    D = np.asarray(D, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    dr = float(r[1] - r[0])
    shape = D.shape[:-1]
    flat = D.reshape(-1, r.size)
    n = flat.shape[0]
    r1 = np.full(n, np.nan)
    r_min = np.full(n, np.nan)
    r2 = np.full(n, np.nan)
    m1 = (r >= r1_range[0]) & (r <= r1_range[1])
    span1 = max(2, int(round(1.1 / dr)))
    span2 = max(2, int(round(1.8 / dr)))

    def refine(y, i):
        if i <= 0 or i >= y.size - 1:
            return r[i]
        d = y[i - 1] - 2.0 * y[i] + y[i + 1]
        if d >= 0:
            return r[i]
        return r[i] + 0.5 * (y[i - 1] - y[i + 1]) / d * dr

    for idx in range(n):
        y = flat[idx]
        if not np.isfinite(y).all():
            continue
        interior = np.zeros(r.size, dtype=bool)
        interior[1:-1] = (y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])
        cand = np.flatnonzero(interior & m1)
        if cand.size == 0:
            continue
        i1 = int(cand[np.argmax(y[cand])])
        r1[idx] = refine(y, i1)
        hi_min = min(r.size, i1 + span1)
        if hi_min > i1 + 1:
            i_min = i1 + int(np.argmin(y[i1:hi_min]))
            r_min[idx] = r[i_min]
            hi_p2 = min(r.size - 1, i_min + span2)
            cand2 = np.flatnonzero(interior & (np.arange(r.size) > i_min) & (np.arange(r.size) <= hi_p2))
            if cand2.size > 0:
                i2 = int(cand2[np.argmax(y[cand2])])
                r2[idx] = refine(y, i2)

    tri = np.degrees(2.0 * np.arcsin(np.clip(r2 / np.maximum(2.0 * r1, 1e-12), 0.0, 1.0)))
    return dict(
        r1=r1.reshape(shape),
        r_min=r_min.reshape(shape),
        r2=r2.reshape(shape),
        triangle_angle_deg=tri.reshape(shape),
    )


def local_pdf_map_3d(
    volume,
    sampling_xy: float,
    sampling_z: float,
    energy: float | None = None,
    semiangle_mrad: float | None = None,
    tile_px: int = 128,
    step_px: int = 32,
    k_c: float = 1.1,
    k_min: float = 0.18,
    k_max: float | None = None,
    r_max: float = 8.0,
    r_step: float = 0.05,
    r1_range: tuple[float, float] = (1.2, 2.6),
    r_core: float = 1.0,
    z_window: str | None = "hann",
    qz_margin: float = 1.0,
    anisotropy_max: float | None = 25.0,
    mask=None,
    method: str = "core",
    floor=0.0,
):
    """
    Compute a 2D map of 3D-cone-filtered local pair distributions D(y, x, r),
    first-neighbor distance r1, triangle angle, anisotropy score, and mean
    speckle contrast across a multislice ptychography volume (nz, ny, nx).
    """
    vol = np.asarray(volume, dtype=np.float64)
    nz, H, W = vol.shape
    wz = _window_1d(nz, z_window)
    wxy = _window_2d(tile_px, tile_px, "round_hann")
    qz = np.fft.fftfreq(nz, d=sampling_z)
    f1 = np.fft.fftfreq(tile_px, d=sampling_xy)
    ky, kx = np.meshgrid(f1, f1, indexing="ij")
    kr = np.hypot(ky, kx)
    ang = np.mod(np.arctan2(ky, kx), np.pi)
    dk = 1.0 / (tile_px * sampling_xy)
    k_lim = min(float(kr.max()), k_c + 0.25) if k_max is None else float(k_max)
    n_k = max(1, int(round(k_lim / dk)))
    k_grid = (np.arange(n_k, dtype=np.float64) + 0.5) * dk
    k_bin = np.floor(kr.ravel() / dk).astype(np.int64)
    valid_k = (k_bin >= 0) & (k_bin < n_k)
    kb = k_bin[valid_k]
    cnt_k = np.maximum(np.bincount(kb, minlength=n_k).astype(np.float64), 1.0)

    if energy is not None and semiangle_mrad is not None:
        Q_grid = missing_cone_cutoff(kr, energy, semiangle_mrad)
        in_cone = np.abs(qz)[:, None, None] <= (qz_margin * Q_grid[None] + 1e-12)
        n_in_pix = np.maximum(in_cone.sum(axis=0), 1)
    else:
        in_cone = np.ones((nz, tile_px, tile_px), dtype=bool)
        n_in_pix = np.full((tile_px, tile_px), nz)

    # Sector bins for anisotropy check (0.3 .. min(1.0, k_c) in 0.1 1/A rings, 12 sectors)
    k_an_hi = min(1.0, k_c)
    ring_m = (kr >= 0.30) & (kr < k_an_hi)
    n_rings = max(1, int(round((k_an_hi - 0.30) / 0.10)))
    r_idx = np.clip(((kr - 0.30) / 0.10).astype(int), 0, n_rings - 1)
    s_idx = np.clip((ang / (np.pi / 12.0)).astype(int), 0, 11)
    sec_lab = (r_idx * 12 + s_idx)[ring_m]
    sec_cnt = np.bincount(sec_lab, minlength=n_rings * 12).reshape(n_rings, 12).astype(np.float64)
    sec_cnt_safe = np.maximum(sec_cnt, 1.0)

    ys = np.arange(0, H - tile_px + 1, step_px)
    xs = np.arange(0, W - tile_px + 1, step_px)
    ny_t, nx_t = ys.size, xs.size
    P_in = np.full((ny_t, nx_t, n_k), np.nan, dtype=np.float64)
    P_out = np.full((ny_t, nx_t, n_k), np.nan, dtype=np.float64)
    anisotropy = np.full((ny_t, nx_t), np.nan, dtype=np.float64)
    speckle = np.full((ny_t, nx_t), np.nan, dtype=np.float64)
    valid_tile = np.zeros((ny_t, nx_t), dtype=bool)
    out_cone = ~in_cone
    n_out_pix = out_cone.sum(axis=0)
    sp_m = (kr >= 0.30) & (kr <= min(0.90, k_c))
    sp_kb = k_bin[sp_m.ravel()]

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            if mask is not None and not mask[y : y + tile_px, x : x + tile_px].all():
                continue
            sub = vol[:, y : y + tile_px, x : x + tile_px]
            sub = sub - sub.mean(axis=(1, 2), keepdims=True)
            F3 = np.fft.fftn(sub * wz[:, None, None] * wxy[None], axes=(0, 1, 2))
            P3 = (np.abs(F3) ** 2) / (tile_px * tile_px * nz) * (sampling_xy**2)
            P2_in = (P3 * in_cone).sum(axis=0) / n_in_pix
            P_in[iy, ix] = np.bincount(kb, weights=P2_in.ravel()[valid_k], minlength=n_k) / cnt_k
            if (n_out_pix > 0).any():
                P2_out = np.where(n_out_pix > 0, (P3 * out_cone).sum(axis=0) / np.maximum(n_out_pix, 1), 0.0)
                ok_o = (n_out_pix.ravel() > 0) & valid_k
                cnt_o = np.bincount(k_bin[ok_o], minlength=n_k).astype(np.float64)
                sum_o = np.bincount(k_bin[ok_o], weights=P2_out.ravel()[ok_o], minlength=n_k)
                P_out[iy, ix] = np.where(cnt_o > 0, sum_o / np.maximum(cnt_o, 1.0), np.nan)

            # Anisotropy on cone-averaged 2D spectrum
            S_sec = np.bincount(sec_lab, weights=P2_in[ring_m], minlength=n_rings * 12).reshape(n_rings, 12)
            Ps = S_sec / sec_cnt_safe
            Pr = S_sec.sum(axis=1, keepdims=True) / np.maximum(sec_cnt.sum(axis=1, keepdims=True), 1.0)
            anisotropy[iy, ix] = float(np.mean(((Ps / np.maximum(Pr, 1e-30) - 1.0) ** 2) * sec_cnt))

            # Per-slice mean speckle contrast on mid-k rings (middle slice)
            P_mid = (np.abs(np.fft.fft2(sub[nz // 2] * wxy)) ** 2).ravel()[sp_m.ravel()]
            u_r, inv_r = np.unique(sp_kb, return_inverse=True)
            c_r = np.bincount(inv_r).astype(np.float64)
            m1 = np.bincount(inv_r, weights=P_mid) / np.maximum(c_r, 1.0)
            m2 = np.bincount(inv_r, weights=P_mid**2) / np.maximum(c_r, 1.0)
            speckle[iy, ix] = float(np.mean(m2 / np.maximum(m1**2, 1e-30) - 1.0))
            valid_tile[iy, ix] = True

    iso = valid_tile & (anisotropy <= anisotropy_max if anisotropy_max is not None else True)
    if not iso.any():
        iso = valid_tile
    env = fit_smooth_envelope(np.nanmean(P_in[iso], axis=0), k_grid, fit_band=(0.38, min(1.05, k_c)))
    r = np.arange(0.05, r_max + 0.5 * r_step, r_step)
    inv = invert_pdf_3d(
        P_in,
        k_grid,
        k_c=k_c,
        r=r,
        k_min=k_min,
        floor=floor,
        envelope=env,
        method=method,
        r_core=r_core,
    )
    pks = pdf_peaks(inv["D"], r, r1_range=r1_range)
    return dict(
        y_centers=ys + tile_px // 2,
        x_centers=xs + tile_px // 2,
        k=k_grid,
        r=r,
        P_in=P_in,
        P_out=P_out,
        envelope=env,
        D=inv["D"],
        anisotropy=anisotropy,
        speckle=speckle,
        isotropic=iso,
        valid=valid_tile,
        **pks,
    )


# ------------------------------------------------------------------ Wigner virtual diffraction


def wigner_virtual_diffraction(
    volume,
    sampling_xy: float,
    root_window_A: float = 12.0,
    step_A: float = 10.0,
    r_flat: float = 7.0,
    r_cut: float = 10.0,
    pad_px: int = 128,
    sampling_z: float | None = None,
    energy: float | None = None,
    semiangle_mrad: float | None = None,
    cone_filter: bool = True,
    z_window: str | None = "hann",
    mask=None,
    volume_b=None,
    slice_indices=None,
    periodic: bool = False,
) -> Dataset4dstem:
    """
    Build root-windowed local-Patterson ("Wigner virtual diffraction") patterns
    from a 2D slice or 3D multislice volume (nz, ny, nx), returning a
    Dataset4dstem ready for quantem.diffraction.padf.PairAngleDistributionFunction.

    Unlike standard |FFT(W * V)|^2 virtual nanodiffraction, windowing only the
    root pixel and applying an isotropic radial lag taper T(rho) keeps in-plane
    and out-of-plane bonds equally weighted (eliminating slab aspect-ratio bias
    and k-space Airy blur). With volume_b (e.g. a second half-reconstruction),
    the cross-Patterson Re[conj(FFT(W * Va)) * FFT(Vb)] has zero noise bias.
    """
    va = np.asarray(volume, dtype=np.float64)
    if va.ndim == 2:
        va = va[None]
    vb = None if volume_b is None else np.asarray(volume_b, dtype=np.float64)
    if vb is not None and vb.ndim == 2:
        vb = vb[None]

    if cone_filter and va.shape[0] > 1 and energy is not None and semiangle_mrad is not None and sampling_z is not None:
        va = filter_missing_cone_3d(va, sampling_xy, sampling_z, energy, semiangle_mrad, z_window=z_window)
        if vb is not None:
            vb = filter_missing_cone_3d(vb, sampling_xy, sampling_z, energy, semiangle_mrad, z_window=z_window)
    else:
        va = va - va.mean(axis=(1, 2), keepdims=True)
        if vb is not None:
            vb = vb - vb.mean(axis=(1, 2), keepdims=True)

    if slice_indices is not None:
        va = va[slice_indices]
        if vb is not None:
            vb = vb[slice_indices]
    if vb is None:
        vb = va

    nz, ny, nx = va.shape
    win_px = max(4, int(round(root_window_A / sampling_xy)))
    step_px = max(1, int(round(step_A / sampling_xy)))
    min_pad = win_px + int(math.ceil(2.0 * r_cut / sampling_xy))
    if pad_px < min_pad:
        pad_px = int(math.ceil(min_pad / 16.0)) * 16

    w_small = _window_2d(win_px, win_px, "round_hann")
    W_big = np.zeros((pad_px, pad_px), dtype=np.float64)
    o = (pad_px - win_px) // 2
    W_big[o : o + win_px, o : o + win_px] = w_small
    W_big /= W_big.sum()

    # Isotropic radial taper in Patterson lag space
    f = np.fft.fftfreq(pad_px, d=1.0 / pad_px)
    lag = np.hypot(f[:, None], f[None, :]) * sampling_xy
    t = np.clip((lag - r_flat) / max(r_cut - r_flat, 1e-9), 0.0, 1.0)
    T_rho = np.cos(0.5 * np.pi * t) ** 2

    half = pad_px // 2
    if periodic:
        va_p = np.pad(va, ((0, 0), (half, half), (half, half)), mode="wrap")
        vb_p = np.pad(vb, ((0, 0), (half, half), (half, half)), mode="wrap")
        ys = np.arange(0, ny, step_px)
        xs = np.arange(0, nx, step_px)
        y_off, x_off = 0, 0
    else:
        va_p, vb_p = va, vb
        ys = np.arange(0, ny - pad_px + 1, step_px)
        xs = np.arange(0, nx - pad_px + 1, step_px)
        y_off, x_off = half, half

    pats = []
    for y in ys:
        for x in xs:
            if mask is not None:
                yc, xc = y + y_off, x + x_off
                if not mask[yc - half : yc + half, xc - half : xc + half].all():
                    continue
            for iz in range(nz):
                ca = va_p[iz, y : y + pad_px, x : x + pad_px]
                cb = vb_p[iz, y : y + pad_px, x : x + pad_px]
                # Remove local weighted mean
                mu_a = float((W_big * ca).sum())
                mu_b = float((W_big * cb).sum())
                ca = ca - mu_a
                cb = cb - mu_b
                Fa = np.fft.fft2(W_big * ca)
                Fb = np.fft.fft2(cb)
                P_sym = np.fft.ifft2(np.real(np.conj(Fa) * Fb)).real
                I_wig = np.fft.fftshift(np.fft.fft2(P_sym * T_rho).real)
                pats.append(I_wig.astype(np.float32))

    if not pats:
        raise ValueError("no valid Wigner patches inside mask/bounds")
    arr = np.stack(pats, axis=0)[:, None, :, :]
    dk = 1.0 / (pad_px * sampling_xy)
    return Dataset4dstem.from_array(
        arr,
        sampling=[1.0, 1.0, dk, dk],
        origin=[0.0, 0.0, -(pad_px // 2) * dk, -(pad_px // 2) * dk],
        units=["index", "index", "A^-1", "A^-1"],
    )


# ------------------------------------------------------------------ 3D-cone bicoherence g3


def _cone_overlap_A3(M_k: np.ndarray, i1: np.ndarray, i2: np.ndarray, i3: np.ndarray):
    """Exact 3-point discrete q_z-support overlap count A3(k1, k2, k3) and A2(k) = 2 M_k + 1."""
    m_max = int(M_k.max())
    lut = np.zeros((m_max + 1, m_max + 1, m_max + 1), dtype=np.float64)
    for m1 in range(m_max + 1):
        a = np.arange(-m1, m1 + 1)[:, None]
        for m2 in range(m_max + 1):
            b = np.arange(-m2, m2 + 1)[None, :]
            s = np.abs(a + b)
            for m3 in range(m_max + 1):
                lut[m1, m2, m3] = float(np.sum(s <= m3))
    A3 = lut[M_k[i1], M_k[i2], M_k[i3]]
    A2 = (2 * M_k + 1).astype(np.float64)
    return A3, A2


def volume_bispectrum_g3(
    volume,
    sampling_xy: float,
    sampling_z: float | None = None,
    energy: float | None = None,
    semiangle_mrad: float | None = None,
    tile_px: int = 128,
    corners=None,
    k_range: tuple[float, float] = (0.35, 1.05),
    dk: float = 0.06,
    n_mu: int = 16,
    cone_mode: str = "cone",
    z_window: str | None = "hann",
    l_max: int = 12,
    r=None,
    theta_deg=None,
    subtract_mode: str = "two_point",
    split_halves=None,
):
    """
    Phase-sensitive 3-body correlation zeta(r1, r2, theta) from the 3D-cone-
    filtered, inverse-variance-weighted (bicoherence) bispectrum of a multislice
    volume (nz, ny, nx).

    cone_mode:
        "cone"     : filter to |q_z| <= Q(k_perp) and divide by the exact
                     non-separable 3-point overlap factor A3 / sqrt(A2_1 A2_2 A2_3).
        "cylinder" : filter to constant-Q cylinder |q_z| <= Q(k_range[0]) so A3 is constant.
        "none"     : no q_z filtering (single-slice or full-3D isotropic volume).
    subtract_mode:
        "two_point": fit [1, S1 + S2 + S3] / sqrt(S1 S2 S3) in bicoherence space.
        "additive" : fit arbitrary per-k-bin additive model g(k1)+g(k2)+g(k3).
    """
    vol = np.asarray(volume, dtype=np.float64)
    if vol.ndim == 2:
        vol = vol[None]
    nz, H, W = vol.shape
    if corners is None:
        corners = [
            (y, x)
            for y in range(0, H - tile_px + 1, tile_px)
            for x in range(0, W - tile_px + 1, tile_px)
        ]
    corners = list(corners)
    if not corners:
        raise ValueError("no tiles available for bispectrum")

    w2 = _window_2d(tile_px, tile_px, "hann")
    wz = _window_1d(nz, z_window) if nz > 1 else np.ones(1)
    f1 = np.fft.fftfreq(tile_px, d=sampling_xy)
    ky, kx = np.meshgrid(f1, f1, indexing="ij")
    kr = np.hypot(ky, kx)
    k_lo, k_hi = k_range

    # Build 2D triangle table
    idx = np.flatnonzero((kr.ravel() >= k_lo) & (kr.ravel() <= k_hi))
    my = np.round(ky.ravel()[idx] * tile_px * sampling_xy).astype(int)
    mx = np.round(kx.ravel()[idx] * tile_px * sampling_xy).astype(int)
    aa, bb = np.meshgrid(np.arange(idx.size), np.arange(idx.size), indexing="ij")
    aa, bb = aa.ravel(), bb.ravel()
    sy, sx = my[aa] + my[bb], mx[aa] + mx[bb]
    k1, k2 = kr.ravel()[idx[aa]], kr.ravel()[idx[bb]]
    k3 = np.hypot(sy, sx) / (tile_px * sampling_xy)
    ok = (k3 >= k_lo) & (k3 <= k_hi) & (k1 <= k2)
    aa, bb, sy, sx, k1, k2, k3 = (v[ok] for v in (aa, bb, sy, sx, k1, k2, k3))
    i1, i2 = idx[aa], idx[bb]
    i3 = (sy % tile_px) * tile_px + (sx % tile_px)
    mu = np.clip((k3**2 - k1**2 - k2**2) / np.maximum(2.0 * k1 * k2, 1e-12), -1.0, 1.0)

    nk = max(2, int(round((k_hi - k_lo) / dk)))
    edges = np.linspace(k_lo, k_hi, nk + 1)
    kc = 0.5 * (edges[:-1] + edges[1:])
    mu_c = (np.arange(n_mu) + 0.5) / n_mu * 2.0 - 1.0
    b1 = np.clip(np.digitize(k1, edges) - 1, 0, nk - 1)
    b2 = np.clip(np.digitize(k2, edges) - 1, 0, nk - 1)
    b3 = np.clip(np.digitize(k3, edges) - 1, 0, nk - 1)
    bm = np.clip(((mu + 1.0) / 2.0 * n_mu).astype(int), 0, n_mu - 1)
    tbin = torch.as_tensor((b1 * nk + b2) * n_mu + bm, dtype=torch.long)
    nbins = nk * nk * n_mu
    cnt = torch.bincount(tbin, minlength=nbins).double().reshape(nk, nk, n_mu).numpy()

    # 3D cone mask & A3 factor
    use_cone = (
        cone_mode != "none"
        and nz > 1
        and sampling_z is not None
        and energy is not None
        and semiangle_mrad is not None
    )
    geom_ratio = np.ones_like(k1)
    if use_cone:
        qz = np.fft.fftfreq(nz, d=sampling_z)
        dqz = 1.0 / (nz * sampling_z)
        if cone_mode == "cone":
            Q_k = missing_cone_cutoff(kr, energy, semiangle_mrad)
            mask_3d = (np.abs(qz)[:, None, None] <= Q_k[None] + 1e-12).astype(np.float64)
            M_k = np.minimum(np.floor(Q_k.ravel() / dqz + 1e-6).astype(int), (nz - 1) // 2)
            A3, A2 = _cone_overlap_A3(M_k, i1, i2, i3)
            geom_ratio = A3 / np.sqrt(np.maximum(A2[i1] * A2[i2] * A2[i3], 1.0))
        elif cone_mode == "cylinder":
            Q_cyl = float(missing_cone_cutoff(k_lo, energy, semiangle_mrad))
            mask_3d = (np.abs(qz)[:, None, None] <= Q_cyl + 1e-12).astype(np.float64)
        else:
            raise ValueError(f"unknown cone_mode {cone_mode!r}")
    else:
        mask_3d = None

    # Pass 1: 3D-cone-filtered 2D tile spectra -> mean radial PSD P(k)
    F2_list = []
    P_mean = np.zeros((tile_px, tile_px), dtype=np.float64)
    for y, x in corners:
        sub = vol[:, y : y + tile_px, x : x + tile_px]
        sub = sub - sub.mean(axis=(1, 2), keepdims=True)
        if mask_3d is not None:
            F3 = np.fft.fftn(sub * wz[:, None, None] * w2[None], axes=(0, 1, 2))
            F2 = np.fft.ifft(F3 * mask_3d, axis=0)
        else:
            F2 = np.fft.fft2(sub * w2[None], axes=(1, 2))
        P_mean += (np.abs(F2) ** 2).mean(axis=0)
        F2_list.append(F2)
    P_mean /= len(corners)

    kr_flat = kr.ravel()
    n_kr = int(math.ceil(kr_flat.max() / 0.01)) + 2
    kb_r = np.clip((kr_flat / 0.01).astype(int), 0, n_kr - 1)
    Pr = (
        np.bincount(kb_r, weights=P_mean.ravel(), minlength=n_kr)
        / np.maximum(np.bincount(kb_r, minlength=n_kr), 1)
    )[kb_r]
    m_env = (kr_flat >= k_lo) & (kr_flat <= k_hi) & (Pr > 0)
    c_env = np.polyfit(kr_flat[m_env] ** 2, np.log(Pr[m_env]), 1)
    S_r = Pr / np.exp(c_env[0] * kr_flat**2 + c_env[1])

    # Pass 2: inverse-variance-weighted (bicoherence) bispectrum (Re, plus oriented Im chirality check)
    w_t = torch.as_tensor(
        1.0 / np.maximum(np.sqrt(Pr[i1] * Pr[i2] * Pr[i3]) * geom_ratio, 1e-30), dtype=torch.float64
    )
    # Sign of 2D cross product k1 x k2 flips under (k1, k2) -> (-k1, -k2), preserving nonzero chiral Im[B]
    cross_sign = np.sign(
        ky.ravel()[i1] * kx.ravel()[i2] - kx.ravel()[i1] * ky.ravel()[i2]
    )
    cs_t = torch.as_tensor(cross_sign, dtype=torch.float64)
    i1_t, i2_t, i3_t = torch.as_tensor(i1), torch.as_tensor(i2), torch.as_tensor(i3)

    if split_halves is None:
        groups = [np.ones(len(corners), dtype=bool)]
    else:
        h = np.asarray(split_halves, dtype=bool)
        groups = [np.ones(len(corners), dtype=bool), h, ~h]

    B_re_list = [torch.zeros(nbins, dtype=torch.float64) for _ in groups]
    B_im_list = [torch.zeros(nbins, dtype=torch.float64) for _ in groups]
    for ti, F2 in enumerate(F2_list):
        Ft = torch.as_tensor(F2.reshape(nz, -1))
        tr = (Ft[:, i1_t] * Ft[:, i2_t] * Ft[:, i3_t].conj()).mean(dim=0)
        tr_re = tr.real * w_t
        tr_im = tr.imag * cs_t * w_t
        for gi, gmask in enumerate(groups):
            if gmask[ti]:
                B_re_list[gi].index_add_(0, tbin, tr_re)
                B_im_list[gi].index_add_(0, tbin, tr_im)

    def bin_mean(vals):
        s = torch.zeros(nbins, dtype=torch.float64).index_add_(
            0, tbin, torch.as_tensor(vals, dtype=torch.float64)
        )
        return (s / torch.as_tensor(cnt.ravel()).clamp(min=1)).reshape(nk, nk, n_mu).numpy()

    m = cnt > 10
    c = cnt[m]
    inv_s = 1.0 / np.sqrt(np.maximum(S_r[i1] * S_r[i2] * S_r[i3], 1e-30))
    if subtract_mode == "two_point":
        M = np.stack(
            [bin_mean(inv_s)[m], bin_mean((S_r[i1] + S_r[i2] + S_r[i3]) * inv_s)[m]], axis=1
        )
    elif subtract_mode == "additive":
        cols = [bin_mean(inv_s)[m]]
        for j in range(nk):
            ind = ((b1 == j).astype(float) + (b2 == j).astype(float) + (b3 == j).astype(float)) * inv_s
            cols.append(bin_mean(ind)[m])
        M = np.stack(cols, axis=1)
    else:
        raise ValueError(f"subtract_mode must be 'two_point' or 'additive', got {subtract_mode!r}")

    if r is None:
        r = np.arange(1.0, 5.1, 0.1)
    r = np.asarray(r, dtype=np.float64)
    if theta_deg is None:
        theta_deg = np.arange(0.0, 181.0, 2.0)
    theta_deg = np.asarray(theta_deg, dtype=np.float64)
    ct = np.cos(np.deg2rad(theta_deg))
    W3 = bin_mean(np.sinc(k3 / k_hi))
    Wk = np.sinc(kc / k_hi) * kc**2 * (kc[1] - kc[0])

    def solve_one(b_re, b_im, n_t):
        B_re = (b_re.reshape(nk, nk, n_mu).numpy() / np.maximum(cnt, 1.0)) / max(n_t, 1)
        B_im = (b_im.reshape(nk, nk, n_mu).numpy() / np.maximum(cnt, 1.0)) / max(n_t, 1)
        coef = np.linalg.lstsq(M * np.sqrt(c)[:, None], B_re[m] * np.sqrt(c), rcond=None)[0]
        Q = np.zeros_like(B_re)
        Q[m] = B_re[m] - M @ coef
        imag_frac = float(
            np.sqrt(np.sum(c * B_im[m] ** 2)) / max(np.sqrt(np.sum(c * B_re[m] ** 2)), 1e-30)
        )
        Qw = Q * W3
        Qw = Qw + np.transpose(Qw, (1, 0, 2)) * (1.0 - np.eye(nk))[:, :, None]
        zeta = np.zeros((r.size, r.size, theta_deg.size), dtype=np.float64)
        for ell in range(l_max + 1):
            Ql = (2 * ell + 1) / n_mu * np.tensordot(Qw, eval_legendre(ell, mu_c), axes=([2], [0]))
            J = spherical_jn(ell, 2.0 * np.pi * r[:, None] * kc[None]) * Wk[None]
            zeta += (
                ((4.0 * np.pi) ** 2 * ((-1) ** ell) * (J @ Ql @ J.T))[:, :, None]
                * eval_legendre(ell, ct)[None, None]
            )
        return B_re, Q, zeta, imag_frac

    B_full, Q_full, zeta_full, imag_frac = solve_one(B_re_list[0], B_im_list[0], len(corners))
    out = dict(
        r=r,
        theta_deg=theta_deg,
        kc=kc,
        mu_c=mu_c,
        B=B_full,
        Q=Q_full,
        zeta=zeta_full,
        imag_fraction=imag_frac,
        counts=cnt,
    )
    if split_halves is not None:
        _, Q0, z0, _ = solve_one(B_re_list[1], B_im_list[1], int(groups[1].sum()))
        _, Q1, z1, _ = solve_one(B_re_list[2], B_im_list[2], int(groups[2].sum()))
        out["Q_half_corr"] = float(np.corrcoef(Q0[m], Q1[m])[0, 1])
        out["Q_half_snr"] = float(
            np.std(0.5 * (Q0[m] + Q1[m])) / max(0.5 * np.std(Q0[m] - Q1[m]), 1e-30)
        )
        t_sel = theta_deg >= 20.0
        z0s, z1s = z0[:, :, t_sel], z1[:, :, t_sel]
        out["zeta_half_corr"] = float(np.corrcoef(z0s.ravel(), z1s.ravel())[0, 1])
        out["zeta_half_snr"] = float(
            np.std(0.5 * (z0s + z1s)) / max(0.5 * np.std(z0s - z1s), 1e-30)
        )
        out["zeta_halves"] = (z0, z1)
    return out


# ------------------------------------------------------------------ 3D volume PADF (AET / tomography)


def volume_padf_3d(
    volume,
    sampling: float,
    window_radius: float | None = None,
    centers=None,
    l_max: int = 24,
    l_min: int = 2,
    q_min: float = 0.1,
    q_max: float | None = None,
    dq: float | None = None,
    missing_wedge_deg: float | None = None,
    missing_wedge_axis: int = 0,
    fq=None,
    damping: float | None = 0.6,
    r_max: float = 8.0,
    r_step: float = 0.1,
    remove_self: bool = True,
    order_taper: bool = True,
    ridge: float = 1e-3,
):
    """
    Direct 3D PDF and PADF Theta(r, r', theta) from a 3D reconstruction volume
    (e.g. atomic electron tomography).

    Computes 3D power spectra |FFT3(W * V)|^2 of spherical Hann-windowed
    subvolumes, projects onto even spherical harmonics Y_lm on each radial
    shell q (via least squares when missing_wedge_deg is given), forms the
    rotational invariants B_l(q, q') = (4 pi / (2l + 1)) sum_m conj(I_lm(q)) I_lm(q'),
    and applies the spherical Bessel transform to real space (matching
    quantem.diffraction.padf conventions).
    """
    vol = np.asarray(volume, dtype=np.float64)
    shape = vol.shape
    if vol.ndim != 3:
        raise ValueError(f"volume must be 3D, got shape {shape}")

    if window_radius is None:
        sub_n = min(shape)
        win_rad_px = 0.5 * sub_n
    else:
        win_rad_px = window_radius / sampling
        sub_n = min(min(shape), int(2 * math.ceil(win_rad_px)) + 2)
    if centers is None:
        centers = [(shape[0] // 2, shape[1] // 2, shape[2] // 2)]
    centers = list(centers)

    # Spherical Hann window on (sub_n, sub_n, sub_n)
    c = np.arange(sub_n) - 0.5 * (sub_n - 1)
    rr = np.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
    W3 = np.where(rr < win_rad_px, np.cos(0.5 * np.pi * rr / win_rad_px) ** 2, 0.0)
    W3 = W3 / math.sqrt(float(np.mean(W3**2)))

    f1 = np.fft.fftfreq(sub_n, d=sampling)
    qz, qy, qx = np.meshgrid(f1, f1, f1, indexing="ij")
    qr = np.sqrt(qz**2 + qy**2 + qx**2)
    q_lim = min(float(qr.max()), 0.5 / sampling) if q_max is None else float(q_max)
    dq_val = (1.0 / (sub_n * sampling)) if dq is None else float(dq)
    n_q = max(2, int(round(q_lim / dq_val)))
    q = (np.arange(n_q, dtype=np.float64) + 0.5) * dq_val
    q_bin = np.floor(qr / dq_val).astype(np.int64)

    # Polar/azimuthal angles in 3D q-space; missing wedge masks |q_axis| / |q| > sin(theta_max)
    q_axes = [qz, qy, qx]
    q_w = q_axes[missing_wedge_axis]
    other = [q_axes[i] for i in range(3) if i != missing_wedge_axis]
    cos_theta = np.divide(q_w, qr, out=np.zeros_like(qr), where=qr > 0)
    theta_q = np.arccos(np.clip(cos_theta, -1.0, 1.0))
    phi_q = np.arctan2(other[0], other[1])

    measured = np.ones_like(qr, dtype=bool)
    if missing_wedge_deg is not None:
        # Tilt range +- missing_wedge_deg -> missing cone around beam axis with |cos_theta| > sin(max_tilt)
        max_cos = math.sin(math.radians(float(missing_wedge_deg)))
        measured = np.abs(cos_theta) <= max_cos

    l_values = np.arange(0, l_max + 1, 2)
    lm_pairs = [(int(ell), m) for ell in l_values for m in range(-int(ell), int(ell) + 1)]
    n_lm = len(lm_pairs)
    l_slices = []
    pos = 0
    for ell in l_values:
        sz = 2 * int(ell) + 1
        l_slices.append((pos, pos + sz))
        pos += sz

    # Precompute Y_lm on each shell inside [q_min, q_lim] (vectorized over all (l, m))
    ell_arr = np.array([e for e, _ in lm_pairs], dtype=np.int64)[:, None]
    m_arr = np.array([m for _, m in lm_pairs], dtype=np.int64)[:, None]
    shell_ops = {}
    for iq in range(n_q):
        if q[iq] < q_min or q[iq] > q_lim:
            continue
        sel = (q_bin == iq) & measured
        n_pts = int(sel.sum())
        if n_pts < 4:
            continue
        th = theta_q[sel][None, :]
        ph = phi_q[sel][None, :]
        Y = sph_harm_y(ell_arr, m_arr, th, ph).T  # (n_pts, n_lm)
        if missing_wedge_deg is None:
            shell_ops[iq] = (sel, (4.0 * np.pi / n_pts) * np.conj(Y).T)
        else:
            YtY = np.conj(Y).T @ Y
            reg = ridge * float(np.trace(YtY).real) / n_lm * np.eye(n_lm)
            shell_ops[iq] = (sel, np.linalg.solve(YtY + reg, np.conj(Y).T))

    f2 = np.ones(n_q, dtype=np.float64) if fq is None else np.asarray(fq(q) if callable(fq) else fq, dtype=np.float64) ** 2

    # Accumulate B_l(q, q') and I_0(q) across subvolumes
    B_all = np.zeros((len(l_values), n_q, n_q), dtype=np.float64)
    I0_sum = np.zeros(n_q, dtype=np.float64)
    half = sub_n // 2
    n_used = 0
    for cz, cy, cx in centers:
        z0, y0, x0 = int(cz) - half, int(cy) - half, int(cx) - half
        if z0 < 0 or y0 < 0 or x0 < 0 or z0 + sub_n > shape[0] or y0 + sub_n > shape[1] or x0 + sub_n > shape[2]:
            continue
        sub = vol[z0 : z0 + sub_n, y0 : y0 + sub_n, x0 : x0 + sub_n]
        sub = (sub - float((sub * W3).sum() / W3.sum())) * W3
        P = np.abs(np.fft.fftn(sub)) ** 2
        Ilm = np.zeros((n_lm, n_q), dtype=np.complex128)
        for iq, (sel, op) in shell_ops.items():
            Ilm[:, iq] = op @ P[sel] / max(f2[iq], 1e-30)
        I0_sum += Ilm[0].real / math.sqrt(4.0 * np.pi)
        for li, (a0, a1) in enumerate(l_slices):
            ell = int(l_values[li])
            block = Ilm[a0:a1]  # (2l+1, n_q)
            B_all[li] += (4.0 * np.pi / (2 * ell + 1)) * np.real(np.conj(block).T @ block)
        n_used += 1

    if n_used == 0:
        raise ValueError("no subvolumes fit inside volume bounds")
    B_all /= n_used
    I0 = I0_sum / n_used

    # Radial window & damping (matching padf.py conventions)
    taper_lo = min(0.1, 0.2 * (q_lim - q_min))
    taper_hi = min(0.25, 0.2 * (q_lim - q_min))
    win = np.ones(n_q, dtype=np.float64)
    win[(q < q_min) | (q > q_lim)] = 0.0
    if taper_lo > 0:
        rm = (q >= q_min) & (q < q_min + taper_lo)
        win[rm] *= np.sin(0.5 * np.pi * (q[rm] - q_min) / taper_lo) ** 2
    if taper_hi > 0:
        rm = (q > q_lim - taper_hi) & (q <= q_lim)
        win[rm] *= np.cos(0.5 * np.pi * (q[rm] - (q_lim - taper_hi)) / taper_hi) ** 2
    weight = win * (np.exp(-((q / (damping * q_lim)) ** 2)) if damping else 1.0)

    # Normalize by plateau intensity
    plat = win == 1.0
    scale = float(I0[plat].mean() if plat.any() else (I0 * win).sum() / max(win.sum(), 1e-30))
    I0_norm = I0 / max(scale, 1e-30)
    keep_l = l_values >= int(l_min)
    B_l = B_all[keep_l] / max(scale**2, 1e-30)  # even l >= l_min (l_min=4 removes uniaxial missing-wedge elongation)
    l_even = l_values[keep_l]

    # Spherical Bessel transforms q -> r
    r = np.arange(0.0, r_max + 0.5 * r_step, r_step)
    w_q = q**2 * dq_val * weight
    K0 = spherical_jn(0, 2.0 * np.pi * np.outer(r, q)) * w_q[None]
    pdf = 4.0 * np.pi * (K0 @ (I0_norm - 1.0))

    G = torch.zeros((len(l_even), r.size, r.size), dtype=torch.float64)
    for ki, ell in enumerate(l_even):
        K = torch.from_numpy(spherical_jn(int(ell), 2.0 * np.pi * np.outer(r, q)) * w_q[None])
        G[ki] = 2.0 * np.pi * (4.0 * np.pi) ** 3 * (K @ torch.from_numpy(B_l[ki]) @ K.T)

    # Self-term removal matching PairAngleDistributionFunction._self_term
    Theta_self = None
    G_self = None
    if remove_self:
        u = np.arange(0.05, r[-1] + 1.0, 0.1)
        du = u[1] - u[0]
        ir, jr = (torch.as_tensor(x) for x in np.nonzero(np.abs(np.subtract.outer(r, r)) <= 0.5))
        images = []
        for ell in l_even:
            Kr = spherical_jn(int(ell), 2.0 * np.pi * np.outer(q, u)) * (u**2 * du)[None]
            K = spherical_jn(int(ell), 2.0 * np.pi * np.outer(r, q)) * w_q[None]
            images.append(torch.from_numpy(K @ Kr))
        AtA = torch.zeros((u.size, u.size), dtype=torch.float64)
        Atb = torch.zeros(u.size, dtype=torch.float64)
        for ki, (ell, A) in enumerate(zip(l_even, images)):
            rows = float(2 * int(ell) + 1) * A[ir] * A[jr]
            AtA += rows.T @ rows
            Atb += rows.T @ G[ki][ir, jr]
        damp = 1e-2 * torch.trace(AtA) / u.size * torch.eye(u.size, dtype=torch.float64)
        h = torch.linalg.solve(AtA + damp, Atb)
        G_self = torch.stack(
            [float(2 * int(ell) + 1) * (A * h) @ A.T for ell, A in zip(l_even, images)]
        )
        A0 = torch.from_numpy(
            K0 @ (spherical_jn(0, 2.0 * np.pi * np.outer(q, u)) * (u**2 * du)[None])
        )
        G0_self = ((A0 * h) @ A0.T).numpy()
        G = G - G_self
        theta_deg = np.arange(0.0, 181.0, 1.0)
        Theta = _legendre_sum(G, l_even, theta_deg, order_taper)
        Theta_self = _legendre_sum(G_self, l_even, theta_deg, order_taper) + G0_self[:, :, None]
    else:
        theta_deg = np.arange(0.0, 181.0, 1.0)
        Theta = _legendre_sum(G, l_even, theta_deg, order_taper)

    return dict(
        r=r,
        theta_deg=theta_deg,
        q=q,
        dq=dq_val,
        weight=weight,
        l_values=l_even,
        I0=I0_norm,
        pdf=pdf,
        B=B_l,
        G=G.numpy(),
        Theta=Theta,
        Theta_self=Theta_self,
        n_subvolumes=n_used,
    )


def model_padf_3d(positions, padf_3d: dict, remove_self: bool = True, order_taper: bool = True):
    """
    Atomic-model reference Theta(r, r', theta) matched to the exact q grid,
    radial weight, l_values, and r grid of volume_padf_3d().
    """
    clusters = (
        [positions]
        if isinstance(positions, (np.ndarray, torch.Tensor)) and positions.ndim == 2
        else list(positions)
    )
    r = padf_3d["r"]
    q = padf_3d["q"]
    dq = padf_3d["dq"]
    weight = padf_3d["weight"]
    l_even = padf_3d["l_values"]
    theta_deg = padf_3d["theta_deg"]
    dr = float(r[1] - r[0])
    r_model = np.arange(0.0, r[-1] + 2.0, dr)
    H = _cluster_power_sphere(clusters, r_model, l_even)
    w_q = q**2 * dq * weight
    G = torch.zeros((len(l_even), r.size, r.size), dtype=torch.float64)
    for ki, ell in enumerate(l_even):
        Kr = torch.from_numpy(
            spherical_jn(int(ell), 2.0 * np.pi * np.outer(q, r_model)) * (r_model**2 * dr)[None]
        )
        B = 4.0 * np.pi * (Kr @ H[ki] @ Kr.T)
        K = torch.from_numpy(spherical_jn(int(ell), 2.0 * np.pi * np.outer(r, q)) * w_q[None])
        G[ki] = 2.0 * np.pi * (4.0 * np.pi) ** 3 * (K @ B @ K.T)
    if remove_self:
        u = np.arange(0.05, r[-1] + 1.0, 0.1)
        du = u[1] - u[0]
        ir, jr = (torch.as_tensor(x) for x in np.nonzero(np.abs(np.subtract.outer(r, r)) <= 0.5))
        images = [
            torch.from_numpy(
                (spherical_jn(int(ell), 2.0 * np.pi * np.outer(r, q)) * w_q[None])
                @ (spherical_jn(int(ell), 2.0 * np.pi * np.outer(q, u)) * (u**2 * du)[None])
            )
            for ell in l_even
        ]
        AtA = torch.zeros((u.size, u.size), dtype=torch.float64)
        Atb = torch.zeros(u.size, dtype=torch.float64)
        for ki, (ell, A) in enumerate(zip(l_even, images)):
            rows = float(2 * int(ell) + 1) * A[ir] * A[jr]
            AtA += rows.T @ rows
            Atb += rows.T @ G[ki][ir, jr]
        damp = 1e-2 * torch.trace(AtA) / u.size * torch.eye(u.size, dtype=torch.float64)
        h = torch.linalg.solve(AtA + damp, Atb)
        G_self = torch.stack(
            [float(2 * int(ell) + 1) * (A * h) @ A.T for ell, A in zip(l_even, images)]
        )
        G = G - G_self
    return _legendre_sum(G, l_even, theta_deg, order_taper)
