"""
Real-space pair angle distribution: three-body correlations of 2D slices of
3D reconstructions, such as the potential slices of a ptychographic
reconstruction.

A reconstruction slice at depth z0 resolves the potential well in the plane
(sigma_xy, 0.25 to 1 A) and poorly along the beam (sigma_z, 10 to 40 A). We
model it as the 3D density D(r) = sum_i f_i b(r - r_i) of atoms blurred by an
isotropic blob b of width sigma_xy, averaged over depth with a weight G of
width sigma_d = sqrt(sigma_z^2 - sigma_xy^2):

    S(x) = int G(z - z0) D(x, z) dz.

For Gaussian atoms this is exact: each atom adds a 2D Gaussian of width
sigma_xy, weighted by a Gaussian of width sigma_z in depth (render_slice).

The pair and triple correlations of the slice fluctuations dS = S - <S>,

    kappa2(rho)        = < dS(x) dS(x + rho) >
    kappa3(rho1, rho2) = < dS(x) dS(x + rho1) dS(x + rho2) >,

are projections of the 3D cumulants of D over the out-of-plane components of
the vectors, weighted by the depth correlations of G:

    kappa2(rho)        = int W2(z) K2(rho, z) dz
    kappa3(rho1, rho2) = int int W3(z1, z2) K3((rho1, z1), (rho2, z2)) dz1 dz2,

with W2 = N(0, 2 sigma_d^2) and W3 = N(0, sigma_d^2 [[2, 1], [1, 2]]). The 3D
cumulants vanish once the atoms are uncorrelated, so these integrals are short
even when the slice averages tens of A of material. A thin slice (sigma_d = 0)
is a section through the 3D cumulants, a thick one a projection; both are
inverted for the same 3D functions (deproject).

No atoms are located: the correlations are those of the slice values. Every
pixel x is a root. On two rings around it, of radii rho1 and rho2, the slice
is expanded in angle, c_m(x, rho) = (1 / 2 pi) int exp(-i m phi)
dS(x + rho e_phi) dphi (ring harmonics, exact for a band-limited image through
the Bessel kernels i^m J_m(2 pi k rho) exp(-i m psi_k) in Fourier space). The
product of the root value dS(x) with the coefficients of the two rings,
averaged over all pixels of all slices, is the triple correlation as an
angular Fourier series:

    T_m(rho1, rho2) = < dS(x) c_m(x, rho1) conj(c_m(x, rho2)) >,

and kappa3(rho1, rho2, dphi) = sum_m T_m exp(i m dphi). The bond angle is not
folded: the root is a third point, so a 109.5 deg bond angle and its
supplement 70.5 deg are told apart (both even and odd orders survive).

With the 3D cumulant expanded in Legendre polynomials of the angle between its
two vectors, K3(u, v) = sum_l H_l(r1, r2) P_l(cos theta), the addition theorem
gives each measured order m as a sum over l >= m,

    T_m(rho1, rho2) = sum_l int int W3(z1, z2) H_l(r1, r2)
                      S_l^m(z1 / r1) S_l^m(z2 / r2) dz1 dz2,

with S_l^m the Schmidt semi-normalized associated Legendre functions and
r = sqrt(rho^2 + z^2) (TripleProjection). deproject solves this linear system
for H_l by preconditioned conjugate gradients, and the pair term by least
squares.

Both ring points can fall on the same atom. In 3D this is a narrow ridge,
N3(u - v; s) a(|u + v| / 2) with s = sqrt(2) sigma_xy, which no truncated
Legendre series can follow, so it is fitted as a separate term: its depth
integral is the in-plane Gaussian of width s, whose angular orders are known,
times a radial amplitude. The root can also sit on the same atom as one ring
point; by the symmetry of the third moment these terms carry the same
amplitude, so the ridge fit sets them too, and one more scalar covers all three
points on one atom (SameAtomTerms). The self peak of the pair term at r = 0
has the known shape of two blurs, and its height is fitted. With these terms
modeled, nothing is cut: g2 and g3 at small r are what the data give for
distinct atoms.

The deprojection needs the depth resolution: a factor of two off distorts g3
by more than its own contrast. The slices give it: atoms keep a core distance,
so the 3D g2 between the self peak and the first neighbors is zero, and only
the right depth weight deprojects the slice pair correlation that way
(estimate_depth).

The three-body distribution of distinct atoms then follows from the cumulants,

    g3(u, v) = 1 + h2(u) + h2(v) + h2(u - v) + K3(u, v) / <D>^3,

with h2 = g2 - 1: the rooted three-body distribution g3(r, r', theta) at the
in-plane resolution, the density of atom pairs at distances r and r' from a
root atom with angle theta between them, relative to an ideal gas
(atom_correlations computes it from atomic coordinates).
"""

import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import ive, jv

# ---------------------------------------------------------------- rendering


def render_slice(
    positions,
    shape: tuple[int, int],
    sampling: float,
    z0: float,
    sigma_xy: float,
    sigma_z: float,
    weights=None,
    cell_z: float | None = None,
    device: str | None = None,
    batch_size: int = 8192,
):
    """
    Pseudo-reconstruction slice: atoms as 2D Gaussians of width sigma_xy (A),
    each weighted by a Gaussian of width sigma_z (A) in its depth from z0.

    This is the depth average, with a Gaussian of width
    sqrt(sigma_z^2 - sigma_xy^2), of 3D Gaussian atoms of width sigma_xy, so
    sigma_z = sigma_xy is a thin section through the atoms. Both Gaussians
    have unit integral, so the slice is in units of weight per A^3 and its
    mean is the weighted atomic density.

    positions : (N, 3) positions (A), (row, col, depth). The image is periodic
        with period shape * sampling along rows and columns.
    shape : (rows, cols) of the image.
    sampling : pixel size (A).
    weights : (N,) scattering weight per atom, default 1.
    cell_z : period along the beam (A), for periodic cells; None for no wrap.
    Returns the (rows, cols) float64 slice as a torch tensor.
    """
    pos = torch.as_tensor(np.asarray(positions), dtype=torch.float64)
    w = (
        torch.ones(pos.shape[0], dtype=torch.float64)
        if weights is None
        else torch.as_tensor(np.asarray(weights), dtype=torch.float64)
    )
    dz = pos[:, 2] - z0
    if cell_z is not None:
        dz = dz - torch.round(dz / cell_z) * cell_z
        depth = sum(_gauss(dz + n * cell_z, sigma_z) for n in (-2, -1, 0, 1, 2))
    else:
        depth = _gauss(dz, sigma_z)
    a = w * depth
    keep = a > a.max() * 1e-12
    pos, a = pos[keep], a[keep]
    kr = torch.fft.fftfreq(shape[0], d=sampling, dtype=torch.float64)
    kc = torch.fft.fftfreq(shape[1], d=sampling, dtype=torch.float64)
    F = torch.zeros(shape, dtype=torch.complex128)
    for start in range(0, pos.shape[0], batch_size):  # separable nonuniform DFT
        p, aa = pos[start : start + batch_size], a[start : start + batch_size]
        er = torch.exp(-2j * np.pi * kr[None, :] * p[:, 0:1])  # (B, rows)
        ec = torch.exp(-2j * np.pi * kc[None, :] * p[:, 1:2])  # (B, cols)
        F += (er * aa[:, None]).T @ ec
    k2 = kr[:, None] ** 2 + kc[None, :] ** 2
    F *= torch.exp(-2 * np.pi**2 * sigma_xy**2 * k2)
    return torch.fft.ifft2(F).real / sampling**2


def _gauss(x, sigma):
    return torch.exp(-0.5 * (x / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


# ---------------------------------------------------------------- Legendre


def _schmidt_legendre(x, l_max: int):
    """
    Schmidt semi-normalized associated Legendre functions
    S_l^m(x) = sqrt((l - m)! / (l + m)!) P_l^m(x), without the Condon-Shortley
    phase, as a (l_max + 1, l_max + 1, *x.shape) tensor indexed [l, m] (zero
    for m > l). With them P_l(cos g) = sum_m (2 - delta_m0) S_l^m(x1) S_l^m(x2)
    cos(m dphi).
    """
    x = torch.as_tensor(x)
    s = torch.sqrt(torch.clamp(1 - x * x, min=0.0))
    out = torch.zeros((l_max + 1, l_max + 1, *x.shape), dtype=x.dtype, device=x.device)
    smm = torch.ones_like(x)
    for m in range(l_max + 1):
        if m > 0:
            smm = smm * s * math.sqrt((2 * m - 1) / (2 * m))
        out[m, m] = smm
        if m + 1 <= l_max:
            out[m + 1, m] = math.sqrt(2 * m + 1) * x * smm
        for ell in range(m + 2, l_max + 1):
            out[ell, m] = (
                (2 * ell - 1) * x * out[ell - 1, m]
                - math.sqrt((ell + m - 1) * (ell - m - 1)) * out[ell - 2, m]
            ) / math.sqrt((ell + m) * (ell - m))
    return out


def _legendre(x, l_max: int):
    """Legendre polynomials P_l(x), (l_max + 1, *x.shape)."""
    x = torch.as_tensor(x)
    out = torch.zeros((l_max + 1, *x.shape), dtype=x.dtype, device=x.device)
    out[0] = 1.0
    if l_max > 0:
        out[1] = x
    for ell in range(2, l_max + 1):
        out[ell] = ((2 * ell - 1) * x * out[ell - 1] - (ell - 1) * out[ell - 2]) / ell
    return out


def _order_taper(l_max: int):
    """cos^2 taper of the orders, 1 at l = 0 and 0 just past l_max."""
    ell = np.arange(l_max + 1)
    return np.cos(0.5 * np.pi * ell / (l_max + 1)) ** 2


# ---------------------------------------------------------------- analysis


class RealSpacePADF:
    """
    Pair and three-body correlations of 2D reconstruction slices, and their
    3D deprojection.

    Parameters
    ----------
    images : (rows, cols) array or tensor, or a list of them
        Slices, all with the same pixel size. Their statistics are summed, so
        several slices of one reconstruction (or several reconstructions) can
        be combined.
    sampling : float
        Pixel size (A).
    r_max : float
        Largest ring radius (A) of the three-body correlation, the radius of
        the moving kernel. Choose it a few A past the largest distance of
        interest: deproject needs the correlations out to where they vanish.
    r_step : float
        Radial step (A) of the rings and of the 3D grid.
    r_max_pair : float or None
        Largest radius (A) of the pair correlation, default 2 r_max, which
        covers the third side of every triangle with two sides up to r_max.
    m_max : int
        Largest angular order of the ring harmonics.
    periodic : bool
        True for periodic images (simulations). For False the image is padded
        with its mean and only roots at least r_max_pair from the edge count.
    roots : (rows, cols) array or None
        Weight of each pixel as a root, such as a mask of one region; it is
        multiplied by the edge mask. Default 1 everywhere.
    mean : float or None
        Mean of the slice density, which normalizes g2 and g3. Default the mean
        of the images; give it when the reconstruction has lost its mean (high
        pass filtering).
    device : torch device for the FFTs and products.
    """

    def __init__(
        self,
        images,
        sampling: float,
        r_max: float = 12.0,
        r_step: float = 0.1,
        r_max_pair: float | None = None,
        m_max: int = 40,
        periodic: bool = True,
        roots=None,
        mean: float | None = None,
        device: str | None = None,
    ):
        if isinstance(images, (np.ndarray, torch.Tensor)) and np.ndim(images) == 2:
            images = [images]
        self.sampling = float(sampling)
        self.r_step = float(r_step)
        self.rho = np.arange(0, r_max + 0.5 * r_step, r_step)
        self.rho_pair = np.arange(
            0, (2 * r_max if r_max_pair is None else r_max_pair) + 0.5 * r_step, r_step
        )
        self.m_max = int(m_max)
        self.periodic = periodic
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        dtype = torch.float64 if self.device.type == "cpu" else torch.float32

        n_rho = self.rho.size
        complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        prepared, means = [], []
        sum_w = sum_w_pair = 0.0
        for image in images:
            image = torch.as_tensor(np.asarray(image), dtype=torch.float64)
            means.append(float(image.mean()))
            dS = image - image.mean()
            w = (
                torch.ones_like(dS)
                if roots is None
                else torch.as_tensor(roots, dtype=torch.float64)
            )
            w_pair = w.clone()
            if not periodic:
                pad = int(np.ceil(self.rho_pair[-1] / self.sampling)) + 1
                edge = _edge_distance(dS.shape) * self.sampling
                w = w * (edge >= self.rho[-1])
                w_pair = w_pair * (edge >= self.rho_pair[-1])
                dS = torch.nn.functional.pad(dS, (pad, pad, pad, pad))
                w = torch.nn.functional.pad(w, (pad, pad, pad, pad))
                w_pair = torch.nn.functional.pad(w_pair, (pad, pad, pad, pad))
            if w.sum() == 0:
                raise ValueError("no root pixels: the image is smaller than twice r_max")
            F = torch.fft.fft2(dS.to(self.device, complex_dtype))
            prepared.append(
                (
                    F,
                    self._kgrid(dS.shape),
                    (w * dS).to(self.device, dtype).reshape(-1),
                    (w_pair * dS).to(self.device, dtype).reshape(-1),
                )
            )
            sum_w += float(w.sum())
            sum_w_pair += float(w_pair.sum())

        self._bessel = {}
        T = torch.zeros((self.m_max + 1, n_rho, n_rho), dtype=torch.float64)
        for m in range(self.m_max + 1):
            for F, kgrid, wdS, _ in prepared:
                c = self._ring_harmonics(F, kgrid, self.rho, m)  # (n_rho, npix) complex
                cr, ci = c.real.to(dtype), c.imag.to(dtype)
                T[m] += ((cr * wdS) @ cr.T + (ci * wdS) @ ci.T).cpu().double()
        A = torch.zeros(self.rho_pair.size, dtype=torch.float64)
        for F, kgrid, _, wdS_pair in prepared:
            c0 = self._ring_harmonics(F, kgrid, self.rho_pair, 0).real.to(dtype)
            A += (c0 @ wdS_pair).cpu().double()
        self._bessel = {}
        self.n_images = len(means)
        self.triple = (T / sum_w).numpy()  # T_m(rho1, rho2), (m, rho, rho)
        self.triple = 0.5 * (self.triple + self.triple.transpose(0, 2, 1))
        self.pair = (A / max(sum_w_pair, 1e-300)).numpy()  # kappa2(rho)
        self.mean = float(np.mean(means)) if mean is None else float(mean)

    # ------------------------------------------------------------ ring harmonics

    def _kgrid(self, shape):
        kr = torch.fft.fftfreq(shape[0], d=self.sampling, dtype=torch.float64)
        kc = torch.fft.fftfreq(shape[1], d=self.sampling, dtype=torch.float64)
        KR, KC = torch.meshgrid(kr, kc, indexing="ij")
        psi = torch.atan2(KC, KR)
        unique, inverse = torch.unique((KR**2 + KC**2).reshape(-1), return_inverse=True)
        return shape, torch.sqrt(unique), inverse, psi

    def _ring_harmonics(self, F, kgrid, rho, m):
        """c_m(x, rho) for all pixels x: (n_rho, npix) complex."""
        shape, k_unique, inverse, psi = kgrid
        key = (tuple(shape), m, rho.size, float(rho[-1]))
        kernel = self._bessel.get(key)
        if kernel is None:  # keep one order at a time, on the device
            J = torch.from_numpy(jv(m, 2 * np.pi * np.outer(rho, k_unique.numpy())))
            phase = (1j**m) * torch.exp(-1j * m * psi)
            kernel = (J[:, inverse].reshape(rho.size, *shape) * phase[None]).to(F.device, F.dtype)
            self._bessel = {key: kernel}
        return torch.fft.ifft2(F[None] * kernel).reshape(rho.size, -1)

    # ------------------------------------------------------------ deprojection

    def deproject(
        self,
        sigma_z: float,
        sigma_xy: float = 0.0,
        l_max: int | None = None,
        r_max: float | None = None,
        ridge: float = 1e-6,
        n_iter: int = 400,
        tol: float = 1e-8,
        theta_step: float = 1.0,
        depth_step: float | None = None,
        verbose: bool = False,
    ):
        """
        Solve for the 3D pair and three-body correlations of the blurred density.

        sigma_z, sigma_xy : depth and in-plane resolution (A) of the slices (as
            Gaussian widths, see estimate_depth). The depth weight of the
            projection is sqrt(sigma_z^2 - sigma_xy^2); sigma_z = sigma_xy is
            a section. sigma_xy also sets the width of the self peak and of
            the same-atom terms (SameAtomTerms); 0 leaves them out.
        l_max : largest Legendre order of the angular part, default m_max.
        r_max : largest r of the output g3 (A), default the measured r_max
            minus 2 A (the outer rings constrain the inner solution).
        ridge : Tikhonov weight, relative to the largest diagonal element of
            the normal equations.
        n_iter, tol : conjugate-gradient iterations and relative tolerance.
        theta_step : angle step (deg) of the output g3.

        Stores r (A), theta_deg, g2 on r_pair (distinct atoms: self_peak, the
        fitted height of the self peak in the slice pair correlation, is
        subtracted), H (l, r, r) the Legendre coefficients
        of the 3D triple cumulant of distinct atoms, G (l, r, r) those of g3,
        g3 (r, r, theta), same_atom (the amplitude B on rho) and triple_self
        (c) of SameAtomTerms, and misfit (relative weighted residual of the
        triple data), and returns g3.
        """
        l_max = self.m_max if l_max is None else int(l_max)
        if l_max > self.m_max:
            raise ValueError(f"l_max = {l_max} exceeds the measured m_max = {self.m_max}")
        self.sigma_z, self.sigma_xy, self.l_max = sigma_z, sigma_xy, l_max
        sigma_d = math.sqrt(max(sigma_z**2 - sigma_xy**2, 0.0))
        self.sigma_depth = sigma_d
        dz = 0.5 * self.r_step if depth_step is None else depth_step

        # pair term: kappa2(rho) = int W2(z) K2(sqrt(rho^2 + z^2)) dz
        r_pair = self.rho_pair
        # each atom with itself adds exp(-rho^2 / 4 sigma_xy^2) to the slice
        # pair correlation at any depth weight; its height is fitted within
        # 4 sigma_xy, over a smooth background (c0 + c2 rho^2) from neighbors
        # projected from other depths, and it is removed before deprojecting
        pair = self.pair
        self.self_peak = 0.0
        if sigma_xy > 0:
            f = np.exp(-(r_pair**2) / (4 * sigma_xy**2))
            fit = r_pair <= 4 * sigma_xy
            A = np.stack([f, np.ones_like(f), r_pair**2], 1)[fit]
            self.self_peak = float(np.linalg.lstsq(A, pair[fit], rcond=None)[0][0])
            pair = pair - self.self_peak * f
        self.pair_3d = self._pair_solve(sigma_d, ridge, dz, pair)  # K2(r) of distinct atoms
        self.r_pair = r_pair
        self.g2 = 1.0 + self.pair_3d / self.mean**2

        # three-body term, rows weighted by sqrt(rho) (data weight rho1 rho2)
        rho = self.rho
        proj = TripleProjection(rho, sigma_d, l_max, dz, device=getattr(self, "device", None))
        self.n_depth_modes = proj.s.numel()
        cm = proj.cm
        sqw = torch.from_numpy(np.sqrt(np.maximum(rho, self.r_step)))
        wt = sqw[None, :, None] * sqw[None, None, :]
        data = torch.from_numpy(self.triple[: l_max + 1]) * wt
        same = SameAtomTerms(rho, sigma_xy, l_max) if sigma_xy > 0 else None
        n_h = (l_max + 1) * rho.size**2
        shape_h = (l_max + 1, rho.size, rho.size)

        w_row = np.maximum(rho, self.r_step)
        d_h = proj.diagonal(w_row).reshape(-1)
        scale = float(d_h.max())
        c_same = 1.0
        if same is not None:  # same-atom amplitudes scaled to the size of the H block
            d_s = same.diagonal(wt**2)
            c_same = math.sqrt(scale / float(d_s.max()))
            d_h = torch.cat([d_h, c_same**2 * d_s])
        lam = ridge * scale
        precond = 1.0 / (d_h + lam)

        def forward(v):
            out = proj.forward(v[:n_h].reshape(shape_h))
            if same is not None:
                out = out + same.forward(c_same * v[n_h:])
            return out * wt

        def adjoint(Y):
            Y = Y * wt
            out = proj.adjoint(Y).reshape(-1)
            if same is not None:
                out = torch.cat([out, c_same * same.adjoint(Y)])
            return out

        def normal(v):
            return adjoint(forward(v)) + lam * v

        # preconditioned conjugate gradients on the normal equations
        rhs = adjoint(data)
        v = torch.zeros_like(rhs)
        res = rhs.clone()
        z = precond * res
        p = z.clone()
        rz = float((res * z).sum())
        rz0 = rz
        for it in range(n_iter):
            Ap = normal(p)
            alpha = rz / float((p * Ap).sum())
            v += alpha * p
            res -= alpha * Ap
            z = precond * res
            rz_new = float((res * z).sum())
            if verbose and it % 50 == 0:
                print(f"cg {it}: residual {np.sqrt(rz_new / rz0):.2e}")
            if rz_new < tol**2 * rz0:
                break
            p = z + (rz_new / rz) * p
            rz = rz_new
        self.n_iter_used = it + 1
        self.misfit = float(
            torch.linalg.norm(cm[:, None, None].sqrt() * (forward(v) - data))
            / torch.linalg.norm(cm[:, None, None].sqrt() * data)
        )
        H = v[:n_h].reshape(shape_h).clone()
        H[1:, 0, :] = 0.0  # the angle is undefined at r = 0
        H[1:, :, 0] = 0.0
        self.H = H.numpy()
        b = None if same is None else (c_same * v[n_h:]).numpy()
        self.same_atom = None if b is None else b[:-1]
        self.triple_self = None if b is None else float(b[-1])

        r_out = rho[1 : int(round((rho[-1] - 2.0 if r_max is None else r_max) / self.r_step)) + 1]
        self.r = r_out
        idx = np.arange(1, r_out.size + 1)
        H_out = self.H[:, idx][:, :, idx] / self.mean**3
        G = _cumulant_legendre(r_out, self.r_pair, self.g2 - 1.0, l_max) + H_out
        return self._set_g3(G, theta_step)

    def _pair_solve(self, sigma_d, ridge=1e-6, dz=None, pair=None):
        """K2(r) on rho_pair from the slice pair correlation (default
        self.pair), by least squares."""
        r_pair = self.rho_pair
        dz = 0.5 * self.r_step if dz is None else dz
        z = _depth_grid(r_pair[-1], dz)
        w2 = _depth_weight_pair(z, sigma_d, dz)
        K2 = (
            _hat_matrix(np.sqrt(r_pair[:, None] ** 2 + z[None, :] ** 2), r_pair)
            * w2[None, :, None]
        ).sum(1)
        wt = np.maximum(r_pair, self.r_step)  # ring area weight
        AtA = K2.T @ (wt[:, None] * K2)
        AtA += ridge * np.trace(AtA) / AtA.shape[0] * np.eye(AtA.shape[0])
        pair = self.pair if pair is None else pair
        return np.linalg.solve(AtA, K2.T @ (wt * pair))

    def estimate_depth(
        self,
        sigma_xy: float,
        r_window: tuple[float, float] | None = None,
        sigma_range: tuple[float, float] = (0.1, 40.0),
        n_grid: int = 40,
    ):
        """
        Depth resolution of the slices (Gaussian width sigma_z, A) from their
        pair correlation. Atoms keep a core distance, so the 3D g2 between the
        self peak at r = 0 and the first neighbors is zero, and only the right
        depth weight deprojects it so: a thinner one leaves g2 > 0 there, a
        thicker one g2 < 0. In the window, g2 minus the best-fitting self peak
        (a Gaussian of width sqrt(2) sigma_xy) is minimized over sigma_z.

        r_window : (r_lo, r_hi) in A. Default 3 sigma_xy up to the first peak
            of g2 minus 3.5 widths of the blurred pair (sqrt(2) sigma_xy), at
            most 0.65 times the peak; the tail of the first peak biases thin
            slices if the window reaches it.
        Stores depth_criterion = (sigma_z grid, rms of g2 in the window) and
        returns sigma_z, refined between the grid points.
        """
        sig = np.exp(
            np.linspace(np.log(max(sigma_range[0], sigma_xy)), np.log(sigma_range[1]), n_grid)
        )
        r = self.rho_pair
        if r_window is None:
            g2 = (
                1.0
                + self._pair_solve(math.sqrt(max(sig[n_grid // 2] ** 2 - sigma_xy**2, 0.0)))
                / self.mean**2
            )
            peak = r[_first_peak(r, g2, 6 * sigma_xy)]
            r_window = (3 * sigma_xy, min(0.65 * peak, peak - 3.5 * math.sqrt(2.0) * sigma_xy))
        win = (r >= r_window[0]) & (r <= r_window[1])
        if win.sum() < 2:
            raise ValueError(f"empty core window {r_window}; give r_window")
        f = np.exp(-(r[win] ** 2) / (4 * sigma_xy**2))

        def criterion(sigma_z):
            y = (
                self._pair_solve(math.sqrt(max(sigma_z**2 - sigma_xy**2, 0.0)))[win] / self.mean**2
                + 1.0
            )
            y = y - f * (f @ y) / (f @ f)
            return float(np.sqrt(np.mean(y**2)))

        values = np.array([criterion(x) for x in sig])
        k = int(np.argmin(values))
        lo, hi = sig[max(k - 1, 0)], sig[min(k + 1, n_grid - 1)]
        fine = np.linspace(lo, hi, 21)
        fine_values = np.array([criterion(x) for x in fine])
        self.depth_criterion = (sig, values)
        self.depth_window = r_window
        return float(fine[int(np.argmin(fine_values))])

    def _set_g3(self, G, theta_step):
        self.G = G
        self.theta_deg = np.arange(0, 180 + 0.5 * theta_step, theta_step)
        self.g3 = _legendre_sum(G, self.theta_deg, _order_taper(G.shape[0] - 1))
        return self.g3

    # ------------------------------------------------------------ atomic models

    def model_correlation(
        self,
        positions,
        cell,
        weights=None,
        sigma: float | None = None,
        n_jitter: int = 4,
        max_roots: int | None = None,
        seed: int = 0,
        batch_size: int = 128,
        device: str | None = None,
    ):
        """
        g2 and g3 of an atomic model, processed like the last deproject() call:
        the atoms are blurred by Gaussians of width sigma (default sigma_xy),
        and g3 has the same r grid, orders and order taper. The blur is applied
        by averaging over n_jitter copies of the model with every atom moved by
        an independent Gaussian displacement of width sigma, which gives the
        pair and triple correlations of the blurred density exactly in the
        limit of many copies. Triplets with both vectors on the same atom are
        left out, as in deproject.

        positions : (N, 3) positions (A) in an orthorhombic periodic cell.
        cell : (3,) cell lengths (A).
        weights : (N,) scattering weight per atom, default 1.
        max_roots : use at most this many root atoms (random subset).
        Returns (g2, g3): g2 on r_pair, g3 on (r, r, theta_deg).
        """
        sigma = self.sigma_xy if sigma is None else sigma
        g2, G = atom_correlations(
            positions,
            cell,
            self.r_pair,
            self.r,
            self.l_max,
            weights=weights,
            sigma=sigma,
            n_jitter=n_jitter,
            max_roots=max_roots,
            seed=seed,
            batch_size=batch_size,
            device=device,
        )
        return g2, _legendre_sum(G, self.theta_deg, _order_taper(self.l_max))

    # ------------------------------------------------------------ plots

    def plot_g3(
        self,
        g3=None,
        g2=None,
        shell_g2=None,
        title=None,
        r_display_power: float = 1.0,
        r_max_display: float | None = None,
        vmax=None,
        axsize: tuple[float, float] = (4.5, 3.5),
        returnfig: bool = False,
    ):
        """
        Maps of g3 - 1 against the bond angle (y) and r' (x), one panel per
        volume, with r averaged over the first neighbor shell (shell_weights:
        the density of a third atom given a first neighbor, 1 far away), times
        r'^p for display (p = r_display_power). g2
        is drawn below each map on the same r axis, as r^p (g2 - 1), with the
        shell shaded.

        g3 : (Nr, Nr, Ntheta) array or a list of them, default self.g3.
        g2 : (Nr_pair,) pair distributions on r_pair, one or one per panel,
            default self.g2.
        shell_g2 : g2 that sets the shell and its weights for every panel,
            default the g2 of the first panel.
        vmax : color limit, shared, default the largest |value| of each map.
        """
        vols = [self.g3] if g3 is None else (list(g3) if isinstance(g3, (list, tuple)) else [g3])
        n = len(vols)
        titles = list(title) if isinstance(title, (list, tuple)) else [title] * n
        g2s = (
            [self.g2] * n
            if g2 is None
            else (list(g2) if isinstance(g2, (list, tuple)) else [g2] * n)
        )
        w = self.shell_weights(g2s[0] if shell_g2 is None else shell_g2)
        band = self.r[w > 0][[0, -1]]
        r, theta = self.r, self.theta_deg
        rs = r <= (r[-1] if r_max_display is None else r_max_display)
        p = (
            ""
            if r_display_power == 0
            else (r" r'" if r_display_power == 1 else rf" r'^{{{r_display_power:g}}}")
        )
        ys = [
            (np.interp(r[rs], self.rho_pair, np.asarray(g)) - 1.0) * r[rs] ** r_display_power
            for g in g2s
        ]
        y_lim = 1.1 * max(np.abs(y).max() for y in ys)
        fig, axs = plt.subplots(
            2,
            n,
            figsize=(axsize[0] * n, axsize[1] * 1.4),
            squeeze=False,
            sharex="col",
            height_ratios=[2.5, 1],
            constrained_layout=True,
        )
        for k in range(n):
            ax = axs[0, k]
            m = np.tensordot(w, np.asarray(vols[k]), axes=(0, 0))[rs] - 1.0
            m = m * (r[rs] ** r_display_power)[:, None]
            lim = np.abs(m).max() if vmax is None else vmax
            im = ax.pcolormesh(
                r[rs], theta, m.T, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto"
            )
            ax.set_ylim(0, 180)
            ax.set_yticks(np.arange(0, 181, 30))
            ax.set_ylabel(r"angle $\theta$ (deg)")
            fig.colorbar(im, ax=ax, label=rf"$(g_3 - 1){p}$")
            if titles[k] is not None:
                ax.set_title(titles[k])
            bottom = axs[1, k]
            bottom.axvspan(*band, color="tab:orange", alpha=0.3, lw=0)
            bottom.plot(r[rs], ys[k], color="k", lw=1.5)
            bottom.axhline(0, color="0.6", lw=0.8)
            bottom.set_ylabel(rf"$(g_2 - 1)${p}")
            bottom.set_xlabel(f"r' (Å), r over {band[0]:.1f} to {band[1]:.1f} Å")
            bottom.set_ylim(-y_lim, y_lim)
            fig.colorbar(im, ax=bottom).ax.set_visible(False)
        if returnfig:
            return fig, axs
        plt.show()

    def first_shell(self, g2=None):
        """(r_lo, r_hi) of the first neighbor shell of g2 (on rho_pair): from
        where the first peak rises above 5% of its height to the first
        minimum after it, the usual coordination cutoff."""
        g2 = self.g2 if g2 is None else np.asarray(g2)
        k = _first_peak(self.rho_pair, g2, 0.5)
        lo = k
        while lo > 0 and g2[lo - 1] > 0.05 * g2[k]:
            lo -= 1
        hi = k
        while hi < g2.size - 1 and g2[hi + 1] < g2[hi]:
            hi += 1
        return float(self.rho_pair[lo]), float(self.rho_pair[hi])

    def shell_weights(self, g2=None):
        """
        Weights on r for averaging g3 over a first neighbor at r: r^2 in the
        first shell of g2, normalized so that sum(w g2) = 1. sum_r w g3(r, ...)
        is then the density of a third atom given the root and a first
        neighbor (1 far from both).
        """
        g2 = self.g2 if g2 is None else np.asarray(g2)
        lo, hi = self.first_shell(g2)
        w = np.where((self.r >= lo) & (self.r <= hi), self.r**2, 0.0)
        return w / np.sum(w * np.interp(self.r, self.rho_pair, g2))

    def bond_angle(self, g3=None, g2=None):
        """
        Distribution of the angle between two first neighbors of a root atom,
        against theta_deg: g3 averaged over both distances in the first shell
        (shell_weights of g2), 1 for neighbors in independent directions. It
        counts bond pairs at theta when multiplied by sin(theta).
        """
        g3 = self.g3 if g3 is None else np.asarray(g3)
        w = self.shell_weights(g2)
        return np.einsum("i,j,ijt->t", w, w, g3)


class TripleProjection:
    """
    The linear map from the Legendre coefficients H_l(r1, r2) of a 3D triple
    cumulant to the angular orders T_m(rho1, rho2) of its slice triple
    correlation, for depth weight width sigma_d (A):

        T_m = sum_l int int W3(z1, z2) H_l(r1, r2) S_l^m(z1 / r1) S_l^m(z2 / r2) dz1 dz2,

    on one radial grid rho for both r and rho (r = sqrt(rho^2 + z^2)).
    """

    def __init__(
        self, rho, sigma_d: float, l_max: int, depth_step: float | None = None, device=None
    ):
        self.rho = np.asarray(rho, dtype=np.float64)
        self.l_max = int(l_max)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.dtype = torch.float64 if self.device.type == "cpu" else torch.float32
        dz = 0.5 * (self.rho[1] - self.rho[0]) if depth_step is None else depth_step
        z = _depth_grid(self.rho[-1], dz)
        e, s = _depth_modes_triple(z, sigma_d, dz)
        self.s = torch.from_numpy(s).to(self.device, self.dtype)
        # per l: (m, n, rho, r)
        self.A = [
            a.to(self.device, self.dtype)
            for a in _forward_matrices(self.rho, self.rho, z, e, self.l_max)
        ]
        self.cm = torch.tensor([1.0] + [2.0] * self.l_max, dtype=torch.float64)

    def forward(self, H):
        """H (l, r, r) -> T (m, rho, rho), float64 on the CPU."""
        n = self.rho.size
        H = torch.as_tensor(H).to(self.device, self.dtype)
        out = torch.zeros((self.l_max + 1, n, n), dtype=self.dtype, device=self.device)
        s = self.s[None, :, None, None]
        for ell, Al in enumerate(self.A):
            X = Al @ H[ell]  # (m, n, rho, r)
            out[: ell + 1] += ((X * s) @ Al.transpose(-1, -2)).sum(1)
        return out.cpu().double()

    def diagonal(self, w):
        """Diagonal of adjoint(w_i w_j forward(.)), with row weight w (rho,)."""
        w = torch.as_tensor(w).to(self.device, self.dtype)
        cm = self.cm.to(self.device, self.dtype)
        n = self.rho.size
        out = torch.zeros((self.l_max + 1, n, n), dtype=self.dtype, device=self.device)
        for ell, Al in enumerate(self.A):
            M = torch.einsum("mnia,mkia,i->mnka", Al, Al, w)  # (m, n, n, r)
            Ms = M * self.s[None, :, None, None] * self.s[None, None, :, None]
            out[ell] = torch.einsum("mnka,mnkb,m->ab", Ms, M, cm[: ell + 1])
        return out.cpu().double()

    def adjoint(self, Y):
        """Adjoint of forward in the inner product sum_m cm_m <T_m, Y_m>."""
        n = self.rho.size
        Y = (self.cm[:, None, None] * torch.as_tensor(Y)[: self.l_max + 1]).to(
            self.device, self.dtype
        )
        out = torch.zeros((self.l_max + 1, n, n), dtype=self.dtype, device=self.device)
        s = self.s[None, :, None, None]
        for ell, Al in enumerate(self.A):
            X = Al.transpose(-1, -2) @ Y[: ell + 1, None] @ Al  # (m, n, r, r)
            out[ell] = (X * s).sum((0, 1))
        return out.cpu().double()


class SameAtomTerms:
    """
    The triple correlation of a slice from atoms counted more than once: two of
    the three points on one atom, or all three. With Gaussian atoms of width
    sigma_xy and s = sqrt(2) sigma_xy the width of two blurs, the 3D third
    cumulant has

        two on one atom:  N3(u - v; s) a(|u + v| / 2) + N3(u; s) a(|v - u / 2|)
                          + N3(v; s) a(|u - v / 2|),
        all three:        c exp(-(|u|^2 + |v|^2 - u.v) / 3 sigma_xy^2).

    The first is the ridge where both ring points sit on one atom, the other
    two have the root on the same atom as one ring point. All three share one
    function a(d) of the distance between the doubly counted atom and the
    other one, since the third moment is symmetric in its three points, and
    their depth weights in a slice are equal (the depth offsets that enter are
    independent of the in-plane ones and have the same variance). So one
    radial amplitude B on the rho grid and one scalar c set all of them:

        ridge:  B((rho1 + rho2) / 2) exp(-(rho1 - rho2)^2 / 2 s^2)
                ive(m, rho1 rho2 / s^2) / (2 pi s^2),
        root:   exp(-rho1^2 / 2 s^2) / (2 pi s^2)
                < B(sqrt(rho2^2 + rho1^2 / 4 - rho1 rho2 cos psi)) exp(-i m psi) >_psi,
                and the same with rho1 and rho2 exchanged,
        triple: c exp(-(rho1^2 + rho2^2 - rho1 rho2) / 3 sigma_xy^2)
                ive(m, rho1 rho2 / 3 sigma_xy^2).

    The parameters are (B, c), rho.size + 1 values.
    """

    def __init__(self, rho, sigma_xy: float, l_max: int, n_psi: int = 256):
        rho = np.asarray(rho, dtype=np.float64)
        self.n = n = rho.size
        s = math.sqrt(2.0) * sigma_xy
        x = np.outer(rho, rho) / s**2
        gauss = np.exp(-((rho[:, None] - rho[None, :]) ** 2) / (2 * s**2)) / (2 * np.pi * s**2)
        self.N = torch.from_numpy(np.stack([gauss * ive(m, x) for m in range(l_max + 1)]))
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        self.lo = torch.from_numpy(((i + j) // 2).ravel())
        self.hi = torch.from_numpy(np.minimum((i + j + 1) // 2, n - 1).ravel())
        self.cm = torch.tensor([1.0] + [2.0] * l_max, dtype=torch.float64)

        # root on one end: rows rho1 within 4 s, B linearly interpolated in d
        dr = rho[1] - rho[0]
        rows = np.nonzero(rho <= 4 * s)[0]
        self.nr = rows.size
        nk = int(np.ceil(rho[rows[-1]] / dr)) + 3
        psi = 2 * np.pi * np.arange(n_psi) / n_psi
        M = np.zeros((self.nr, n, nk, l_max + 1))
        K = np.zeros((self.nr, n, nk), dtype=np.int64)
        for a in rows:
            d = np.sqrt(
                np.maximum(
                    rho[:, None] ** 2 + rho[a] ** 2 / 4 - rho[a] * rho[:, None] * np.cos(psi), 0.0
                )
            )
            k0 = np.floor(d.min(1) / dr).astype(np.int64)
            q = np.arange(nk)
            hat = np.maximum(0.0, 1.0 - np.abs((d / dr - k0[:, None])[..., None] - q))
            k = k0[:, None] + q
            hat = hat * (k < n)[:, None, :]
            coef = np.fft.rfft(hat, axis=1)[:, : l_max + 1].real / n_psi  # (n, m, nk)
            M[a] = (
                np.exp(-(rho[a] ** 2) / (2 * s**2)) / (2 * np.pi * s**2) * coef.transpose(0, 2, 1)
            )
            K[a] = np.minimum(k, n - 1)
        self.M = torch.from_numpy(M)
        self.K = torch.from_numpy(K)

        y = np.outer(rho, rho) / (3 * sigma_xy**2)
        e = np.exp(
            -(rho[:, None] ** 2 + rho[None, :] ** 2 - np.outer(rho, rho)) / (3 * sigma_xy**2)
        )
        self.T3 = torch.from_numpy(np.stack([e * ive(m, y) for m in range(l_max + 1)]))

    def forward(self, v):
        B, c = v[: self.n], v[self.n]
        Bm = 0.5 * (B[self.lo] + B[self.hi]).reshape(self.n, self.n)
        out = self.N * Bm[None] + c * self.T3
        R = torch.einsum("ijqm,ijq->mij", self.M, B[self.K])
        out[:, : self.nr, :] += R
        out[:, :, : self.nr] += R.transpose(1, 2)
        return out

    def adjoint(self, Y):
        Yc = self.cm[:, None, None] * Y
        Z = (self.N * Yc).sum(0).reshape(-1)
        out = torch.zeros(self.n + 1, dtype=torch.float64)
        out.index_add_(0, self.lo, 0.5 * Z)
        out.index_add_(0, self.hi, 0.5 * Z)
        Ys = Yc[:, : self.nr, :] + Yc.transpose(1, 2)[:, : self.nr, :]
        out.index_add_(
            0, self.K.reshape(-1), torch.einsum("ijqm,mij->ijq", self.M, Ys).reshape(-1)
        )
        out[self.n] = (self.T3 * Yc).sum()
        return out

    def diagonal(self, weight):
        """Diagonal of adjoint(weight * forward), column by column."""
        out = torch.zeros(self.n + 1, dtype=torch.float64)
        for k in range(self.n + 1):
            e = torch.zeros(self.n + 1, dtype=torch.float64)
            e[k] = 1.0
            out[k] = (self.cm[:, None, None] * self.forward(e) ** 2 * weight).sum()
        return out


def _first_peak(r, g2, r_min: float):
    """Index of the first peak of g2 past r_min: the first local maximum of at
    least a quarter of the largest value past r_min. In a compound the
    nearest neighbors (Si-O) can be weaker than a later shell (Si-Si)."""
    idx = np.nonzero(r > r_min)[0]
    y = g2[idx]
    for k in range(1, y.size - 1):
        if y[k] >= y[k - 1] and y[k] > y[k + 1] and y[k] >= 0.25 * y.max():
            return int(idx[k])
    return int(idx[np.argmax(y)])


# ---------------------------------------------------------------- helpers


def _edge_distance(shape):
    """Distance (pixels) of each pixel from the nearest edge."""
    rows = torch.arange(shape[0], dtype=torch.float64)
    cols = torch.arange(shape[1], dtype=torch.float64)
    dr = torch.minimum(rows, shape[0] - 1 - rows)
    dc = torch.minimum(cols, shape[1] - 1 - cols)
    return torch.minimum(dr[:, None], dc[None, :])


def _depth_grid(r_max, dz):
    n = int(np.ceil(r_max / dz))
    return np.arange(-n, n + 1) * dz


def _depth_weight_pair(z, sigma_d, dz):
    """Quadrature weights of W2 = N(0, 2 sigma_d^2) on z (a delta at 0 for sigma_d < dz)."""
    if sigma_d < dz:
        w = np.zeros(z.size)
        w[z.size // 2] = 1.0
        return w
    s2 = 2 * sigma_d**2
    return np.exp(-0.5 * z**2 / s2) / np.sqrt(2 * np.pi * s2) * dz


def _depth_modes_triple(z, sigma_d, dz, tol: float = 1e-9):
    """
    Separable modes of the triple depth weight W3 = N(0, sigma_d^2 [[2, 1],
    [1, 2]]) on z with quadrature weights: W3(z1, z2) dz^2 = sum_n s_n e_n(z1)
    e_n(z2). A delta at the origin for sigma_d < dz.
    """
    if sigma_d < dz:
        e = np.zeros((1, z.size))
        e[0, z.size // 2] = 1.0
        return e, np.ones(1)
    q = (z[:, None] ** 2 - z[:, None] * z[None, :] + z[None, :] ** 2) / (3 * sigma_d**2)
    M = np.exp(-q) / (2 * np.pi * sigma_d**2 * np.sqrt(3)) * dz**2
    s, V = np.linalg.eigh(M)
    keep = np.abs(s) > tol * np.abs(s).max()
    return V[:, keep].T, s[keep]


def _hat_matrix(r, grid):
    """Linear interpolation weights of values at radii r (any shape) onto grid,
    zero beyond the last grid point: (*r.shape, grid.size)."""
    step = grid[1] - grid[0]
    t = r / step
    i0 = np.floor(t).astype(np.int64)
    f = t - i0
    out = np.zeros((*r.shape, grid.size))
    inside0 = i0 < grid.size
    inside1 = i0 + 1 < grid.size
    idx = np.nonzero(inside0)
    out[(*idx, i0[idx])] += 1 - f[idx]
    idx = np.nonzero(inside1)
    out[(*idx, i0[idx] + 1)] += f[idx]
    return out


def _forward_matrices(rho, r, z, e, l_max):
    """
    A[l][m, n, i, a] = sum_z e_n(z) S_l^m(z / r_iz) hat_a(r_iz) for m <= l,
    with r_iz = sqrt(rho_i^2 + z^2): the projection of order-l radial
    functions on the r grid to the rho grid, for depth mode n. Order l > 0 has
    no value at r = 0, where the angle is undefined.
    """
    R = np.sqrt(rho[:, None] ** 2 + z[None, :] ** 2)  # (rho, z)
    x = np.divide(z[None, :], R, out=np.zeros_like(R), where=R > 0)
    S = _schmidt_legendre(torch.from_numpy(x), l_max)  # (l, m, rho, z)
    hat = torch.from_numpy(_hat_matrix(R, r))  # (rho, z, r)
    E = torch.from_numpy(e)  # (n, z)
    out = []
    for ell in range(l_max + 1):
        Al = torch.zeros((ell + 1, E.shape[0], rho.size, r.size), dtype=torch.float64)
        for i in range(rho.size):  # (m, n, z) @ (z, r)
            Al[:, :, i, :] = (S[ell, : ell + 1, None, i, :] * E[None]) @ hat[i]
        if ell > 0:
            Al[..., 0] = 0.0
        out.append(Al)
    return out


def _cumulant_legendre(r, r_pair, h2, l_max, n_cos: int = 2048):
    """Legendre coefficients (l, r, r) of 1 + h2(r1) + h2(r2) + h2(r12)."""
    t, wq = np.polynomial.legendre.leggauss(n_cos)
    r12 = np.sqrt(
        np.maximum(
            r[:, None, None] ** 2 + r[None, :, None] ** 2 - 2 * np.outer(r, r)[:, :, None] * t, 0
        )
    )
    f = np.interp(r12, r_pair, h2)  # (r, r, cos)
    P = _legendre(torch.from_numpy(t), l_max).numpy()  # (l, cos)
    G = np.einsum("ijc,lc->lij", f * wq, P) * ((2 * np.arange(l_max + 1) + 1) / 2)[:, None, None]
    h1 = np.interp(r, r_pair, h2)
    G[0] += 1.0 + h1[:, None] + h1[None, :]
    return G


def _legendre_sum(G, theta_deg, taper):
    """g(r, r', theta) = sum_l taper_l G_l(r, r') P_l(cos theta)."""
    P = _legendre(torch.from_numpy(np.cos(np.deg2rad(theta_deg))), G.shape[0] - 1).numpy()
    return np.einsum("lij,lt->ijt", G * taper[:, None, None], P)


# ---------------------------------------------------------------- atomic reference


def _real_harmonics(u, l_max):
    """Real orthonormal spherical harmonics of unit vectors u (V, 3), as
    (V, (l_max + 1)^2) ordered by l, then m = 0, (cos, sin) for m = 1..l."""
    x = u[:, 2]
    phi = torch.atan2(u[:, 1], u[:, 0])
    S = _schmidt_legendre(x, l_max)  # (l, m, V)
    cols = []
    for ell in range(l_max + 1):
        norm = math.sqrt((2 * ell + 1) / (4 * math.pi))
        cols.append(norm * S[ell, 0])
        for m in range(1, ell + 1):
            cols.append(norm * math.sqrt(2) * S[ell, m] * torch.cos(m * phi))
            cols.append(norm * math.sqrt(2) * S[ell, m] * torch.sin(m * phi))
    return torch.stack(cols, dim=1)


def atom_correlations(
    positions,
    cell,
    r_pair,
    r,
    l_max: int,
    weights=None,
    sigma: float = 0.0,
    n_jitter: int = 4,
    max_roots: int | None = None,
    seed: int = 0,
    batch_size: int = 128,
    same_atom: bool = False,
    device: str | None = None,
):
    """
    Pair distribution g2(r_pair) and the Legendre coefficients G (l, r, r) of
    the rooted three-body distribution g3 of a periodic atomic model, with
    every atom blurred by a Gaussian of width sigma.

    The blur is applied by jittered copies of the model: the root atoms, the
    ends of the first vectors and the ends of the second vectors each get their
    own independent Gaussian displacements. Averaged over copies this gives the
    pair and triple correlations of the blurred density exactly. The term with
    both vectors on the same atom (a ridge at theta = 0 on r = r' with the
    width of two blurs) is included only for same_atom = True. Coincidences
    with the root, which only add at r below a few sigma, are left out.

    Atoms are weighted by their scattering weight; both functions are
    normalized by the ideal gas of the same weighted density, so they tend to
    1 at large r.
    """
    dev = torch.device(device) if device is not None else torch.device("cpu")
    dtype = torch.float64 if dev.type == "cpu" else torch.float32
    pos0 = torch.as_tensor(np.array(positions, dtype=np.float64))
    L = torch.as_tensor(np.array(cell, dtype=np.float64))
    n = pos0.shape[0]
    w = (
        torch.ones(n, dtype=torch.float64)
        if weights is None
        else torch.as_tensor(np.array(weights, dtype=np.float64))
    )
    rho_w = float(w.sum() / L.prod())
    gen = torch.Generator().manual_seed(seed)
    roots = torch.arange(n)
    if max_roots is not None and max_roots < n:
        roots = torch.randperm(n, generator=gen)[:max_roots]
    dr2 = r_pair[1] - r_pair[0]
    dr = r[1] - r[0]
    r_cut3 = r[-1] + dr
    r_cut2 = r_pair[-1] + dr2
    n_r = r.size + 1  # grid 0 .. r[-1]
    grid = np.arange(n_r) * dr
    pair_hist = torch.zeros(r_pair.size, dtype=torch.float64)
    H = torch.zeros((l_max + 1, n_r, n_r), dtype=torch.float64)
    blocks = [(ell * ell, (ell + 1) ** 2) for ell in range(l_max + 1)]
    root_weight = 0.0
    for _ in range(n_jitter):
        jitter = [
            torch.remainder(
                pos0 + sigma * torch.randn(pos0.shape, generator=gen, dtype=torch.float64), L
            )
            for _ in range(3)
        ]
        p_root = jitter[0]
        for start in range(0, roots.numel(), batch_size):
            ids = roots[start : start + batch_size]
            wi = w[ids]
            Q = []
            for k, p in enumerate(jitter[1:]):
                d = p[None, :, :] - p_root[ids, None, :]
                d -= torch.round(d / L) * L
                dist = torch.linalg.norm(d, dim=-1)
                dist[torch.arange(ids.numel()), ids] = np.inf  # not the root itself
                if k == 0:  # pairs
                    b, j = torch.nonzero(dist < r_cut2, as_tuple=True)
                    t = dist[b, j] / dr2
                    i0 = torch.floor(t).long()
                    f = t - i0
                    v = wi[b] * w[j]
                    ok = i0 < r_pair.size
                    pair_hist.index_add_(0, i0[ok], (v * (1 - f))[ok])
                    ok = i0 + 1 < r_pair.size
                    pair_hist.index_add_(0, i0[ok] + 1, (v * f)[ok])
                # Q_lm(r) of the vector ends around each root
                b, j = torch.nonzero(dist < r_cut3, as_tuple=True)
                dd = torch.clamp(dist[b, j], min=1e-12)
                Y = _real_harmonics((d[b, j] / dd[:, None]).to(dev, dtype), l_max)
                t = (dd / dr).to(dev, dtype)
                i0 = torch.floor(t).long()
                f = t - i0
                wj = w[j].to(dev, dtype)
                Qk = torch.zeros((ids.numel() * n_r, Y.shape[1]), dtype=dtype, device=dev)
                row = b.to(dev) * n_r + i0
                ok = i0 < n_r
                Qk.index_add_(0, row[ok], Y[ok] * (wj * (1 - f))[ok, None])
                ok = i0 + 1 < n_r
                Qk.index_add_(0, row[ok] + 1, Y[ok] * (wj * f)[ok, None])
                Q.append(Qk.reshape(ids.numel(), n_r, -1) / dr)
            Qw = Q[0] * wi.to(dev, dtype)[:, None, None]
            for ell, (a0, a1) in enumerate(blocks):
                H[ell] += (
                    torch.einsum("bri,bsi->rs", Qw[:, :, a0:a1], Q[1][:, :, a0:a1]).cpu().double()
                )
            if not same_atom:
                H -= _same_atom_term(jitter, p_root, ids, L, w, r_cut3, dr, n_r, l_max, dev, dtype)
            root_weight += float(wi.sum())
    H = 0.5 * (H + H.transpose(1, 2))
    shell2 = 4 * np.pi * np.maximum(r_pair, 0.5 * dr2) ** 2 * dr2
    g2 = pair_hist.numpy() / (root_weight * rho_w * shell2)
    g2[0] = g2[1] if g2.size > 1 else g2[0]
    rr = np.maximum(grid, 0.5 * dr)
    # sum_m Y_lm Y_lm = (2l + 1) / (4 pi) P_l, and G_l = (2l + 1) / 2 int g3 P_l
    G = H.numpy() / (4 * np.pi * root_weight * rho_w**2 * np.outer(rr, rr) ** 2)[None]
    return g2, G[:, 1:, 1:]


def _same_atom_term(jitter, p_root, ids, L, w, r_cut, dr, n_r, l_max, dev, dtype):
    """The part of sum_root Q_lm(r) Q_lm(r') in which both vectors end on the
    same atom (its two independent jitters), (l, n_r, n_r)."""
    d = [p[None, :, :] - p_root[ids, None, :] for p in jitter[1:]]
    for dk in d:
        dk -= torch.round(dk / L) * L
    dist = [torch.linalg.norm(dk, dim=-1) for dk in d]
    for dk in dist:
        dk[torch.arange(ids.numel()), ids] = np.inf
    b, j = torch.nonzero((dist[0] < r_cut) & (dist[1] < r_cut), as_tuple=True)
    harm, hats = [], []
    for dk, rk in zip(d, dist):
        rr = rk[b, j]
        harm.append(_real_harmonics((dk[b, j] / rr[:, None]).to(dev, dtype), l_max))
        t = (rr / dr).to(dev, dtype)
        i0 = torch.floor(t).long()
        hats.append((i0, t - i0))
    ell_of = torch.cat([torch.full((2 * ell + 1,), ell) for ell in range(l_max + 1)]).to(dev)
    dot = torch.zeros((b.numel(), l_max + 1), dtype=dtype, device=dev)
    dot.index_add_(1, ell_of, harm[0] * harm[1])
    dot *= (w[ids][b] * w[j] ** 2).to(dev, dtype)[:, None] / dr**2
    out = torch.zeros((l_max + 1, n_r * n_r), dtype=dtype, device=dev)
    (ia, fa), (ib, fb) = hats
    for sa, wa in ((0, 1 - fa), (1, fa)):
        for sb, wb in ((0, 1 - fb), (1, fb)):
            ok = (ia + sa < n_r) & (ib + sb < n_r)
            flat = (ia + sa) * n_r + ib + sb
            out.index_add_(1, flat[ok], (dot * (wa * wb)[:, None])[ok].T)
    return out.reshape(l_max + 1, n_r, n_r).cpu().double()


def self_correlation(r, positions, cell, sigma: float, weights=None):
    """
    The pair correlation of each blurred atom with itself, h_self(r), in the
    units of g2 - 1: the slice pair correlation is g2 - 1 + h_self. A Gaussian
    of width sigma * sqrt(2), scaled by V sum(w^2) / sum(w)^2.
    """
    w = np.ones(len(positions)) if weights is None else np.asarray(weights, dtype=np.float64)
    volume = float(np.prod(cell))
    scale = volume * np.sum(w**2) / np.sum(w) ** 2
    s2 = 4 * sigma**2
    return scale * np.exp(-(np.asarray(r) ** 2) / s2) / (np.pi * s2) ** 1.5
