import numpy as np
import torch

from quantem.imaging.rpadf import (
    RealSpacePADF,
    SameAtomTerms,
    TripleProjection,
    atom_correlations,
    render_slice,
)


def test_ring_harmonics_match_direct_angular_transform():
    rng = np.random.default_rng(0)
    shape, sampling = (24, 24), 0.25
    pos = np.column_stack([rng.uniform(0, 6, (2, 12)).T, rng.uniform(0, 4, 12)])
    image = render_slice(pos, shape, sampling, z0=2.0, sigma_xy=0.3, sigma_z=1.0)
    rp = RealSpacePADF(image, sampling, r_max=1.0, r_step=0.5, m_max=3)
    F = torch.fft.fft2(image - image.mean())
    kgrid = rp._kgrid(shape)
    rho = np.array([0.5, 1.0])
    # band-limited image evaluated off grid by its Fourier series
    kr = np.fft.fftfreq(shape[0], sampling)
    kc = np.fft.fftfreq(shape[1], sampling)
    phi = np.arange(64) * 2 * np.pi / 64
    root = np.array([7, 15])
    pts = root * sampling + rho[:, None, None] * np.stack([np.cos(phi), np.sin(phi)], -1)[None]
    phase = np.exp(
        2j * np.pi * (pts[..., 0, None, None] * kr[:, None] + pts[..., 1, None, None] * kc)
    )
    ring = (phase * F.numpy()).sum((-1, -2)) / F.numel()
    for m in range(4):
        rp._bessel = {}
        c = rp._ring_harmonics(F, kgrid, rho, m).reshape(rho.size, *shape)[:, root[0], root[1]]
        direct = (ring * np.exp(-1j * m * phi)).mean(-1)
        assert np.allclose(c.numpy(), direct, atol=1e-9 * np.abs(ring).max()), f"order {m}"


def test_projection_adjoints_and_diagonals():
    rho = np.arange(0, 2.05, 0.25)
    w = np.maximum(rho, 0.25)
    wt = torch.from_numpy(np.sqrt(np.outer(w, w)))[None]
    gen = torch.Generator().manual_seed(0)
    for name, op, shape in [
        ("triple", TripleProjection(rho, 1.5, 4), (5, rho.size, rho.size)),
        ("same atom", SameAtomTerms(rho, 0.2, 4), (rho.size + 1,)),
    ]:
        x = torch.randn(shape, generator=gen, dtype=torch.float64)
        y = torch.randn((5, rho.size, rho.size), generator=gen, dtype=torch.float64)
        lhs = float((op.cm[:, None, None] * op.forward(x) * y).sum())
        rhs = float((x * op.adjoint(y)).sum())
        assert abs(lhs - rhs) < 1e-10 * abs(lhs), f"{name} adjoint"
        diag = op.diagonal(w) if name == "triple" else op.diagonal(wt**2)
        e = torch.zeros(shape, dtype=torch.float64)
        index = (2, 3, 5)[: len(shape)]
        e[index] = 1.0
        assert torch.isclose(op.adjoint(op.forward(e) * wt**2)[index], diag[index]), (
            f"{name} diagonal"
        )


def test_deproject_section_recovers_cumulant():
    rho = np.arange(0, 3.05, 0.25)
    l_max = 4
    rr = np.maximum(rho, 0.25)
    H = (
        np.exp(-((rr[:, None] - 2) ** 2 + (rr[None] - 2) ** 2))[None]
        * (0.5 ** np.arange(l_max + 1))[:, None, None]
    )
    H[1:, 0, :] = H[1:, :, 0] = 0.0
    rp = RealSpacePADF(np.zeros((32, 32)) + np.eye(32), 0.25, r_max=3.0, r_step=0.25, m_max=l_max)
    rp.triple = TripleProjection(rho, 0.0, l_max).forward(torch.from_numpy(H)).numpy()
    rp.pair[:] = 0.0
    rp.mean = 1.0
    rp.deproject(sigma_z=0.0, sigma_xy=0.0, l_max=l_max, ridge=1e-12, tol=1e-12)
    assert rp.misfit < 1e-6
    assert np.allclose(rp.H, H, atol=1e-6 * np.abs(H).max())


def test_atom_correlations_pair_and_same_atom_term():
    cell = np.array([20.0, 20.0, 20.0])
    pos = np.array([[5.0, 5.0, 5.0], [5.0, 5.0, 7.0]])
    r_pair = np.arange(0, 4.05, 0.1)
    r = np.arange(1, 31) * 0.1
    rho_n = 2 / np.prod(cell)
    g2, G = atom_correlations(pos, cell, r_pair, r, 2, n_jitter=1)
    expected = 2 / (2 * rho_n * 4 * np.pi * 2.0**2 * 0.1)
    assert np.isclose(g2[20], expected), "pair at 2 A"
    # one neighbor per root: no distinct triplets, with or without blur
    for sigma in (0.0, 0.2):
        _, G = atom_correlations(pos, cell, r_pair, r, 2, sigma=sigma, n_jitter=2)
        assert np.abs(G).max() < 1e-9, f"distinct triplets, sigma {sigma}"
    _, G = atom_correlations(pos, cell, r_pair, r, 2, same_atom=True, n_jitter=1)
    i = 19  # r = 2.0
    for ell in range(3):
        same = (2 * ell + 1) / (4 * np.pi) / 0.1**2 / (4 * np.pi * rho_n**2 * 2.0**4)
        assert np.isclose(G[ell, i, i], same), f"same-atom term, l = {ell}"


def test_estimate_depth_from_pair_core():
    rp = RealSpacePADF(np.eye(64), 0.1, r_max=3.0, r_step=0.1, m_max=0)
    r = rp.rho_pair
    sigma_xy, sigma_z = 0.2, 2.0
    # g2 - 1: hard core below 1.8 A, a first shell at 2.35 A, and the self peak
    h2 = -1 / (1 + np.exp((r - 2.0) / 0.08)) + 1.5 * np.exp(-((r - 2.35) ** 2) / 0.02) * (r > 1.8)
    K2 = h2 + 30.0 * np.exp(-(r**2) / (4 * sigma_xy**2))
    rp.mean = 1.0
    dz = 0.05
    z = np.arange(-120, 121) * dz
    var = 2 * (sigma_z**2 - sigma_xy**2)
    w2 = np.exp(-(z**2) / (2 * var)) / np.sqrt(2 * np.pi * var) * dz
    R = np.sqrt(r[:, None] ** 2 + z[None] ** 2)
    rp.pair = (np.interp(R, r, K2, right=0.0) * w2).sum(1)
    estimate = rp.estimate_depth(sigma_xy=sigma_xy, r_window=(0.6, 1.5), sigma_range=(0.2, 10.0))
    assert abs(estimate - sigma_z) < 0.05 * sigma_z, estimate
