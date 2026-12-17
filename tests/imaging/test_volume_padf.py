import numpy as np
from ase.build import bulk

from quantem.diffraction.padf import PairAngleDistributionFunction
from quantem.imaging.rpadf import render_slice
from quantem.imaging.volume_padf import (
    cone_spectrum_3d,
    double_overlap_chord,
    filter_missing_cone_3d,
    invert_pdf_3d,
    missing_cone_cutoff,
    model_padf_3d,
    pdf_peaks,
    volume_bispectrum_g3,
    volume_padf_3d,
    wigner_virtual_diffraction,
)


def test_missing_cone_cutoff_and_chord():
    Q = missing_cone_cutoff(np.array([0.0, 0.5, 1.0, 4.0]), energy=300e3, semiangle_mrad=30.0)
    assert Q[0] == 0.0 and Q[3] == 0.0
    assert abs(Q[1] - 0.01254) < 1e-4
    assert abs(Q[2] - 0.02016) < 1e-4
    D0 = double_overlap_chord(np.array([0.5]), np.array([0.0]), 300e3, 30.0)
    D_out = double_overlap_chord(np.array([0.5]), np.array([0.02]), 300e3, 30.0)
    assert np.isclose(D0[0], 1.0) and D_out[0] == 0.0


def test_cone_spectrum_3d_separates_passband_and_missing_cone():
    rng = np.random.default_rng(0)
    raw = rng.standard_normal((16, 64, 64))
    filt = filter_missing_cone_3d(
        raw, sampling_xy=0.25, sampling_z=20.0, energy=300e3, semiangle_mrad=30.0, z_window=None
    )
    sp = cone_spectrum_3d(
        filt, sampling_xy=0.25, sampling_z=20.0, energy=300e3, semiangle_mrad=30.0,
        z_window=None, xy_window=None, dk=0.05,
    )
    mid = (sp.k >= 0.25) & (sp.k <= 0.85)
    assert np.nanmean(sp.P_out[mid]) < 1e-10 * np.nanmean(sp.P_in[mid])
    # Cross-spectrum removes independent noise bias
    va = filt + 0.5 * rng.standard_normal(filt.shape)
    vb = filt + 0.5 * rng.standard_normal(filt.shape)
    sp_x = cone_spectrum_3d(
        va, sampling_xy=0.25, sampling_z=20.0, energy=300e3, semiangle_mrad=30.0,
        z_window=None, xy_window=None, dk=0.05, volume_b=vb,
    )
    err = np.abs(sp_x.P_in[mid] - sp.P_in[mid]).mean() / sp.P_in[mid].mean()
    assert err < 0.15, err


def test_invert_pdf_3d_recovers_shell_distance():
    k = np.arange(0.01, 2.0, 0.01)
    r_true = 2.35
    S = 1.0 + 0.8 * np.sinc(2.0 * k * r_true) * np.exp(-0.5 * (k / 1.2) ** 2)
    env = 1.0 / (1.0 + (k / 0.25) ** 2) ** 2
    P = env * S
    res = invert_pdf_3d(P, k, k_c=1.6, k_min=0.1, envelope=env, method="core", r_core=1.2)
    pks = pdf_peaks(res["D"], res["r"], r1_range=(1.8, 3.0))
    assert abs(pks["r1"] - r_true) < 0.06, pks


def test_wigner_virtual_diffraction_recovers_3d_bond_angle():
    si = bulk("Si", "diamond", a=5.431, cubic=True) * (6, 6, 6)
    pos0 = si.positions - si.positions.mean(0)
    cluster = pos0[np.linalg.norm(pos0, axis=1) < 10.0]
    side = 32.0
    px = side / 128
    # Render 24 random 3D orientations as thick slices (sigma_z = 8 A)
    rng = np.random.default_rng(0)
    slices = []
    for _ in range(24):
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        if np.linalg.det(R) < 0:
            R[:, 0] *= -1
        p_rot = cluster @ R.T + 0.5 * side
        slices.append(render_slice(p_rot, (128, 128), px, 0.5 * side, 0.25, 8.0, cell_z=None).numpy())
    ds = wigner_virtual_diffraction(
        np.stack(slices), px, root_window_A=14.0, step_A=32.0, r_flat=6.0, r_cut=9.0,
        pad_px=128, cone_filter=False, periodic=False,
    )
    padf = PairAngleDistributionFunction(
        ds, energy=None, origin=(64, 64), n_phi=180,
        fq=lambda q: np.exp(-2 * np.pi**2 * 0.25**2 * q**2),
        k_min=0.15, k_max=1.5, damping=0.6,
    )
    theta, Th = padf.correlation("sphere", r_max=4.5, r_step=0.1, l_max=20)
    M = padf.model_correlation([cluster])
    i1 = int(np.argmin(np.abs(padf.r - 2.35)))
    ang = (theta >= 25) & (theta <= 155)
    corr = float(np.corrcoef(Th[i1, i1, ang], M[i1, i1, ang])[0, 1])
    assert corr > 0.80, corr
    sub = (theta >= 50) & (theta <= 130)
    pk = float(theta[sub][np.argmax(Th[i1, i1, sub])])
    pk_mod = float(theta[sub][np.argmax(M[i1, i1, sub])])
    assert min(abs(pk - pk_mod), abs(pk - (180.0 - pk_mod))) <= 6.0, (pk, pk_mod)


def test_volume_bispectrum_g3_null_on_gaussian_noise():
    rng = np.random.default_rng(2)
    vol = rng.standard_normal((8, 128, 128))
    corners = [(0, 0), (0, 64), (64, 0), (64, 64)]
    halves = np.array([True, False, False, True])
    res = volume_bispectrum_g3(
        vol, sampling_xy=0.25, sampling_z=20.0, energy=300e3, semiangle_mrad=30.0,
        tile_px=64, corners=corners, k_range=(0.35, 1.05), dk=0.12, n_mu=10,
        cone_mode="cone", l_max=6, r=np.arange(1.2, 3.5, 0.3), split_halves=halves,
    )
    assert abs(res["Q_half_corr"]) < 0.4, res["Q_half_corr"]


def test_volume_padf_3d_matches_atomic_model():
    # Small fcc nanocrystal rendered as 3D Gaussians on a 64^3 grid
    au = bulk("Cu", "fcc", a=3.61, cubic=True) * (5, 5, 5)
    pos = au.positions - au.positions.mean(0)
    pos = pos[np.linalg.norm(pos, axis=1) < 8.5]
    N, sampling, sig = 64, 0.35, 0.35
    grid = (np.arange(N) - 0.5 * (N - 1)) * sampling
    vol = np.zeros((N, N, N), dtype=np.float64)
    for p in pos:
        gx = np.exp(-0.5 * ((grid - p[0]) / sig) ** 2)
        gy = np.exp(-0.5 * ((grid - p[1]) / sig) ** 2)
        gz = np.exp(-0.5 * ((grid - p[2]) / sig) ** 2)
        vol += gx[:, None, None] * gy[None, :, None] * gz[None, None, :]

    def fq(q):
        return np.exp(-2 * np.pi**2 * sig**2 * q**2)

    p3 = volume_padf_3d(
        vol, sampling=sampling, window_radius=9.5, l_max=16,
        q_min=0.15, q_max=1.3, fq=fq, damping=0.6, r_max=5.0, r_step=0.1, remove_self=True,
    )
    M = model_padf_3d(pos, p3, remove_self=True)
    i1 = int(np.argmin(np.abs(p3["r"] - 2.55)))
    ang = (p3["theta_deg"] >= 20) & (p3["theta_deg"] <= 160)
    corr = float(np.corrcoef(p3["Theta"][i1, i1, ang], M[i1, i1, ang])[0, 1])
    assert corr > 0.92, corr
    # Also check missing-wedge (+-70 deg) recovery and l_min=4 filtering
    p3_mw = volume_padf_3d(
        vol, sampling=sampling, window_radius=9.5, l_max=16, l_min=4,
        q_min=0.15, q_max=1.3, missing_wedge_deg=70.0, fq=fq, damping=0.6,
        r_max=5.0, r_step=0.1, remove_self=True,
    )
    M_l4 = model_padf_3d(pos, p3_mw, remove_self=True)
    corr_mw = float(np.corrcoef(p3_mw["Theta"][i1, i1, ang], M_l4[i1, i1, ang])[0, 1])
    assert corr_mw > 0.90, corr_mw
