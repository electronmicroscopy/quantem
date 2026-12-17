import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from scipy.special import eval_legendre

from quantem.core.datastructures.dataset2d import Dataset2d
from quantem.core.datastructures.dataset4dstem import Dataset4dstem
from quantem.core.utils.utils import electron_wavelength_angstrom
from quantem.diffraction.lattices import (
    cluster_patterns,
    gaussian_form_factor,
    make_images,
    polycrystal,
    probe_patterns,
    random_clusters,
)
from quantem.diffraction.multislice import circular_window
from quantem.diffraction.padf import (
    PairAngleDistributionFunction,
    _bright_field_radius,
    _cluster_body_power_beam,
    _cluster_body_power_sphere,
    _cluster_power_beam,
    _cluster_power_sphere,
    _solve_sphere,
    descan_origins,
    detector_clusters,
    order_parameter,
    pair_vector_marks,
    speckle_coherence,
)
from quantem.diffraction.wk_scattering_factors import compute_WK_factor

N_PX, PIXEL, SIGMA, BOND = 128, 0.2, 0.4, 2.5


@pytest.fixture(scope="module")
def triangular():
    """FFT intensity of a triangular lattice image, and its atom positions."""
    data, info = make_images(
        im_shape=(N_PX, N_PX),
        pixel_size_ang=PIXEL,
        atom_sigma_ang=SIGMA,
        bond_length_ang=(BOND,),
        lattices=("triangular",),
        plot_images=False,
        seed=0,
    )
    intensity = np.abs(np.fft.fftshift(np.fft.fft2(data[0] * circular_window((N_PX, N_PX))))) ** 2
    return intensity, info[0]["positions_ang"]


def _padf(intensity, origin, **kwargs):
    dq = 1 / (N_PX * PIXEL)
    ds = Dataset2d.from_array(intensity, sampling=(dq, dq), units=["A^-1", "A^-1"])
    return PairAngleDistributionFunction(
        ds,
        origin=origin,
        fq=lambda q: np.maximum(gaussian_form_factor(q, SIGMA), 1e-3),
        **({"k_min": 0.1, "k_max": 1.48} | kwargs),
    )


def test_sphere_solve_recovers_invariants_without_folding():
    """B_l up to l_max = 30 is recovered from the ring correlations
    C(psi) = sum_l B_l P_l(cos gamma), on a flat and on the 200 kV Ewald sphere,
    although C also holds an l = 0 background and orders up to 38, which fold
    into the fitted orders of a fit to the harmonics n <= l_max."""
    q = np.linspace(0.3, 2.5, 5)
    ls, l_all = np.arange(2, 31, 2), np.arange(0, 39, 2)
    psi = 2 * np.pi * np.arange(128) / 128
    rng = np.random.default_rng(0)
    for wavelength in (0.0, 0.02508):
        beta = np.pi / 2 + np.arcsin(wavelength * q / 2)
        B = rng.normal(size=(l_all.size, q.size, q.size))
        B = B + B.transpose(0, 2, 1)
        cb, sb = np.cos(beta)[:, None, None], np.sin(beta)[:, None, None]
        cos_gamma = cb * cb.transpose(1, 0, 2) + sb * sb.transpose(1, 0, 2) * np.cos(psi)
        C = sum(B[k][:, :, None] * eval_legendre(ell, cos_gamma) for k, ell in enumerate(l_all))
        S = np.fft.rfft(C, axis=-1).real.transpose(2, 0, 1)[:40] / psi.size
        err = np.abs(_solve_sphere(S, beta, ls) - B[1 : ls.size + 1]).max()
        assert err < 1e-10, f"wavelength {wavelength}: error {err:.1e}"


def test_cluster_power_matches_pair_vector_sums():
    """The cluster power, which counts each pair once and evaluates repeated pair
    vectors of a lattice once, equals the double sum over all pair vectors of their
    radial bin weights times (2l + 1) / (4 pi) P_l(cos of the angle between them),
    or exp(i n (phi - phi')) for the projected positions. The parts of the double
    sum whose two pair vectors share two, one or no atoms are the two-, three- and
    four-body terms of model_body_terms."""
    rng = np.random.default_rng(0)
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    grid = np.stack(np.meshgrid(*[np.arange(3.0)] * 3, indexing="ij"), -1).reshape(-1, 3)
    clusters = [1.7 * grid @ rotation.T, rng.uniform(-3, 3, size=(20, 3))]
    r = np.arange(0, 5.0, 0.1)
    for model, orders in (("sphere", np.arange(2, 13, 2)), ("beam", np.arange(1, 9))):
        dim = 3 if model == "sphere" else 2
        bin_size = np.maximum(r, 0.05) ** (dim - 1) * 0.1 * (1.0 if dim == 3 else 2 * np.pi)
        expected = np.zeros((3, orders.size, r.size, r.size), dtype=complex)  # 2-, 3-, 4-body
        for pos in clusters:
            n = len(pos)
            a, b = np.divmod(np.arange(n * n), n)
            d = (pos[None, :, :dim] - pos[:, None, :dim]).reshape(-1, dim)
            dist = np.linalg.norm(d, axis=1)
            keep = (dist > 0) & (dist < r[-1])
            a, b, d, dist = a[keep], b[keep], d[keep], dist[keep]
            i0 = np.floor(dist / 0.1).astype(int)
            f = dist / 0.1 - i0
            W = np.zeros((r.size, dist.size))
            W[i0, np.arange(dist.size)] = (1 - f) / bin_size[i0]
            W[i0 + 1, np.arange(dist.size)] += f / bin_size[i0 + 1]
            shared = sum(np.equal.outer(x, y).astype(int) for x in (a, b) for y in (a, b))
            if model == "sphere":
                cos = (d / dist[:, None]) @ (d / dist[:, None]).T
                angular = [(2 * ell + 1) / (4 * np.pi) * eval_legendre(ell, cos) for ell in orders]
            else:
                dphi = np.subtract.outer(*[np.arctan2(d[:, 0], d[:, 1])] * 2)
                angular = [np.exp(1j * m * dphi) for m in orders]
            for k, A in enumerate(angular):
                for part, atoms in enumerate((2, 1, 0)):
                    expected[part, k] += W @ (A * (shared == atoms)) @ W.T
        if model == "sphere":
            power = _cluster_power_sphere(clusters, r, orders, memory=0, block=16)
            body = _cluster_body_power_sphere(clusters, r, orders)
        else:
            power = _cluster_power_beam(clusters, r, orders, memory=0)
            body = _cluster_body_power_beam(clusters, r, orders)
        scale = np.abs(expected).sum(0).max()
        names = ("cluster power", "two-body", "three-body", "four-body", "body total")
        for name, H, E in zip(
            names, (power, *body), (expected.sum(0), *expected, expected.sum(0))
        ):
            assert np.abs(H.numpy() - E).max() < 1e-10 * scale, (model, name)


def test_beam_correlation_and_patterson_of_lattice(triangular, recwarn):
    """One triangular-lattice pattern: the beam correlation matches the model of the
    atom positions and peaks at the angles pair_vector_marks expects, and the
    Patterson peaks at the bond vector."""
    intensity, positions = triangular
    padf = _padf(intensity, (N_PX // 2, N_PX // 2))
    assert not any("n = 1 harmonic" in str(w.message) for w in recwarn), (
        "centered pattern should not warn"
    )
    theta, T = padf.correlation("beam", r_max=6.0)
    M = padf.model_correlation([np.c_[positions, np.zeros(len(positions))]])
    i = int(np.argmin(np.abs(padf.r - BOND)))
    interior = slice(15, 166)
    assert np.corrcoef(T[i, i, interior], M[i, i, interior])[0, 1] > 0.98
    angles = [a for _, a in pair_vector_marks(positions, BOND, 3.0, model="beam")]
    assert angles == [60.0, 120.0, 240.0, 300.0], angles
    for a in angles:
        near = np.abs(theta - a) <= 20
        assert abs(theta[near][np.argmax(T[i, i, near])] - a) <= 2, f"peak near {a} deg"

    image, px = padf.patterson(r_max=4.0)
    c = image.shape[0] // 2
    rho = (
        np.hypot(
            *np.meshgrid(
                np.arange(image.shape[0]) - c, np.arange(image.shape[1]) - c, indexing="ij"
            )
        )
        * px
    )
    shell = np.abs(rho - BOND) < 0.15
    assert image[shell].max() > 3 * np.abs(image[(rho > 0.8) & (rho < 1.8)]).max(), (
        "Patterson should peak at the bond length"
    )


def test_miscentered_pattern_warns(triangular):
    """A pattern transformed about a point 2 px off its center has an n = 1 mean
    harmonic, also with no lower taper, and odd harmonics, which the centered
    kinematic pattern lacks. Tapers longer than the window, which leave no flat
    part, multiply where they overlap, so the window stays below the product of
    the two ramps at mid-window (0.56), and the moments are still normalized."""
    intensity, _ = triangular
    for taper in ((0.1, 0.25), (0.0, 0.0)):
        with pytest.warns(UserWarning, match="n = 1 harmonic"):
            off = _padf(intensity, (N_PX // 2 + 2, N_PX // 2), taper=taper)
    center = (N_PX // 2, N_PX // 2)
    odd = [p.odd_fraction() for p in (_padf(intensity, center), off)]
    assert odd[0] < 1e-6 and odd[1] > 0.1, odd
    narrow = _padf(intensity, center, k_min=0.4, k_max=0.6, taper=(0.15, 0.15))
    assert np.isfinite(narrow.second_moment).all() and narrow.window.max() < 0.6


def test_probe_patterns_bright_field_and_kinematic_limit():
    """The bright-field disk of multislice patterns of a nanocrystalline film is
    measured at its radius alpha / lambda, also when its edge is the last radial
    bin, and single scattering by this thin
    film matches multislice outside the disk. Under plane-wave illumination,
    single scattering by a Mo-S film equals the sum over atoms with their own
    scattering factors, each at its own depth on the Ewald sphere."""
    film = polycrystal(bulk("Si", "diamond", a=5.431, cubic=True), 8.0, 24.0, 8.0, seed=0)
    ds = probe_patterns(film, 4, 10.0, q_max=1.0)
    padf = PairAngleDistributionFunction(ds, energy=200e3)
    expected = 10e-3 / electron_wavelength_angstrom(200e3)
    dq, n = ds.sampling[-1], ds.shape[-1]
    assert abs(padf.bright_field_radius - expected) < 0.5 * dq
    edge = _bright_field_radius(np.arange(10.0), np.r_[np.full(9, 10.0), 1.0])
    assert abs(edge - 8.5) < 1e-12, edge

    kinematic = probe_patterns(film, 4, 10.0, q_max=1.0, kinematic=True).array
    q = np.hypot(*np.meshgrid(np.arange(n) - n // 2, np.arange(n) - n // 2, indexing="ij")) * dq
    outside = q > expected + 2 * dq
    dynamic = ds.array[..., outside]
    error = np.linalg.norm(kinematic[..., outside] - dynamic) / np.linalg.norm(dynamic)
    assert error < 0.06, error

    rng = np.random.default_rng(0)
    width, thickness, energy = 10.0, 6.0, 200e3
    mixed = Atoms(
        numbers=rng.choice([16, 42], 30),
        positions=rng.random((30, 3)) * [width, width, thickness],
        cell=[width, width, thickness],
    )
    pattern = probe_patterns(
        mixed, 1, 1e-3, energy=energy, q_max=2.0, slice_thickness=2.0, kinematic=True
    )
    n = pattern.shape[-1]
    k = (np.arange(n) - n // 2) / width
    q = np.hypot(*np.meshgrid(k, k, indexing="ij"))
    amplitude = 0
    for pos, z in zip(mixed.positions, mixed.numbers):
        depth = 1j * np.pi * electron_wavelength_angstrom(energy) * pos[2] * k**2
        amplitude = amplitude + compute_WK_factor(q.ravel(), int(z), energy).reshape(
            q.shape
        ) * np.outer(
            np.exp(-2j * np.pi * pos[0] * k + depth), np.exp(-2j * np.pi * pos[1] * k + depth)
        )
    ring = (q > 0.05) & (q < 1.9)
    expected, simulated = np.abs(amplitude[ring]) ** 2, pattern.array[0, 0][ring]
    scale = (simulated @ expected) / (simulated @ simulated)
    error = np.linalg.norm(scale * simulated - expected) / np.linalg.norm(expected)
    assert error < 1e-4, error


def test_split_counts_removes_shot_noise_bias():
    """Poisson noise on a flat pattern biases the second moment at k = k'; the
    cross moment of two random halves of the counts does not. A memory budget
    of a few patterns per chunk gives the same moments. When each electron
    gives 2 counts on its pixel and 1 on a neighbor (charge sharing), the halves
    still share electrons; detector_clusters measures 3 counts per electron, and
    the noise-only patterns redrawn with its events remove the bias, which is
    then all of the measured fluctuation. Electrons that land next to each other
    count as one event, so a few percent too much is removed."""
    counts = np.random.default_rng(0).poisson(20.0, size=(200, 1, 48, 48)).astype(np.float32)
    ds = Dataset4dstem.from_array(
        counts, origin=(0, 0, -24, -24), sampling=(1, 1, 1, 1), units=["pixels"] * 4
    )
    S = [
        PairAngleDistributionFunction(ds, k_min=4, k_max=20, split_counts=split).second_moment
        for split in (False, True)
    ]
    bias = [np.diagonal(s[1:], axis1=1, axis2=2).real.mean() for s in S]
    assert bias[0] > 0 and abs(bias[1]) < 0.1 * bias[0], bias
    chunked = PairAngleDistributionFunction(
        ds, k_min=4, k_max=20, split_counts=True, max_memory_gb=2e-3
    ).second_moment
    assert np.abs(chunked - S[1]).max() < 1e-12 * np.abs(S[1]).max()

    rng = np.random.default_rng(1)
    electrons = rng.poisson(0.005, size=(400, 48, 48))
    k, r, c = (np.repeat(x, electrons[np.nonzero(electrons)]) for x in np.nonzero(electrons))
    shared = np.zeros((400, 48, 48))
    np.add.at(shared, (k, r, c), 2)
    step = np.array([(0, 1), (0, -1), (1, 0), (-1, 0)])[rng.integers(0, 4, k.size)]
    r, c = r + step[:, 0], c + step[:, 1]
    on = (r >= 0) & (r < 48) & (c >= 0) & (c < 48)
    np.add.at(shared, (k[on], r[on], c[on]), 1)
    ds = Dataset4dstem.from_array(
        shared[:, None], origin=(0, 0, -24, -24), sampling=(1, 1, 1, 1), units=["pixels"] * 4
    )
    clusters = detector_clusters(ds)
    assert abs(clusters.counts_per_electron - 3) < 0.2, clusters.counts_per_electron
    split, corrected = (
        PairAngleDistributionFunction(
            ds, k_min=4, k_max=20, n_phi=90, split_counts=True, detector_clusters=x
        )
        for x in (None, clusters)
    )
    bias = [
        np.diagonal(p._part("fluctuation")[1:], axis1=1, axis2=2).real.mean()
        for p in (split, corrected)
    ]
    assert bias[0] > 0 and abs(bias[1]) < 0.25 * bias[0], bias
    assert 0.9 < corrected.detector_bias_fraction < 1.15, corrected.detector_bias_fraction


def test_descan_origins():
    """The direct beam moves on a plane over the scan; the fit finds it to a few
    hundredths of a pixel, also when two patterns have a brighter hot pixel."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:8, :8]
    beam = np.stack([14.3 + 0.35 * yy - 0.1 * xx, 16.1 - 0.25 * yy + 0.2 * xx], -1)
    r, c = np.mgrid[:32, :32]
    distance2 = (r - beam[..., :1, None]) ** 2 + (c - beam[..., 1:, None]) ** 2
    patterns = rng.poisson(200 * np.exp(-distance2 / 1.28) + 0.05).astype(float)
    patterns[0, 3, 2, 2] = patterns[5, 5, 28, 3] = 1000
    error = np.abs(descan_origins(patterns) - beam).max()
    assert error < 0.05, error


def test_order_parameter_removes_noise_bias():
    """Eight groups share a distinct map and a self map, each group with noise
    three times the distinct amplitude. The distinct fraction of their average
    is biased toward 1 by the noise; order_parameter recovers the true value
    inside its confidence interval. Points with a pair vector shorter than 2 A
    hold 100 times more noise and are left out. Groups of noise alone have no
    significant angular variance, so Omega is not measurable (nan)."""
    rng = np.random.default_rng(0)
    r, theta = np.arange(0, 4.05, 0.1), np.arange(0, 181.0)
    shape = (r.size, r.size, theta.size)
    distinct, self_term = rng.normal(size=shape), 0.8 * rng.normal(size=shape)
    noise = 3.0 * rng.normal(size=(8, *shape))
    noise[:, np.minimum.outer(r, r) < 2.0] *= 100
    groups, self_groups = distinct + noise, self_term + 0.1 * rng.normal(size=(8, *shape))
    omega = order_parameter(groups, self_groups, r, theta, r_range=(2.0, 4.0), r_min=2.0)
    assert np.allclose(omega.r_eff, [2.5, 3.5]), omega.r_eff

    r_eff, r_short = np.maximum.outer(r, r), np.minimum.outer(r, r)
    weight = np.sin(np.deg2rad(theta))

    def variance(x):
        """Variance over a bin with each angle weighted by its solid angle."""
        w = np.broadcast_to(weight, x.shape)
        return np.average((x - np.average(x, weights=w)) ** 2, weights=w)

    truth, naive = [], []
    for lo in (2.0, 3.0):
        inside = (r_eff >= lo) & (r_eff < lo + 1) & (r_short >= 2.0)
        d, s = variance(distinct[inside]), variance(self_term[inside])
        truth.append(d / (d + s))
        d, s = variance(groups.mean(0)[inside]), variance(self_groups.mean(0)[inside])
        naive.append(d / (d + s))
    truth, naive = np.mean(truth), np.mean(naive)
    assert omega.interval[0] <= truth <= omega.interval[1], (omega.value, omega.interval, truth)
    assert abs(omega.value - truth) < 0.02, (omega.value, truth)
    assert naive > truth + 0.1, (naive, truth)

    noise_only = order_parameter(noise, 0.1 * rng.normal(size=noise.shape), r, theta, (2.0, 4.0))
    assert np.isnan(noise_only.value) and np.isnan(noise_only.profile).all(), noise_only
    assert omega.distinct_significance is not None and (omega.distinct_significance > 3.0).all()
    assert np.all(noise_only.distinct_significance < 3.0)


def test_self_term_removal(triangular):
    """Theta leaves out the correlation of each pair vector with itself near
    0 deg on r = r', which Theta_self holds, in both rotation models and in the
    Martin PADF, and the fitted amplitude peaks at the bond length. For the
    sphere model the fitted self term of the atom positions is their exact
    two-body term, and without self-term removal the model is the sum of its
    two-, three- and four-body terms. A single pattern has no fluctuation part,
    so the sphere model uses the total second moment. The projected pair
    distribution of the mean pattern, which holds that two-body information
    instead, matches the atom positions (one projection has no 3D pair
    distribution), and its first neighbor shell holds the bond length and stops
    short of the next shell."""
    intensity, positions = triangular
    cluster = [np.c_[positions, np.zeros(len(positions))]]
    padf = _padf(intensity, (N_PX // 2, N_PX // 2))
    with pytest.raises(ValueError, match="more than one pattern"):
        padf.correlation("sphere", part="fluctuation")
    for model, method in (("beam", "moments"), ("sphere", "moments"), ("sphere", "martin")):
        case = f"{model}, {method}"
        _, T = padf.correlation(model, method=method, r_max=4.0, remove_self=True)
        i = int(np.argmin(np.abs(padf.r - BOND)))
        small = padf.theta_deg <= 15
        spike = [
            np.abs(V[i, i, small]).max() / np.abs(V[i, i, 30:150]).max()
            for V in (T + padf.Theta_self, T)
        ]
        assert spike[1] < 0.4 * spike[0], (case, spike)
        u, h = padf.self_amplitude
        assert abs(u[np.argmax(h.sum(0))] - BOND) <= 0.1, case
        if model == "sphere":
            M_self = padf.model_correlation(cluster, return_self=True)[1]
            two_body = padf.model_body_terms(cluster).two_body
            assert np.corrcoef(M_self[i, i], two_body[i, i])[0, 1] > 0.99, case
        else:
            g2 = padf.pair_distribution()
            g2_model = padf.model_pair_distribution(cluster)
            inside = padf.r > 1.0
            assert np.corrcoef(g2[inside], g2_model[inside])[0, 1] > 0.98
            lo, hi = padf.neighbor_shell(g2=g2)
            assert lo < BOND < hi < 0.5 * (1 + np.sqrt(3)) * BOND, (lo, hi)
    padf.correlation("sphere", method="martin", r_max=4.0, remove_self=False)
    M, terms = padf.model_correlation(cluster), padf.model_body_terms(cluster)
    assert np.abs(sum(terms[:3]) - M).max() < 1e-10 * np.abs(M).max()


def test_martin_method():
    """The Martin PADF of bcc Fe cluster patterns matches its model, processed
    the same way, at r = r' = the first shell, with peaks at the bond angles."""
    fe = bulk("Fe", "bcc", a=2.87, cubic=True) * (8, 8, 8)
    ds = cluster_patterns(fe, 200, n_px=96, q_max=3.5, r_cluster=6.0, blur_px=0.0, seed=0)
    padf = PairAngleDistributionFunction(
        ds, fq=lambda q: compute_WK_factor(q, 26, 200e3).real, k_min=0.1
    )
    with pytest.raises(ValueError, match="sphere model only"):
        padf.correlation("beam", method="martin")
    theta, T = padf.correlation("sphere", method="martin", l_max=30, r_max=4.0)
    assert padf.Theta_self is None
    M = padf.model_correlation([pos for pos, _ in random_clusters(fe, 100, 6.0, seed=1)])
    i = int(np.argmin(np.abs(padf.r - 2.485)))
    interior = slice(15, 166)
    assert np.corrcoef(T[i, i, interior], M[i, i, interior])[0, 1] > 0.9
    for a in (70.5, 109.5):
        near = np.abs(theta - a) <= 15
        assert abs(theta[near][np.argmax(T[i, i, near])] - a) <= 3, f"peak near {a} deg"


def test_analytic_bias_matches_mc_and_angular_psf_and_coherence(triangular):
    """Analytic compound-Poisson charge-sharing bias agrees with MC redraw;
    angular_transfer and nonneg_self run cleanly; speckle_coherence separates
    correlated probes from independent noise."""
    rng = np.random.default_rng(7)
    electrons = rng.poisson(0.005, size=(300, 48, 48))
    k, r, c = (np.repeat(x, electrons[np.nonzero(electrons)]) for x in np.nonzero(electrons))
    shared = np.zeros((300, 48, 48))
    np.add.at(shared, (k, r, c), 2)
    step = np.array([(0, 1), (0, -1), (1, 0), (-1, 0)])[rng.integers(0, 4, k.size)]
    r, c = r + step[:, 0], c + step[:, 1]
    on = (r >= 0) & (r < 48) & (c >= 0) & (c < 48)
    np.add.at(shared, (k[on], r[on], c[on]), 1)
    ds = Dataset4dstem.from_array(
        shared.reshape(15, 20, 48, 48), origin=(0, 0, -24, -24), sampling=(1, 1, 1, 1), units=["px"] * 4
    )
    clusters = detector_clusters(ds)
    p_an = PairAngleDistributionFunction(
        ds, k_min=4, k_max=20, n_phi=90, split_counts=True, detector_clusters=clusters,
        detector_bias_mode="analytic",
    )
    p_mc = PairAngleDistributionFunction(
        ds, k_min=4, k_max=20, n_phi=90, split_counts=True, detector_clusters=clusters,
        detector_bias_mode="mc",
    )
    assert abs(p_an.detector_bias_fraction - p_mc.detector_bias_fraction) < 0.15
    coh_noise = speckle_coherence(ds, origin=(24, 24), n_phi=60, k_min=4, k_max=20)
    assert abs(coh_noise["mean"]) < 0.08, coh_noise

    # Correlated scan: smooth spatially varying speckle across scan grid -> high coherence
    base = rng.normal(size=(8, 8, 48, 48))
    corr_scan = 0.25 * (
        base + np.roll(base, 1, axis=0) + np.roll(base, 1, axis=1) + np.roll(np.roll(base, 1, axis=0), 1, axis=1)
    ) + 5.0
    ds_coh = Dataset4dstem.from_array(
        corr_scan, origin=(0, 0, -24, -24), sampling=(1, 1, 1, 1), units=["px"] * 4
    )
    coh_sig = speckle_coherence(ds_coh, origin=(24, 24), n_phi=60, k_min=4, k_max=20)
    assert coh_sig["mean"] > 0.35, coh_sig

    intensity, _ = triangular
    padf = _padf(intensity, (N_PX // 2, N_PX // 2))
    T = padf.angular_transfer(k_alpha=0.05, sigma_det=0.01, orders=np.array([0, 6, 12]))
    assert np.allclose(T[0], 1.0) and T[2, 10] < T[1, 10] < 1.0
    padf.correlation("sphere", r_max=4.0, angular_psf=(0.05, 0.01), nonneg_self=True)
    assert np.all(padf.self_amplitude[1] >= -1e-12)
