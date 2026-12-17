import numpy as np
import pytest
import torch

from quantem.core.datastructures.dataset4dstem import Dataset4dstem
from quantem.core.utils.utils import to_numpy
from quantem.diffraction.pdf_unmixing import PDFUnmixing, _estimate_noise, _parse_formula
from quantem.diffraction.polar import PairDistributionFunction

# ============================================================================
# Synthetic PDFs
# ============================================================================

R = np.arange(0.0, 10.0, 0.02)
FIT = (R >= 1.4) & (R <= 8.0)
FORMULAS = {"A": "AlO1.5", "B": "TiO2"}
K_RANGE = (0.4, 2.4)


def _curve(peaks):
    """A G(r)-like curve: Gaussian peaks on a falling baseline."""
    G = sum(h * np.exp(-((R - p) ** 2) / (2 * 0.08**2)) for p, h in peaks)
    return G - 0.3 * R * np.exp(-R / 2)


CURVE_A = _curve([(1.85, 2.0), (3.1, 1.0), (4.4, 0.6)])
CURVE_B = _curve([(1.95, 2.5), (3.4, 1.2), (4.9, 0.7)])
CURVE_MIX = _curve([(2.6, 0.8), (3.8, -0.5)])  # structure that forms only on mixing


def _map(w, noise=0.002, mixing=0.0, seed=0):
    """PDFs with weight w (scan_row, scan_col) of B and 1 - w of A, plus noise."""
    rng = np.random.default_rng(seed)
    w = w[..., None]
    G = w * CURVE_B + (1 - w) * CURVE_A + mixing * w * (1 - w) * CURVE_MIX
    return G + noise * rng.standard_normal(G.shape)


def _rms_off(curve, truth):
    """Rms difference over the fit range, relative to the truth's rms."""
    return np.sqrt(np.mean((curve[FIT] - truth[FIT]) ** 2) / np.mean(truth[FIT] ** 2))


@pytest.fixture
def graded():
    """A 12 x 10 map whose B weight rises from 0 to 1 down the rows."""
    w = np.repeat(np.linspace(0, 1, 12)[:, None], 10, axis=1)
    return _map(w), w


def _rows(n_rows, rows):
    mask = np.zeros((n_rows, 10), dtype=bool)
    mask[rows] = True
    return mask


# ============================================================================
# Construction
# ============================================================================


class TestConstruction:
    def test_direct_init_without_token_raises(self, graded):
        G, _ = graded
        with pytest.raises(RuntimeError, match="Direct instantiation"):
            PDFUnmixing(G, R, ["A", "B"], {}, {}, None, None, (1.4, 8.0), 1.0, "cpu")

    def test_a_line_of_pdfs_gets_one_scan_column(self, graded):
        G, _ = graded
        u = PDFUnmixing.from_array(G[:, 0], R)
        assert u.Gr.shape == (12, 1, len(R))

    def test_component_names_from_a_number(self):
        u = PDFUnmixing.from_array(
            _map(np.zeros((3, 3))), R, components=3, references={"A": CURVE_A}
        )
        assert u.components == ["A", "component_1", "component_2"]

    def test_reference_must_be_a_component(self, graded):
        G, _ = graded
        with pytest.raises(ValueError, match="not one of the components"):
            PDFUnmixing.from_array(G, R, components=["A", "B"], references={"C": CURVE_A})

    def test_noise_estimate_ignores_a_steady_gradient(self):
        w = np.repeat(np.linspace(0, 1, 40)[:, None], 30, axis=1)
        G = torch.from_numpy(_map(w, noise=0.01)[..., FIT])
        assert _estimate_noise(G) == pytest.approx(0.01, rel=0.05)


# ============================================================================
# Formulas and scattering
# ============================================================================


class TestFormulas:
    def test_parse_formula(self):
        assert _parse_formula("SrTiO3") == {"Sr": 1.0, "Ti": 1.0, "O": 3.0}
        assert _parse_formula("Cu0.6Zr0.4") == {"Cu": 0.6, "Zr": 0.4}
        assert _parse_formula("AlO1.3-1.6") == {"Al": 1.0, "O": (1.3, 1.6)}
        assert _parse_formula({"Al": 1, "O": (1.3, 1.6)}) == {"Al": 1.0, "O": (1.3, 1.6)}

    def test_unreadable_formula_raises(self):
        for formula, message in [("Al(O)1.5", "Cannot read"), ("Xy2", "Unknown element")]:
            with pytest.raises(ValueError, match=message):
                _parse_formula(formula)

    def test_scattering_per_formula_unit(self):
        u = PDFUnmixing.from_array(
            _map(np.zeros((3, 3))), R, components=["A", "B"], formulas=FORMULAS, k_range=K_RANGE
        )
        scattering = u._scattering(u._formula_versions()[0])
        assert scattering["B"] / scattering["A"] == pytest.approx(2.16, abs=0.02)


# ============================================================================
# Curves and weights
# ============================================================================


class TestCurvesAndWeights:
    def test_weights_with_every_reference(self, graded):
        G, w = graded
        refs = {"A": CURVE_A, "B": CURVE_B}
        torch_refs = {name: torch.from_numpy(curve) for name, curve in refs.items()}
        inputs = {
            "numpy": (G, R, refs),
            "torch": (torch.from_numpy(G), torch.from_numpy(R), torch_refs),
        }
        for kind, (Gr, r, references) in inputs.items():
            u = PDFUnmixing.from_array(Gr, r, components=["A", "B"], references=references)
            weights = u.fit_weights(returnval=True)
            assert np.allclose(weights.sum(axis=-1), 1), kind
            assert (weights >= 0).all(), kind
            assert np.allclose(weights[..., 1], w, atol=0.01), kind
        assert u.misfit.mean() == pytest.approx(1.0, rel=0.2)  # noise only
        assert u.status == "all curves are references"

    def test_missing_curve_from_a_region_of_known_composition(self, graded):
        G, w = graded
        u = PDFUnmixing.from_array(
            G,
            R,
            components=["A", "B"],
            references={"A": CURVE_A},
            formulas=FORMULAS,
            k_range=K_RANGE,
        )
        # rows 6-7 have G(r) weights 0.55 and 0.64; turn them into formula units
        scattering = u._scattering(u._formula_versions()[0])
        per_unit = np.array(
            [(1 - w[6:8, 0]).mean() / scattering["A"], w[6:8, 0].mean() / scattering["B"]]
        )
        fractions = per_unit / per_unit.sum()
        u.infer_curves(known_regions=[(_rows(12, [6, 7]), dict(zip("AB", fractions)))])
        u.fit_weights()
        assert _rms_off(u.curves[1], CURVE_B) < 0.01
        assert np.allclose(u.weights[..., 1], w, atol=0.01)
        assert u.curve_sources == ["reference", "known regions"]

    def test_pure_region_needs_no_formulas(self, graded):
        G, _ = graded
        u = PDFUnmixing.from_array(G, R, components=["A", "B"], references={"A": CURVE_A})
        u.infer_curves(known_regions=[(_rows(12, [11]), {"B": 1.0})])
        assert _rms_off(u.curves[1], CURVE_B) < 0.01

    def test_two_known_regions_without_references(self, graded):
        G, w = graded
        u = PDFUnmixing.from_array(G, R, components=["A", "B"])
        regions = [(_rows(12, [r]), {"A": 1 - w[r, 0], "B": w[r, 0]}) for r in (3, 9)]
        u.infer_curves(known_regions=regions, as_weights=True)
        assert _rms_off(u.curves[0], CURVE_A) < 0.02
        assert _rms_off(u.curves[1], CURVE_B) < 0.02
        assert "assumed weights" in u.status

    def test_known_regions_must_have_different_compositions(self, graded):
        G, _ = graded
        u = PDFUnmixing.from_array(G, R, components=["A", "B"])
        same = {"A": 0.5, "B": 0.5}
        with pytest.raises(ValueError, match="different compositions"):
            u.infer_curves(
                known_regions=[(_rows(12, [3]), same), (_rows(12, [9]), same)], as_weights=True
            )

    def test_purest_pixels_without_references(self, graded):
        G, w = graded
        u = PDFUnmixing.from_array(G, R, components=2)
        u.infer_curves()
        u.fit_weights()
        # which recovered curve is which is up to the user; here B is the one nearer B
        b = int(_rms_off(u.curves[1], CURVE_B) < _rms_off(u.curves[0], CURVE_B))
        assert _rms_off(u.curves[b], CURVE_B) < 0.02
        assert _rms_off(u.curves[1 - b], CURVE_A) < 0.02
        assert np.allclose(u.weights[..., b], w, atol=0.02)
        assert "purest pixels" in u.status

    def test_total_variation_lowers_the_weight_error(self):
        w = np.zeros((24, 20))
        w[8:16, 6:14] = 0.7
        G = _map(w, noise=0.3)
        u = PDFUnmixing.from_array(
            G, R, components=["A", "B"], references={"A": CURVE_A, "B": CURVE_B}
        )
        plain = u.fit_weights(returnval=True)
        smooth = u.fit_weights(tv_strength=2.0, returnval=True)
        assert np.allclose(smooth.sum(axis=-1), 1, atol=1e-5)
        assert smooth.min() >= 0
        error_plain = np.sqrt(np.mean((plain[..., 1] - w) ** 2))
        error_smooth = np.sqrt(np.mean((smooth[..., 1] - w) ** 2))
        assert error_smooth < 0.7 * error_plain

    def test_fit_weights_needs_curves(self, graded):
        G, _ = graded
        with pytest.raises(RuntimeError, match="infer_curves"):
            PDFUnmixing.from_array(G, R).fit_weights()


# ============================================================================
# Extract mode
# ============================================================================


class TestExtract:
    def test_refined_curve_absorbs_the_mixing_structure(self, graded):
        _, w = graded
        G = _map(w, mixing=1.0)
        u = PDFUnmixing.from_array(G, R, components=["A", "B"], references={"A": CURVE_A})
        middle = w[6:8, 0].mean()
        u.infer_curves(
            known_regions=[(_rows(12, [6, 7]), {"A": 1 - middle, "B": middle})], as_weights=True
        )
        u.fit_weights()
        before = np.sqrt(np.mean(u.misfit**2))
        u.refine_curves()
        # one curve cannot carry every composition's mixing, but it fits better on average
        assert np.sqrt(np.mean(u.misfit**2)) < 0.9 * before
        assert u.curve_sources[1] == "known regions, refined over the scan"
        assert "MCR-ALS" in u.status

    def test_refine_curves_on_selected_positions(self, graded):
        G, w = graded
        G[9:] += 0.5 * np.exp(-((R - 6.0) ** 2) / (2 * 0.1**2))  # rows 9-11 carry an extra peak
        middle = w[6:8, 0].mean()
        known = [(_rows(12, [6, 7]), {"A": 1 - middle, "B": middle})]

        def refined(mask):
            u = PDFUnmixing.from_array(G, R, components=["A", "B"], references={"A": CURVE_A})
            u.infer_curves(known_regions=known, as_weights=True)
            u.refine_curves(mask=mask)
            return u.curves[1]

        assert _rms_off(refined(None), CURVE_B) > 0.05  # unmasked, the curve takes up the peak
        assert _rms_off(refined(_rows(12, range(9))), CURVE_B) < 0.01

    def test_remainders_recover_the_missing_curve(self, graded):
        G, w = graded
        u = PDFUnmixing.from_array(G, R, components=["A", "B"], references={"A": CURVE_A})
        u.infer_curves(known_regions=[(_rows(12, [11]), {"B": 1.0})])
        u.fit_weights()
        remainders = u.calculate_remainders(returnval=True)  # (12, 10, n_r)
        assert np.isnan(remainders[0]).all()  # pure A: nothing left
        assert all(_rms_off(rem, CURVE_B) < 0.05 for rem in remainders[3:, 0])
        binned = u.calculate_remainders(bin_size=2, returnval=True)
        assert binned.shape == (6, 5, len(R))
        assert all(_rms_off(rem, CURVE_B) < 0.05 for rem in binned[2:, 0])
        regions = [_rows(12, [5, 6]), _rows(12, [10, 11])]
        by_region = u.calculate_remainders(regions=regions, returnval=True)
        assert by_region.shape == (2, len(R))
        assert all(_rms_off(rem, CURVE_B) < 0.05 for rem in by_region)

    def test_mixing_curve_with_every_reference(self, graded):
        _, w = graded
        G = _map(w, mixing=1.0)
        u = PDFUnmixing.from_array(
            G, R, components=["A", "B"], references={"A": CURVE_A, "B": CURVE_B}
        )
        u.fit_weights()
        before = np.sqrt(np.mean(u.misfit**2))
        mixing = u.fit_mixing_curve(returnval=True)
        # the true mixing structure without its part along B - A, which the weights take up
        d = CURVE_B - CURVE_A
        expected = CURVE_MIX - (CURVE_MIX[FIT] @ d[FIT]) / (d[FIT] @ d[FIT]) * d
        assert _rms_off(mixing, expected) < 0.05
        assert np.allclose(u.mixing_weight, u.weights[..., 0] * u.weights[..., 1])
        assert np.sqrt(np.mean(u.misfit**2)) < 0.3 * before
        u.fit_weights()
        assert u.mixing_curve is None  # new weights: the old mixing curve no longer applies


# ============================================================================
# Support membranes
# ============================================================================


@pytest.fixture
def membrane_scan():
    """A membrane (curve A) under a sample (curve B) whose amount varies down the rows.

    The membrane's background level is 1 everywhere and the sample's grows from 0 (a
    bare patch in rows 0-1) to 3, so the membrane's weight is 1 / (1 + sample level).
    """
    sample_level = np.repeat(np.linspace(0, 3, 16)[:, None], 10, axis=1)
    sample_level[:2] = 0
    background = 1 + sample_level
    G = _map(sample_level / background, noise=0.001)
    return G, background


class TestMembrane:
    @pytest.mark.parametrize(
        "route",
        [
            {"bare_mask": _rows(16, [0, 1])},
            {"regions": [_rows(16, [4, 5]), _rows(16, [9, 10]), _rows(16, [14, 15])]},
            {"dose_ratio": 2.0, "reference_background_level": 0.5},
        ],
    )
    def test_routes_to_the_membrane_constant(self, membrane_scan, route):
        G, background = membrane_scan
        u = PDFUnmixing.from_array(
            G,
            R,
            components=["membrane", "sample"],
            references={"membrane": CURVE_A},
            background_level=background,
        )
        u.fit_membrane(**route)
        assert u.membrane_constant == pytest.approx(1.0, rel=0.01)
        remainders = u.calculate_remainders(returnval=True)
        assert all(_rms_off(rem, CURVE_B) < 0.02 for rem in remainders[4:, 0])

    def test_assumed_weight(self, membrane_scan):
        G, background = membrane_scan
        u = PDFUnmixing.from_array(
            G,
            R,
            components=["membrane", "sample"],
            references={"membrane": CURVE_A},
            background_level=background,
        )
        u.fit_membrane(weight=0.3)
        assert u.membrane_constant == pytest.approx(0.3 * background.mean())
        assert "assumed" in u.status

    def test_needs_background_level_and_one_route(self, membrane_scan):
        G, background = membrane_scan
        args = dict(components=["membrane", "sample"], references={"membrane": CURVE_A})
        with pytest.raises(ValueError, match="background_level"):
            PDFUnmixing.from_array(G, R, **args).fit_membrane(weight=0.3)
        u = PDFUnmixing.from_array(G, R, background_level=background, **args)
        with pytest.raises(ValueError, match="exactly one"):
            u.fit_membrane(weight=0.3, dose_ratio=1.0)


# ============================================================================
# Amounts
# ============================================================================


class TestAmounts:
    def test_amounts_invert_the_composition(self, graded):
        G, _ = graded
        u = PDFUnmixing.from_array(
            G,
            R,
            components=["A", "B"],
            references={"A": CURVE_A, "B": CURVE_B},
            formulas={"A": "AlO1.3-1.7", "B": "TiO2"},
            k_range=K_RANGE,
        )
        u.fit_weights()
        amounts = u.calculate_amounts(returnval=True)
        scattering = u._scattering(u._formula_versions()[0])
        per_unit = u.weights / np.array([scattering["A"], scattering["B"]])
        assert np.allclose(amounts, per_unit / per_unit.sum(axis=-1, keepdims=True), atol=1e-6)
        low, high = u.amounts_range
        assert (low <= amounts + 1e-9).all() and (amounts <= high + 1e-9).all()
        assert (high[1:11, :, 1] > low[1:11, :, 1]).all()  # the oxygen range matters in mixtures
        assert u.elements == ["Al", "O", "Ti"]
        a = amounts[6, 0]  # formula units of A and B in a mixed row
        atoms = np.array([a[0], 1.5 * a[0] + 2 * a[1], a[1]])  # Al, O, Ti from AlO1.5 and TiO2
        assert np.allclose(u.element_fractions[6, 0], atoms / atoms.sum())

    def test_amounts_need_every_formula(self, graded):
        G, _ = graded
        u = PDFUnmixing.from_array(
            G,
            R,
            components=["A", "B"],
            references={"A": CURVE_A, "B": CURVE_B},
            formulas={"A": "AlO1.5"},
            k_range=K_RANGE,
        )
        u.fit_weights()
        with pytest.raises(ValueError, match="formula"):
            u.calculate_amounts()


# ============================================================================
# From a PairDistributionFunction
# ============================================================================


class TestFromPdf:
    @pytest.fixture
    def pdf(self):
        ny = nx = 64
        y, x = np.ogrid[:ny, :nx]
        radius = np.hypot(y - 31.5, x - 31.5)
        pattern = 0.5 + 400 * np.exp(-(radius**2) / 18) + 6 * np.exp(-radius / 20)
        array = np.stack([[pattern * (1 + 0.05 * (i + j)) for j in range(3)] for i in range(2)])
        data = Dataset4dstem.from_array(
            array=array.astype(np.float32),
            origin=(0, 0, 0, 0),
            sampling=(1.0, 1.0, 0.04, 0.04),
            units=["nm", "nm", "1/Angstrom", "1/Angstrom"],
        )
        return PairDistributionFunction.from_data(data, find_origin=False)

    def test_from_pdf_takes_the_map_background_and_k_range(self, pdf):
        pdf.calculate_Gr_map(k_min_fit=0.2, k_max_window=1.2, r_max=10.0)
        u = PDFUnmixing.from_pdf(pdf)
        assert np.allclose(to_numpy(u.Gr), pdf.reduced_pdf_map)
        # every pattern is the same one scaled by 1 + 0.05 (i + j), and so is its background
        level = to_numpy(u.background_level)
        scale = 1 + 0.05 * np.add.outer(np.arange(2), np.arange(3))
        assert np.allclose(level / level[0, 0], scale, rtol=1e-3)
        assert u.k_range == (pdf.kmin_window, pdf.kmax_window)

    def test_from_pdf_needs_the_map(self, pdf):
        with pytest.raises(RuntimeError, match="calculate_Gr_map"):
            PDFUnmixing.from_pdf(pdf)
