from __future__ import annotations

import itertools
import re
from typing import TYPE_CHECKING, Self

import matplotlib.pyplot as plt
import numpy as np
import torch
from ase.data import atomic_numbers
from numpy.typing import NDArray

from quantem.core.io.serialize import AutoSerialize
from quantem.core.utils.utils import to_numpy
from quantem.diffraction.crystal import electron_scattering_factor

if TYPE_CHECKING:
    from quantem.diffraction.polar import PairDistributionFunction


class PDFUnmixing(AutoSerialize):
    """Split reduced PDFs G(r) into component PDFs and their weights

    Every measured G(r) is modelled as a weighted sum of a few component curves,
    G(r) = sum_j w_j C_j(r), where at each probe position the weights are >= 0 and add
    to 1. A component's curve is either a reference (a G(r) processed exactly like the
    mixed PDFs) or missing, in which case it is inferred from the data. Two modes share
    the first steps:

    - Quantify: every component has a curve, either a reference or one inferred from
      regions of known composition (``infer_curves``). With a reference for every
      component, the curves are set on creation and ``infer_curves`` is not needed. The
      weights are fitted with the curves fixed (``fit_weights``). They are shares of the
      scattering, not of atoms, so each component's formula is needed to convert them
      to amounts in formula units (``calculate_amounts``).
    - Extract: some references are known, and the goal is the PDF of everything else,
      including contributions from structure that none of the pure-phase references
      contain. The references are subtracted at every position or region
      (``calculate_remainders``), and ``refine_curves`` can return one curve for the
      rest, fitted to the whole scan or to selected positions by multivariate curve
      resolution with alternating least squares (MCR-ALS).

    With every component's curve given, ``fit_mixing_curve`` fits one more curve, the
    mixing curve: the remaining PDF contribution, which arises from structural
    differences not present in any of the pure-phase reference PDFs.

    A support membrane measured separately is a reference that scatters the same amount
    at every position. Its weight at a position is therefore inversely proportional to
    that position's total scattering, which the fitted background level follows
    (``fit_membrane``).

    Missing curves are not unique: moving part of a reference curve into or out of a
    missing curve, with matching changes to the weights, fits the data equally well
    (rotational ambiguity). The PDFs alone therefore cannot set how much of each
    reference a missing curve contains. ``infer_curves`` fixes this from regions of
    known composition or a pure region (``known_regions``). Without them, it takes each
    missing curve from its purest pixels: the positions whose PDFs lie farthest out in
    principal-component space, where the data are closest to that component alone (see
    ``infer_curves``). That is exact only if some positions contain a single component,
    and ``status`` records the assumption.

    Attributes
    ----------
    Gr : torch.Tensor
        Mixed PDFs, shape (scan_row, scan_col, n_r). A line of PDFs has scan_col = 1.
    components : list of str
        Component names, in the order of the last axis of ``weights``.
    references : dict of str to torch.Tensor
        Reference curves, shape (n_r,), for any subset of the components.
    formulas : dict of str to dict
        Element counts of each component's formula. A count may be a (low, high) range.
    background_level : torch.Tensor or None
        Each PDF's fitted background B(k) averaged over the k range, shape
        (scan_row, scan_col). Needed for a support membrane.
    k_range : tuple of float or None
        k range (1/Å) of the G(r) window, over which scattering factors are averaged.
    fit_range : tuple of float
        r range (Å) over which the weights are fitted.
    noise_level : float
        Noise of a single G(r), the unit of ``misfit``.
    device : str
        Torch device used for computation.
    curve_sources : list of str or None
        Where each component curve comes from. Set on creation when every component has
        a reference, otherwise by ``infer_curves``.
    purest_pixels : dict of str to torch.Tensor
        For each curve taken from the purest pixels, a boolean (scan_row, scan_col) map
        of the positions averaged into it.
    membrane_constant : float or None
        Membrane scattering level c, set by ``fit_membrane``: the membrane's weight at a
        position is c / background_level.
    elements : list of str or None
        Element symbols, in the order of ``element_fractions``.

    Exposed as read-only numpy-valued properties:

    r : NDArray
        Real-space radial axis in Å.
    curves : NDArray or None
        Component curves (n_components, n_r).
    weights : NDArray or None
        Weight maps (scan_row, scan_col, n_components).
    misfit : NDArray or None
        Rms misfit at each position over the fit range, in units of ``noise_level``.
    remainders : NDArray or None
        PDFs left after removing the references, set by ``calculate_remainders``.
    mixing_curve, mixing_weight : NDArray or None
        The PDF contribution not present in any pure-phase reference (n_r,) and its
        weight map (scan_row, scan_col), set by ``fit_mixing_curve``.
    amounts, amounts_range, element_fractions : NDArray or None
        Set by ``calculate_amounts``.
    status : str
        The assumptions behind the current results.

    Examples
    --------
    Quantify with an AlOx and a TiOx reference, which set the curves on creation:

    >>> import quantem as em
    >>> rdf.calculate_Gr_map(k_min_fit=0.4, k_max_window=2.4, r_max=10.0)
    >>> unmix = em.diffraction.PDFUnmixing.from_pdf(
    ...     rdf,
    ...     components=["AlOx", "TiOx"],
    ...     references={"AlOx": G_alox, "TiOx": G_tiox},
    ...     formulas={"AlOx": "AlO1.3-1.6", "TiOx": "TiO1.8-2.1"},
    ... )
    >>> unmix.fit_weights()
    >>> unmix.calculate_amounts()

    With only the AlOx reference, the TiOx curve is first inferred from a layer of known
    composition:

    >>> unmix = em.diffraction.PDFUnmixing.from_pdf(
    ...     rdf,
    ...     components=["AlOx", "TiOx"],
    ...     references={"AlOx": G_alox},
    ...     formulas={"AlOx": "AlO1.3-1.6", "TiOx": "TiO1.8-2.1"},
    ... )
    >>> unmix.infer_curves(known_regions=[(layer_mask, {"AlOx": 0.2, "TiOx": 0.8})])
    >>> unmix.fit_weights()
    >>> unmix.calculate_amounts()

    Extract the PDF of a sample on a support membrane, with a bare patch in the scan:

    >>> unmix = em.diffraction.PDFUnmixing.from_pdf(
    ...     rdf, components=["membrane", "sample"], references={"membrane": G_membrane}
    ... )
    >>> unmix.fit_membrane(bare_mask=bare)
    >>> unmix.calculate_remainders(bin_size=2)
    """

    _token = object()

    def __init__(
        self,
        Gr: torch.Tensor,
        r: torch.Tensor,
        components: list[str],
        references: dict[str, torch.Tensor],
        formulas: dict[str, dict[str, float | tuple[float, float]]],
        background_level: torch.Tensor | None,
        k_range: tuple[float, float] | None,
        fit_range: tuple[float, float],
        noise_level: float,
        device: str,
        _token: object | None = None,
    ):
        if _token is not self._token:
            raise RuntimeError(
                "Direct instantiation of PDFUnmixing is not allowed. "
                "Use PDFUnmixing.from_array() or PDFUnmixing.from_pdf() to instantiate this class."
            )

        super().__init__()
        self.Gr = Gr
        self._r = r
        self.components = components
        self.references = references
        self.formulas = formulas
        self.background_level = background_level
        self.k_range = k_range
        self.fit_range = fit_range
        self.noise_level = noise_level
        self.device = device

        self._curves: torch.Tensor | None = None
        self.curve_sources: list[str] | None = None
        self.purest_pixels: dict[str, torch.Tensor] = {}
        self._weights: torch.Tensor | None = None
        self._misfit: torch.Tensor | None = None
        self._remainders: torch.Tensor | None = None
        self._amounts: torch.Tensor | None = None
        self._amounts_range: torch.Tensor | None = None
        self._element_fractions: torch.Tensor | None = None
        self._mixing_curve: torch.Tensor | None = None
        self._mixing_weight: torch.Tensor | None = None
        self.elements: list[str] | None = None
        self.membrane_constant: float | None = None
        self._notes: dict[str, str] = {}

        # with a reference for every component, the curves are known from the start
        if not self._missing:
            self.infer_curves()

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_array(
        cls,
        Gr: NDArray | torch.Tensor,
        r: NDArray | torch.Tensor,
        *,
        components: int | list[str] = 2,
        references: dict[str, NDArray | torch.Tensor] | None = None,
        formulas: dict[str, str | dict] | None = None,
        background_level: NDArray | torch.Tensor | None = None,
        k_range: tuple[float, float] | None = None,
        fit_range: tuple[float, float] = (1.4, 8.0),
        noise_level: float | None = None,
        device: str | None = None,
    ) -> Self:
        """Create a PDFUnmixing from G(r) arrays.

        Parameters
        ----------
        Gr : ndarray or torch.Tensor
            Mixed PDFs, shape (scan_row, scan_col, n_r), or (n, n_r) for a line.
        r : ndarray or torch.Tensor
            Radial axis in Å, shape (n_r,).
        components : int or list of str
            Number of components, or their names. With a number, the references keep
            their names and the other components are called ``"component_<i>"``.
        references : dict, optional
            Reference curves on the same r axis, keyed by component name, processed
            exactly like the mixed PDFs.
        formulas : dict, optional
            Formula of each component with any elements, e.g. ``"AlO1.5"`` or
            ``"SrTiO3"``. An uncertain count is a range: ``"AlO1.3-1.6"`` or
            ``{"Al": 1, "O": (1.3, 1.6)}``. Needed for amounts and for regions of known
            composition.
        background_level : ndarray or torch.Tensor, optional
            Each PDF's fitted background averaged over the k range, shape
            (scan_row, scan_col). Needed for a support membrane.
        k_range : tuple of float, optional
            k range (1/Å) of the G(r) window. Needed with formulas.
        fit_range : tuple of float
            r range (Å) over which the weights are fitted.
        noise_level : float, optional
            Noise of a single G(r), used as the unit of the misfit. If None, it is
            estimated from the differences between neighbouring positions.
        device : str, optional
            Torch device. If None, the device of ``Gr`` (cpu for numpy input).

        Returns
        -------
        PDFUnmixing
        """
        if device is None:
            device = str(Gr.device) if isinstance(Gr, torch.Tensor) else "cpu"
        Gr = torch.as_tensor(Gr, device=device)
        if Gr.ndim == 2:
            Gr = Gr[:, None, :]  # a line of PDFs: (scan_row, 1, n_r)
        if Gr.ndim != 3:
            raise ValueError(
                f"Gr has shape {tuple(Gr.shape)}; expected (scan_row, scan_col, n_r) or (n, n_r)."
            )
        r = torch.as_tensor(r, dtype=Gr.dtype, device=device)
        if r.shape != Gr.shape[-1:]:
            raise ValueError(f"r has shape {tuple(r.shape)}; expected ({Gr.shape[-1]},).")

        references = {
            name: torch.as_tensor(curve, dtype=Gr.dtype, device=device)
            for name, curve in (references or {}).items()
        }
        if isinstance(components, int):
            if components < len(references):
                raise ValueError(f"{len(references)} references but only {components} components.")
            missing = range(len(references), components)
            components = list(references) + [f"component_{i}" for i in missing]
        components = list(components)
        if len(set(components)) != len(components):
            raise ValueError(f"Component names must be unique, got {components}.")
        for name, curve in references.items():
            if name not in components:
                raise ValueError(f"Reference '{name}' is not one of the components {components}.")
            if curve.shape != r.shape:
                raise ValueError(
                    f"Reference '{name}' has shape {tuple(curve.shape)}; expected ({len(r)},)."
                )
        formulas = {name: _parse_formula(formula) for name, formula in (formulas or {}).items()}
        if not set(formulas) <= set(components):
            raise ValueError(
                f"Formulas given for {sorted(set(formulas) - set(components))}, "
                f"which are not among the components {components}."
            )
        if background_level is not None:
            background_level = torch.as_tensor(background_level, dtype=Gr.dtype, device=device)
            background_level = background_level.reshape(Gr.shape[:2])
        if noise_level is None:
            fit = (r >= fit_range[0]) & (r <= fit_range[1])
            noise_level = _estimate_noise(Gr[..., fit])

        return cls(
            Gr=Gr,
            r=r,
            components=components,
            references=references,
            formulas=formulas,
            background_level=background_level,
            k_range=k_range,
            fit_range=fit_range,
            noise_level=noise_level,
            device=device,
            _token=cls._token,
        )

    @classmethod
    def from_pdf(
        cls,
        pdf: PairDistributionFunction,
        *,
        components: int | list[str] = 2,
        references: dict[str, NDArray | torch.Tensor] | None = None,
        formulas: dict[str, str | dict] | None = None,
        fit_range: tuple[float, float] = (1.4, 8.0),
        noise_level: float | None = None,
    ) -> Self:
        """Create a PDFUnmixing from the G(r) at every position of a PairDistributionFunction.

        Run ``PairDistributionFunction.calculate_Gr_map`` first. The background levels
        and the k range are taken from the same run.

        Parameters
        ----------
        pdf : PairDistributionFunction
            Holds the G(r) map.
        components, references, formulas, fit_range, noise_level
            As in :meth:`from_array`.

        Returns
        -------
        PDFUnmixing
        """
        if pdf._reduced_pdf_map is None:
            raise RuntimeError(
                "Run PairDistributionFunction.calculate_Gr_map() before PDFUnmixing.from_pdf()."
            )
        if pdf._reduced_pdf_map.shape[-1] != len(pdf._r):
            raise RuntimeError(
                "The r axis changed after calculate_Gr_map(): run calculate_Gr_map() again."
            )
        k = torch.as_tensor(pdf.qq, device=pdf.bg_map.device)
        window = (k >= pdf.kmin_window) & (k <= pdf.kmax_window)
        return cls.from_array(
            pdf._reduced_pdf_map,
            pdf._r,
            components=components,
            references=references,
            formulas=formulas,
            background_level=pdf.bg_map[..., window].mean(dim=-1),
            k_range=(pdf.kmin_window, pdf.kmax_window),
            fit_range=fit_range,
            noise_level=noise_level,
            device=pdf.device,
        )

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------
    @property
    def r(self) -> NDArray:
        """Real-space radial axis in Å."""
        return to_numpy(self._r)

    @property
    def curves(self) -> NDArray | None:
        """Component curves (n_components, n_r)."""
        return None if self._curves is None else to_numpy(self._curves)

    @property
    def weights(self) -> NDArray | None:
        """Weight maps (scan_row, scan_col, n_components)."""
        return None if self._weights is None else to_numpy(self._weights)

    @property
    def misfit(self) -> NDArray | None:
        """Rms misfit at each position, in units of ``noise_level``."""
        return None if self._misfit is None else to_numpy(self._misfit)

    @property
    def remainders(self) -> NDArray | None:
        """PDFs left after removing the references."""
        return None if self._remainders is None else to_numpy(self._remainders)

    @property
    def amounts(self) -> NDArray | None:
        """Each component's fraction in formula units (scan_row, scan_col, n_components)."""
        return None if self._amounts is None else to_numpy(self._amounts)

    @property
    def amounts_range(self) -> NDArray | None:
        """Lowest and highest amounts over the formula ranges, (2, scan_row, scan_col, n)."""
        return None if self._amounts_range is None else to_numpy(self._amounts_range)

    @property
    def mixing_curve(self) -> NDArray | None:
        """Mixing curve: the PDF contribution not in any pure-phase reference (n_r,)."""
        return None if self._mixing_curve is None else to_numpy(self._mixing_curve)

    @property
    def mixing_weight(self) -> NDArray | None:
        """Weight of the mixing curve at each position (scan_row, scan_col)."""
        return None if self._mixing_weight is None else to_numpy(self._mixing_weight)

    @property
    def element_fractions(self) -> NDArray | None:
        """Atom fraction of each element in ``elements``, (scan_row, scan_col, n_elements)."""
        return None if self._element_fractions is None else to_numpy(self._element_fractions)

    @property
    def status(self) -> str:
        """The assumptions behind the current results."""
        return "; ".join(self._notes.values())

    @property
    def _fit(self) -> torch.Tensor:
        """Boolean mask of the r values in the fit range."""
        return (self._r >= self.fit_range[0]) & (self._r <= self.fit_range[1])

    @property
    def _missing(self) -> list[int]:
        """Indices of the components without a reference."""
        return [j for j, name in enumerate(self.components) if name not in self.references]

    @property
    def _known(self) -> list[int]:
        """Indices of the components with a reference."""
        return [j for j, name in enumerate(self.components) if name in self.references]

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------
    def infer_curves(
        self,
        known_regions: list[tuple[NDArray | torch.Tensor, dict[str, float]]] | None = None,
        as_weights: bool = False,
        purity_threshold: float = 0.98,
        returnval: bool = False,
    ) -> NDArray | None:
        """
        Set the component curves: references as given, missing curves inferred.

        Only needed when a component has no reference: with a reference for every
        component, the curves are set on creation.

        Each region of known composition gives one equation: its mean PDF is the sum of
        its weights times the curves. These are solved for the missing curves, by least
        squares when there are more regions than missing curves. One region is needed
        per missing curve, and a pure region counts, as 100% of one component. The
        compositions are given in formula units and converted to G(r) weights, which are
        shares of the scattering, as in :meth:`calculate_amounts`, so ``formulas`` and
        ``k_range`` are needed. Regions rich in the missing components work best: solving
        for a curve divides by its weight in the region, so a small weight magnifies the
        noise.

        Without known regions, each missing curve comes from its purest pixels. Every PDF
        is a weighted average of the component curves, so in the space of the leading
        principal components, which keep the signal and leave out most of the noise, the
        PDFs fill the simplex spanned by the curves (a line segment for two components, a
        triangle for three), and the purest positions are its outermost points. Each
        missing curve starts as the PDF of the position farthest from the curves found so
        far: the references and earlier picks, or the mean PDF if there are none. It is
        then replaced by the mean PDF of every position whose fitted weight for that
        component is at least ``purity_threshold``. These positions are stored in
        ``purest_pixels``. The result is exact only if some positions hold a single
        component. Otherwise the curve still contains some of the other components, so
        its weights are upper limits (with references) or only rank the positions
        (without), and ``status`` records this assumption.

        Parameters
        ----------
        known_regions : list of (mask, composition), optional
            Boolean masks of shape (scan_row, scan_col), each with a dict of component
            fractions in formula units that add to 1, e.g. ``{"AlOx": 0.2, "TiOx": 0.8}``.
        as_weights : bool, optional
            If True, the fractions are G(r) weights (shares of the scattering) and no
            formulas are needed, e.g. for an assumed weight in a scan that is one
            uniform region.
        purity_threshold : float, optional
            Fitted weight from which a position is averaged into a purest-pixel curve.
        returnval : bool, optional
            If True, return the curves (n_components, n_r) as a numpy array.

        Returns
        -------
        NDArray or None
        """
        missing, known = self._missing, self._known
        missing_names = ", ".join(self.components[j] for j in missing)
        curves = torch.zeros(
            len(self.components), len(self._r), dtype=self.Gr.dtype, device=self.device
        )
        for j in known:
            curves[j] = self.references[self.components[j]]
        self.curve_sources = [
            "reference" if name in self.references else "" for name in self.components
        ]
        self.purest_pixels = {}

        if not missing:
            note = "all curves are references"
        elif known_regions:
            masks = [self._mask(mask) for mask, _ in known_regions]
            if len(masks) < len(missing):
                raise ValueError(
                    f"{len(missing)} missing curves need at least {len(missing)} known "
                    f"regions, got {len(masks)}."
                )
            W = torch.stack(
                [self._region_weights(composition, as_weights) for _, composition in known_regions]
            )  # (n_regions, n_components)
            G = torch.stack([self.Gr[mask].mean(dim=0) for mask in masks])  # (n_regions, n_r)
            if torch.linalg.matrix_rank(W[:, missing]) < len(missing):
                raise ValueError(
                    "The known regions do not separate the missing curves: "
                    "they need different compositions."
                )
            known_parts = W[:, known] @ curves[known]
            curves[missing] = torch.linalg.lstsq(W[:, missing], G - known_parts).solution
            for j in missing:
                self.curve_sources[j] = "known regions"
            regions = f"{len(masks)} known region" + ("s" if len(masks) > 1 else "")
            note = f"{missing_names} inferred from {regions}"
            if as_weights:
                note += ", resting on assumed weights"
        else:
            curves = self._purest_pixel_curves(curves, missing, purity_threshold)
            for j in missing:
                n = int(self.purest_pixels[self.components[j]].sum())
                self.curve_sources[j] = f"purest pixels ({n} positions)"
            if self.references:
                note = (
                    f"{missing_names} from the purest pixels: they may still hold some of "
                    "the other components, so their weights are upper limits"
                )
            else:
                note = (
                    "curves from the purest pixels: they may still hold some of each other, "
                    "so the weights only rank the positions"
                )

        # results from earlier curves no longer apply
        self._curves = curves
        self._weights = self._misfit = None
        self._clear_results()
        self._notes = {"curves": note}
        if returnval:
            return to_numpy(curves)
        return None

    def fit_weights(
        self,
        tv_strength: float = 0.0,
        n_iter: int = 400,
        returnval: bool = False,
    ) -> NDArray | None:
        """
        Fit the weights at every position, with the curves fixed.

        At each position, the weights are >= 0, add to 1, and reproduce the PDF over the
        fit range as closely as possible: fully constrained least squares (FCLS), solved
        exactly.

        For noisy maps, ``tv_strength > 0`` adds total-variation (TV) smoothing. The fit
        then minimises half the squared misfit, summed over the fit range and all
        positions, plus ``tv_strength`` times the sum of the absolute differences between
        neighbouring positions' weights. TV removes noise within uniform regions while
        keeping boundaries sharp, but too strong a penalty also removes small features.
        As the penalty couples all positions, the fit is solved iteratively by the
        alternating direction method of multipliers (ADMM), which alternates between a
        least-squares step, the constraints and the smoothing until they agree.

        Parameters
        ----------
        tv_strength : float, optional
            Strength of the total-variation penalty, as defined above. 0 gives plain
            FCLS.
        n_iter : int, optional
            Number of ADMM iterations, used when ``tv_strength > 0``.
        returnval : bool, optional
            If True, return the weights (scan_row, scan_col, n_components) as numpy.

        Returns
        -------
        NDArray or None
        """
        if self._curves is None:
            raise RuntimeError("Run PDFUnmixing.infer_curves() before fit_weights().")
        X = self.Gr[..., self._fit]  # (scan_row, scan_col, n_fit)
        S = self._curves[:, self._fit]  # (n_components, n_fit)
        if tv_strength > 0:
            weights = _fcls_tv(X, S, tv_strength, n_iter)
            self._notes["weights"] = f"weights smoothed by total variation ({tv_strength})"
        else:
            weights = _fcls(X.reshape(-1, X.shape[-1]), S).reshape(*X.shape[:2], -1)
            self._notes.pop("weights", None)

        self._weights = weights
        self._misfit = (X - weights @ S).pow(2).mean(dim=-1).sqrt() / self.noise_level
        self._clear_results()
        if returnval:
            return to_numpy(weights)
        return None

    def refine_curves(
        self,
        mask: NDArray | torch.Tensor | None = None,
        n_iter: int = 500,
        tol: float = 1e-6,
        returnval: bool = False,
    ) -> NDArray | None:
        """
        Refine the missing curves by fitting them to the PDFs of many positions at once.

        This uses multivariate curve resolution by alternating least squares (MCR-ALS).
        Every PDF is modelled as a weighted sum of the component curves. The weights and
        the missing curves are both unknown, but each is a least-squares fit once the
        other is held fixed, so the two are fitted in turn:

        1. With the curves fixed, fit the weights at each position by FCLS, as in
           :meth:`fit_weights`.
        2. With the weights fixed, fit the missing curves to all the PDFs together,
           keeping the reference curves fixed.

        This repeats until the missing curves stop changing, and the weights are then
        refitted at every position, also outside ``mask``, with plain FCLS. The missing
        curves fit the PDFs of the whole scan, or of the positions in ``mask``, and take
        up any PDF contribution that the references do not contain. In extract mode,
        with one missing component, that curve is the PDF of everything that is not a
        reference.

        The starting curves come from :meth:`infer_curves`, which must be run first. The
        refinement keeps how much of each reference they contain, because any amount
        fits the data equally well (rotational ambiguity, see the class description).

        Parameters
        ----------
        mask : NDArray or torch.Tensor, optional
            Boolean (scan_row, scan_col) map of the positions the curves are refitted
            from, e.g. to leave out pure regions, vacuum or a substrate. All positions
            by default.
        n_iter : int, optional
            Maximum number of rounds of the two steps.
        tol : float, optional
            Stop once no missing curve changes in a round by more than this, relative to
            its norm.
        returnval : bool, optional
            If True, return the curves (n_components, n_r) as a numpy array.

        Returns
        -------
        NDArray or None
        """
        if self._curves is None:
            raise RuntimeError("Run PDFUnmixing.infer_curves() before refine_curves().")
        missing, known = self._missing, self._known
        if not missing:
            raise ValueError("Every component has a reference, so there is no curve to refine.")
        # (N, n_r): every position, or only those in the mask
        G = self.Gr.reshape(-1, len(self._r)) if mask is None else self.Gr[self._mask(mask)]
        curves = self._curves.clone()
        for _ in range(n_iter):
            W = _fcls(G[:, self._fit], curves[:, self._fit])  # (N, n_components)
            known_parts = W[:, known] @ curves[known]
            new = torch.linalg.lstsq(W[:, missing], G - known_parts).solution
            change = (new - curves[missing]).norm(dim=1) / curves[missing].norm(dim=1)
            curves[missing] = new
            if change.max() < tol:
                break

        where = "the scan" if mask is None else "the selected positions"
        self._curves = curves
        for j in missing:
            self.curve_sources[j] += f", refined over {where}"
        self.fit_weights()
        refined = ", ".join(self.components[j] for j in missing)
        self._notes["refine"] = f"{refined} refined over {where} (MCR-ALS)"
        if returnval:
            return to_numpy(curves)
        return None

    def fit_mixing_curve(self, returnval: bool = False) -> NDArray | None:
        """
        Fit the mixing curve, the PDF contribution that no pure-phase reference contains.

        With every component's curve and the weights from :meth:`fit_weights`, each PDF
        is modelled as G = sum_j w_j C_j + m H. The mixing curve H is the remaining PDF
        contribution, which arises from structural differences not present in any of the
        pure-phase reference PDFs. Its weight m is the sum over pairs of components of
        w_i w_j (w (1 - w) for two components), which, like the share of unlike
        neighbouring pairs in a random mixture, is zero in pure regions and largest where
        the components are evenly mixed. The weights w_j stay as fitted.

        H is fitted by least squares to what the curves leave. Any part of H along the
        differences between the curves is removed, because adding such a part is the
        same as changing the weights. ``misfit`` is updated to include the mixing curve.

        Parameters
        ----------
        returnval : bool, optional
            If True, return the mixing curve (n_r,) as a numpy array.

        Returns
        -------
        NDArray or None
        """
        if self._weights is None or self._curves is None:
            raise RuntimeError("Run PDFUnmixing.fit_weights() before fit_mixing_curve().")
        if len(self.components) < 2:
            raise ValueError("A mixing curve needs two or more components.")
        G = self.Gr.reshape(-1, len(self._r))  # (N, n_r)
        W = self._weights.reshape(-1, len(self.components))  # (N, n_components)
        left = G - W @ self._curves  # what the curves leave
        m = (1 - W.pow(2).sum(dim=1)) / 2  # sum over pairs of w_i w_j, as the weights add to 1
        H = m @ left / (m @ m)
        differences = (self._curves[1:] - self._curves[0]).T  # (n_r, n_components - 1)
        along = torch.linalg.lstsq(differences[self._fit], H[self._fit, None]).solution
        H = H - (differences @ along)[:, 0]

        self._mixing_curve = H
        self._mixing_weight = m.reshape(self.Gr.shape[:2])
        model = (
            self._weights @ self._curves[:, self._fit]
            + self._mixing_weight[..., None] * H[self._fit]
        )
        residual = self.Gr[..., self._fit] - model
        self._misfit = residual.pow(2).mean(dim=-1).sqrt() / self.noise_level
        self._notes["mixing"] = "plus a mixing curve for the contribution not in the references"
        if returnval:
            return to_numpy(H)
        return None

    def fit_membrane(
        self,
        bare_mask: NDArray | torch.Tensor | None = None,
        regions: list[NDArray | torch.Tensor] | None = None,
        dose_ratio: float | None = None,
        reference_background_level: float | None = None,
        weight: float | None = None,
        returnval: bool = False,
    ) -> NDArray | None:
        """
        Set a support membrane's weight at every position from the background levels.

        The fitted background level B of a PDF follows the total scattering at that
        position. The membrane adds the same scattering everywhere in one scan, while the
        amount of sample varies, so the membrane's share of the scattering at a position
        is w = c / B, with c the membrane's own background level, one constant for the
        scan. c is set by exactly one of:

        - ``bare_mask``: a bare patch of membrane; c is its mean background level.
        - ``regions``: two or more regions with different amounts of the same sample; c
          is the value for which every region gives the same sample curve.
        - ``dose_ratio`` with ``reference_background_level``: c is the background level
          of the membrane reference times the dose ratio. This assumes the membrane is
          equally thick in both.
        - ``weight``: an assumed membrane weight, for a scan that is one uniform region;
          c is this weight times the mean background level.

        The membrane is the one reference and the other component is the sample. Use
        :meth:`calculate_remainders` for the sample's PDF.

        Make the G(r) map with one background shape for the whole scan
        (``bg_model="shape"`` in ``PairDistributionFunction.calculate_Gr_map``). With a
        separate background fit at each position, the membrane's and the sample's G(r)
        do not add up where their scattering factors fall off differently with k, as for
        carbon and heavy atoms.

        Parameters
        ----------
        bare_mask : ndarray or torch.Tensor, optional
            Boolean mask (scan_row, scan_col) of a bare patch of membrane.
        regions : list of masks, optional
            Boolean masks (scan_row, scan_col) of regions with different amounts of sample.
        dose_ratio : float, optional
            Electrons per position in the scan relative to the membrane reference (beam
            current x dwell time x positions summed into one), times the ratio of their
            detector pixel areas in k if the camera lengths differ.
        reference_background_level : float, optional
            Background level of the membrane reference, averaged over the same k range.
        weight : float, optional
            Assumed membrane weight.
        returnval : bool, optional
            If True, return the weights (scan_row, scan_col, 2) as a numpy array.

        Returns
        -------
        NDArray or None
        """
        if self.background_level is None:
            raise ValueError("fit_membrane needs background_level (from_pdf sets it).")
        if len(self.components) != 2 or len(self.references) != 1:
            raise ValueError(
                "fit_membrane needs two components: the membrane, which is the one "
                "reference, and the sample."
            )
        if sum(x is not None for x in (bare_mask, regions, dose_ratio, weight)) != 1:
            raise ValueError("Give exactly one of bare_mask, regions, dose_ratio or weight.")
        B = self.background_level
        membrane = next(iter(self.references))

        if bare_mask is not None:
            c = float(B[self._mask(bare_mask)].mean())
            note = "membrane weight from a bare patch"
        elif regions is not None:
            c = self._membrane_constant_from_regions([self._mask(mask) for mask in regions])
            note = f"membrane weight fitted across {len(regions)} regions"
        elif dose_ratio is not None:
            if reference_background_level is None:
                raise ValueError("dose_ratio needs reference_background_level.")
            c = dose_ratio * reference_background_level
            note = "membrane weight from the dose ratio, assuming the same membrane thickness"
        else:
            c = weight * float(B.mean())
            note = f"membrane weight assumed ({weight})"

        w_membrane = c / B
        weights = [w_membrane if name == membrane else 1 - w_membrane for name in self.components]
        self._weights = torch.stack(weights, dim=-1)
        self._misfit = None
        self._clear_results()
        self.membrane_constant = c
        self._notes["membrane"] = note
        if returnval:
            return to_numpy(self._weights)
        return None

    def calculate_remainders(
        self,
        bin_size: int = 1,
        regions: list[NDArray | torch.Tensor] | None = None,
        min_remaining: float = 0.02,
        returnval: bool = False,
    ) -> NDArray | None:
        """
        Calculate the PDF of everything that is not a reference, at every position or region.

        remainder = (G - sum of reference weights x reference curves)
        / (1 - sum of reference weights),

        with each position's own weights, from :meth:`fit_weights` or, for a support
        membrane, :meth:`fit_membrane`. Each remainder keeps that position's own
        contribution from structure not present in the references. The division
        magnifies noise and weight errors where little is left, so positions can be
        binned first. Where less than ``min_remaining`` is left, the remainder is NaN.

        Parameters
        ----------
        bin_size : int, optional
            Positions are averaged in bin_size x bin_size blocks before the subtraction.
            The block is clipped to the scan size, and incomplete blocks at the edges
            are dropped.
        regions : list of masks, optional
            Boolean masks (scan_row, scan_col). If given, there is one remainder per
            region, from its mean PDF and mean weights, and ``bin_size`` is ignored.
        min_remaining : float, optional
            Smallest share left after the references for which a remainder is returned.
        returnval : bool, optional
            If True, return the remainders as a numpy array.

        Returns
        -------
        NDArray or None
            Remainders of shape (scan_row // bin_size, scan_col // bin_size, n_r), or
            (n_regions, n_r) with regions.
        """
        if self._weights is None:
            raise RuntimeError(
                "Run PDFUnmixing.fit_weights() or fit_membrane() before calculate_remainders()."
            )
        known = self._known
        if not known:
            raise ValueError("Remainders need at least one reference.")
        reference_curves = torch.stack([self.references[self.components[j]] for j in known])
        if regions is not None:
            masks = [self._mask(mask) for mask in regions]
            G = torch.stack([self.Gr[mask].mean(dim=0) for mask in masks])
            W = torch.stack([self._weights[mask].mean(dim=0) for mask in masks])
        else:
            G, W = _bin(self.Gr, bin_size), _bin(self._weights, bin_size)

        w_reference = W[..., known]
        remaining = 1 - w_reference.sum(dim=-1, keepdim=True)
        remainders = (G - w_reference @ reference_curves) / remaining
        self._remainders = torch.where(remaining > min_remaining, remainders, torch.nan)
        if returnval:
            return to_numpy(self._remainders)
        return None

    def calculate_amounts(self, returnval: bool = False) -> NDArray | None:
        """
        Convert the weights into amounts: each component's fraction in formula units.

        A component's G(r) weight is its share of the scattering. Dividing each weight
        by the component's scattering per formula unit (the squared electron scattering
        factors of Lobato and Van Dyck (2014) for the atoms in its formula, averaged
        over the k range) and rescaling to a sum of 1 gives fractions in formula units as
        written in ``formulas``. Element fractions follow from the formulas. A count
        range, such as an uncertain oxygen content, changes the scattering per formula
        unit: ``amounts`` uses the middle of each range, and ``amounts_range`` the lowest
        and highest amounts over the ends of the ranges.

        Stored as ``amounts`` (scan_row, scan_col, n_components), ``amounts_range``
        (2, scan_row, scan_col, n_components) and ``element_fractions``
        (scan_row, scan_col, n_elements), with the symbols in ``elements``.

        Parameters
        ----------
        returnval : bool, optional
            If True, return the amounts as a numpy array.

        Returns
        -------
        NDArray or None
        """
        if self._weights is None:
            raise RuntimeError("Run PDFUnmixing.fit_weights() before calculate_amounts().")
        without = [name for name in self.components if name not in self.formulas]
        if without:
            raise ValueError(f"Amounts need every component's formula; missing {without}.")
        versions = self._formula_versions()
        amounts = []
        for formulas in versions:
            scattering = self._scattering(formulas)
            per_unit = self._weights / self._as_tensor([scattering[n] for n in self.components])
            amounts.append(per_unit / per_unit.sum(dim=-1, keepdim=True))
        amounts = torch.stack(amounts)  # (n_versions, scan_row, scan_col, n_components)

        self._amounts = amounts[0]
        self._amounts_range = torch.stack([amounts.amin(dim=0), amounts.amax(dim=0)])
        midpoints = versions[0]
        self.elements = list(
            dict.fromkeys(el for name in self.components for el in midpoints[name])
        )
        counts = self._as_tensor(
            [[midpoints[name].get(el, 0.0) for el in self.elements] for name in self.components]
        )  # (n_components, n_elements)
        atoms = self._amounts @ counts
        self._element_fractions = atoms / atoms.sum(dim=-1, keepdim=True)
        if returnval:
            return to_numpy(self._amounts)
        return None

    # ------------------------------------------------------------------
    # Plotting functions
    # ------------------------------------------------------------------
    def plot_curves(
        self,
        rmin: float | None = None,
        rmax: float | None = None,
        figsize: tuple[float, float] = (8, 4),
        returnfig: bool = False,
    ):
        """Plot the component curves, labelled with where each comes from."""
        if self._curves is None:
            raise RuntimeError(
                "Component curves have not been set yet. "
                "Run PDFUnmixing.infer_curves() before plotting."
            )
        keep = _r_range(self.r, rmin, rmax)
        fig, ax = plt.subplots(figsize=figsize)
        for name, source, curve in zip(self.components, self.curve_sources, self.curves):
            ax.plot(self.r[keep], curve[keep], label=f"{name} ({source})")
        if self._mixing_curve is not None:
            ax.plot(self.r[keep], self.mixing_curve[keep], "--", label="mixing")
        ax.set_xlabel("r (Å)")
        ax.set_ylabel("G(r)")
        ax.legend()
        fig.tight_layout()
        if returnfig:
            return fig
        plt.show()

    def plot_weights(
        self,
        figsize: tuple[float, float] | None = None,
        returnfig: bool = False,
    ):
        """Plot each component's weight map, or its weight along a line of PDFs."""
        if self._weights is None:
            raise RuntimeError(
                "Weights have not been fitted yet. "
                "Run PDFUnmixing.fit_weights() or fit_membrane() before plotting."
            )
        weights = self.weights
        if weights.shape[1] == 1:  # a line of PDFs
            fig, ax = plt.subplots(figsize=figsize or (8, 4))
            for j, name in enumerate(self.components):
                ax.plot(weights[:, 0, j], label=name)
            ax.set_xlabel("Scan row")
            ax.set_ylabel("Weight")
            ax.set_ylim(-0.02, 1.02)
            ax.legend()
            fig.tight_layout()
        else:
            n = len(self.components)
            fig, axes = plt.subplots(1, n, figsize=figsize or (4 * n, 4), squeeze=False)
            for j, (ax, name) in enumerate(zip(axes[0], self.components)):
                image = ax.imshow(weights[..., j], vmin=0, vmax=1)
                ax.set_title(name)
                ax.axis("off")
            fig.colorbar(image, ax=list(axes[0]), shrink=0.8, label="Weight")
        if returnfig:
            return fig
        plt.show()

    def plot_remainders(
        self,
        rmin: float | None = None,
        rmax: float | None = None,
        figsize: tuple[float, float] = (8, 4),
        returnfig: bool = False,
    ):
        """Plot the remainders: one line per region, or the median over positions with
        the band that holds the middle 80% of them."""
        if self._remainders is None:
            raise RuntimeError(
                "Remainders have not been calculated yet. "
                "Run PDFUnmixing.calculate_remainders() before plotting."
            )
        keep = _r_range(self.r, rmin, rmax)
        r = self.r[keep]
        remainders = self.remainders[..., keep]
        fig, ax = plt.subplots(figsize=figsize)
        if remainders.ndim == 2:  # one remainder per region
            for i, curve in enumerate(remainders):
                ax.plot(r, curve, label=f"Region {i}")
        else:
            low, median, high = np.nanpercentile(
                remainders.reshape(-1, len(r)), [10, 50, 90], axis=0
            )
            ax.fill_between(r, low, high, alpha=0.3, label="Middle 80% of positions")
            ax.plot(r, median, label="Median")
        ax.set_xlabel("r (Å)")
        ax.set_ylabel("G(r)")
        ax.legend()
        fig.tight_layout()
        if returnfig:
            return fig
        plt.show()

    # ------------------------------------------------------------------
    # Helper functions
    # ------------------------------------------------------------------
    def _clear_results(self) -> None:
        """Forget the results that depend on the weights, which have just changed."""
        self._remainders = self._amounts = self._amounts_range = self._element_fractions = None
        self._mixing_curve = self._mixing_weight = None
        self._notes.pop("mixing", None)

    def _as_tensor(self, values) -> torch.Tensor:
        """A tensor of numbers with the dtype and device of the PDFs."""
        return torch.tensor(values, dtype=self.Gr.dtype, device=self.device)

    def _mask(self, mask: NDArray | torch.Tensor) -> torch.Tensor:
        """A boolean mask of positions as a (scan_row, scan_col) tensor."""
        mask = torch.as_tensor(mask, device=self.device)
        if mask.dtype != torch.bool or mask.numel() != self.Gr.shape[0] * self.Gr.shape[1]:
            raise ValueError(
                f"Masks must be boolean with shape {tuple(self.Gr.shape[:2])}, "
                f"got {mask.dtype} with shape {tuple(mask.shape)}."
            )
        if not mask.any():
            raise ValueError("A mask selects no positions.")
        return mask.reshape(self.Gr.shape[:2])

    def _region_weights(self, composition: dict[str, float], as_weights: bool) -> torch.Tensor:
        """G(r) weights (n_components,) of a region from its composition in formula units."""
        unknown = set(composition) - set(self.components)
        if unknown:
            raise ValueError(f"{sorted(unknown)} are not among the components {self.components}.")
        fractions = self._as_tensor([composition.get(name, 0.0) for name in self.components])
        if abs(float(fractions.sum()) - 1) > 1e-3:
            raise ValueError(f"The fractions of a known region must add to 1, got {composition}.")
        if as_weights or int((fractions > 0).sum()) == 1:
            return fractions  # already weights, or a pure region
        needed = [name for name, fraction in composition.items() if fraction > 0]
        without = [name for name in needed if name not in self.formulas]
        if without:
            raise ValueError(f"Known regions need the formulas of {without}.")
        scattering = self._scattering(self._formula_versions()[0])
        weights = fractions * self._as_tensor(
            [scattering.get(name, 0.0) for name in self.components]
        )
        return weights / weights.sum()

    def _scattering(self, formulas: dict[str, dict[str, float]]) -> dict[str, float]:
        """Scattering per formula unit: the sum of f(k)^2 over its atoms, averaged over k."""
        if self.k_range is None:
            raise ValueError(
                "Converting between compositions and weights needs k_range, "
                "the k window of the G(r)."
            )
        k = torch.linspace(*self.k_range, 201, dtype=torch.float64)
        elements = sorted({el for counts in formulas.values() for el in counts})
        numbers = torch.tensor([atomic_numbers[el] for el in elements])
        f = electron_scattering_factor(numbers, k)  # Lobato & Van Dyck (2014), (n_elements, n_k)
        f_squared = dict(zip(elements, (f**2).mean(dim=1).tolist()))
        return {
            name: sum(n * f_squared[el] for el, n in counts.items())
            for name, counts in formulas.items()
        }

    def _formula_versions(self) -> list[dict[str, dict[str, float]]]:
        """The formulas at the middle of every count range, then at every combination of
        the range ends."""
        midpoints = {
            name: {el: sum(n) / 2 if isinstance(n, tuple) else n for el, n in counts.items()}
            for name, counts in self.formulas.items()
        }
        ranged = [
            (name, el)
            for name, counts in self.formulas.items()
            for el, n in counts.items()
            if isinstance(n, tuple)
        ]
        versions = [midpoints]
        for ends in itertools.product(*(self.formulas[name][el] for name, el in ranged)):
            version = {name: dict(counts) for name, counts in midpoints.items()}
            for (name, el), n in zip(ranged, ends):
                version[name][el] = n
            versions.append(version)
        return versions

    def _purest_pixel_curves(
        self, curves: torch.Tensor, missing: list[int], threshold: float
    ) -> torch.Tensor:
        """Fill the missing curves from their purest pixels (see :meth:`infer_curves`)."""
        G = self.Gr.reshape(-1, len(self._r))  # (N, n_r)
        X = G[:, self._fit]
        # Start positions are chosen in the space of the top principal components,
        # where the noise is low.
        mean = X.mean(dim=0)
        centred = X - mean
        n_pc = len(self.components) + 1
        axes = torch.linalg.eigh(centred.T @ centred).eigenvectors[:, -n_pc:]
        Z = centred @ axes
        found = [(curves[j, self._fit] - mean) @ axes for j in self._known]
        for j in missing:
            # the position farthest from the curves found so far (from the mean if none)
            if found:
                distance = torch.cdist(Z, torch.stack(found)).amin(dim=1)
            else:
                distance = Z.norm(dim=1)
            start = int(distance.argmax())
            curves[j] = G[start]
            found.append(Z[start])
        # Average the positions whose weight for the component reaches the threshold.
        # With several missing curves each depends on the others, so they are refined in
        # turn twice.
        for _ in range(1 if len(missing) == 1 else 2):
            for j in missing:
                pure = _fcls(X, curves[:, self._fit])[:, j] >= threshold
                curves[j] = G[pure].mean(dim=0)
                self.purest_pixels[self.components[j]] = pure.reshape(self.Gr.shape[:2])
        return curves

    def _membrane_constant_from_regions(self, masks: list[torch.Tensor]) -> float:
        """The membrane constant for which every region gives the same sample curve,
        found by a grid search."""
        if len(masks) < 2:
            raise ValueError(
                "Fitting the membrane needs two or more regions with different amounts of sample."
            )
        membrane = next(iter(self.references.values()))[self._fit]
        B = torch.stack([self.background_level[mask].mean() for mask in masks])  # (n_regions,)
        G = torch.stack([self.Gr[mask].mean(dim=0) for mask in masks])[:, self._fit]
        # candidate constants, keeping every region's membrane weight below 0.98
        c = torch.linspace(0, 0.98, 2001, dtype=B.dtype, device=self.device) * B.min()
        w = c[:, None] / B  # (n_c, n_regions)
        left = G - w[..., None] * membrane  # what remains is (1 - w) x the sample curve
        share = 1 - w
        sample = (share[..., None] * left).sum(dim=1) / share.pow(2).sum(dim=1, keepdim=True)
        misfit = (left - share[..., None] * sample[:, None]).pow(2).mean(dim=(1, 2))
        return float(c[misfit.argmin()])


# ----------------------------------------------------------------------
# Solvers
# ----------------------------------------------------------------------
def _fcls(X: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """Fully constrained least squares, exact.

    For each row x of X (N, n), the weights a >= 0 with sum(a) = 1 that minimise
    ||x - a S|| for the curves S (K, n); returns (N, K). The optimum is the sum-to-one
    least-squares solution on some subset of the curves, with the other weights at 0.
    Every subset is therefore solved in closed form, and each row keeps the best subset
    whose weights are all >= 0. With 2^K - 1 subsets, this is fast for a few components.
    """
    N, K = X.shape[0], S.shape[0]
    XS = X @ S.T  # (N, K)
    weights = X.new_zeros(N, K)
    best = X.new_full((N,), torch.inf)
    for n in range(1, K + 1):
        for subset in itertools.combinations(range(K), n):
            idx = list(subset)
            gram = S[idx] @ S[idx].T
            gram_inv = torch.linalg.inv(gram)
            a = XS[:, idx] @ gram_inv  # unconstrained least squares
            g = gram_inv.sum(dim=1)
            a = a - ((a.sum(dim=1) - 1) / g.sum())[:, None] * g  # now sum(a) = 1
            # ||x - a S||^2 without ||x||^2, which every subset shares
            cost = ((a @ gram) * a).sum(dim=1) - 2 * (a * XS[:, idx]).sum(dim=1)
            better = (a >= 0).all(dim=1) & (cost < best)
            candidate = X.new_zeros(N, K)
            candidate[:, idx] = a
            weights = torch.where(better[:, None], candidate, weights)
            best = torch.where(better, cost, best)
    return weights


def _fcls_tv(X: torch.Tensor, S: torch.Tensor, strength: float, n_iter: int) -> torch.Tensor:
    """FCLS with a total-variation penalty on each weight map, solved by ADMM.

    Minimises 1/2 sum_p ||x_p - a_p S||^2 + strength * sum_(p,q) |a_p - a_q| over pairs
    of neighbouring positions, with every a_p >= 0 adding to 1 (SUnSAL-TV: Iordache,
    Bioucas-Dias and Plaza, IEEE Trans. Geosci. Remote Sens. 50, 4484, 2012).
    X (scan_row, scan_col, n), S (K, n) -> (scan_row, scan_col, K).

    The alternating direction method of multipliers (ADMM) splits the problem with two
    extra variables: U, a copy of the weights held on the simplex, and V, a copy of
    their differences between neighbours. Each round solves a linear least-squares step
    for the weights A, projects A onto the simplex for U, soft-thresholds the
    differences for V (the TV step), and updates the scaled duals D and E, which pull U
    and V into agreement with A.
    """
    scan_row, scan_col, _ = X.shape
    eigval, eigvec = torch.linalg.eigh(S @ S.T)
    rho = eigval.mean()  # ADMM penalty, on the scale of the data term
    XS = X @ S.T  # (scan_row, scan_col, K)
    # The linear step solves (S S^T + rho + rho L) A = R, with L the Laplacian of the
    # maps with mirror boundaries. It is diagonal in the eigenbasis of S S^T and in the
    # Fourier basis of the maps mirrored to twice their size.
    m_row = torch.arange(2 * scan_row, dtype=X.dtype, device=X.device)
    m_col = torch.arange(2 * scan_col, dtype=X.dtype, device=X.device)
    laplacian = (2 - 2 * torch.cos(torch.pi * m_row / scan_row))[:, None] + (
        2 - 2 * torch.cos(torch.pi * m_col / scan_col)
    )[None, :]
    denominator = eigval + rho + rho * laplacian[..., None]  # (2 scan_row, 2 scan_col, K)

    A = _fcls(X.reshape(scan_row * scan_col, -1), S).reshape(scan_row, scan_col, -1)
    U, D = A.clone(), torch.zeros_like(A)  # copy of A on the simplex, and its scaled dual
    V = _grad(A)
    E = torch.zeros_like(V)  # copy of the gradient of A, and its scaled dual
    for _ in range(n_iter):
        R = XS + rho * (U - D) + rho * _grad_adjoint(V - E)
        A = _solve_mirrored(R @ eigvec, denominator) @ eigvec.T
        U = _project_simplex(A + D)
        grad_A = _grad(A)
        Y = grad_A + E
        V = Y.sign() * (Y.abs() - strength / rho).clamp(min=0)  # soft threshold
        D = D + A - U
        E = E + grad_A - V
    return U


def _grad(A: torch.Tensor) -> torch.Tensor:
    """Forward differences along scan rows and columns, zero at the far edges: (2, *A.shape)."""
    grad = torch.zeros(2, *A.shape, dtype=A.dtype, device=A.device)
    grad[0, :-1] = A[1:] - A[:-1]
    grad[1, :, :-1] = A[:, 1:] - A[:, :-1]
    return grad


def _grad_adjoint(grad: torch.Tensor) -> torch.Tensor:
    """Adjoint of :func:`_grad` (the negative divergence)."""
    out = torch.zeros_like(grad[0])
    out[:-1] -= grad[0, :-1]
    out[1:] += grad[0, :-1]
    out[:, :-1] -= grad[1, :, :-1]
    out[:, 1:] += grad[1, :, :-1]
    return out


def _solve_mirrored(R: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """Solve the linear step of :func:`_fcls_tv`: divide the maps R (scan_row, scan_col, K)
    by ``denominator`` in the Fourier basis of their mirror extension, where the
    Laplacian with mirror boundaries is diagonal."""
    scan_row, scan_col = R.shape[:2]
    mirrored = torch.cat([R, R.flip(0)], dim=0)
    mirrored = torch.cat([mirrored, mirrored.flip(1)], dim=1)
    solution = torch.fft.ifft2(torch.fft.fft2(mirrored, dim=(0, 1)) / denominator, dim=(0, 1))
    return solution.real[:scan_row, :scan_col]


def _project_simplex(V: torch.Tensor) -> torch.Tensor:
    """Closest point to each vector (last axis) with entries >= 0 that add to 1, by the
    sorting algorithm of Duchi et al. (ICML 2008)."""
    sorted_V = V.sort(dim=-1, descending=True).values
    cumsum = sorted_V.cumsum(dim=-1) - 1
    k = torch.arange(1, V.shape[-1] + 1, dtype=V.dtype, device=V.device)
    n_positive = (sorted_V - cumsum / k > 0).sum(dim=-1, keepdim=True)
    theta = cumsum.gather(-1, n_positive - 1) / n_positive
    return (V - theta).clamp(min=0)


# ----------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------
_FORMULA_TOKEN = r"([A-Z][a-z]?)(\d*\.?\d+)?(?:-(\d*\.?\d+))?"


def _parse_formula(formula: str | dict) -> dict[str, float | tuple[float, float]]:
    """Element counts of a formula: "AlO1.5" -> {"Al": 1.0, "O": 1.5}.

    An uncertain count is a (low, high) range, written "AlO1.3-1.6" or
    {"Al": 1, "O": (1.3, 1.6)}.
    """
    if isinstance(formula, str):
        if not re.fullmatch(f"(?:{_FORMULA_TOKEN})+", formula):
            raise ValueError(
                f"Cannot read the formula '{formula}': use element symbols and counts, "
                "e.g. 'AlO1.5' or 'AlO1.3-1.6'."
            )
        formula = {
            symbol: (low, high) if high else low or 1
            for symbol, low, high in re.findall(_FORMULA_TOKEN, formula)
        }
    counts = {}
    for symbol, n in formula.items():
        if symbol not in atomic_numbers:
            raise ValueError(f"Unknown element '{symbol}'.")
        counts[symbol] = (float(n[0]), float(n[1])) if isinstance(n, (tuple, list)) else float(n)
    return counts


def _estimate_noise(G: torch.Tensor) -> float:
    """Noise of one G(r), from second differences between neighbouring positions.

    G has shape (scan_row, scan_col, n). A second difference G[i-1] - 2 G[i] + G[i+1]
    cancels steady changes in composition, and with independent noise its rms is
    sqrt(1 + 4 + 1) = sqrt(6) times the noise. Boundaries between regions affect only a
    few positions, so the median of the rms over positions reflects the noise.
    """
    differences = [G[2:] - 2 * G[1:-1] + G[:-2], G[:, 2:] - 2 * G[:, 1:-1] + G[:, :-2]]
    rms = torch.cat([d.pow(2).mean(dim=-1).sqrt().flatten() for d in differences])
    if rms.numel() == 0:
        return float("nan")  # fewer than three positions in a row
    return float(rms.median()) / 6**0.5


def _bin(x: torch.Tensor, bin_size: int) -> torch.Tensor:
    """Average x (scan_row, scan_col, ...) in bin_size x bin_size blocks, clipped to the scan."""
    bin_row, bin_col = min(bin_size, x.shape[0]), min(bin_size, x.shape[1])
    rows, cols = x.shape[0] // bin_row, x.shape[1] // bin_col
    x = x[: rows * bin_row, : cols * bin_col]
    return x.reshape(rows, bin_row, cols, bin_col, *x.shape[2:]).mean(dim=(1, 3))


def _r_range(r: NDArray, rmin: float | None, rmax: float | None) -> NDArray:
    """Boolean mask of r within [rmin, rmax]; None means no limit."""
    return (r >= (r.min() if rmin is None else rmin)) & (r <= (r.max() if rmax is None else rmax))
