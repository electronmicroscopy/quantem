from typing import Any, Self

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from numpy.typing import NDArray

from quantem.core.datastructures.dataset import Dataset
from quantem.core.datastructures.dataset3d import _NORM_KEYS, Dataset3d
from quantem.core.utils.validators import ensure_valid_array
from quantem.core.visualization import show_2d
from quantem.core.visualization.visualization import _NORM_KWARGS, _channels_to_rgb
from quantem.core.visualization.visualization_utils import ScalebarConfig

_DEFAULT_CHANNEL_NAMES = ("red", "green", "blue")
_IDENTITY_NORM = {"interval_type": "manual", "vmin": 0.0, "vmax": 1.0}


def _with_channel_axis(value: Any, channel_value: Any, name: str) -> Any:
    """Prepend the channel axis to a calibration given for the two image axes.

    A scalar applies to both image axes, a 2-sequence is (y, x), and a
    3-sequence is already (channel, y, x) and is returned unchanged.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return [channel_value, value, value]
    values = list(np.atleast_1d(np.asarray(value, dtype=object)))
    if len(values) == 1:
        return [channel_value, values[0], values[0]]
    if len(values) == 2:
        return [channel_value, *values]
    if len(values) == 3:
        return values
    raise ValueError(
        f"{name} must be a scalar, (y, x) or (channel, y, x), got {len(values)} values."
    )


class DatasetRGB(Dataset3d):
    """A color image stored as three calibrated 2D channels (red, green, blue).

    The array has shape ``(3, height, width)``, channels first like the frames of a
    ``Dataset3d``, so axis 0 is the color channel and axes 1 and 2 are the image axes
    whose sampling and units give the scale bar.

    Each channel can be any real 2D signal, such as a photograph's color channels or
    three elemental maps to overlay. It can be used to represent angle and magnitude
    in one image, such as plotting phase and amplitude for complex quantities or angle
    and intensity in composite_ddf.  ``show()`` and ``show_2d`` display the channels as
    one color image: each channel is scaled to [0, 1] with the usual ``show_2d``
    normalization (2%-98% quantiles by default, ``uint8`` data is shown as 0-255), and
    the scale bar is taken from the image calibration. ``display_norm`` replaces that
    default for one dataset, e.g. ``{"interval_type": "manual", "vmin": 0, "vmax": 1}``
    for a composite already scaled to [0, 1].
    """

    def __init__(
        self,
        array: NDArray,
        name: str,
        origin: NDArray | tuple | list | float | int,
        sampling: NDArray | tuple | list | float | int,
        units: list[str] | tuple | list,
        signal_units: str = "arb. units",
        metadata: dict = {},
        _token: object | None = None,
    ):
        super().__init__(
            array=array,
            name=name,
            origin=origin,
            sampling=sampling,
            units=units,
            signal_units=signal_units,
            metadata=metadata,
            _token=_token,
        )
        if self.ndim != 3 or self.shape[0] != 3:
            raise ValueError(
                f"DatasetRGB needs an array of shape (3, height, width), got {self.shape}."
            )
        self._channel_names = _DEFAULT_CHANNEL_NAMES
        self._display_norm = None

    # --- Array validation ---
    @property
    def array(self) -> NDArray | None:
        return Dataset.array.fget(self)  # type: ignore[attr-defined]

    @array.setter
    def array(self, value: NDArray) -> None:
        shape = np.shape(value)
        if len(shape) != 3 or shape[0] != 3:
            raise ValueError(
                f"DatasetRGB needs an array of shape (3, height, width), got {shape}. "
                "Operations such as bin, crop and pad must leave the channel axis (axis 0) "
                "unchanged."
            )
        Dataset.array.fset(self, value)  # type: ignore[attr-defined]

    # --- Constructors ---
    @classmethod
    def from_array(
        cls,
        array: NDArray,
        name: str | None = None,
        origin: NDArray | tuple | list | float | int | None = None,
        sampling: NDArray | tuple | list | float | int | None = None,
        units: list[str] | tuple | list | str | None = None,
        signal_units: str = "arb. units",
        channel_axis: int | None = None,
        channel_names: tuple[str, str, str] | list[str] | None = None,
        display_norm: Any = None,
    ) -> Self:
        """Create a DatasetRGB from a 3-channel array.

        Parameters
        ----------
        array : NDArray
            Array of shape ``(3, height, width)`` or ``(height, width, 3)``.
        name : str | None
            Dataset name. Default: "RGB dataset"
        origin, sampling : scalar, (y, x) or (channel, y, x), optional
            Calibration of the image axes. A scalar applies to both image axes.
            Default: origin 0 and sampling 1.
        units : str, (y, x) or (channel, y, x), optional
            Units of the image axes, e.g. ``"nm"``. Default: "pixels"
        signal_units : str
            Units for array values. Default: "arb. units"
        channel_axis : int | None
            Axis of ``array`` that holds the three channels. If None, axis 0 is used
            when it has length 3, otherwise the last axis.
        channel_names : sequence of 3 str, optional
            Labels for the channels, e.g. ``("Fe", "O", "Ti")``.
            Default: ("red", "green", "blue")
        display_norm : NormalizationConfig, dict, str or a sequence of 3, optional
            Normalization used for display when none is passed; see ``display_norm``.

        Returns
        -------
        DatasetRGB

        Examples
        --------
        >>> img = np.random.rand(64, 64, 3)        # channels last, as from an image file
        >>> rgb = DatasetRGB.from_array(img, sampling=0.2, units="nm")
        >>> rgb.shape
        (3, 64, 64)
        >>> rgb.show()                              # color image with a 0.2 nm/px scale bar
        """
        array = ensure_valid_array(array, ndim=3)
        if channel_axis is None:
            if array.shape[0] == 3:
                channel_axis = 0
            elif array.shape[-1] == 3:
                channel_axis = -1
            else:
                hint = (
                    " Drop the alpha channel with array[..., :3]." if array.shape[-1] == 4 else ""
                )
                raise ValueError(
                    f"DatasetRGB needs 3 channels on the first or last axis, got shape "
                    f"{array.shape}.{hint}"
                )
        if array.shape[channel_axis] != 3:
            raise ValueError(
                f"Axis {channel_axis} of an array of shape {array.shape} does not have 3 channels."
            )
        array = np.moveaxis(array, channel_axis, 0)

        origin = _with_channel_axis(origin, 0.0, "origin")
        sampling = _with_channel_axis(sampling, 1.0, "sampling")
        units = _with_channel_axis(units, "channel", "units")

        dataset = cls(
            array=array,
            name=name if name is not None else "RGB dataset",
            origin=np.asarray(origin, dtype=float) if origin is not None else np.zeros(3),
            sampling=np.asarray(sampling, dtype=float) if sampling is not None else np.ones(3),
            units=[str(u) for u in units]
            if units is not None
            else ["channel", "pixels", "pixels"],
            signal_units=signal_units,
            _token=cls._token,
        )
        if channel_names is not None:
            dataset.channel_names = channel_names
        dataset.display_norm = display_norm
        return dataset

    @classmethod
    def from_channels(
        cls,
        red: NDArray | Dataset,
        green: NDArray | Dataset,
        blue: NDArray | Dataset,
        name: str | None = None,
        channel_names: tuple[str, str, str] | list[str] | None = None,
        **calibration: Any,
    ) -> Self:
        """Stack three 2D images into a DatasetRGB.

        If any channel is a ``Dataset2d``, its origin, sampling, units and signal
        units are used, and all ``Dataset2d`` channels must share the same sampling
        and units. Keyword arguments (``origin``, ``sampling``, ``units``,
        ``signal_units``) override that calibration.

        Examples
        --------
        >>> rgb = DatasetRGB.from_channels(fe_map, o_map, ti_map, channel_names=("Fe", "O", "Ti"))
        """
        channels = [red, green, blue]
        datasets = [c for c in channels if isinstance(c, Dataset)]
        for ds in datasets:
            if ds.ndim != 2:
                raise ValueError(f"Each channel must be 2D, got a {ds.ndim}D dataset.")
        if datasets:
            ref = datasets[0]
            for ds in datasets[1:]:
                if not np.allclose(ds.sampling, ref.sampling) or list(ds.units) != list(ref.units):
                    raise ValueError(
                        "Channels have different calibrations: "
                        f"sampling {list(ref.sampling)} {list(ref.units)} vs "
                        f"{list(ds.sampling)} {list(ds.units)}."
                    )
            defaults = {
                "origin": ref.origin,
                "sampling": ref.sampling,
                "units": list(ref.units),
                "signal_units": ref.signal_units,
            }
            calibration = {**defaults, **calibration}

        arrays = [np.asarray(c.numpy() if isinstance(c, Dataset) else c) for c in channels]
        shapes = {a.shape for a in arrays}
        if len(shapes) != 1 or arrays[0].ndim != 2:
            raise ValueError(
                f"Channels must be 2D with equal shapes, got {[a.shape for a in arrays]}."
            )

        return cls.from_array(
            np.stack(arrays, axis=0),
            name=name,
            channel_axis=0,
            channel_names=channel_names,
            **calibration,
        )

    # --- Channels ---
    @property
    def channel_names(self) -> tuple[str, str, str]:
        """Labels for the three channels, used as panel titles by ``show(show_channels=True)``."""
        return self._channel_names

    @channel_names.setter
    def channel_names(self, value: tuple[str, str, str] | list[str]) -> None:
        names = tuple(str(v) for v in value)
        if len(names) != 3:
            raise ValueError(f"channel_names needs 3 names, got {len(names)}.")
        self._channel_names = names

    @property
    def display_norm(self) -> Any:
        """Normalization used by ``to_rgb``, ``show`` and ``show_2d`` when none is passed.

        None uses the ``show_2d`` default (per-channel 2%-98% quantiles, ``uint8`` as
        0-255). Set ``{"interval_type": "manual", "vmin": 0, "vmax": 1}`` to show data
        already scaled to [0, 1] unchanged.
        """
        return self._display_norm

    @display_norm.setter
    def display_norm(self, value: Any) -> None:
        if isinstance(value, (list, tuple)) and len(value) != 3:
            raise ValueError(f"A per-channel display_norm needs 3 entries, got {len(value)}.")
        self._display_norm = value

    @property
    def red(self) -> Dataset:
        """The red channel as a calibrated Dataset2d."""
        return self[0]

    @property
    def green(self) -> Dataset:
        """The green channel as a calibrated Dataset2d."""
        return self[1]

    @property
    def blue(self) -> Dataset:
        """The blue channel as a calibrated Dataset2d."""
        return self[2]

    def __getitem__(self, index) -> Any:
        """Index like a Dataset3d.

        The result stays a DatasetRGB while all three channels are kept (e.g. spatial
        crops ``rgb[:, 10:50, 10:50]``); selecting one channel gives a Dataset2d and
        selecting fewer channels gives a Dataset3d.
        """
        stack = Dataset3d.from_array(
            self.array,
            name=self.name,
            origin=self.origin,
            sampling=self.sampling,
            units=self.units,
            signal_units=self.signal_units,
        )
        out = stack[index]
        if type(out) is not Dataset3d or out.shape[0] != 3:
            return out
        channel_index = index[0] if isinstance(index, tuple) and len(index) > 0 else index
        keeps_order = channel_index is Ellipsis or channel_index == slice(None)
        return type(self).from_array(
            out.array,
            name=out.name,
            origin=out.origin,
            sampling=out.sampling,
            units=out.units,
            signal_units=out.signal_units,
            channel_axis=0,
            channel_names=self.channel_names if keeps_order else None,
            display_norm=self.display_norm,
        )

    def bin(self, bin_factors, axes=None, modify_in_place: bool = False, reducer: str = "sum"):
        """Bin the image axes; see ``Dataset.bin``.

        With ``axes=None`` only the two image axes (1, 2) are binned, so the three
        channels are kept.
        """
        if axes is None:
            axes = (1, 2)
            if not np.isscalar(bin_factors) and len(bin_factors) == 3:
                bin_factors = tuple(bin_factors)[1:]
        return super().bin(
            bin_factors, axes=axes, modify_in_place=modify_in_place, reducer=reducer
        )

    # --- Display ---
    def to_rgb(
        self,
        norm: Any = None,
        same_scale: bool = False,
        **kwargs: Any,
    ) -> NDArray:
        """Return the displayed color image, shape ``(height, width, 3)``, values in [0, 1].

        Parameters
        ----------
        norm : NormalizationConfig, dict, str or a sequence of 3 of these, optional
            Normalization applied to each channel, as in ``show_2d``. A sequence of
            three sets one normalization per channel. If neither ``norm`` nor a
            normalization keyword is given, ``display_norm`` is used, and without that
            each channel is stretched between its 2% and 98% quantiles (``uint8`` data
            is shown unchanged as 0-255).
        same_scale : bool, default False
            If True, the quantile limits are found over all three channels together, so
            relative intensities between channels are kept. If False, each channel is
            stretched on its own.
        **kwargs
            Normalization keywords accepted by ``show_2d`` (``vmin``, ``vmax``,
            ``lower_quantile``, ``upper_quantile``, ``stretch_type``). For float data
            already in [0, 1], pass ``vmin=0, vmax=1`` to show it unchanged.
        """
        if norm is None and not any(k in kwargs for k in _NORM_KWARGS):
            norm = self.display_norm
        return _channels_to_rgb(self.numpy(), norm=norm, same_scale=same_scale, **kwargs)

    def show(
        self,
        norm: Any = None,
        same_scale: bool = False,
        scalebar: ScalebarConfig | bool | dict = True,
        title: str | None = None,
        show_channels: bool = False,
        returnfig: bool = False,
        **kwargs: Any,
    ) -> tuple[Figure, Any] | None:
        """Display the three channels as one color image with a calibrated scale bar.

        Parameters
        ----------
        norm : NormalizationConfig, dict, str or a sequence of 3 of these, optional
            Per-channel normalization; see ``to_rgb``.
        same_scale : bool, default False
            Use one intensity range for all channels; see ``to_rgb``.
        scalebar : ScalebarConfig, ShowParams.Scalebar, dict or bool, default True
            Scale bar. Sampling and units come from the dataset unless set explicitly.
        title : str, optional
            Title of the color image. Default: the dataset name.
        show_channels : bool, default False
            If True, show each channel in its own color next to the color image, all
            with the same normalization as the color image.
        returnfig : bool, default False
            If True, return ``(fig, axes)``.
        **kwargs
            Keyword arguments for ``show_2d`` (``axsize``, ``figax``, ``vmin``, ...).

        Examples
        --------
        >>> rgb.show()
        >>> rgb.show(same_scale=True)                        # keep channel intensity ratios
        >>> rgb.show(norm=["linear_auto", "log_auto", None])  # one norm per channel
        >>> rgb.show(show_channels=True)                     # R, G, B and color image
        """
        if title is None:
            title = self.name
        per_channel_norm = isinstance(norm, (list, tuple))

        if per_channel_norm or show_channels:
            # Normalize once here, then show the result unchanged so every panel matches.
            rgb = self.to_rgb(norm=norm, same_scale=same_scale, **kwargs)
            kwargs = {k: v for k, v in kwargs.items() if k not in _NORM_KEYS}
            display = type(self).from_array(
                rgb,
                name=self.name,
                origin=self.origin,
                sampling=self.sampling,
                units=self.units,
                signal_units=self.signal_units,
                channel_axis=-1,
                channel_names=self.channel_names,
            )
            norm, same_scale = _IDENTITY_NORM, False
        else:
            display = self

        if show_channels:
            cmaps = [
                LinearSegmentedColormap.from_list(f"black_{name}", ["black", color])
                for name, color in zip(_DEFAULT_CHANNEL_NAMES, ("#ff0000", "#00ff00", "#0000ff"))
            ]
            fig, axes = show_2d(
                [display.red, display.green, display.blue, display],
                norm=norm,
                cmap=[*cmaps, "gray"],
                title=[*self.channel_names, title],
                scalebar=scalebar,
                **kwargs,
            )
        else:
            fig, axes = show_2d(
                display,
                norm=norm,
                same_scale=same_scale,
                scalebar=scalebar,
                title=title,
                **kwargs,
            )
        return (fig, axes) if returnfig else None
