"""
Reader for NeXus electron-microscopy archives (NXem application definition, ``.nxs``).

Data is found the way NeXus specifies: every ``NXdata`` group with a ``@signal``
attribute is a dataset, its axes come from ``@axes`` and ``@<axis>_indices``, and
calibrations come from the axis coordinate arrays and their ``@units``. Nothing
depends on the group names a particular writer uses.
"""

import warnings
from os import PathLike

import h5py
import numpy as np

from quantem.core.datastructures import Dataset as Dataset
from quantem.core.datastructures import Dataset1d as Dataset1d
from quantem.core.datastructures import Dataset2d as Dataset2d
from quantem.core.datastructures import Dataset3d as Dataset3d
from quantem.core.datastructures import Dataset4dstem as Dataset4dstem
from quantem.spectroscopy import Dataset3deels as Dataset3deels
from quantem.spectroscopy import Dataset3dxeds as Dataset3dxeds

# NeXus unit -> (quantem unit, scale factor)
_UNIT_CONVERSIONS = {
    "m": ("A", 1e10),
    "nm": ("A", 10.0),
    "pm": ("A", 1e-2),
    "A": ("A", 1.0),
    "Å": ("A", 1.0),
    "angstrom": ("A", 1.0),
    "1/m": ("A^-1", 1e-10),
    "1/nm": ("A^-1", 0.1),
    "1/A": ("A^-1", 1.0),
    "1/Å": ("A^-1", 1.0),
    "A^-1": ("A^-1", 1.0),
    "rad": ("mrad", 1e3),
    "mrad": ("mrad", 1.0),
}
_ENERGY_UNITS = ("eV", "keV")

# NX_class of an instrument component -> prefix for its fields in Dataset.metadata
_INSTRUMENT_CLASSES = {
    "NXem_optical_system": "",
    "NXmanipulator": "stage_",
    "NXsource": "source_",
    "NXfabrication": "instrument_",
}

# Factors to SI for the unit dimensions used by instrument fields
_LENGTH = {
    "m": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "nm": 1e-9,
    "pm": 1e-12,
    "Å": 1e-10,
    "angstrom": 1e-10,
}
_ANGLE = {"rad": 1.0, "mrad": 1e-3, "deg": np.pi / 180, "°": np.pi / 180}
_CURRENT = {"A": 1.0, "mA": 1e-3, "uA": 1e-6, "µA": 1e-6, "nA": 1e-9, "pA": 1e-12}
_VOLTAGE = {"V": 1.0, "kV": 1e3, "MV": 1e6}

# Instrument fields stored under quantem's metadata conventions: flat keys with the
# unit in the name (``semiconv_mrad``), and ``energy`` for the beam energy in eV.
# (metadata key prefix + NeXus field) -> (quantem key, unit table, quantem unit)
_KNOWN_FIELDS = {
    "semi_convergence_angle": ("semiconv_mrad", _ANGLE, "mrad"),
    "camera_length": ("camera_length_mm", _LENGTH, "mm"),
    "defocus": ("defocus_A", _LENGTH, "Å"),
    "field_of_view": ("field_of_view_A", _LENGTH, "Å"),
    "probe_current": ("probe_current_pA", _CURRENT, "pA"),
    "rotation": ("rotation_deg", _ANGLE, "deg"),
    "stage_position": ("stage_position_um", _LENGTH, "um"),
    "stage_tilt1": ("stage_tilt1_deg", _ANGLE, "deg"),
    "stage_tilt2": ("stage_tilt2_deg", _ANGLE, "deg"),
    "stage_rotation": ("stage_rotation_deg", _ANGLE, "deg"),
    # An electron accelerated through V volts has an energy of V electronvolts.
    "source_voltage": ("energy", _VOLTAGE, "V"),
}

# NX_class of an ancestor group -> spectrum technique
_TECHNIQUE_CLASSES = {"NXem_eds": "XEDS", "NXem_eels": "EELS"}


def _decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.dtype.kind in "OS":
        return np.array([_decode(v) for v in value.ravel()], dtype=object).reshape(value.shape)
    return value


def _nx_class(obj) -> str | None:
    return _decode(obj.attrs.get("NX_class"))


def _find_nxdata(file: h5py.File) -> list[str]:
    """Paths of all NXdata groups that name a signal, in sorted order."""
    paths = []

    def visit(name, obj):
        if isinstance(obj, h5py.Group) and _nx_class(obj) == "NXdata":
            signal = _decode(obj.attrs.get("signal"))
            if isinstance(signal, str) and signal in obj:
                paths.append("/" + name)

    file.visititems(visit)
    return sorted(paths)


def _ancestors(group: h5py.Group):
    """The group's parents, nearest first, ending with the file root."""
    while group.name != "/":
        group = group.parent
        yield group


def _axis_names(group: h5py.Group, ndim: int) -> list[str | None]:
    """Name of the axis coordinate dataset for each dimension, None where there is none."""
    names: list[str | None] = [None] * ndim
    axes = _decode(group.attrs.get("axes"))
    if axes is None:
        return names
    if isinstance(axes, str):
        axes = axes.split(",") if "," in axes else [axes]
    for position, name in enumerate(axes):
        name = str(name).strip()
        if name == "." or name not in group:
            continue
        index = group.attrs.get(f"{name}_indices", position)
        index = int(np.ravel(index)[0])
        if 0 <= index < ndim:
            names[index] = name
    return names


def _calibrate_axis(
    group: h5py.Group, name: str | None, size: int, index_slice: slice
) -> tuple[float, float, str, str | None]:
    """Return (origin, sampling, units, long_name) for one dimension."""
    if name is None:
        return 0.0, 1.0, "pixels", None

    axis = group[name]
    long_name = _decode(axis.attrs.get("long_name"))
    units = _decode(axis.attrs.get("units"))
    coords = np.asarray(axis[()], dtype=np.float64)

    if coords.ndim != 1 or coords.size != size:
        warnings.warn(
            f"Axis '{name}' in {group.name} has shape {coords.shape}, expected ({size},); "
            "the dimension is returned in pixels."
        )
        return 0.0, 1.0, "pixels", long_name

    coords = coords[index_slice]
    if coords.size > 1:
        steps = np.diff(coords)
        sampling = float(steps.mean())
        if sampling == 0 or np.max(np.abs(steps - sampling)) > 1e-3 * abs(sampling):
            warnings.warn(
                f"Axis '{name}' in {group.name} is not uniformly spaced; "
                "the dimension is returned in pixels."
            )
            return 0.0, 1.0, "pixels", long_name
    else:
        sampling = 1.0
    origin = float(coords[0])

    if not units:
        # An axis without units is a pixel index: never invent a calibration.
        return origin, sampling, "pixels", long_name
    if units in _UNIT_CONVERSIONS:
        units, factor = _UNIT_CONVERSIONS[units]
        origin, sampling = origin * factor, sampling * factor
    return origin, sampling, units, long_name


def _read_value(dataset: h5py.Dataset):
    value = _decode(dataset[()])
    if isinstance(value, np.generic):
        value = value.item()
    return value


def _metadata_item(name: str, value, units: str | None) -> tuple[str, object]:
    """Key and value of one instrument field under quantem's metadata conventions."""
    known = _KNOWN_FIELDS.get(name)
    if known is not None and units is not None:
        key, table, target = known
        if units in table and isinstance(value, (int, float, np.ndarray)):
            return key, value * (table[units] / table[target])
    if not units:
        return name, value
    # Unknown field or unit: keep the value as stored, with its unit in the key name.
    suffix = "".join(c if c.isalnum() else "_" for c in units.replace("/", "_per_"))
    return f"{name}_{suffix.strip('_')}", value


def _instrument_metadata(group: h5py.Group) -> dict:
    """Fields of the instrument components that apply to an NXdata group.

    Components are looked up in each ancestor's NXem_instrument, nearest first, so
    the settings recorded with an event take precedence over run-level ones.
    """
    metadata: dict = {}
    seen: set[str] = set()
    for ancestor in _ancestors(group):
        if "start_time" in ancestor and "start_time" not in metadata:
            metadata["start_time"] = _read_value(ancestor["start_time"])
        for child in ancestor.values():
            if not (isinstance(child, h5py.Group) and _nx_class(child) == "NXem_instrument"):
                continue
            components = []
            child.visititems(lambda _, obj: components.append(obj))
            for component in components:
                prefix = _INSTRUMENT_CLASSES.get(_nx_class(component) or "")
                if prefix is None or not isinstance(component, h5py.Group):
                    continue
                for field_name, field in component.items():
                    name = prefix + field_name
                    if not isinstance(field, h5py.Dataset) or name in seen:
                        continue
                    seen.add(name)
                    units = _decode(field.attrs.get("units"))
                    key, value = _metadata_item(name, _read_value(field), units)
                    metadata[key] = value
    return metadata


def _points_done(group: h5py.Group, scan_shape: tuple[int, int]) -> np.ndarray | None:
    """A boolean ``points_done`` scan mask stored beside the NXdata group, if present."""
    for sibling in group.parent.values():
        if isinstance(sibling, h5py.Group) and _nx_class(sibling) == "NXcollection":
            mask = sibling.get("points_done")
            if isinstance(mask, h5py.Dataset) and mask.shape == scan_shape:
                return np.asarray(mask[()], dtype=bool)
    return None


def _technique(group: h5py.Group) -> str | None:
    for ancestor in [group, *_ancestors(group)]:
        technique = _TECHNIQUE_CLASSES.get(_nx_class(ancestor) or "")
        if technique is not None:
            return technique
    return None


def _scan_index(scan_slice, ndim: int) -> tuple[slice, ...]:
    full = (slice(None),) * ndim
    if scan_slice is None or ndim != 4:
        return full
    if len(scan_slice) != 2 or not all(isinstance(s, slice) for s in scan_slice):
        raise TypeError(
            "scan_slice must be a tuple of two slices, e.g. (slice(0, 5), slice(0, 5))."
        )
    if any(s.step is not None and s.step < 1 for s in scan_slice):
        raise ValueError("scan_slice steps must be positive.")
    return (*scan_slice, slice(None), slice(None))


def _read_nxdata(file: h5py.File, path: str, scan_slice, spectrum_type: str | None) -> Dataset:
    group = file[path]
    signal = group[_decode(group.attrs["signal"])]
    index = _scan_index(scan_slice, signal.ndim)
    array = signal[index]

    origin, sampling, units, axis_long_names = [], [], [], []
    for dim, name in enumerate(_axis_names(group, signal.ndim)):
        o, s, u, long_name = _calibrate_axis(group, name, signal.shape[dim], index[dim])
        origin.append(o)
        sampling.append(s)
        units.append(u)
        axis_long_names.append(long_name)

    technique = spectrum_type or _technique(group)
    has_energy_axis = units[-1] in _ENERGY_UNITS
    if technique == "XEDS" and units[-1] == "eV":
        origin[-1], sampling[-1], units[-1] = origin[-1] / 1000, sampling[-1] / 1000, "keV"

    if array.ndim == 4:
        cls = Dataset4dstem
    elif array.ndim == 3 and has_energy_axis and technique == "XEDS":
        cls = Dataset3dxeds
    elif array.ndim == 3 and has_energy_axis and technique == "EELS":
        cls = Dataset3deels
    else:
        cls = {1: Dataset1d, 2: Dataset2d, 3: Dataset3d}.get(array.ndim, Dataset)

    long_name = _decode(signal.attrs.get("long_name"))
    dataset = cls.from_array(
        array=array,
        name=long_name or path,
        origin=origin,
        sampling=sampling,
        units=units,
        signal_units=_decode(signal.attrs.get("units")) or "arb. units",
    )
    dataset.file_path = file.filename

    metadata = {
        "nexus_path": path,
        "signal_long_name": long_name,
        "axis_long_names": axis_long_names,
    }
    if technique is not None and has_energy_axis:
        metadata["spectrum_type"] = technique
    metadata.update(_instrument_metadata(group))
    if array.ndim == 4:
        points_done = _points_done(group, signal.shape[:2])
        if points_done is not None:
            points_done = points_done[index[:2]]
            metadata["points_done"] = points_done
            if not points_done.all():
                warnings.warn(
                    f"{path}: only {int(points_done.sum())} of {points_done.size} scan points "
                    "were acquired. The others hold no measurement; see "
                    "metadata['points_done']."
                )
    dataset.metadata.update(metadata)
    return dataset


def list_nxem(file_path: str | PathLike, verbose: bool = True) -> list[dict]:
    """
    List the NXdata groups in a NeXus file.

    Parameters
    ----------
    file_path : str | PathLike
        Path to the ``.nxs`` file.
    verbose : bool, default True
        If True, print one line per NXdata group.

    Returns
    -------
    list[dict]
        One dict per NXdata group with keys ``path``, ``shape``, ``dtype``, ``units``
        (one entry per dimension, None where the axis has no units) and ``long_name``.
    """
    entries = []
    with h5py.File(file_path, "r") as file:
        for path in _find_nxdata(file):
            group = file[path]
            signal = group[_decode(group.attrs["signal"])]
            units = [
                None if name is None else _decode(group[name].attrs.get("units"))
                for name in _axis_names(group, signal.ndim)
            ]
            entries.append(
                {
                    "path": path,
                    "shape": signal.shape,
                    "dtype": signal.dtype,
                    "units": units,
                    "long_name": _decode(signal.attrs.get("long_name")),
                }
            )
    if verbose:
        for entry in entries:
            print(
                f"{entry['path']}: {entry['shape']} {entry['dtype']}, "
                f"units {entry['units']}, '{entry['long_name']}'"
            )
    return entries


def read_nxem(
    file_path: str | PathLike,
    data_path: str | None = None,
    scan_slice: tuple[slice, slice] | None = None,
    spectrum_type: str | None = None,
) -> Dataset | list[Dataset]:
    """
    Read a NeXus electron-microscopy archive (NXem, ``.nxs``) into quantem datasets.

    Every NXdata group with a ``@signal`` attribute is read. The dataset class is chosen
    from the signal's rank and axis units: rank 4 gives a `Dataset4dstem`, rank 3 with an
    energy axis gives `Dataset3dxeds` / `Dataset3deels` when the technique is known, and
    otherwise ranks 1, 2 and 3 give `Dataset1d`, `Dataset2d` and `Dataset3d`.

    Sampling and origin come from the axis coordinate arrays. Lengths are converted to
    Å, reciprocal lengths to Å⁻¹ and angles to mrad. An axis without ``@units`` is a
    pixel index and is returned in pixels; no calibration is invented.

    Instrument settings that apply to the data (optical system, stage, source,
    instrument vendor and model, start time) are copied into ``Dataset.metadata`` following
    quantem's conventions: flat keys with the unit in the name (``semiconv_mrad``,
    ``camera_length_mm``, ``probe_current_pA``, ``stage_tilt1_deg``) and ``energy`` for
    the beam energy in eV. Other fields keep the value stored in the file, with its unit
    appended to the key. Fields absent from the file stay absent.

    Parameters
    ----------
    file_path : str | PathLike
        Path to the ``.nxs`` file.
    data_path : str, optional
        Path of one NXdata group to read (see `list_nxem`). If None, all are read.
    scan_slice : tuple[slice, slice], optional
        Read only part of the scan of 4D datasets, e.g. ``(slice(0, 5), slice(0, 5))``.
        The scan calibration and ``metadata['points_done']`` are sliced to match.
        Datasets of other ranks are read in full.
    spectrum_type : {"XEDS", "EELS"}, optional
        The technique of energy spectra. If None, it is taken from an ``NXem_eds`` or
        ``NXem_eels`` group containing the data; if the file does not say, 3D spectrum
        images are returned as `Dataset3d`. For XEDS the energy axis is given in keV.

    Returns
    -------
    Dataset or list[Dataset]
        The dataset at ``data_path``, or a list of all datasets in file order.

    Raises
    ------
    ValueError
        If the file holds no NXdata group with a signal, ``data_path`` is not one of
        them, or ``spectrum_type`` is not "XEDS" or "EELS".

    Notes
    -----
    If a 4D dataset has a boolean ``points_done`` scan mask in an NXcollection beside
    its NXdata group, the mask is copied to ``metadata['points_done']`` and a warning
    is raised when the scan is incomplete. Points not acquired hold no measurement.

    Examples
    --------
    >>> from quantem.core.io import list_nxem, read_nxem
    >>> entries = list_nxem("acquisition.nxs")
    >>> datasets = read_nxem("acquisition.nxs")
    >>> cube = read_nxem(
    ...     "acquisition.nxs",
    ...     data_path="/entry/measurement/event_00000/diffraction_4d/image_4d",
    ...     scan_slice=(slice(0, 5), slice(0, 5)),
    ... )
    """
    if spectrum_type is not None:
        spectrum_type = str(spectrum_type).upper()
        if spectrum_type not in ("XEDS", "EELS"):
            raise ValueError(f"spectrum_type must be 'XEDS' or 'EELS', not '{spectrum_type}'.")

    with h5py.File(file_path, "r") as file:
        paths = _find_nxdata(file)
        if not paths:
            raise ValueError(f"No NXdata group with a signal found in '{file_path}'.")
        if data_path is not None:
            data_path = "/" + data_path.strip("/")
            if data_path not in paths:
                raise ValueError(
                    f"'{data_path}' is not an NXdata group in '{file_path}'. "
                    f"Available: {', '.join(paths)}"
                )
            return _read_nxdata(file, data_path, scan_slice, spectrum_type)
        return [_read_nxdata(file, path, scan_slice, spectrum_type) for path in paths]
