import h5py
import numpy as np
import pytest

from quantem.core.datastructures import Dataset1d, Dataset2d, Dataset3d, Dataset4dstem
from quantem.core.io import list_nxem, read_nxem
from quantem.spectroscopy import Dataset3deels, Dataset3dxeds

CUBE = "/entry/measurement/event_00000/diffraction_4d/image_4d"
SURVEY = "/entry/measurement/event_00000/image/image_2d"
SPECTRUM_IMAGE = "/entry/measurement/event_00000/eds/spectrum_image/spectrum_2d"
SPECTRUM = "/entry/measurement/event_00000/spectrum/spectrum_0d"
NONUNIFORM = "/entry/measurement/event_00001/image/image_2d"
UNKNOWN_SPECTRUM_IMAGE = "/entry/measurement/event_00001/spectrum_image/spectrum_2d"


def _group(parent, name, nx_class):
    group = parent.create_group(name)
    group.attrs["NX_class"] = nx_class
    return group


def _nxdata(parent, name, signal, axes):
    """NXdata group with signal `real` and `axes` as (name, coordinates, units or None)."""
    group = _group(parent, name, "NXdata")
    group.attrs["signal"] = "real"
    group.attrs["axes"] = np.array([a[0] for a in axes], dtype=h5py.string_dtype())
    group["real"] = signal
    group["real"].attrs["long_name"] = f"{name} intensity"
    for index, (axis, coords, units) in enumerate(axes):
        group[axis] = coords
        group.attrs[f"{axis}_indices"] = np.uint32(index)
        if units is not None:
            group[axis].attrs["units"] = units
    return group


@pytest.fixture(scope="module")
def nxem_file(tmp_path_factory):
    """A small NXem archive with a 4D cube, images and spectra in two events."""
    path = tmp_path_factory.mktemp("nxem") / "acquisition.nxs"
    rng = np.random.default_rng(0)
    cube = rng.integers(0, 1000, (3, 4, 5, 6), dtype=np.uint16)
    with h5py.File(path, "w") as f:
        entry = _group(f, "entry", "NXentry")
        entry["start_time"] = "2026-01-01T00:00:00+00:00"
        user = _group(entry, "user1", "NXuser")
        user["name"] = "Operator Name"
        measurement = _group(entry, "measurement", "NXem_measurement")
        run_instrument = _group(measurement, "instrument", "NXem_instrument")
        fabrication = _group(run_instrument, "fabrication", "NXfabrication")
        fabrication["vendor"] = "acme"
        run_optics = _group(run_instrument, "optics", "NXem_optical_system")
        run_optics["camera_length"] = 0.5
        source = _group(
            _group(run_instrument, "ebeam_column", "NXebeam_column"), "source", "NXsource"
        )
        source["voltage"] = 200.0
        source["voltage"].attrs["units"] = "kV"

        event = _group(measurement, "event_00000", "NXem_event_data")
        event["start_time"] = "2026-01-01T00:00:05+00:00"
        optics = _group(
            _group(event, "instrument", "NXem_instrument"), "optics", "NXem_optical_system"
        )
        optics["camera_length"] = 0.1
        optics["camera_length"].attrs["units"] = "m"
        optics["semi_convergence_angle"] = 0.02
        optics["semi_convergence_angle"].attrs["units"] = "rad"
        optics["power_setting"] = 1234
        optics["power_setting"].attrs["units"] = "counts"

        diffraction = _group(event, "diffraction_4d", "NXimage")
        _nxdata(
            diffraction,
            "image_4d",
            cube,
            [
                ("axis_m", np.array([2e-9, 1e-9, 0.0]), "m"),  # descending
                ("axis_k", 1e-9 * np.arange(4), "m"),
                ("axis_j", 0.5 * np.arange(5), "1/nm"),
                ("axis_i", 0.5 * np.arange(6), "1/nm"),
            ],
        )
        points_done = np.ones((3, 4), dtype=bool)
        points_done[2, 3] = False
        _group(diffraction, "acquisition", "NXcollection")["points_done"] = points_done

        image = _group(event, "image", "NXimage")
        _nxdata(image, "image_2d", np.ones((5, 6)), [("axis_j", np.arange(5), None)])

        eds = _group(event, "eds", "NXem_eds")
        _nxdata(
            _group(eds, "spectrum_image", "NXspectrum"),
            "spectrum_2d",
            np.ones((2, 3, 8), dtype=np.float32),
            [
                ("axis_j", 1e-9 * np.arange(2), "m"),
                ("axis_i", 1e-9 * np.arange(3), "m"),
                ("axis_energy", 10.0 * np.arange(8), "eV"),
            ],
        )
        _nxdata(
            _group(event, "spectrum", "NXspectrum"),
            "spectrum_0d",
            np.ones(8, dtype=np.float32),
            [("axis_energy", 10.0 * np.arange(8), "eV")],
        )

        later = _group(measurement, "event_00001", "NXem_event_data")
        _nxdata(
            _group(later, "image", "NXimage"),
            "image_2d",
            np.ones((3, 2)),
            [("axis_j", np.array([0.0, 1e-9, 3e-9]), "m"), ("axis_i", 1e-9 * np.arange(2), "m")],
        )
        _nxdata(
            _group(later, "spectrum_image", "NXspectrum"),
            "spectrum_2d",
            np.ones((2, 3, 8), dtype=np.float32),
            [("axis_energy", 10.0 * np.arange(8), "eV")],
        )
        later["spectrum_image/spectrum_2d"].attrs["axes"] = np.array(
            [".", ".", "axis_energy"], dtype=h5py.string_dtype()
        )
        later["spectrum_image/spectrum_2d"].attrs["axis_energy_indices"] = np.uint32(2)
    return path, cube


def test_read_nxem_returns_every_nxdata(nxem_file):
    path, _ = nxem_file
    expected = {
        CUBE: Dataset4dstem,
        SURVEY: Dataset2d,
        SPECTRUM_IMAGE: Dataset3dxeds,
        SPECTRUM: Dataset1d,
        NONUNIFORM: Dataset2d,
        UNKNOWN_SPECTRUM_IMAGE: Dataset3d,
    }
    with pytest.warns(UserWarning):
        datasets = read_nxem(path)
    found = {ds.metadata["nexus_path"]: type(ds) for ds in datasets}
    assert found == expected
    listed = list_nxem(path, verbose=False)
    assert [entry["path"] for entry in listed] == sorted(expected)
    cube_entry = next(entry for entry in listed if entry["path"] == CUBE)
    assert cube_entry["shape"] == (3, 4, 5, 6)
    assert cube_entry["units"] == ["m", "m", "1/nm", "1/nm"]


def test_read_nxem_4dstem(nxem_file):
    path, cube = nxem_file
    with pytest.warns(UserWarning, match="11 of 12 scan points"):
        ds = read_nxem(path, data_path=CUBE)
    assert np.array_equal(ds.array, cube)
    assert ds.units == ["A", "A", "A^-1", "A^-1"]
    assert np.allclose(ds.sampling, [-10.0, 10.0, 0.05, 0.05])
    assert np.allclose(ds.origin, [20.0, 0.0, 0.0, 0.0])
    assert ds.name == "image_4d intensity"
    md = ds.metadata
    expected = {
        "camera_length_mm": 100.0,
        "semiconv_mrad": 20.0,
        "energy": 200e3,
        "power_setting_counts": 1234,
    }
    for key, value in expected.items():
        assert np.isclose(md[key], value), key
    assert "camera_length" not in md, "event-level settings take precedence"
    assert md["instrument_vendor"] == "acme", "run-level component is used"
    assert md["start_time"] == "2026-01-01T00:00:05+00:00"
    assert md["points_done"].sum() == 11
    assert not any("name" == key or "Operator" in str(value) for key, value in md.items())


def test_read_nxem_scan_slice(nxem_file):
    path, cube = nxem_file
    ds = read_nxem(path, data_path=CUBE, scan_slice=(slice(1, 3), slice(None, None, 2)))
    assert np.array_equal(ds.array, cube[1:3, ::2])
    assert np.allclose(ds.sampling[:2], [-10.0, 20.0])
    assert np.allclose(ds.origin[:2], [10.0, 0.0])
    assert ds.metadata["points_done"].shape == (2, 2)
    for bad, error in [
        ((slice(0, 2),), TypeError),
        ((slice(None, None, -1), slice(None)), ValueError),
    ]:
        with pytest.raises(error):
            read_nxem(path, data_path=CUBE, scan_slice=bad)


def test_read_nxem_uncalibrated_and_nonuniform_axes(nxem_file):
    path, _ = nxem_file
    survey = read_nxem(path, data_path=SURVEY)
    assert survey.units == ["pixels", "pixels"], "no @units, and no axis for dim 1"
    assert np.allclose(survey.sampling, [1.0, 1.0])
    with pytest.warns(UserWarning, match="not uniformly spaced"):
        image = read_nxem(path, data_path=NONUNIFORM)
    assert image.units == ["pixels", "A"]
    assert np.allclose(image.sampling, [1.0, 10.0])


def test_read_nxem_spectra(nxem_file):
    path, _ = nxem_file
    xeds = read_nxem(path, data_path=SPECTRUM_IMAGE)
    assert xeds.units[-1] == "keV", "technique taken from the NXem_eds ancestor"
    assert np.isclose(xeds.sampling[-1], 0.01)
    spectrum = read_nxem(path, data_path=SPECTRUM)
    assert spectrum.units == ["eV"] and "spectrum_type" not in spectrum.metadata
    unknown = read_nxem(path, data_path=UNKNOWN_SPECTRUM_IMAGE)
    assert type(unknown) is Dataset3d, "the file does not say XEDS or EELS"
    assert unknown.units == ["pixels", "pixels", "eV"], "'.' axes are pixels"
    eels = read_nxem(path, data_path=SPECTRUM_IMAGE, spectrum_type="eels")
    assert isinstance(eels, Dataset3deels)
    assert eels.units[-1] == "eV"
    with pytest.raises(ValueError, match="spectrum_type"):
        read_nxem(path, spectrum_type="EDX")


def test_read_nxem_errors(nxem_file, tmp_path):
    path, _ = nxem_file
    with pytest.raises(ValueError, match="Available"):
        read_nxem(path, data_path="/entry/measurement/event_00000/image")
    empty = tmp_path / "empty.nxs"
    with h5py.File(empty, "w") as f:
        _group(f, "entry", "NXentry")["notes"] = np.array([], dtype=h5py.string_dtype())
    with pytest.raises(ValueError, match="No NXdata"):
        read_nxem(empty)
