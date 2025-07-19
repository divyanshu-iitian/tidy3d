"""Tests file export and loading."""

from __future__ import annotations

import json
import os
import sys
from time import time

import dill as pickle
import h5py
import numpy as np
import pytest

import tidy3d as td
from tidy3d import __version__
from tidy3d.components.base import DATA_ARRAY_MAP
from tidy3d.components.data.sim_data import DATA_TYPE_MAP
from tidy3d.exceptions import FileError

from ..test_data.test_monitor_data import make_flux_data
from ..test_data.test_sim_data import make_sim_data
from ..utils import SIM_FULL as SIM
from ..utils import SIM_MONITORS as SIM2
from ..utils import run_emulated

# Store an example of every minor release simulation to test updater in the future
SIM_DIR = "tests/sims"

# Skip zarr tests on Python < 3.11
zarr_requires_py311 = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="zarr requires Python 3.11+"
)


@pytest.fixture
def split_string(monkeypatch):
    """Lower the max string length in hdf5 read/write, in order to test the string splitting."""
    from tidy3d.components import base

    monkeypatch.setattr(base, "MAX_STRING_LENGTH", 100)


def set_datasets_to_none(sim):
    sim_dict = sim.dict()
    for src in sim_dict["sources"]:
        if src["type"] == "CustomFieldSource":
            src["field_dataset"] = None
        elif src["type"] == "CustomCurrentSource":
            src["current_dataset"] = None
        if src["source_time"]["type"] == "CustomSourceTime":
            src["source_time"]["source_time_dataset"] = None
    for structure in sim_dict["structures"]:
        if structure["geometry"]["type"] == "TriangleMesh":
            structure["geometry"]["mesh_dataset"] = None
        if structure["geometry"]["type"] == "GeometryGroup":
            for geometry in structure["geometry"]["geometries"]:
                if geometry["type"] == "TriangleMesh":
                    geometry["mesh_dataset"] = None
        if "Custom" in structure["medium"]["type"]:
            # all UnstructuredGridDataset will be converted into SpatialDataArray (vacuum)
            for field_name in ["permittivity", "conductivity", "eps_inf"]:
                if field_name in structure["medium"]:
                    if isinstance(structure["medium"][field_name], dict):
                        structure["medium"][field_name] = "SpatialDataArray"
            if structure["medium"]["type"] == "CustomMedium":
                structure["medium"]["eps_dataset"] = None
            elif structure["medium"]["type"] == "CustomPoleResidue":
                structure["medium"]["poles"] = []
            else:
                structure["medium"]["coeffs"] = []
    return td.Simulation.parse_obj(sim_dict)


def test_simulation_load_export(split_string, tmp_path):
    major, minor, patch = __version__.split(".")
    path = os.path.join(tmp_path, f"simulation_{major}_{minor}_{patch}.json")
    path_hdf5 = os.path.join(tmp_path, f"simulation_{major}_{minor}_{patch}.h5")
    SIM.to_file(path)
    SIM.to_hdf5(path_hdf5)
    SIM2 = td.Simulation.from_file(path)
    SIM_HDF5 = td.Simulation.from_hdf5(path_hdf5)
    assert set_datasets_to_none(SIM)._json_string == SIM2._json_string, (
        "original and loaded simulations are not the same"
    )
    assert SIM == SIM_HDF5, "original and loaded from hdf5 simulations are not the same"


def test_simulation_load_export_yaml(tmp_path):
    path = str(tmp_path / "simulation.yaml")
    SIM.to_file(path)
    SIM2 = td.Simulation.from_file(path)
    assert set_datasets_to_none(SIM)._json_string == SIM2._json_string, (
        "original and loaded simulations are not the same"
    )


def test_component_load_export(tmp_path):
    path = str(tmp_path / "medium.json")
    td.Medium().to_file(path)
    M2 = td.Medium.from_file(path)
    assert td.Medium() == M2, "original and loaded medium are not the same"


def test_component_load_export_yaml(tmp_path):
    path = str(tmp_path / "medium.yaml")
    td.Medium().to_file(path)
    M2 = td.Medium.from_file(path)
    assert td.Medium() == M2, "original and loaded medium are not the same"


def test_simulation_load_export_hdf5(split_string, tmp_path):
    path = str(tmp_path / "simulation.hdf5")
    SIM.to_file(path)
    SIM2 = td.Simulation.from_file(path)
    assert SIM == SIM2, "original and loaded simulations are not the same"


def test_simulation_load_export_hdf5_gz(split_string, tmp_path):
    path = str(tmp_path / "simulation.hdf5.gz")
    SIM.to_file(path)
    SIM2 = td.Simulation.from_file(path)
    assert SIM == SIM2, "original and loaded simulations are not the same"


def test_simulation_load_export_hdf5_explicit(split_string, tmp_path):
    path = str(tmp_path / "simulation.hdf5")
    SIM.to_hdf5(path)
    SIM2 = td.Simulation.from_hdf5(path)
    assert SIM == SIM2, "original and loaded simulations are not the same"


def test_simulation_load_export_hdf5_gz_explicit(split_string, tmp_path):
    path = str(tmp_path / "simulation.hdf5.gz")
    SIM.to_hdf5_gz(path)
    SIM2 = td.Simulation.from_hdf5_gz(path)
    assert SIM == SIM2, "original and loaded simulations are not the same"


def test_simulation_load_export_pckl(tmp_path):
    path = str(tmp_path / "simulation.pckl")
    with open(path, "wb") as pickle_file:
        pickle.dump(SIM, pickle_file)
    with open(path, "rb") as pickle_file:
        SIM2 = pickle.load(pickle_file)
    assert SIM == SIM2, "original and loaded simulations are not the same"


def test_simulation_preserve_types(tmp_path):
    """Test that all re-loaded components have the same types."""
    path = str(tmp_path / "simulation.json")
    SIM.to_file(path)
    sim_2 = td.Simulation.from_file(path)
    assert set_datasets_to_none(SIM)._json_string == sim_2._json_string

    M_types = [type(s.medium) for s in sim_2.structures]
    for M in (td.Medium, td.PoleResidue, td.Lorentz, td.Sellmeier, td.Debye):
        assert M in M_types

    G_types = [type(s.geometry) for s in sim_2.structures]
    for G in (td.Box, td.Sphere, td.Cylinder, td.PolySlab):
        assert G in G_types

    S_types = [type(s) for s in sim_2.sources]
    for S in (td.UniformCurrentSource, td.PlaneWave, td.GaussianBeam):
        assert S in S_types

    M_types = [type(m) for m in sim_2.monitors]
    for M in (
        td.FieldMonitor,
        td.FieldTimeMonitor,
        td.ModeMonitor,
        td.FluxMonitor,
        td.FluxTimeMonitor,
    ):
        assert M in M_types


def test_1a_simulation_load_export2(tmp_path):
    path = str(tmp_path / "simulation.json")
    SIM2.to_file(path)
    SIM3 = td.Simulation.from_file(path)
    assert SIM2 == SIM3, "original and loaded simulations are not the same"


def test_validation_speed(tmp_path):
    sizes_bytes = []
    times_sec = []
    path = str(tmp_path / "simulation.json")

    _ = SIM
    N_tests = 10

    # adjust as needed, keeping small to speed tests up
    num_structures = np.logspace(0, 2, N_tests).astype(int)

    for n in num_structures:
        new_structures = []
        for i in range(n):
            new_structure = SIM.structures[0].copy(update={"name": str(i)})
            new_structures.append(new_structure)
        S = SIM.copy(update={"structures": new_structures})

        S.to_file(path)
        time_start = time()
        _S = td.Simulation.from_file(path)
        time_validate = time() - time_start
        times_sec.append(time_validate)
        assert set_datasets_to_none(S)._json_string == _S._json_string

        size = os.path.getsize(path)
        sizes_bytes.append(size)

        print(f"{n} structures \t {size:.1e} bytes \t {time_validate:.1f} seconds to validate")


SIM_FILES = [os.path.join(SIM_DIR, file) for file in os.listdir(SIM_DIR)]


@pytest.mark.parametrize("sim_file", SIM_FILES)
def test_simulation_updater(sim_file):
    """Test that all simulations in ``SIM_DIR`` can be updated to current version and loaded."""
    if "fdtd" in sim_file:
        sim_loaded = td.Simulation.from_file(sim_file)
    else:
        sim_loaded = td.HeatChargeSimulation.from_file(sim_file)
    assert sim_loaded.version == __version__, "Simulation not converted properly"

    # just make sure the loaded sim does something properly using this version
    assert sim_loaded.scene is not None


def test_yaml(tmp_path):
    path = str(tmp_path / "simulation.json")
    SIM.to_file(path)
    sim = td.Simulation.from_file(path)
    path1 = str(tmp_path / "simulation.yaml")
    sim.to_yaml(path1)
    sim1 = td.Simulation.from_yaml(path1)
    assert sim1 == sim


def test_to_json_data():
    """Tests that the json string with data in separate file behaves correctly."""

    # type saved in the combined json file?
    data = make_flux_data()
    json_dict = json.loads(data._json_string)
    assert json_dict["flux"] in DATA_ARRAY_MAP


def test_to_hdf5_group_path_sim_data(tmp_path):
    """Tests that the json string with data in separate file behaves correctly in SimulationData."""

    # type saved in the combined json file?
    sim_data = make_sim_data()
    FNAME = str(tmp_path / "sim_data.hdf5")
    sim_data.to_file(fname=FNAME)

    for i, monitor in enumerate(sim_data.simulation.monitors):
        group_name = sim_data.get_tuple_group_name(index=i)
        group_path = f"/data/{group_name}"
        MntDataType = DATA_TYPE_MAP[type(monitor)]
        mnt_data = MntDataType.from_file(fname=FNAME, group_path=group_path)
        assert mnt_data == sim_data.monitor_data[monitor.name]


def test_none_hdf5(tmp_path):
    """Tests that values of None where None is not the default are loaded correctly."""

    sim = td.Simulation(
        size=(1, 1, 1),
        grid_spec=td.GridSpec(wavelength=1.0),
        run_time=1e-12,
        normalize_index=None,
    )

    assert sim.normalize_index is None, "'normalize_index' of 'None' not initialized correctly."

    fname = str(tmp_path / "sim_none.hdf5")
    sim.to_file(fname)
    sim2 = td.Simulation.from_file(fname)

    assert sim2.normalize_index is None, "'normalize_index' of 'None' not loaded correctly."


def test_group_name_tuple():
    """Test conversion of group names and tuples."""

    tidy = td.Medium()
    tuple_values = ["Something", "Another thing", "Something different entirely"]
    test_dict = tidy.tuple_to_dict(tuple_values=tuple_values)

    # make sure we can pick out the index from the dictionary keys and get the correct key
    for true_index, key_name in enumerate(test_dict.keys()):
        index = tidy.get_tuple_index(key_name=key_name)
        assert index == true_index
        group_name = tidy.get_tuple_group_name(index=index)
        assert group_name == key_name


def test_monitor_data_from_file():
    """Test the ability to load specific monitor data from a file."""

    sim = td.Simulation(
        size=(1, 1, 1),
        grid_spec=td.GridSpec.auto(wavelength=1.0),
        monitors=[
            td.FieldMonitor(center=(0, 0, 0), size=(1, 1, 0), freqs=[2e14], name="field"),
            td.ModeMonitor(
                center=(0, 0, 0), size=(1, 1, 0), freqs=[2e14], mode_spec=td.ModeSpec(), name="mode"
            ),
        ],
        sources=[
            td.PointDipole(
                center=(0, 0, 0),
                polarization="Ex",
                source_time=td.GaussianPulse(freq0=2e14, fwidth=1e13),
            )
        ],
        run_time=2e-12,
    )

    sim_data = run_emulated(sim, task_name="test")

    fname = "tests/data/sim_data.hdf5"
    sim_data.to_file(fname)

    fld_data = td.SimulationData.mnt_data_from_file(fname, mnt_name="field")
    assert isinstance(fld_data, td.FieldData)
    assert fld_data.monitor == sim.monitors[0]

    mode_data = td.SimulationData.mnt_data_from_file(fname, mnt_name="mode")
    assert isinstance(mode_data, td.ModeData)
    assert mode_data.monitor == sim.monitors[1]


def test_data_array_to_hdf5(tmp_path):
    values = np.linspace(0, 1, 10)
    coords = {"f": values}
    flux = td.FluxDataArray(values, coords=coords)

    path = str(tmp_path / "flux.hdf5")

    # pass a file handle
    with h5py.File(path, "w") as f_handle:
        flux.to_hdf5(fname=f_handle, group_path="test")

    # pass a file name
    flux.to_hdf5(fname=path, group_path="test")


def test_inf_attrs(tmp_path):
    """But if infinity added to attrs."""

    path = str(tmp_path / "test.json")
    m = td.Medium(attrs={"a": td.inf})
    m.to_file(path)
    m2 = m.from_file(path)
    m2.to_file(path)
    m.from_file(path)


@zarr_requires_py311
def test_simulation_load_export_zarr(split_string, tmp_path):
    path = str(tmp_path / "simulation.zarr")
    SIM.to_file(path)
    SIM2 = td.Simulation.from_file(path)
    assert SIM == SIM2, "original and loaded simulations are not the same"


@zarr_requires_py311
def test_simulation_load_export_zarr_explicit(split_string, tmp_path):
    path = str(tmp_path / "simulation.zarr")
    SIM.to_zarr(path)
    SIM2 = td.Simulation.from_zarr(path)
    assert SIM == SIM2, "original and loaded simulations are not the same"


@zarr_requires_py311
def test_component_load_export_zarr(tmp_path):
    path = str(tmp_path / "medium.zarr")
    td.Medium().to_file(path)
    M2 = td.Medium.from_file(path)
    assert td.Medium() == M2, "original and loaded medium are not the same"


@zarr_requires_py311
def test_data_array_to_zarr(tmp_path):
    values = np.linspace(0, 1, 10)
    coords = {"f": values}
    flux = td.FluxDataArray(values, coords=coords)

    path = str(tmp_path / "flux.zarr")

    # pass a file name
    flux.to_zarr(fname=path, group_path="test")

    # test loading
    flux2 = td.FluxDataArray.from_zarr(fname=path, group_path="test")
    assert np.allclose(flux.values, flux2.values)
    assert np.allclose(flux.coords["f"].values, flux2.coords["f"].values)


@zarr_requires_py311
def test_sim_data_to_zarr(tmp_path):
    """Test SimulationData to zarr with monitor data."""
    sim_data = make_sim_data()
    FNAME = str(tmp_path / "sim_data.zarr")
    sim_data.to_file(fname=FNAME)

    # Load back and compare
    sim_data2 = type(sim_data).from_file(fname=FNAME)
    assert sim_data.simulation == sim_data2.simulation

    # Check that monitor data is preserved
    for monitor_name in sim_data.monitor_data:
        assert monitor_name in sim_data2.monitor_data
        # Check that the monitor data types match
        assert type(sim_data.monitor_data[monitor_name]) is type(
            sim_data2.monitor_data[monitor_name]
        )


@zarr_requires_py311
def test_zarr_with_string_coords(tmp_path):
    """Test zarr with string coordinates in DataArray."""
    values = np.random.rand(3, 4, 5, 2)
    coords = {
        "x": ["a", "b", "c"],  # String coordinates
        "y": [1.0, 2.0, 3.0, 4.0],
        "z": [0.1, 0.2, 0.3, 0.4, 0.5],
        "f": [1e14, 2e14],
    }

    data = td.ScalarFieldDataArray(values, coords=coords)

    path = str(tmp_path / "string_coords.zarr")
    data.to_zarr(fname=path, group_path="test_data")

    data2 = td.ScalarFieldDataArray.from_zarr(fname=path, group_path="test_data")
    assert np.allclose(data.values, data2.values)
    assert list(data.coords["x"].values) == list(data2.coords["x"].values)
    assert np.allclose(data.coords["y"].values, data2.coords["y"].values)
    assert np.allclose(data.coords["z"].values, data2.coords["z"].values)
    assert np.allclose(data.coords["f"].values, data2.coords["f"].values)


@zarr_requires_py311
def test_zarr_extension_detection():
    """Test that zarr extension is properly detected."""
    from tidy3d.components.base import _get_valid_extension

    assert _get_valid_extension("test.zarr") == ".zarr"
    assert _get_valid_extension("/path/to/file.zarr") == ".zarr"

    with pytest.raises(FileError):
        _get_valid_extension("test.invalid")


@zarr_requires_py311
def test_zarr_complex_simulation(tmp_path):
    """Test zarr with complex simulation containing multiple data types."""
    # use SIM2 which has monitors
    path = str(tmp_path / "complex_sim.zarr")
    SIM2.to_zarr(path)
    loaded_sim = td.Simulation.from_zarr(path)

    # check all components are preserved
    assert len(loaded_sim.structures) == len(SIM2.structures)
    assert len(loaded_sim.sources) == len(SIM2.sources)
    assert len(loaded_sim.monitors) == len(SIM2.monitors)

    # check types are preserved
    for orig, loaded in zip(SIM2.structures, loaded_sim.structures):
        assert type(orig.medium) is type(loaded.medium)
        assert type(orig.geometry) is type(loaded.geometry)

    for orig, loaded in zip(SIM2.monitors, loaded_sim.monitors):
        assert type(orig) is type(loaded)
        assert orig.name == loaded.name


@zarr_requires_py311
def test_hdf5_zarr_equivalence(tmp_path):
    """Test that HDF5 and Zarr produce equivalent results."""
    hdf5_path = str(tmp_path / "test.hdf5")
    zarr_path = str(tmp_path / "test.zarr")

    SIM2.to_hdf5(hdf5_path)
    SIM2.to_zarr(zarr_path)

    sim_hdf5 = td.Simulation.from_hdf5(hdf5_path)
    sim_zarr = td.Simulation.from_zarr(zarr_path)

    assert sim_hdf5 == sim_zarr

    # test with simulation data
    sim_data = make_sim_data()
    hdf5_data_path = str(tmp_path / "sim_data.hdf5")
    zarr_data_path = str(tmp_path / "sim_data.zarr")

    sim_data.to_hdf5(hdf5_data_path)
    sim_data.to_zarr(zarr_data_path)

    sim_data_hdf5 = type(sim_data).from_hdf5(hdf5_data_path)
    sim_data_zarr = type(sim_data).from_zarr(zarr_data_path)

    assert sim_data_hdf5.simulation == sim_data_zarr.simulation

    # check monitor data
    for name in sim_data.monitor_data:
        assert name in sim_data_hdf5.monitor_data
        assert name in sim_data_zarr.monitor_data
        assert type(sim_data_hdf5.monitor_data[name]) is type(sim_data_zarr.monitor_data[name])


def test_data_array_string_coords_equivalence(tmp_path):
    """Test that HDF5 and Zarr handle string coordinates identically."""
    values = np.random.rand(3, 4, 5, 2)
    coords = {
        "x": ["short", "medium_length", "very_long_string_coordinate"],  # Various string lengths
        "y": [1.0, 2.0, 3.0, 4.0],
        "z": [0.1, 0.2, 0.3, 0.4, 0.5],
        "f": [1e14, 2e14],
    }

    data = td.ScalarFieldDataArray(values, coords=coords)

    hdf5_path = str(tmp_path / "string_data.hdf5")
    zarr_path = str(tmp_path / "string_data.zarr")

    data.to_hdf5(fname=hdf5_path, group_path="test")
    data.to_zarr(fname=zarr_path, group_path="test")

    data_hdf5 = td.ScalarFieldDataArray.from_hdf5(fname=hdf5_path, group_path="test")
    data_zarr = td.ScalarFieldDataArray.from_zarr(fname=zarr_path, group_path="test")

    assert np.allclose(data_hdf5.values, data_zarr.values)
    assert list(data_hdf5.coords["x"].values) == list(data_zarr.coords["x"].values)
    assert np.allclose(data_hdf5.coords["y"].values, data_zarr.coords["y"].values)


@zarr_requires_py311
def test_custom_encoders_decoders(tmp_path):
    """Test custom encoders and decoders work identically for HDF5 and Zarr."""

    encoder_calls = []
    decoder_calls = []

    def custom_encoder(fname, group_path, value):
        """Custom encoder that tracks calls."""
        encoder_calls.append((group_path, type(value).__name__))

    def custom_decoder(fname, group_path, model_dict, key, value):
        """Custom decoder that tracks calls and modifies dict."""
        decoder_calls.append((group_path, key))
        # example: add a custom attribute
        if key == "medium" and isinstance(value, dict):
            model_dict[key]["custom_attr"] = "decoded"

    encoder_calls.clear()
    decoder_calls.clear()

    hdf5_path = str(tmp_path / "custom.hdf5")
    td.Medium().to_hdf5(hdf5_path, custom_encoders=[custom_encoder])

    # Note: HDF5 doesn't actually support custom decoders in from_hdf5,
    # only in dict_from_hdf5
    hdf5_dict = td.Medium.dict_from_hdf5(hdf5_path, custom_decoders=[custom_decoder])
    hdf5_encoder_calls = encoder_calls.copy()
    hdf5_decoder_calls = decoder_calls.copy()

    encoder_calls.clear()
    decoder_calls.clear()

    zarr_path = str(tmp_path / "custom.zarr")
    td.Medium().to_zarr(zarr_path, custom_encoders=[custom_encoder])
    zarr_dict = td.Medium.dict_from_zarr(zarr_path, custom_decoders=[custom_decoder])

    assert len(hdf5_encoder_calls) == len(encoder_calls)
    assert len(hdf5_decoder_calls) == len(decoder_calls)
