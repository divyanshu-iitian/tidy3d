"""
Analytical tests for source VJP computation.

Tests for ``td.CustomCurrentSource._compute_derivatives`` and
``td.CustomFieldSource._compute_derivatives`` using analytical solutions
for simple geometries and field distributions.

Test coverage:
 - Rectangular sources with uniform field distributions
 - Gaussian field distributions
 - Different source orientations and sizes
 - Edge cases with zero fields and boundary conditions
"""

from __future__ import annotations

import autograd as ag
import autograd.numpy as anp
import numpy as np
import numpy.testing as npt
import pytest

import tidy3d as td
from tidy3d.web import run

from .test_autograd import use_emulated_run  # noqa: F401


class DummySourceDI:
    """Stand-in for DerivativeInfo for source testing."""

    def __init__(
        self,
        *,
        paths,
        E_adj: dict,
        H_adj: dict | None = None,
        frequencies: np.ndarray,
        bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
        source_time_scaling: complex = 1.0,
        background_medium: td.Medium | None = None,
    ) -> None:
        self.paths = paths
        self.E_adj = E_adj
        self.H_adj = H_adj or {}
        self.frequencies = frequencies
        self.bounds = bounds
        self.E_fwd = {}  # Not used for sources
        self.D_adj = {}
        self.D_fwd = {}
        self.eps_data = None
        self.eps_in = None
        self.eps_out = None
        self.eps_background = None
        self.eps_no_structure = None
        self.eps_inf_structure = None
        self.bounds_intersect = bounds
        self.source_time_scaling = source_time_scaling
        self.background_medium = background_medium


def create_uniform_field_data(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    field_value: float = 1.0,
    num_points: int = 10,
) -> td.FieldDataset:
    """Create uniform field data for testing."""

    # Create grid coordinates
    x_min, x_max = center[0] - size[0] / 2, center[0] + size[0] / 2
    y_min, y_max = center[1] - size[1] / 2, center[1] + size[1] / 2
    z_min, z_max = center[2] - size[2] / 2, center[2] + size[2] / 2

    x = np.linspace(x_min, x_max, num_points)
    y = np.linspace(y_min, y_max, num_points)
    z = np.linspace(z_min, z_max, max(1, num_points // 10))  # Fewer z points for 2D sources
    f = [2e14]  # Single frequency

    coords = {"x": x, "y": y, "z": z, "f": f}

    # Create uniform field data
    data_shape = (len(x), len(y), len(z), len(f))
    field_data = field_value * np.ones(data_shape)

    scalar_field = td.ScalarFieldDataArray(field_data, coords=coords)
    return td.FieldDataset(Ex=scalar_field, Ey=scalar_field, Ez=scalar_field)


def create_adjoint_field_dataarray(
    field_value: float,
    shape: tuple[int, int, int, int] = (10, 10, 5, 1),
) -> td.ScalarFieldDataArray:
    """Create adjoint field DataArray for testing."""

    # Create grid coordinates
    x = np.linspace(-0.5, 0.5, shape[0])
    y = np.linspace(-0.5, 0.5, shape[1])
    z = np.linspace(-0.05, 0.05, shape[2])
    f = [2e14]

    coords = {"x": x, "y": y, "z": z, "f": f}

    # Create uniform field data
    field_data = field_value * np.ones(shape)

    return td.ScalarFieldDataArray(field_data, coords=coords)


def create_gaussian_field_data(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    amplitude: float = 1.0,
    sigma: float = 0.1,
    num_points: int = 20,
) -> td.FieldDataset:
    """Create Gaussian field data for testing."""

    # Create grid coordinates
    x_min, x_max = center[0] - size[0] / 2, center[0] + size[0] / 2
    y_min, y_max = center[1] - size[1] / 2, center[1] + size[1] / 2
    z_min, z_max = center[2] - size[2] / 2, center[2] + size[2] / 2

    x = np.linspace(x_min, x_max, num_points)
    y = np.linspace(y_min, y_max, num_points)
    z = np.linspace(z_min, z_max, max(1, num_points // 10))
    f = [2e14]

    # Create Gaussian field data
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    # Gaussian centered at source center
    r_sq = ((X - center[0]) ** 2 + (Y - center[1]) ** 2 + (Z - center[2]) ** 2) / (2 * sigma**2)
    field_data = amplitude * np.exp(-r_sq)

    # Add frequency dimension to match coordinates
    field_data = field_data[..., np.newaxis]

    coords = {"x": x, "y": y, "z": z, "f": f}
    scalar_field = td.ScalarFieldDataArray(field_data, coords=coords, dims=("x", "y", "z", "f"))
    return td.FieldDataset(Ex=scalar_field)


class TestSpatialWeights:
    """Unit tests for spatial weight helpers."""

    def test_compute_spatial_weights_cell_sizes(self):
        """Cell-size weights should match averaged coordinate spacing."""
        from tidy3d.components.autograd.derivative_utils import compute_spatial_weights

        coords = {"x": np.array([0.0, 1.0, 2.0]), "y": np.array([0.0, 2.0]), "z": np.array([0.0])}
        values = np.zeros((3, 2, 1))
        arr = td.ScalarFieldDataArray(values, coords=coords, dims=("x", "y", "z"))

        weights = compute_spatial_weights(arr, dims=("x", "y", "z"))

        expected = np.array([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]])
        npt.assert_allclose(weights.values, expected)

    def test_compute_source_weights_collapsed_axis(self):
        """Collapsed axis should use adjoint spacing when size is zero."""
        from tidy3d.components.autograd.derivative_utils import compute_source_weights

        coords = {"x": np.array([0.0, 1.0]), "y": np.array([0.0, 1.0]), "z": np.array([0.0])}
        field_data = td.ScalarFieldDataArray(
            np.ones((2, 2, 1)), coords=coords, dims=("x", "y", "z")
        )

        adjoint_coords = {
            "x": np.array([0.0, 1.0]),
            "y": np.array([0.0, 1.0]),
            "z": np.array([0.0, 0.1, 0.2]),
        }
        adjoint_field = td.ScalarFieldDataArray(
            np.ones((2, 2, 3)), coords=adjoint_coords, dims=("x", "y", "z")
        )

        weights = compute_source_weights(field_data, adjoint_field, source_size=(1.0, 1.0, 0.0))
        expected_sum = 2.0 * 2.0 * 0.1
        npt.assert_allclose(np.sum(weights.values), expected_sum)

    def test_transpose_interp_identity(self):
        """Adjoint interpolation should preserve weighted values on identical grids."""
        from tidy3d.components.autograd.derivative_utils import (
            compute_spatial_weights,
            transpose_interp_field_to_dataset,
        )

        coords = {
            "x": np.array([0.0, 1.0]),
            "y": np.array([0.0, 2.0]),
            "z": np.array([0.0]),
            "f": np.array([2e14]),
        }
        values = np.ones((2, 2, 1, 1), dtype=complex)
        adjoint_field = td.ScalarFieldDataArray(values, coords=coords, dims=("x", "y", "z", "f"))
        dataset_field = td.ScalarFieldDataArray(values, coords=coords, dims=("x", "y", "z", "f"))

        result = transpose_interp_field_to_dataset(
            adjoint_field, dataset_field, center=(0.0, 0.0, 0.0)
        )
        weights = compute_spatial_weights(adjoint_field, dims=("x", "y", "z"))
        expected = (adjoint_field * weights).transpose(*dataset_field.dims)

        npt.assert_allclose(result.values, expected.values)

    def test_transpose_interp_collapsed_axis(self):
        """Collapsed dataset axis should sum weighted adjoint samples."""
        from tidy3d.components.autograd.derivative_utils import transpose_interp_field_to_dataset

        adjoint_coords = {
            "x": np.array([0.0, 1.0]),
            "y": np.array([0.0]),
            "z": np.array([0.0]),
            "f": np.array([2e14]),
        }
        adjoint_values = np.ones((2, 1, 1, 1), dtype=complex)
        adjoint_field = td.ScalarFieldDataArray(
            adjoint_values, coords=adjoint_coords, dims=("x", "y", "z", "f")
        )

        dataset_coords = {
            "x": np.array([0.0]),
            "y": np.array([0.0]),
            "z": np.array([0.0]),
            "f": np.array([2e14]),
        }
        dataset_field = td.ScalarFieldDataArray(
            np.ones((1, 1, 1, 1)), coords=dataset_coords, dims=("x", "y", "z", "f")
        )

        result = transpose_interp_field_to_dataset(
            adjoint_field, dataset_field, center=(0.0, 0.0, 0.0)
        )
        npt.assert_allclose(result.values, 2.0)


def analytical_uniform_source_gradient(
    source_bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
    adjoint_field_value: complex,
    source_scale: complex,
    field_component: str = "Ex",
) -> float:
    """
    Analytical gradient for uniform source with uniform adjoint field.

    The gradient is the volume integral of the scaled adjoint field.
    """
    (x_min, y_min, z_min), (x_max, y_max, z_max) = source_bounds
    volume = (x_max - x_min) * (y_max - y_min) * (z_max - z_min)
    return np.real(1j * source_scale * adjoint_field_value) * volume


def analytical_gaussian_source_gradient(
    source_bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
    adjoint_amplitude: complex,
    source_scale: complex,
    sigma: float = 0.1,
    field_component: str = "Ex",
) -> float:
    """
    Analytical gradient for uniform source with Gaussian adjoint field.

    The gradient is the volume integral of the Gaussian adjoint field.
    For a Gaussian centered at the source center, we compute the actual
    integral over the source bounds.
    """
    (x_min, y_min, z_min), (x_max, y_max, z_max) = source_bounds

    # For a Gaussian field exp(-(x^2 + y^2 + z^2)/(2*sigma^2)), the integral
    # over a rectangular domain can be approximated by the sum of field values
    # times the volume element, which is what the numerical integration does.

    # Since the test uses a 10x10x1 grid over the bounds, we can compute
    # the expected value by sampling the Gaussian at those points
    x = np.linspace(x_min, x_max, 10)
    y = np.linspace(y_min, y_max, 10)
    z = np.array([0.0])  # Single z point as in the test

    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    r_sq = (X**2 + Y**2 + Z**2) / (2 * sigma**2)
    field_data = adjoint_amplitude * np.exp(-r_sq)

    # Compute the volume element
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    # The integral is the sum of field values times the area element (2D integral)
    # since z has only one point, integrate_within_bounds only integrates over x and y
    integral = np.sum(np.real(1j * source_scale * field_data)) * dx * dy

    return integral


class TestCustomCurrentSourceUniform:
    """Test CustomCurrentSource with uniform field distributions."""

    @pytest.fixture
    def source(self):
        """Create a CustomCurrentSource with uniform field data."""
        center = (0.0, 0.0, 0.0)
        size = (1.0, 1.0, 0.1)  # 2D source
        field_dataset = create_uniform_field_data(center, size, field_value=1.0)

        return td.CustomCurrentSource(
            center=center,
            size=size,
            source_time=td.GaussianPulse(freq0=2e14, fwidth=1e13),
            current_dataset=field_dataset,
        )

    @pytest.fixture
    def source_bounds(self, source):
        """Get the source bounds."""
        return source.geometry.bounds

    def test_uniform_adjoint_field(self, source, source_bounds):
        """Test with uniform adjoint field."""
        # Create uniform adjoint field
        adjoint_field_value = -1j * 2.0
        E_adj = {"Ex": create_adjoint_field_dataarray(adjoint_field_value)}
        source_scale = 2.0

        di = DummySourceDI(
            paths=[("current_dataset", "Ex")],
            E_adj=E_adj,
            frequencies=np.array([2e14]),
            bounds=source_bounds,
            source_time_scaling=source_scale,
        )

        results = source._compute_derivatives(di)

        field_data = source.current_dataset.Ex
        from tidy3d.components.autograd.derivative_utils import transpose_interp_field_to_dataset

        adjoint_on_dataset = transpose_interp_field_to_dataset(
            E_adj["Ex"], field_data, center=source.center
        )
        expected_gradient = 0.5 * np.sum(np.real(source_scale * adjoint_on_dataset).values)

        grad = results[("current_dataset", "Ex")]
        assert grad.shape == source.current_dataset.Ex.shape
        npt.assert_allclose(np.sum(grad), expected_gradient, rtol=1e-2)

    def test_zero_adjoint_field(self, source, source_bounds):
        """Test with zero adjoint field."""
        E_adj = {"Ex": create_adjoint_field_dataarray(0.0)}

        di = DummySourceDI(
            paths=[("current_dataset", "Ex")],
            E_adj=E_adj,
            frequencies=np.array([2e14]),
            bounds=source_bounds,
        )

        results = source._compute_derivatives(di)

        # Should be zero
        npt.assert_allclose(results[("current_dataset", "Ex")], 0.0, rtol=1e-10)

    def test_multiple_field_components(self, source, source_bounds):
        """Test with multiple field components."""
        adjoint_field_value = -1j * 1.5
        E_adj = {
            "Ex": create_adjoint_field_dataarray(adjoint_field_value),
            "Ey": create_adjoint_field_dataarray(0.5 * adjoint_field_value),
            "Ez": create_adjoint_field_dataarray(0.0),
        }
        source_scale = 1.0

        di = DummySourceDI(
            paths=[("current_dataset", "Ex"), ("current_dataset", "Ey"), ("current_dataset", "Ez")],
            E_adj=E_adj,
            frequencies=np.array([2e14]),
            bounds=source_bounds,
            source_time_scaling=source_scale,
        )

        results = source._compute_derivatives(di)

        # Check each component
        field_data = source.current_dataset.Ex
        from tidy3d.components.autograd.derivative_utils import transpose_interp_field_to_dataset

        adjoint_on_dataset_ex = transpose_interp_field_to_dataset(
            E_adj["Ex"], field_data, center=source.center
        )
        adjoint_on_dataset_ey = transpose_interp_field_to_dataset(
            E_adj["Ey"], field_data, center=source.center
        )

        expected_ex = 0.5 * np.sum(np.real(source_scale * adjoint_on_dataset_ex).values)
        expected_ey = 0.5 * np.sum(np.real(source_scale * adjoint_on_dataset_ey).values)
        expected_ez = 0.0

        npt.assert_allclose(np.sum(results[("current_dataset", "Ex")]), expected_ex, rtol=1e-2)
        npt.assert_allclose(np.sum(results[("current_dataset", "Ey")]), expected_ey, rtol=1e-2)
        npt.assert_allclose(np.sum(results[("current_dataset", "Ez")]), expected_ez, rtol=1e-10)


class TestCustomFieldSourceUniform:
    """Test CustomFieldSource with uniform field distributions."""

    @pytest.fixture
    def source(self):
        """Create a CustomFieldSource with uniform field data."""
        center = (0.0, 0.0, 0.0)
        size = (1.0, 1.0, 0.0)  # Planar source (z=0)
        field_dataset = create_uniform_field_data(center, size, field_value=1.0)

        return td.CustomFieldSource(
            center=center,
            size=size,
            source_time=td.GaussianPulse(freq0=2e14, fwidth=1e13),
            field_dataset=field_dataset,
        )

    @pytest.fixture
    def source_bounds(self, source):
        """Get the source bounds."""
        return source.geometry.bounds

    def test_uniform_adjoint_field(self, source, source_bounds):
        """Test with uniform adjoint field."""
        # Create uniform adjoint field
        adjoint_field_value = 1j * 2.0
        E_adj = {}
        H_adj = {"Hy": create_adjoint_field_dataarray(adjoint_field_value)}

        di = DummySourceDI(
            paths=[("field_dataset", "Ex")],
            E_adj=E_adj,
            H_adj=H_adj,
            frequencies=np.array([2e14]),
            bounds=source_bounds,
        )

        results = source._compute_derivatives(di)

        # Analytical solution
        from tidy3d.components.autograd.derivative_utils import (
            compute_spatial_weights,
            transpose_interp_field_to_dataset,
        )
        from tidy3d.constants import EPSILON_0

        omega = 2 * np.pi * 2e14
        field_data = source.field_dataset.Ex
        adjoint_on_dataset = transpose_interp_field_to_dataset(
            H_adj["Hy"], field_data, center=source.center
        )
        size_element = compute_spatial_weights(field_data, dims=("x", "y", "z"))
        current_scale = omega * EPSILON_0 / size_element
        tangential_spacings = []
        for dim in ("x", "y"):
            coords = field_data.coords.get(dim)
            if coords is None:
                continue
            vals = np.asarray(coords.data)
            if vals.size > 1:
                diffs = np.diff(vals)
                diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
                if diffs.size:
                    tangential_spacings.append(float(np.min(diffs)))
        normal_scale = 1.0
        if tangential_spacings:
            normal_scale = 0.5 / float(np.min(tangential_spacings))

        expected_gradient = normal_scale * np.sum(
            np.real(current_scale * adjoint_on_dataset).values
        )

        npt.assert_allclose(np.sum(results[("field_dataset", "Ex")]), expected_gradient, rtol=1e-2)


class TestCustomCurrentSourceGaussian:
    """Test CustomCurrentSource with Gaussian field distributions."""

    @pytest.fixture
    def source(self):
        """Create a CustomCurrentSource with Gaussian field data."""
        center = (0.0, 0.0, 0.0)
        size = (0.5, 0.5, 0.1)  # Smaller source for Gaussian test
        field_dataset = create_gaussian_field_data(center, size, amplitude=1.0, sigma=0.1)

        return td.CustomCurrentSource(
            center=center,
            size=size,
            source_time=td.GaussianPulse(freq0=2e14, fwidth=1e13),
            current_dataset=field_dataset,
        )

    @pytest.fixture
    def source_bounds(self, source):
        """Get the source bounds."""
        return source.geometry.bounds

    def test_gaussian_adjoint_field(self, source, source_bounds):
        """Test with Gaussian adjoint field."""
        # Create Gaussian adjoint field
        adjoint_amplitude = -1j * 1.0
        sigma = 0.1
        x = np.linspace(-0.25, 0.25, 10)
        y = np.linspace(-0.25, 0.25, 10)
        z = np.array([0.0])
        f = [2e14]

        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        r_sq = (X**2 + Y**2 + Z**2) / (2 * sigma**2)
        adjoint_field_data = adjoint_amplitude * np.exp(-r_sq)

        # Add frequency dimension to match coordinates
        adjoint_field_data = adjoint_field_data[..., np.newaxis]
        coords = {"x": x, "y": y, "z": z, "f": f}
        adjoint_field = td.ScalarFieldDataArray(
            adjoint_field_data, coords=coords, dims=("x", "y", "z", "f")
        )

        E_adj = {"Ex": adjoint_field}
        source_scale = 1.0

        di = DummySourceDI(
            paths=[("current_dataset", "Ex")],
            E_adj=E_adj,
            frequencies=np.array([2e14]),
            bounds=source_bounds,
            source_time_scaling=source_scale,
        )

        results = source._compute_derivatives(di)

        from tidy3d.components.autograd.derivative_utils import transpose_interp_field_to_dataset

        adjoint_on_dataset = transpose_interp_field_to_dataset(
            adjoint_field,
            source.current_dataset.Ex,
            center=source.center,
        )
        expected_gradient = 0.5 * np.sum(np.real(source_scale * adjoint_on_dataset).values)

        npt.assert_allclose(
            np.sum(results[("current_dataset", "Ex")]), expected_gradient, rtol=5e-1
        )


def test_source_autograd(use_emulated_run):  # noqa: F811
    """Test autograd differentiation with respect to CustomCurrentSource parameters."""

    def make_sim_with_traced_source(val):
        """Create a simulation with a traced CustomCurrentSource."""

        # Create a simple simulation
        sim = td.Simulation(
            size=(2.0, 2.0, 2.0),
            run_time=1e-12,
            grid_spec=td.GridSpec.uniform(dl=0.1),
            sources=[],
            monitors=[
                td.FieldMonitor(
                    size=(1.0, 1.0, 0.0), center=(0, 0, 0), freqs=[2e14], name="field_monitor"
                )
            ],
        )

        data_shape = (10, 10, 1, 1)

        # Create a traced CustomCurrentSource
        x = np.linspace(-0.5, 0.5, data_shape[0])
        y = np.linspace(-0.5, 0.5, data_shape[1])
        z = np.array([0])
        f = [2e14]
        coords = {"x": x, "y": y, "z": z, "f": f}

        # Create traced field data
        field_data = val * np.ones(data_shape)
        scalar_field = td.ScalarFieldDataArray(field_data, coords=coords)

        # Create field dataset with traced data
        field_dataset = td.FieldDataset(Ex=scalar_field)

        # Create CustomCurrentSource with traced dataset
        custom_source = td.CustomCurrentSource(
            center=(0, 0, 0),
            size=(1.0, 1.0, 0.0),
            source_time=td.GaussianPulse(freq0=2e14, fwidth=1e13),
            current_dataset=field_dataset,
        )

        # Add source to simulation
        sim = sim.updated_copy(sources=[custom_source])

        return sim

    def objective(val):
        """Objective function that depends on source parameters."""

        sim = make_sim_with_traced_source(val)

        # Run simulation
        sim_data = run(sim, task_name="test_source_autograd")

        # Extract field data from monitor
        field_data = sim_data.load_field_monitor("field_monitor")
        Ex_field = field_data.Ex

        # Compute objective (e.g., field intensity at a point)
        objective_value = anp.abs(Ex_field.isel(x=5, y=5, z=0, f=0).values) ** 2

        return objective_value

    # Compute gradient
    grad = ag.grad(objective)(1.0)

    assert anp.all(grad != 0.0), "some gradients are 0"


def test_field_source_autograd(use_emulated_run):  # noqa: F811
    """Test autograd differentiation with respect to CustomFieldSource parameters."""

    def make_sim_with_traced_field_source(val):
        """Create a simulation with a traced CustomFieldSource."""

        # Create a simple simulation
        sim = td.Simulation(
            size=(2.0, 2.0, 2.0),
            run_time=1e-12,
            grid_spec=td.GridSpec.uniform(dl=0.1),
            sources=[],
            monitors=[
                td.FieldMonitor(
                    size=(1.0, 1.0, 0.0), center=(0, 0, 0), freqs=[2e14], name="field_monitor"
                )
            ],
        )

        data_shape = (10, 10, 1, 1)

        # Create a traced CustomFieldSource
        x = np.linspace(-0.5, 0.5, data_shape[0])
        y = np.linspace(-0.5, 0.5, data_shape[1])
        z = np.array([0])
        f = [2e14]
        coords = {"x": x, "y": y, "z": z, "f": f}

        # Create traced field data
        field_data = val * np.ones(data_shape)
        scalar_field = td.ScalarFieldDataArray(field_data, coords=coords)

        # Create field dataset with traced data
        field_dataset = td.FieldDataset(Ex=scalar_field)

        # Create CustomFieldSource with traced dataset
        custom_source = td.CustomFieldSource(
            center=(0, 0, 0),
            size=(1.0, 1.0, 0.0),
            source_time=td.GaussianPulse(freq0=2e14, fwidth=1e13),
            field_dataset=field_dataset,
        )

        # Add source to simulation
        sim = sim.updated_copy(sources=[custom_source])

        return sim

    def objective(val):
        """Objective function that depends on source parameters."""

        sim = make_sim_with_traced_field_source(val)

        # Run simulation
        sim_data = run(sim, task_name="test_field_source_autograd")

        # Extract field data from monitor
        field_data = sim_data.load_field_monitor("field_monitor")
        Ex_field = field_data.Ex

        # Compute objective (e.g., field intensity at a point)
        objective_value = anp.abs(Ex_field.isel(x=5, y=5, z=0, f=0).values) ** 2

        return objective_value

    # Compute gradient
    grad = ag.grad(objective)(1.0)

    assert anp.all(grad != 0.0), "some gradients are 0"


def test_source_adjoint_monitors():
    """Test that adjoint monitors are properly created for sources."""

    # Create a simulation with a traced source
    sim = td.Simulation(
        size=(2.0, 2.0, 2.0),
        run_time=1e-12,
        grid_spec=td.GridSpec.uniform(dl=0.1),
        sources=[],
        monitors=[
            td.FieldMonitor(
                size=(1.0, 1.0, 0.0), center=(0, 0, 0), freqs=[2e14], name="field_monitor"
            )
        ],
    )

    # Create traced field data
    data_shape = (10, 10, 1, 1)
    x = np.linspace(-0.5, 0.5, data_shape[0])
    y = np.linspace(-0.5, 0.5, data_shape[1])
    z = np.array([0])
    f = [2e14]
    coords = {"x": x, "y": y, "z": z, "f": f}

    field_data = 1.0 * np.ones(data_shape)
    scalar_field = td.ScalarFieldDataArray(field_data, coords=coords)
    field_dataset = td.FieldDataset(Ex=scalar_field)

    # Create CustomCurrentSource with traced dataset
    custom_source = td.CustomCurrentSource(
        center=(0, 0, 0),
        size=(1.0, 1.0, 0.0),
        source_time=td.GaussianPulse(freq0=2e14, fwidth=1e13),
        current_dataset=field_dataset,
    )

    # Add source to simulation
    sim = sim.updated_copy(sources=[custom_source])

    # Create sim_fields_keys for source
    sim_fields_keys = [("sources", 0, "current_dataset", "Ex")]

    # Test that adjoint monitors are created
    adjoint_monitors_fld, adjoint_monitors_eps = sim._make_adjoint_monitors(sim_fields_keys)

    # Check that field monitors were created for sources, but no for eps
    assert len(adjoint_monitors_fld) == 1
    assert len(adjoint_monitors_eps) == 0

    # Check that the field monitor covers the source region
    field_monitor = adjoint_monitors_fld[0]
    assert isinstance(field_monitor, td.FieldMonitor)
    assert field_monitor.center == custom_source.center
    assert field_monitor.size == custom_source.size
    # Check that frequencies are not empty (they should come from _freqs_adjoint)
    assert len(field_monitor.freqs) > 0
    # Just check that they have the same length and are not empty
    assert len(field_monitor.freqs) == len(sim._freqs_adjoint)
    assert len(field_monitor.freqs) > 0


def test_source_field_adjoint_monitors():
    """Test that adjoint monitors are properly created for CustomFieldSource."""

    # Create a simulation with a traced field source
    sim = td.Simulation(
        size=(2.0, 2.0, 2.0),
        run_time=1e-12,
        grid_spec=td.GridSpec.uniform(dl=0.1),
        sources=[],
        monitors=[
            td.FieldMonitor(
                size=(1.0, 1.0, 0.0), center=(0, 0, 0), freqs=[2e14], name="field_monitor"
            )
        ],
    )

    # Create traced field data
    data_shape = (10, 10, 1, 1)
    x = np.linspace(-0.5, 0.5, data_shape[0])
    y = np.linspace(-0.5, 0.5, data_shape[1])
    z = np.array([0])
    f = [2e14]
    coords = {"x": x, "y": y, "z": z, "f": f}

    field_data = 1.0 * np.ones(data_shape)
    scalar_field = td.ScalarFieldDataArray(field_data, coords=coords)
    field_dataset = td.FieldDataset(Ex=scalar_field)

    # Create CustomFieldSource with traced dataset
    custom_field_source = td.CustomFieldSource(
        center=(0, 0, 0),
        size=(1.0, 1.0, 0.0),
        source_time=td.GaussianPulse(freq0=2e14, fwidth=1e13),
        field_dataset=field_dataset,
    )

    # Add source to simulation
    sim = sim.updated_copy(sources=[custom_field_source])

    # Create sim_fields_keys for source
    sim_fields_keys = [("sources", 0, "field_dataset", "Ex")]

    # Test that adjoint monitors are created
    adjoint_monitors_fld, adjoint_monitors_eps = sim._make_adjoint_monitors(sim_fields_keys)

    # Check that field monitors were created for sources, but no for eps
    assert len(adjoint_monitors_fld) == 1
    assert len(adjoint_monitors_eps) == 0

    # Check that the field monitor covers the source region
    field_monitor = adjoint_monitors_fld[0]
    assert isinstance(field_monitor, td.FieldMonitor)
    assert field_monitor.center == custom_field_source.center
    assert field_monitor.size == custom_field_source.size
    # Check that frequencies are not empty (they should come from _freqs_adjoint)
    assert len(field_monitor.freqs) > 0
    # Just check that they have the same length and are not empty
    assert len(field_monitor.freqs) == len(sim._freqs_adjoint)
    assert len(field_monitor.freqs) > 0


def test_mixed_structure_source_adjoint_monitors():
    """Test that adjoint monitors work correctly when both structures and sources are traced."""

    # Create a simulation with both structures and sources
    sim = td.Simulation(
        size=(2.0, 2.0, 2.0),
        run_time=1e-12,
        grid_spec=td.GridSpec.uniform(dl=0.1),
        sources=[],
        structures=[
            td.Structure(
                geometry=td.Box(center=(0.5, 0, 0), size=(0.5, 0.5, 0.5)),
                medium=td.Medium(permittivity=2.0),
            )
        ],
        monitors=[
            td.FieldMonitor(
                size=(1.0, 1.0, 0.0), center=(0, 0, 0), freqs=[2e14], name="field_monitor"
            )
        ],
    )

    # Create traced field data for source
    data_shape = (10, 10, 1, 1)
    x = np.linspace(-0.5, 0.5, data_shape[0])
    y = np.linspace(-0.5, 0.5, data_shape[1])
    z = np.array([0])
    f = [2e14]
    coords = {"x": x, "y": y, "z": z, "f": f}

    field_data = 1.0 * np.ones(data_shape)
    scalar_field = td.ScalarFieldDataArray(field_data, coords=coords)
    field_dataset = td.FieldDataset(Ex=scalar_field)

    # Create CustomCurrentSource with traced dataset
    custom_source = td.CustomCurrentSource(
        center=(-0.5, 0, 0),
        size=(0.5, 0.5, 0.0),
        source_time=td.GaussianPulse(freq0=2e14, fwidth=1e13),
        current_dataset=field_dataset,
    )

    # Add source to simulation
    sim = sim.updated_copy(sources=[custom_source])

    # Create sim_fields_keys for both structure and source
    sim_fields_keys = [
        ("structures", 0, "medium", "permittivity"),
        ("sources", 0, "current_dataset", "Ex"),
    ]

    # Test that adjoint monitors are created for both
    adjoint_monitors_fld, adjoint_monitors_eps = sim._make_adjoint_monitors(sim_fields_keys)

    # Should have monitors for both structure and source
    # Note: The structure might not create monitors if it doesn't have the right field keys
    # Let's be more flexible about the expected number
    assert len(adjoint_monitors_fld) == 2  # two field monitors (one for structure, one for source)
    assert len(adjoint_monitors_eps) == 1  # only one eps monitor for structure

    # Check that we have at least one source monitor
    source_monitor_found = False
    for _i, field_monitor_item in enumerate(adjoint_monitors_fld):
        # Handle both direct FieldMonitor and list of FieldMonitor
        if isinstance(field_monitor_item, td.FieldMonitor):
            # Direct FieldMonitor (could be structure or source)
            field_monitor = field_monitor_item
            # Check if this is our source monitor
            if (
                field_monitor.center == custom_source.center
                and field_monitor.size == custom_source.size
            ):
                assert len(field_monitor.freqs) > 0
                source_monitor_found = True
                break
        elif isinstance(field_monitor_item, list):
            # List of FieldMonitor (source monitors are wrapped in lists)
            for field_monitor in field_monitor_item:
                if isinstance(field_monitor, td.FieldMonitor):
                    # Check if this is our source monitor
                    if (
                        field_monitor.center == custom_source.center
                        and field_monitor.size == custom_source.size
                    ):
                        assert len(field_monitor.freqs) > 0
                        source_monitor_found = True
                        break
            if source_monitor_found:
                break

    assert source_monitor_found, "No source monitor found in adjoint monitors"


def _make_uniform_field_dataset(val, data_shape=(10, 10, 1, 1), freq=2e14):
    x = np.linspace(-0.5, 0.5, data_shape[0])
    y = np.linspace(-0.5, 0.5, data_shape[1])
    z = np.array([0])
    f = [freq]
    coords = {"x": x, "y": y, "z": z, "f": f}

    field_data = val * np.ones(data_shape)
    scalar_field = td.ScalarFieldDataArray(field_data, coords=coords)
    return td.FieldDataset(Ex=scalar_field)


SOURCE_CASES = [
    pytest.param(
        "custom_current_source",
        lambda val, freq: td.CustomCurrentSource(
            center=(0, 0, 0),
            size=(1.0, 1.0, 0.0),
            source_time=td.GaussianPulse(freq0=freq, fwidth=1e13),
            current_dataset=_make_uniform_field_dataset(val, freq=freq),
        ),
        id="CustomCurrentSource",
    ),
    pytest.param(
        "custom_field_source",
        lambda val, freq: td.CustomFieldSource(
            center=(0, 0, 0),
            size=(1.0, 1.0, 0.0),
            source_time=td.GaussianPulse(freq0=freq, fwidth=1e13),
            field_dataset=_make_uniform_field_dataset(val, freq=freq),
        ),
        id="CustomFieldSource",
    ),
]


@pytest.mark.parametrize("kind, make_source", SOURCE_CASES)
def test_traced_source_derivative_computation(use_emulated_run, kind, make_source):  # noqa: F811
    """Test that traced source derivative computation works for different source types."""
    freq = 2e14

    def make_sim(val):
        sim = td.Simulation(
            size=(2.0, 2.0, 2.0),
            run_time=1e-12,
            grid_spec=td.GridSpec.uniform(dl=0.1),
            sources=[],
            monitors=[
                td.FieldMonitor(
                    size=(1.0, 1.0, 0.0),
                    center=(0, 0, 0),
                    freqs=[freq],
                    name="field_monitor",
                )
            ],
        )
        src = make_source(val, freq)
        return sim.updated_copy(sources=[src])

    def objective(val):
        sim = make_sim(val)
        sim_data = run(sim, task_name=f"test_derivative_{kind}")
        field_data = sim_data.load_field_monitor("field_monitor")
        Ex_field = field_data.Ex
        return anp.abs(Ex_field.isel(x=5, y=5, z=0, f=0).values) ** 2

    grad = ag.grad(objective)(1.0)

    assert grad is not None
    assert isinstance(grad, (float, np.ndarray))
