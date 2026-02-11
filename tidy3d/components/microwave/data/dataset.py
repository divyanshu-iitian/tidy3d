"""Dataset for microwave and RF transmission line mode data, including impedance, voltage, and current coefficients."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr
from pydantic import Field

from tidy3d.components.base import cached_property
from tidy3d.components.data.data_array import (
    CurrentFreqModeDataArray,
    CurrentFreqTerminalModeDataArray,
    ImpedanceFreqModeDataArray,
    ImpedanceFreqModeModeDataArray,
    ImpedanceFreqTerminalTerminalDataArray,
    VoltageFreqModeDataArray,
    VoltageFreqTerminalModeDataArray,
)
from tidy3d.components.data.dataset import ModeFreqDataset

if TYPE_CHECKING:
    from typing import Union


class AbstractTransmissionLineDataset(ModeFreqDataset):
    """Base class for transmission line datasets."""

    @property
    @abstractmethod
    def Z0_matrix(
        self,
    ) -> Union[ImpedanceFreqModeModeDataArray, ImpedanceFreqTerminalTerminalDataArray]:
        """The characteristic impedance matrix."""


class TransmissionLineDataset(AbstractTransmissionLineDataset):
    """Holds mode data that is specific to transmission lines in microwave and RF applications,
    like characteristic impedance.

    Notes
    -----
        The data in this class is only calculated when a :class:`~tidy3d.rf.MicrowaveModeSpec`
        is provided to the :class:`ModeMonitor`, :class:`ModeSolverMonitor`, :class:`ModeSolver`,
        or :class:`ModeSimulation`.
    """

    Z0: ImpedanceFreqModeDataArray = Field(
        title="Characteristic Impedance",
        description="The characteristic impedance of the transmission line.",
    )

    voltage_coeffs: VoltageFreqModeDataArray = Field(
        title="Mode Voltage Coefficients",
        description="Quantity calculated for transmission lines, which associates "
        "a voltage-like quantity with each mode profile that scales linearly with the "
        "complex-valued mode amplitude.",
    )

    current_coeffs: CurrentFreqModeDataArray = Field(
        title="Mode Current Coefficients",
        description="Quantity calculated for transmission lines, which associates "
        "a current-like quantity with each mode profile that scales linearly with the "
        "complex-valued mode amplitude.",
    )

    @cached_property
    def Z0_matrix(self) -> ImpedanceFreqModeModeDataArray:
        """The characteristic impedance matrix (diagonal matrix here)."""
        # Convert to full matrix with dimensions (f, mode_index_out, mode_index_in)
        mode_indices = self.Z0.coords["mode_index"].values
        num_modes = len(mode_indices)

        # Create identity matrix as xarray DataArray
        eye = xr.DataArray(
            np.eye(num_modes),
            coords={"mode_index_out": mode_indices, "mode_index_in": mode_indices},
        )

        # Rename dimension and multiply - xarray broadcasts correctly
        # Z0[f, mode_index_out] * eye[mode_index_out, mode_index_in] -> Z0_diag[f, mode_index_out, mode_index_in]
        Z0_diag = self.Z0.rename({"mode_index": "mode_index_out"}) * eye

        return ImpedanceFreqModeModeDataArray(Z0_diag)


class TransmissionLineTerminalDataset(AbstractTransmissionLineDataset):
    """Holds terminal data that is specific to transmission lines in microwave and RF applications,
    like characteristic impedance, and voltage and current mode to terminal transformation matrices.

    Notes
    -----
        The data in this class is only calculated when a :class:`MicrowaveTerminalModeSpec`
        is provided to the :class:`ModeMonitor`, :class:`ModeSolverMonitor`, :class:`ModeSolver`,
        or :class:`ModeSimulation`.
    """

    Z0: ImpedanceFreqTerminalTerminalDataArray = Field(
        ...,
        title="Terminal Characteristic Impedance Matrix",
        description="The terminal characteristic impedance matrix of the transmission line.",
    )

    voltage_transform: VoltageFreqTerminalModeDataArray = Field(
        ...,
        title="Voltage Transformation Matrix",
        description="The voltage transformation matrix from modes to terminals.",
    )

    current_transform: CurrentFreqTerminalModeDataArray = Field(
        ...,
        title="Current Transformation Matrix",
        description="The current transformation matrix from modes to terminals.",
    )

    @cached_property
    def Z0_matrix(self) -> ImpedanceFreqTerminalTerminalDataArray:
        """The characteristic impedance matrix (diagonal matrix here)."""
        return self.Z0

    @cached_property
    def voltage_transform_inv(self) -> VoltageFreqTerminalModeDataArray:
        """Inverse of the voltage transformation matrix.

        Returns
        -------
        VoltageFreqTerminalModeDataArray
            Inverse of the voltage transform matrix that maps modes to terminals.
        """
        return xr.apply_ufunc(
            np.linalg.inv,
            self.voltage_transform,
            input_core_dims=[["terminal_index", "mode_index"]],
            output_core_dims=[["terminal_index", "mode_index"]],
            vectorize=True,
        )
