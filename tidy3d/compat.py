"""Compatibility layer for handling differences between package versions."""

from __future__ import annotations

import functools
import importlib
from typing import Any

from packaging.version import parse as parse_version

try:
    from xarray.structure import alignment
except ImportError:
    from xarray.core import alignment


@functools.lru_cache(maxsize=8)
def _shapely_is_older_than(version: str) -> bool:
    return parse_version(importlib.metadata.version("shapely")) < parse_version(version)


def import_zarr() -> Any:
    """Import zarr with Python version check.

    Returns
    -------
    module
        The zarr module if available.

    Raises
    ------
    ImportError
        If zarr is not available (Python < 3.11).
    """
    try:
        import zarr

        return zarr
    except ImportError as e:
        raise ImportError(
            "Zarr support requires Python 3.11 or later. "
            "Please upgrade your Python version to use zarr functionality."
        ) from e


__all__ = ["alignment", "import_zarr"]
