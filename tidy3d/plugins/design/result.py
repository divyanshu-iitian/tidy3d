"""Defines parameter sweeping utilities for tidy3d."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas
import pydantic.v1 as pd

from tidy3d.components.base import Tidy3dBaseModel, cached_property


class Result(Tidy3dBaseModel):
    """Stores the result of a run over a ``DesignSpace``."""

    dims: tuple[str, ...] = pd.Field((), title="Dimensions")
    values: tuple[Any, ...] = pd.Field((), title="Values")
    coords: tuple[tuple[Any, ...], ...] = pd.Field((), title="Coordinates")
    output_names: Optional[tuple[str, ...]] = pd.Field(None, title="Output Names")
    fn_source: Optional[str] = pd.Field(None, title="Function Source Code")
    task_names: Optional[list] = pd.Field(None, title="Task Names")
    task_paths: Optional[list] = pd.Field(None, title="Task Paths")
    aux_values: Optional[tuple[Any, ...]] = pd.Field(None, title="Auxiliary values")
    optimizer: Any = pd.Field(None, title="Optimizer object")

    @pd.validator("coords", always=True)
    def _coords_and_dims_shape(cls, val, values):
        dims = values.get("dims")
        if val is None or dims is None:
            return val
        for i, _val in enumerate(val):
            if len(_val) != len(dims):
                raise ValueError(f"Coord at index {i} has len {len(_val)} != num dims {len(dims)}")
        return val

    @pd.validator("coords", always=True)
    def _coords_and_values_shape(cls, val, values):
        _values = values.get("values")
        if val is None or _values is None:
            return val
        if len(val) != len(_values):
            raise ValueError(f"Num coords {len(val)} != num values {len(_values)}")
        return val

    def value_as_dict(self, value) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        keys = self.default_value_keys(value)
        if len(keys) == 1:
            return {keys[0]: value}
        return dict(zip(keys, value))

    @staticmethod
    def default_value_keys(value) -> tuple[str, ...]:
        if isinstance(value, dict):
            return tuple(value.keys())
        if isinstance(value, (tuple, list, np.ndarray)):
            return tuple(f"output_{i}" for i in range(len(value)))
        return ("output",)

    def to_dataframe(self, include_aux: bool = False) -> pandas.DataFrame:
        data = []
        for coord_dict, val in self.items():
            data.append(list(coord_dict.values()) + list(self.value_as_dict(val).values()))

        val_keys = list(self.value_as_dict(self.values[0])) if self.values else [""]
        columns = list(self.dims) + val_keys

        if include_aux:
            if self.aux_values is None:
                raise ValueError("`aux_values` not found.")
            aux_keys, expanded_data = [], []
            if all(isinstance(a, dict) for a in self.aux_values if a is not None):
                first_dict = next(
                    (item for item in self.aux_values if isinstance(item, dict)), None
                )
                if first_dict:
                    aux_keys = list(first_dict.keys())
                    expanded_data = [
                        d + list(a.values() if a else [None] * len(aux_keys))
                        for d, a in zip(data, self.aux_values)
                    ]
            else:
                first_item = next((item for item in self.aux_values if item is not None), None)
                num_aux = len(first_item) if first_item is not None else 0
                aux_keys = [f"aux_key_{i}" for i in range(num_aux)]
                expanded_data = [
                    d + (list(a) if a is not None else [None] * num_aux)
                    for d, a in zip(data, self.aux_values)
                ]
            columns.extend(aux_keys)
            data = expanded_data

        df = pandas.DataFrame(data=data, columns=columns)
        df.attrs = {
            k: getattr(self, k)
            for k in ["task_names", "output_names", "fn_source", "dims"]
            if getattr(self, k) is not None
        }
        return df

    def items(self) -> tuple[dict, Any]:
        for coord_tuple, val in zip(self.coords, self.values):
            yield dict(zip(self.dims, coord_tuple)), val

    @cached_property
    def data(self) -> dict[tuple, Any]:
        return dict(zip(self.coords, self.values))

    def sel(self, **kwargs) -> Any:
        coords_tuple = tuple(kwargs[dim] for dim in self.dims)
        return self.data[coords_tuple]

    @classmethod
    def from_dataframe(cls, df: pandas.DataFrame, dims: Optional[list[str]] = None) -> Result:
        if dims is None:
            dims = df.attrs.get("dims")
            if dims is None:
                raise ValueError("'dims' not found in DataFrame attributes.")

        coords = df[dims].to_numpy().tolist()
        values_df = df.drop(columns=dims)
        values = values_df.to_numpy()
        if values_df.shape[1] == 1:
            values = values.flatten().tolist()
        else:
            values = values.tolist()

        return cls(
            dims=tuple(dims),
            coords=coords,
            values=values,
            **{k: v for k, v in df.attrs.items() if k != "dims"},
        )

    def combine(self, other: Result) -> Result:
        if self.fn_source != other.fn_source:
            raise ValueError("Function sources do not match.")
        if self.output_names != other.output_names:
            raise ValueError("Output names do not match.")
        if self.dims != other.dims:
            raise ValueError("Dims do not match.")

        def _combine(a, b):
            if a is None and b is None:
                return None
            if (a is None) != (b is None):
                raise ValueError("Cannot combine None with data.")
            return list(a) + list(b)

        return self.updated_copy(
            coords=_combine(self.coords, other.coords),
            values=_combine(self.values, other.values),
            task_names=_combine(self.task_names, other.task_names),
        )

    def add(self, fn_args: dict, value: Any) -> Result:
        new_coords = [*self.coords, tuple(fn_args[dim] for dim in self.dims)]
        new_values = [*self.values, value]
        if self.optimizer is not None:
            return Result(**{**self.dict(), "coords": new_coords, "values": new_values})
        return self.updated_copy(coords=new_coords, values=new_values)

    def delete(self, fn_args: dict) -> Result:
        try:
            index = list(self.coords).index(tuple(fn_args[dim] for dim in self.dims))
        except ValueError:
            return self
        new_coords = list(self.coords)
        new_coords.pop(index)
        new_values = list(self.values)
        new_values.pop(index)
        if self.optimizer is not None:
            return Result(**{**self.dict(), "coords": new_coords, "values": new_values})
        return self.updated_copy(coords=new_coords, values=new_values)

    def __add__(self, other):
        return self.combine(other)

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        return np.array(self.coords[i]), np.array(self.values[i])
