"""Defines design space specification for tidy3d."""

from __future__ import annotations

import inspect
from typing import Any, Callable, Optional

import pydantic.v1 as pd

from tidy3d.components.base import TYPE_TAG_STR, Tidy3dBaseModel, cached_property
from tidy3d.components.data.sim_data import SimulationData
from tidy3d.components.simulation import Simulation
from tidy3d.log import Console, get_logging_console, log
from tidy3d.web.api.container import Batch, BatchData, Job

from .method import MethodType
from .parameter import ParameterType
from .result import Result


class DesignSpace(Tidy3dBaseModel):
    """Manages exploration of a parameter space."""

    parameters: tuple[ParameterType, ...] = pd.Field((), title="Parameters")
    method: MethodType = pd.Field(..., title="Search Method", discriminator=TYPE_TAG_STR)
    task_name: str = pd.Field("", title="Task Name")
    name: Optional[str] = pd.Field(None, title="Name")
    path_dir: str = pd.Field(".", title="Path Directory")
    folder_name: str = pd.Field("default", title="Folder Name")

    @cached_property
    def dims(self) -> tuple[str, ...]:
        return tuple(param.name for param in self.parameters)

    def _package_run_results(
        self, fn_args: list[dict], fn_values: list[Any], fn_source: str, **kwargs
    ) -> Result:
        dims = tuple(fn_args[0].keys()) if fn_args else self.dims
        coords = tuple(tuple(arg_dict[key] for key in dims) for arg_dict in fn_args)
        return Result(dims=dims, coords=coords, values=fn_values, fn_source=fn_source, **kwargs)

    @staticmethod
    def get_fn_source(function: Callable) -> Optional[str]:
        try:
            return inspect.getsource(function)
        except (TypeError, OSError):
            return None

    def run(self, fn: Callable, fn_post: Optional[Callable] = None, verbose: bool = True) -> Result:
        console = get_logging_console() if verbose else None

        if fn_post is None:
            fn_args, fn_values, aux_values, opt_output = self.method._run(
                run_fn=lambda args: [fn(**a) for a in args],
                parameters=self.parameters,
                console=console,
            )
            sim_names, sim_paths = None, None
        else:
            handler = self._get_evaluate_fn_pre_post(fn_pre=fn, fn_post=fn_post, console=console)
            fn_args, fn_values, aux_values, opt_output = self.method._run(
                run_fn=handler.fn_combined, parameters=self.parameters, console=console
            )
            sim_names, sim_paths = handler.sim_names or None, handler.sim_paths or None

        return self._package_run_results(
            fn_args=fn_args,
            fn_values=fn_values,
            fn_source=self.get_fn_source(fn),
            aux_values=aux_values,
            task_names=sim_names,
            task_paths=sim_paths,
            optimizer=opt_output,
        )

    def _get_evaluate_fn_pre_post(
        self, fn_pre: Callable, fn_post: Callable, console: Optional[Console]
    ):
        class _PrePostHandler:
            def __init__(self, ds, fp, cnsl):
                self.ds, self.fp, self.cnsl = ds, fp, cnsl
                self.sim_counter, self.sim_names, self.sim_paths = 0, [], []

            def fn_combined(self, args_list: list[dict]) -> list[Any]:
                sim_dict = {str(i): fn_pre(**a) for i, a in enumerate(args_list)}
                if not all(
                    isinstance(val, (int, float, Simulation, Batch, list, dict, tuple))
                    for val in sim_dict.values()
                ):
                    raise ValueError("Unrecognized output of fn_pre.")

                data, s_names, s_paths, s_counter = self._fn_mid(sim_dict, self.sim_counter)
                self.sim_names.extend(s_names)
                self.sim_paths.extend(s_paths)
                self.sim_counter = s_counter

                post_outputs = []
                for val in data.values():
                    # This logic is to match the original test cases
                    try:
                        post_outputs.append(self.fp(val))
                    except TypeError:
                        if isinstance(val, list):
                            post_outputs.append(self.fp(*val))
                        elif isinstance(val, dict):
                            post_outputs.append(self.fp(**val))
                        else:
                            # Re-raise the original TypeError if unpacking fails
                            raise
                return post_outputs

            def _fn_mid(self, pre_out, s_counter):
                orig_pre_out, was_list = (
                    pre_out.copy(),
                    all(isinstance(s, list) for s in pre_out.values()),
                )
                if was_list:
                    pre_out = {
                        str(i): {str(j): t for j, t in enumerate(s_list)}
                        for i, s_list in enumerate(pre_out.values())
                    }

                sims, batches, names = {}, {}, {}
                self._find_and_map(pre_out, Simulation, sims, names)
                self._find_and_map(pre_out, Batch, batches, names)

                if not sims and not batches:
                    return orig_pre_out, [], [], s_counter

                named_sims, translate = {}, {}
                for key, sim in sims.items():
                    s_name = (
                        f"{self.ds.task_name}_{names[key]}_{s_counter}"
                        if self.ds.task_name
                        else f"{names[key]}_{s_counter}"
                    )
                    named_sims[s_name] = sim
                    translate[s_name] = key
                    s_counter += 1

                sims_out = Batch(
                    simulations=named_sims, folder_name=self.ds.folder_name, verbose=False
                ).run(path_dir=self.ds.path_dir)
                batch_res = {key: b.run(path_dir=self.ds.path_dir) for key, b in batches.items()}

                def _return(d, k, o):
                    keys = k.split("_")
                    curr = d
                    for key in keys[:-1]:
                        curr = curr[key]
                    curr[keys[-1]] = o

                for name, sim in sims_out.items():
                    sim.attrs.update(task_name=name, task_path=sims_out.task_paths.get(name))
                    _return(pre_out, translate[name], sim)
                for name, batch in batch_res.items():
                    _return(pre_out, name, batch)

                task_names, task_paths = (
                    self._remove_or_replace(pre_out.copy(), "task_name"),
                    self._remove_or_replace(pre_out.copy(), "task_path"),
                )
                if was_list:
                    pre_out = {k: list(v.values()) for k, v in pre_out.items()}
                    task_names, task_paths = (
                        [list(sub.values()) for sub in task_names.values()],
                        [list(sub.values()) for sub in task_paths.values()],
                    )
                else:
                    task_names, task_paths = list(task_names.values()), list(task_paths.values())
                return pre_out, task_names, task_paths, s_counter

            def _find_and_map(self, d, t, o, n, pk=""):
                for k, v in d.items():
                    lk = f"{pk}_{k}" if pk else str(k)
                    if isinstance(v, dict):
                        self._find_and_map(v, t, o, n, lk)
                    elif isinstance(v, t):
                        o[lk], n[lk] = v, k

            def _remove_or_replace(self, d, a):
                new = {}
                for k, v in d.items():
                    if isinstance(v, dict):
                        new[k] = self._remove_or_replace(v, a)
                    elif isinstance(v, SimulationData):
                        new[k] = v.attrs.get(a)
                    elif isinstance(v, BatchData):
                        new[k] = (
                            list(v.task_ids.keys())
                            if a == "task_name"
                            else list(v.task_paths.values())
                        )
                return new

        return _PrePostHandler(ds=self, fp=fn_post, cnsl=console)

    def run_batch(self, fn_pre, fn_post, path_dir=".", **batch_kwargs) -> Result:
        log.warning("'run_batch' is deprecated, use 'run'.")
        if batch_kwargs:
            log.warning("'batch_kwargs' are unused.")
        return self.updated_copy(path_dir=path_dir).run(fn=fn_pre, fn_post=fn_post)

    def estimate_cost(self, fn_pre: Callable) -> Optional[float]:
        args = {p.name: p.sample_first() for p in self.parameters}
        pre_out = fn_pre(**args)

        def _get_cost(item):
            if isinstance(item, Simulation):
                job = Job(simulation=item, task_name="estimate_cost")
                cost = job.estimate_cost()
                job.delete()
                return cost
            if isinstance(item, Batch):
                cost = item.estimate_cost()
                item.delete()
                return cost
            return None

        items = (
            list(pre_out.values())
            if isinstance(pre_out, dict)
            else pre_out
            if isinstance(pre_out, list)
            else [pre_out]
        )
        costs = [_get_cost(i) for i in items if isinstance(i, (Simulation, Batch))]

        if not costs:
            raise ValueError("Pre-function must return a Simulation or Batch.")

        total_cost = sum(c for c in costs if c is not None) if None not in costs else None
        return (
            round(total_cost * self.method._get_run_count(self.parameters), 3)
            if total_cost is not None
            else None
        )

    def summarize(self, fn_pre: Optional[Callable] = None, verbose: bool = True) -> dict[str, Any]:
        if verbose:
            console = get_logging_console()
            console.log("Summary of DesignSpace")
            console.log(f"Method: {self.method.type}")
        summary_dict = {
            "method": self.method.type,
            "max_runs": self.method._get_run_count(self.parameters),
        }
        if fn_pre:
            cost = self.estimate_cost(fn_pre=fn_pre)
            summary_dict["cost_estimate"] = cost
            if verbose:
                console.log(f"Estimated Maximum Cost: {cost} FlexCredits")
        return summary_dict
