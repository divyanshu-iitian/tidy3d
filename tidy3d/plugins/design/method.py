"""Defines the methods used for parameter sweep."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Union

import numpy as np
import pydantic.v1 as pd

from tidy3d.components.base import Tidy3dBaseModel
from tidy3d.constants import inf

from .parameter import ParameterAny, ParameterFloat, ParameterInt, ParameterType

if TYPE_CHECKING:
    from scipy.stats import qmc as qmc_type


class Method(Tidy3dBaseModel, ABC):
    """Spec for a sweep algorithm, with a method to run it."""

    name: str = pd.Field(None, title="Name", description="Optional name for the sweep method.")

    @abstractmethod
    def _run(
        self, parameters: tuple[ParameterType, ...], run_fn: Callable, console: Any
    ) -> tuple[Any]:
        """Defines the search algorithm."""

    @abstractmethod
    def _get_run_count(self, parameters: Optional[list] = None) -> int:
        """Return the maximum number of runs for the method based on current method arguments."""

    def _force_int(self, next_point: dict, parameters: list) -> None:
        """Convert a float asigned to an int parameter to be an int. Update dict in place."""
        for param in parameters:
            if isinstance(param, ParameterInt):
                if param.name in next_point:
                    next_point[param.name] = int(round(next_point[param.name], 0))

    @staticmethod
    def _extract_output(output: list, sampler: bool = False) -> tuple:
        """Format the user function output for further optimization and result storage."""

        if sampler:
            return output

        if not all(isinstance(val, type(output[0])) for val in output):
            raise ValueError(
                "Unrecognized output from supplied post function. The type of output varies across the output."
                "Use of multiple return functions in 'fn_post' is discouraged."
                "If this is a problem please raise an issue on the Tidy3D Github page."
            )

        if all(isinstance(val, (float, int)) for val in output):
            none_aux = [None for _ in range(len(output))]
            return (output, none_aux)

        if all(isinstance(val, (list, tuple)) for val in output):
            if all(isinstance(val[0], (float, int)) for val in output):
                float_out, aux_out = [], []
                for val in output:
                    if len(val) > 2:
                        raise ValueError(
                            "Unrecognized output from supplied post function. Too many elements in the return object, it should be a 'float' and a 'list'/'tuple'/'dict'."
                        )
                    float_out.append(val[0])
                    aux_out.append(val[1] if len(val) > 1 else None)
                return (float_out, aux_out)
            raise ValueError(
                "Unrecognized output from supplied post function. The first element in the iterable object should be a 'float'."
            )

        raise ValueError(
            "Unrecognized output from supplied post function. Output should be a 'float' or an iterable object."
        )

    @staticmethod
    def _flatten_and_append(list_of_lists: list[list], append_target: list) -> None:
        """Flatten a list of lists and append the sublist to a new list."""
        if list_of_lists is not None:
            for sub_list in list_of_lists:
                if sub_list:
                    append_target.append(sub_list)


class MethodSample(Method, ABC):
    """A sweep method where all points are independently computed in one iteration."""

    @abstractmethod
    def sample(self, parameters: tuple[ParameterType, ...], **kwargs) -> dict[str, Any]:
        """Defines how the design parameters are sampled."""

    def _assemble_args(self, parameters: tuple[ParameterType, ...]) -> tuple[dict, int]:
        fn_args = self.sample(parameters)
        for arg_dict in fn_args:
            self._force_int(arg_dict, parameters)
        return fn_args

    def _run(self, parameters: tuple[ParameterType, ...], run_fn: Callable, console) -> tuple[Any]:
        fn_args = self._assemble_args(parameters)
        results = self._extract_output(run_fn(fn_args), sampler=True)
        return fn_args, results, None, None


class MethodGrid(MethodSample):
    """Select parameters uniformly on a grid."""

    def _get_run_count(self, parameters: list) -> int:
        return len(self.sample(parameters))

    @staticmethod
    def sample(parameters: tuple[ParameterType, ...]) -> dict[str, Any]:
        vals_each_dim = {param.name: param.sample_grid() for param in parameters}
        vals_grid = np.meshgrid(*vals_each_dim.values())
        vals_grid = (np.ravel(x).tolist() for x in vals_grid)
        vals_dict = dict(zip(vals_each_dim.keys(), vals_grid))
        return [dict(zip(vals_dict.keys(), values)) for values in zip(*vals_dict.values())]


class MethodOptimize(Method, ABC):
    """A method for handling design searches that optimize the design."""

    seed: Optional[pd.PositiveInt] = pd.Field(default=None)

    def any_to_int_param(self, parameter: ParameterAny) -> dict:
        return dict(enumerate(parameter.allowed_values))

    def sol_array_to_dict(
        self, solution: np.array, keys: list, param_converter: dict
    ) -> list[dict]:
        sol_dict_list = [dict(zip(keys, sol)) for sol in solution]
        self._handle_param_convert(param_converter, sol_dict_list)
        return sol_dict_list

    def _handle_param_convert(self, param_converter: dict, sol_dict_list: list[dict]) -> None:
        for param, convert in param_converter.items():
            for sol in sol_dict_list:
                if isinstance(sol.get(param), float):
                    sol[param] = int(round(sol[param], 0))
                if param in sol:
                    sol[param] = convert[sol[param]]


class MethodBayOpt(MethodOptimize):
    """A standard method for performing a Bayesian optimization search."""

    initial_iter: pd.PositiveInt = pd.Field(...)
    n_iter: pd.PositiveInt = pd.Field(...)
    acq_func: Literal["ucb", "ei", "poi"] = "ucb"
    kappa: pd.PositiveFloat = 2.5
    xi: pd.NonNegativeFloat = 0.0

    def _get_run_count(self, parameters: Optional[list] = None) -> int:
        return self.initial_iter + self.n_iter

    def _run(
        self, parameters: tuple[ParameterType, ...], run_fn: Callable, console: Any
    ) -> tuple[Any]:
        try:
            from bayes_opt import BayesianOptimization, UtilityFunction
        except ImportError as e:
            raise ImportError("Please install 'bayesian-optimization==1.5.1'.") from e

        param_converter, boundary_dict = {}, {}
        for param in parameters:
            if isinstance(param, ParameterAny):
                param_converter[param.name] = self.any_to_int_param(param)
                boundary_dict[param.name] = (0, len(param.allowed_values) - 1)
            else:
                boundary_dict[param.name] = param.span

        invert_param_converter = {
            p: {v: k for k, v in pv.items()} for p, pv in param_converter.items()
        }
        utility = UtilityFunction(kind=self.acq_func, kappa=self.kappa, xi=self.xi)
        opt = BayesianOptimization(
            f=run_fn, pbounds=boundary_dict, random_state=self.seed, allow_duplicate_points=True
        )

        arg_list, total_aux_out, result = [], [], []
        for _ in range(self.initial_iter):
            p = opt.suggest(utility)
            self._force_int(p, parameters)
            self._handle_param_convert(param_converter, [p])
            arg_list.append(p)

        init_output, aux_out = self._extract_output(run_fn(arg_list))
        self._flatten_and_append(aux_out, total_aux_out)

        for p, o in zip(arg_list, init_output):
            result.append(o)
            reg_p = p.copy()
            self._handle_param_convert(invert_param_converter, [reg_p])
            opt.register(params=reg_p, target=o)

        if console:
            console.log(f"Best from Initial: {max(init_output):.3f}\n")

        for i in range(self.n_iter):
            p = opt.suggest(utility)
            self._force_int(p, parameters)
            self._handle_param_convert(param_converter, [p])
            obj, aux = self._extract_output(run_fn([p]))
            result.append(obj[0])
            self._flatten_and_append(aux, total_aux_out)
            reg_p = p.copy()
            self._handle_param_convert(invert_param_converter, [reg_p])
            opt.register(params=reg_p, target=obj[0])
            if console and obj[0] >= opt.max["target"]:
                console.log(f"Iter {i} Best: {obj[0]:.3f}\n")

        fn_args = [o["params"] for o in opt.res]
        [self._handle_param_convert(param_converter, [arg]) for arg in fn_args]
        return fn_args, result, total_aux_out, opt


class MethodGenAlg(MethodOptimize):
    """A standard method for performing genetic algorithm search."""

    solutions_per_pop: pd.PositiveInt = pd.Field(...)
    n_generations: pd.PositiveInt = pd.Field(...)
    n_parents_mating: pd.PositiveInt = pd.Field(...)
    stop_criteria_type: Optional[Literal["reach", "saturate"]] = None
    stop_criteria_number: Optional[pd.PositiveFloat] = None
    parent_selection_type: Literal["sss", "rws", "sus", "rank", "random", "tournament"] = "sss"
    keep_parents: Union[pd.PositiveInt, Literal[-1, 0]] = -1
    keep_elitism: Union[pd.PositiveInt, Literal[0]] = 1
    crossover_type: Optional[Literal["single_point", "two_points", "uniform", "scattered"]] = (
        "single_point"
    )
    crossover_prob: pd.confloat(ge=0, le=1) = 0.8
    mutation_type: Optional[Literal["random", "swap", "inversion", "scramble", "adaptive"]] = (
        "random"
    )
    mutation_prob: Optional[pd.confloat(ge=0, le=1)] = 0.2
    save_solution: pd.StrictBool = False

    def _get_run_count(self, parameters: Optional[list] = None) -> int:
        return self.solutions_per_pop * (self.n_generations + 1)

    def _run(
        self, parameters: tuple[ParameterType, ...], run_fn: Callable, console: Any
    ) -> tuple[Any]:
        try:
            import pygad
        except ImportError as e:
            raise ImportError("Please install 'pygad'.") from e

        param_keys, s_params, s_fit, s_aux, prev_sols = [p.name for p in parameters], [], [], [], {}
        p_conv, g_spaces, g_types = {}, [], []
        for p in parameters:
            if isinstance(p, ParameterAny):
                p_conv[p.name] = self.any_to_int_param(p)
                g_spaces.append(range(len(p.allowed_values)))
            else:
                g_spaces.append(
                    {"low": p.span[0], "high": p.span[1]}
                    if isinstance(p, ParameterFloat)
                    else range(p.span[0], p.span[1] + 1)
                )
            g_types.append(int if not isinstance(p, ParameterFloat) else float)

        def capture_aux(sol_dict_list: list[dict]):
            for sol in sol_dict_list:
                s_aux.append(prev_sols.get(str(sol.keys()) + str(sol.values()), (None, None))[1])

        def fitness_func(ga_inst, solution, solution_idx):
            sol_dicts = self.sol_array_to_dict(solution, param_keys, p_conv)
            unk, kn, unk_k = [], {}, []
            for i, sol in enumerate(sol_dicts):
                k = str(sol.keys()) + str(sol.values())
                if k in prev_sols:
                    kn[i] = k
                elif k in unk_k:
                    kn[i] = k
                else:
                    unk.append(sol)
                    unk_k.append(k)

            if unk:
                sol_o, aux_o = self._extract_output(run_fn(unk))
                for k, r, a in zip(unk_k, sol_o, aux_o):
                    prev_sols[k] = (r, a)

            full_res = [0] * len(sol_dicts)
            u_idx = 0
            for i in range(len(sol_dicts)):
                if i in kn:
                    full_res[i] = prev_sols[kn[i]][0]
                else:
                    full_res[i] = prev_sols[unk_k[u_idx]][0]
                    u_idx += 1
            return full_res

        init_state = []

        def on_gen(ga_inst):
            s_params.extend(self.sol_array_to_dict(ga_inst.population.copy(), param_keys, p_conv))
            s_fit.append(ga_inst.last_generation_fitness)
            capture_aux(self.sol_array_to_dict(ga_inst.population.copy(), param_keys, p_conv))
            if console:
                console.log(
                    f"Gen {ga_inst.generations_completed} Best: {ga_inst.best_solution()[1]:.3f}"
                )

        def on_fit(ga_inst, pop_fit):
            if not init_state:
                s_dicts = self.sol_array_to_dict(
                    ga_inst.initial_population.copy(), param_keys, p_conv
                )
                s_params.extend(s_dicts)
                s_fit.append(pop_fit)
                init_state.append(True)
                capture_aux(s_dicts)

        s_crit = (
            f"{self.stop_criteria_type}_{self.stop_criteria_number}"
            if self.stop_criteria_type and self.stop_criteria_number
            else None
        )
        if (self.stop_criteria_type or self.stop_criteria_number) and not s_crit:
            raise ValueError("Both stop_criteria fields must be set.")

        ga = pygad.GA(
            num_generations=self.n_generations,
            num_parents_mating=self.n_parents_mating,
            fitness_func=fitness_func,
            on_fitness=on_fit,
            on_generation=on_gen,
            sol_per_pop=self.solutions_per_pop,
            num_genes=len(parameters),
            random_seed=self.seed,
            parent_selection_type=self.parent_selection_type,
            keep_parents=self.keep_parents,
            crossover_type=self.crossover_type,
            mutation_type=self.mutation_type,
            mutation_probability=self.mutation_prob,
            gene_space=g_spaces,
            gene_type=g_types,
            fitness_batch_size=self.solutions_per_pop,
            stop_criteria=s_crit,
            save_solutions=self.save_solution,
            suppress_warnings=True,
        )
        ga.run()
        return s_params, [v for arr in s_fit for v in arr], s_aux, ga


class MethodParticleSwarm(MethodOptimize):
    n_particles: pd.PositiveInt = pd.Field(...)
    n_iter: pd.PositiveInt = pd.Field(...)
    cognitive_coeff: pd.PositiveFloat = 1.5
    social_coeff: pd.PositiveFloat = 1.5
    weight: pd.PositiveFloat = 0.9
    ftol: Union[pd.confloat(ge=0, le=1), Literal[-inf]] = -inf
    ftol_iter: pd.PositiveInt = 1
    init_pos: Optional[np.ndarray] = None

    def _get_run_count(self, parameters: Optional[list] = None) -> int:
        return self.n_particles * self.n_iter

    def _run(
        self, parameters: tuple[ParameterType, ...], run_fn: Callable, console: Any
    ) -> tuple[Any]:
        try:
            from pyswarms.single.global_best import GlobalBestPSO
        except ImportError as e:
            raise ImportError("Please install 'pyswarms'.") from e
        if self.seed:
            np.random.seed(self.seed)

        p_keys, s_params, s_fit, s_aux = [p.name for p in parameters], [], [], []
        p_conv, min_b, max_b = {}, [], []
        for p in parameters:
            if isinstance(p, ParameterAny):
                p_conv[p.name] = self.any_to_int_param(p)
                min_b.append(0)
                max_b.append(len(p.allowed_values) - 1)
            else:
                min_b.append(p.span[0])
                max_b.append(p.span[1])

        def fit_fn(sol: np.ndarray) -> np.ndarray:
            s_dicts = self.sol_array_to_dict(sol, p_keys, p_conv)
            for s in s_dicts:
                self._force_int(s, parameters)
            s_params.append(s_dicts)
            sol_o, aux_o = self._extract_output(run_fn(s_dicts))
            self._flatten_and_append(aux_o, s_aux)
            s_fit.append(sol_o)
            return -np.array(sol_o)

        options = {"c1": self.cognitive_coeff, "c2": self.social_coeff, "w": self.weight}
        opt = GlobalBestPSO(
            n_particles=self.n_particles,
            dimensions=len(parameters),
            options=options,
            bounds=(min_b, max_b),
            ftol=self.ftol,
            ftol_iter=self.ftol_iter,
            init_pos=self.init_pos,
        )
        opt.optimize(fit_fn, self.n_iter, verbose=bool(console))

        return [v for sub in s_params for v in sub], [v for sub in s_fit for v in sub], s_aux, opt


class AbstractMethodRandom(MethodSample, ABC):
    num_points: pd.PositiveInt = pd.Field(...)
    seed: Optional[pd.PositiveInt] = None

    @abstractmethod
    def _get_sampler(self, parameters: tuple[ParameterType, ...]) -> qmc_type.QMCEngine: ...

    def _get_run_count(self, parameters: Optional[list] = None) -> int:
        return self.num_points

    def sample(self, parameters: tuple[ParameterType, ...], **kwargs) -> list[dict[str, Any]]:
        sampler = self._get_sampler(parameters)
        pts_01 = sampler.random(self.num_points)
        args_by_param = [p.select_from_01(pts_01[..., i]) for i, p in enumerate(parameters)]
        args_by_sample = [[row[i] for row in args_by_param] for i in range(len(args_by_param[0]))]
        keys = [param.name for param in parameters]
        return [{keys[j]: row[j] for j in range(len(keys))} for row in args_by_sample]


class MethodMonteCarlo(AbstractMethodRandom):
    def _get_sampler(self, parameters: tuple[ParameterType, ...]) -> qmc_type.QMCEngine:
        from scipy.stats import qmc

        return qmc.LatinHypercube(d=len(parameters), seed=self.seed)


MethodType = Union[MethodMonteCarlo, MethodGrid, MethodBayOpt, MethodGenAlg, MethodParticleSwarm]
