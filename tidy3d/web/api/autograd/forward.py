from __future__ import annotations

import tidy3d as td
from tidy3d.components.autograd import AutogradFieldMap


def setup_fwd(
    sim_fields: AutogradFieldMap,
    sim_original: td.Simulation,
    local_gradient: bool = False,
) -> td.Simulation:
    """Return a forward simulation with adjoint monitors attached."""

    # Debug visibility: list forward monitors and their frequencies before adjoint injection.
    td.log.debug("Autograd sim_fields keys: %s", list(sim_fields.keys()))

    def _track_freq(monitor: object) -> float | None:
        """Best-effort extraction of track_freq/sort_spec.track_freq for debug."""
        track = getattr(monitor, "track_freq", None)
        if track is None:
            sort_spec = getattr(monitor, "sort_spec", None)
            track = getattr(sort_spec, "track_freq", None) if sort_spec else None
        mode_spec = getattr(monitor, "mode_spec", None)
        if track is None and mode_spec is not None:
            track = getattr(mode_spec, "track_freq", None)
        return track

    mon_info = []
    for m in sim_original.monitors:
        freqs = getattr(m, "freqs", None)
        mon_info.append(
            {
                "name": m.name,
                "type": m.__class__.__name__,
                "freqs": freqs,
                "track_freq": _track_freq(m),
            }
        )
    td.log.debug("Autograd forward monitors: %s", mon_info)

    # Always try to build the variant that includes adjoint monitors so that
    # errors in monitor placement are caught early.
    sim_with_adj_mon = sim_original._with_adjoint_monitors(sim_fields)
    return sim_with_adj_mon if local_gradient else sim_original


def postprocess_fwd(
    sim_data_combined: td.SimulationData,
    sim_original: td.Simulation,
    aux_data: dict,
) -> AutogradFieldMap:
    """Postprocess the combined simulation data into an Autograd field map."""

    num_mnts_original = len(sim_original.monitors)
    sim_data_original, sim_data_fwd = sim_data_combined._split_original_fwd(
        num_mnts_original=num_mnts_original
    )

    aux_data["sim_data"] = sim_data_original
    aux_data["sim_data_fwd_adjoint"] = sim_data_fwd

    # strip out the tracer AutogradFieldMap for the .data from the original sim
    data_traced = sim_data_original._strip_traced_fields(
        include_untraced_data_arrays=True, starting_path=("data",)
    )

    # return the AutogradFieldMap that autograd registers as the "output" of the primitive
    return data_traced
