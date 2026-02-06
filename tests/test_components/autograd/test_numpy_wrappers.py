# Regression tests for autograd numpy wrappers with NumPy 2.x.
from __future__ import annotations

import autograd as ag
import autograd.numpy as anp
import pytest

import tidy3d as td

# Import side effect from tidy3d so autograd wrapper patches are applied.
_ = td.Box

REDUCTION_NAMES = ("mean", "var", "std")


@pytest.mark.parametrize("reduction_name", REDUCTION_NAMES)
def test_reductions_accept_boxed_python_sequences(reduction_name):
    """Boxed list/tuple inputs should match explicit array conversion behavior."""
    reduction = getattr(anp, reduction_name)

    def objective_sequence(x):
        return reduction([x, x + 2.0, x - 1.0])

    def objective_array(x):
        return reduction(anp.array([x, x + 2.0, x - 1.0]))

    grad_sequence = ag.grad(objective_sequence)(2.0)
    grad_array = ag.grad(objective_array)(2.0)
    assert grad_sequence == pytest.approx(grad_array, rel=0.0, abs=1e-12)
