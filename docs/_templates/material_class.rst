{{ fullname }}
{{ underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
    :members:
    :undoc-members:
    :show-inheritance:

Scattering Loss Estimation
--------------------------

The ModeSolver class now includes functionality to estimate scattering loss, enabling accurate calculations of radiated loss from rough surfaces on waveguides. This feature addresses the limitations of the Payne and Lacey model for 2D structured waveguides with high-index contrast.

For more details, see the :ref:`scattering_loss` section in the documentation.
