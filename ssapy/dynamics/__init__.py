"""Differentiable equations of motion for SSAPy.

Every force model and formulation is written once against a small backend
namespace and evaluated with NumPy, JAX or CasADi (optional:
``pip install 'llnl-ssapy[casadi]'``).

Typical use::

    import ssapy.dynamics as sd
    from ssapy.dynamics.forces import SphericalHarmonics, ThirdBody
    span = sd.TimeSpan(epoch=1.4e9, start=0.0, end=7 * 86400)
    dyn = sd.PerturbedOrbit([SphericalHarmonics("EGM84", 8), ThirdBody("sun"),
                             ThirdBody("moon")]).bind(span)
    f_np = dyn.numpy()         # f(t, x, u=None, params=None)
    f_jax = dyn.jax()          # same, traceable by jax.jit / jacfwd / vmap
    F = dyn.casadi()           # casadi.Function(t, x[, u]) -> xdot; free=("mu_earth",) adds inputs

SSAPy provides dynamics, not integrators: hand ``f_np`` to
``scipy.integrate.solve_ivp``, ``f_jax`` to diffrax, ``F`` to an optimiser.

See :doc:`/dynamics` for the design: components, binding to a
:class:`TimeSpan`, exact vs smooth variants, formulation families.
"""
from .backends import get_backend, Backend, BackendUnavailableError  # noqa: F401
from .core import (Dim, Variable, Parameter, TimeSpan, Component, Dynamics, kernel,  # noqa: F401
                   NotBoundError, UnsupportedBackendError, NonSmoothError)
from .data import Exact, Smooth  # noqa: F401
from . import data, forces, formulations  # noqa: F401
from .formulations import (ElementSet, Cartesian, ModifiedEquinoctial, PerturbedOrbit, HamiltonianSystem,  # noqa: F401
                           CR3BP, CR3BPHamiltonian, BCR4BP, EARTH_MOON, SynodicUnits,
                           synodic_from_inertial, inertial_from_synodic, ClohessyWiltshire,
                           RelativeTwoBodyLVLH, RelativePerturbed, lvlh_from_inertial, inertial_from_lvlh,
                           Scaled, FixedParameters, WithMass)
from .compile import (numpy_function, jax_function, casadi_function, metadata, export_casadi,  # noqa: F401
                      merge_parameters, split_parameters)
from .legacy import ForceAccel  # noqa: F401
