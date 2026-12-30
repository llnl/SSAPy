"""Turn bound :class:`~ssapy.dynamics.Dynamics` into plain functions.

* :func:`numpy_function` -- ``f(t, x, u=None, params=None) -> ndarray``.
  The signature works directly with ``scipy.integrate.solve_ivp`` (pass
  ``args=(u, params)`` for controls/parameters).
* :func:`jax_function` -- pure ``f(t, x, u=None, params=None)``; ``jit``,
  ``vmap``, ``grad``, ``jacfwd`` and integrators such as diffrax work on it.
  It needs float64 and so enables ``jax_enable_x64`` for the process.
* :func:`casadi_function` -- ``casadi.Function`` with named inputs
  ``t, x[, u]`` plus the parameters listed in ``free`` (the rest are fixed at
  their defaults or ``params``), output ``xdot``: call it with an optimiser's
  symbols, or save it with :func:`export_casadi`.

``t`` is in the dynamics' own time unit: seconds since the span epoch, or
scaled time for :class:`~ssapy.dynamics.Scaled` (see ``dyn.time_unit``).

SSAPy deliberately ships no integrators for these functions; see the
"Integrating" section of the dynamics guide for SciPy and diffrax recipes.
"""

import numpy as np

from .backends import get_backend
from .core import NotBoundError

__all__ = ["numpy_function", "jax_function", "casadi_function", "metadata", "export_casadi",
           "merge_parameters", "split_parameters"]


def _prepare(dyn, backend):
    dyn.check_backend(backend)
    if not dyn.is_bound:
        names = [repr(c) for c in dyn.walk() if c.needs_span and c.span is None]
        raise NotBoundError(f"bind the dynamics to a TimeSpan first; unbound: {', '.join(names)}")
    return dyn.parameters()


def merge_parameters(params, given):
    """Parameter values: ``given`` (a dict) over the declared defaults."""
    given = dict(given or {})
    unknown = set(given) - {p.name for p in params}
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}; expected {[p.name for p in params]}")
    out = {}
    for p in params:
        if p.name in given:
            out[p.name] = given[p.name]
        elif p.default is not None:
            out[p.name] = p.default
        else:
            raise ValueError(f"parameter {p.name!r} has no default and was not given")
    return out


def numpy_function(dyn):
    """NumPy callable; raises if ``t`` is outside the bound data span.
    (JAX and CasADi traces cannot raise: keep their times inside the span,
    e.g. by bounding the OCP phase times.)"""
    declared = _prepare(dyn, "numpy")
    xp = get_backend("numpy")
    nu = dyn.nu
    tscale = dyn.time_unit
    bounds = dyn.time_bounds()

    def f(t, x, u=None, params=None):
        if bounds is not None:
            dyn.check_time(t, tscale, bounds)
        x = np.asarray(x, dtype=float)
        u = np.zeros(nu) if u is None else np.asarray(u, dtype=float)
        return np.asarray(dyn.rhs(xp, float(t), x, u, merge_parameters(declared, params)), dtype=float)

    f.dynamics = dyn
    return f


def jax_function(dyn, enable_x64=True):
    """Pure JAX right-hand side ``f(t, x, u=None, params=None)``.

    Orbital dynamics need float64 (GPS seconds, metre positions at GEO), so
    by default this sets ``jax.config.update("jax_enable_x64", True)`` for
    the whole process.  Pass ``enable_x64=False`` to leave the configuration
    alone; then call ``f`` (and trace anything using it) inside
    ``with jax.enable_x64(True):`` yourself, or results are float32.
    """
    declared = _prepare(dyn, "jax")
    xp = get_backend("jax", enable_x64=enable_x64)
    jnp = xp.jnp
    nu = dyn.nu

    def f(t, x, u=None, params=None):
        x = jnp.asarray(x, dtype=jnp.float64)
        u = jnp.zeros(nu) if u is None else jnp.asarray(u, dtype=jnp.float64)
        return dyn.rhs(xp, t, x, u, merge_parameters(declared, params))

    f.dynamics = dyn
    return f


def split_parameters(dyn, free=(), params=None):
    """``(free, fixed)``: the parameters that become CasADi inputs (in
    declaration order) and the values the others are fixed at (``params``
    over defaults).  Raises if a parameter without a default is neither
    free nor given."""
    declared = dyn.parameters()
    names = [p.name for p in declared]
    free = tuple(free)
    unknown = (set(free) | set(params or {})) - set(names)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}; available {names}")
    both = set(free) & set(params or {})
    if both:
        raise ValueError(f"parameters {sorted(both)} are both free and fixed")
    fixed = {}
    for p in declared:
        if p.name in free:
            continue
        val = (params or {}).get(p.name, p.default)
        if val is None:
            raise ValueError(f"parameter {p.name!r} has no default: list it in free= or give it in params=")
        fixed[p.name] = val
    return tuple(p for p in declared if p.name in free), fixed


def casadi_function(dyn, sym="SX", name="dynamics", free=(), params=None):
    """``casadi.Function`` ``(t, x[, u], *free) -> xdot``.

    Parameters listed in ``free`` become inputs (in declaration order);
    every other parameter is fixed at ``params[name]`` or its default -- the
    same rule as the NumPy and JAX functions.
    """
    _prepare(dyn, "casadi")
    free_p, fixed = split_parameters(dyn, free, params)
    xp = get_backend("casadi-mx" if sym == "MX" else "casadi")
    ca = xp.ca
    S = xp.S
    t = S.sym("t")
    x = S.sym("x", dyn.nx)
    u = S.sym("u", dyn.nu)
    psym = {p.name: S.sym(p.name) for p in free_p}
    xdot = dyn.rhs(xp, t, x, u if dyn.nu else ca.DM.zeros(0, 1), dict(fixed, **psym))
    ins = [t, x] + ([u] if dyn.nu else []) + [psym[p.name] for p in free_p]
    names = ["t", "x"] + (["u"] if dyn.nu else []) + [p.name for p in free_p]
    return ca.Function(name, ins, [ca.vertcat(xdot)], names, ["xdot"])


def metadata(dyn, free=(), params=None):
    """JSON-serialisable description of the CasADi interface built with the
    same ``free`` / ``params``: inputs, free and fixed parameters, states,
    controls, smoothness, span and units (from any ``Scaled`` in the model)."""
    from .formulations.wrappers import Scaled
    free_p, fixed = split_parameters(dyn, free, params)
    span = next((c.span for c in dyn.walk() if c.span is not None), None)
    md = {
        "model": repr(dyn),
        "inputs": ["t", "x"] + (["u"] if dyn.nu else []) + [p.name for p in free_p],
        "states": [v.name for v in dyn.states],
        "controls": [v.name for v in dyn.controls],
        "free_parameters": [{"name": p.name, "default": p.default} for p in free_p],
        "fixed_parameters": {k: float(v) for k, v in fixed.items()},
        "smooth": dyn.is_smooth(),
        "nonsmooth_components": [repr(c) for c in dyn.nonsmooth_components()],
        "span": None if span is None else {"epoch_gps": span.epoch, "start": span.start, "end": span.end},
        "time_unit": dyn.time_unit,
    }
    scaled = next((c for c in dyn.walk() if isinstance(c, Scaled)), None)
    if scaled is not None:
        md["units"] = {"length": scaled.length, "time": scaled.time, "mass": scaled.mass,
                       "state_scale": list(map(float, scaled.state_scale)),
                       "control_scale": list(map(float, scaled.control_scale))}
    return md


def export_casadi(dyn, path, sym="SX", name="dynamics", free=(), params=None):
    """Save ``casadi_function(dyn, ...)`` to ``path`` and its
    :func:`metadata` to ``path + ".json"``, built from the same choices so the
    two always agree.  Loading needs only CasADi: ``casadi.Function.load``."""
    import json
    F = casadi_function(dyn, sym=sym, name=name, free=free, params=params)
    F.save(str(path))
    with open(str(path) + ".json", "w") as fh:
        json.dump(metadata(dyn, free=free, params=params), fh, indent=2)
    return F
