"""Wrappers that transform any :class:`~ssapy.dynamics.Dynamics`.

They compose: ``Scaled(WithMass(FixedParameters(orbit, CR=1.2), isp=300), ...)``.
"""

import numpy as np

from ..core import Dim, Dynamics, Parameter, Variable

__all__ = ["Wrapper", "Scaled", "FixedParameters", "WithMass"]

G0 = 9.80665


class Wrapper(Dynamics):
    """Base class: transform an ``inner`` dynamics.  Model-specific helpers
    (``to_rv``, ``jacobi_constant``...) are deliberately *not* forwarded --
    call them on ``wrapper.inner`` so their units are unambiguous."""

    component_attrs = ("inner",)

    def __init__(self, inner):
        if not isinstance(inner, Dynamics):
            raise TypeError("can only wrap Dynamics")
        self.inner = inner

    @property
    def states(self):
        return self.inner.states

    @property
    def controls(self):
        return self.inner.controls

    @property
    def time_unit(self):
        return self.inner.time_unit

    def parameters(self):
        return self.inner.parameters()


class FixedParameters(Wrapper):
    """Bake parameter values in as constants (they disappear from the
    function signatures)."""

    def __init__(self, inner, **values):
        super().__init__(inner)
        names = {p.name for p in inner.parameters()}
        unknown = set(values) - names
        if unknown:
            raise ValueError(f"unknown parameters {sorted(unknown)}; available {sorted(names)}")
        self.values = dict(values)

    def parameters(self):
        return tuple(p for p in self.inner.parameters() if p.name not in self.values)

    def rhs(self, xp, t, x, u, p):
        return self.inner.rhs(xp, t, x, u, dict(p, **self.values))

    def __repr__(self):
        return f"FixedParameters({self.inner!r}, {self.values})"


class Scaled(Wrapper):
    """Nondimensionalise: states, controls, parameters and time are divided
    by characteristic scales built from their declared dimensions.

    ``t_model = time_unit * t_scaled`` (both measured from the span epoch),
    ``x_model = scale * x_scaled``.  Use for optimisers, which work far
    better with O(1) variables.

    Parameters
    ----------
    length, time, mass : float
        Units in metres, seconds and kilograms.
    """

    def __init__(self, inner, length, time, mass=1.0):
        super().__init__(inner)
        self.length, self.time, self.mass = float(length), float(time), float(mass)

    def _s(self, variables):
        return np.array([v.dim.scale(self.length, self.time, self.mass) for v in variables])

    @property
    def state_scale(self):
        return self._s(self.inner.states)

    @property
    def control_scale(self):
        return self._s(self.inner.controls)

    def parameters(self):
        out = []
        for p in self.inner.parameters():
            d = None if p.default is None else p.default / p.dim.scale(self.length, self.time, self.mass)
            out.append(Parameter(p.name, d, Dim.NONE, p.description + " (scaled)"))
        return tuple(out)

    @property
    def states(self):
        return tuple(Variable(v.name, Dim.NONE, v.description) for v in self.inner.states)

    @property
    def controls(self):
        return tuple(Variable(v.name, Dim.NONE, v.description) for v in self.inner.controls)

    @property
    def time_unit(self):
        return self.time * self.inner.time_unit

    def _unscale(self, xp, x, p):
        sx = self.state_scale
        dims = {q.name: q.dim for q in self.inner.parameters()}
        pp = {k: v * dims[k].scale(self.length, self.time, self.mass) for k, v in p.items()}
        return xp.stack([x[i] * sx[i] for i in range(len(sx))]), pp

    def rhs(self, xp, t, x, u, p):
        sx, su = self.state_scale, self.control_scale
        xm, pp = self._unscale(xp, x, p)
        um = xp.stack([u[i] * su[i] for i in range(len(su))]) if len(su) else u
        xd = self.inner.rhs(xp, t * self.time, xm, um, pp)
        return xp.stack([xd[i] * (self.time / sx[i]) for i in range(len(sx))])

    def scale_state(self, x):
        return np.asarray(x, float) / self.state_scale

    def unscale_state(self, x):
        return np.asarray(x, float) * self.state_scale

    def __repr__(self):
        return f"Scaled({self.inner!r}, length={self.length:g}, time={self.time:g}, mass={self.mass:g})"


class WithMass(Wrapper):
    """Add a mass state and turn acceleration controls into thrust.

    The inner dynamics must have exactly three acceleration controls.  The
    wrapper's controls are thrust forces [N] in the same frame; the inner
    model sees ``thrust / mass``, and ``mdot = -|thrust| / (g0 isp)``.

    Parameters
    ----------
    isp : float
        Specific impulse [s].
    smoothing : float
        Thrust [N] added in quadrature in ``|thrust|``; 0 (default) is exact
        but not differentiable at zero thrust (``smooth = False``).  A positive
        value also drains ``smoothing / (g0 isp)`` kg/s at zero thrust, so keep
        it small compared with the thrust levels of interest.

    If the inner dynamics has a ``mass`` parameter (radiation pressure, drag),
    it is driven by the mass state and removed from the parameters.
    """

    def __init__(self, inner, isp, smoothing=0.0):
        super().__init__(inner)
        ctl = inner.controls
        if len(ctl) != 3 or any(c.dim != Dim.ACCELERATION for c in ctl):
            raise ValueError("WithMass needs dynamics with three acceleration controls")
        self.isp, self.eps = float(isp), float(smoothing)
        self.smooth = self.eps > 0

    @property
    def states(self):
        return tuple(self.inner.states) + (Variable("mass", Dim.MASS, "spacecraft mass [kg]"),)

    def parameters(self):
        return tuple(p for p in self.inner.parameters() if p.name != "mass")

    @property
    def controls(self):
        return tuple(Variable(c.name, Dim.FORCE, "thrust [N]") for c in self.inner.controls)

    def _inner_args(self, xp, x, p):
        n = self.inner.nx
        m = x[n]
        xi = xp.stack([x[i] for i in range(n)])
        if any(q.name == "mass" for q in self.inner.parameters()):
            p = dict(p, mass=m)
        return xi, m, p

    def rhs(self, xp, t, x, u, p):
        xi, m, p = self._inner_args(xp, x, p)
        xd = self.inner.rhs(xp, t, xi, u / m, p)
        thrust = xp.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2 + self.eps ** 2)
        return xp.concatenate([xd, xp.stack([-thrust / (G0 * self.isp)])])

    def __repr__(self):
        return f"WithMass({self.inner!r}, isp={self.isp:g})"
