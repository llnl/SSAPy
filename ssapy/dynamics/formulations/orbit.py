"""Perturbed orbital motion about a central body, in a choice of state
representation (element set).

The forces are always evaluated in inertial Cartesian coordinates; the
element set decides how the state is represented and how the perturbing
acceleration enters (Gauss variational equations for element sets).  Adding a
new element set means implementing :class:`ElementSet` -- the forces, the
compilers and the wrappers are unchanged.
"""

import numpy as np

from ..core import Dim, Dynamics, Parameter, Variable
from ..forces.base import ForceSum, central_parameter

__all__ = ["ElementSet", "Cartesian", "ModifiedEquinoctial", "PerturbedOrbit"]


class ElementSet:
    """State representation of a single orbit.  Subclasses define
    :attr:`states` and the three methods below (all backend-generic)."""

    name = None
    states = ()

    def to_rv(self, xp, x, mu):
        raise NotImplementedError

    def from_rv(self, xp, r, v, mu):
        raise NotImplementedError

    def rates(self, xp, x, a_pert, mu):
        """d(state)/dt under central gravity ``mu`` plus ``a_pert`` (inertial)."""
        raise NotImplementedError

    def __repr__(self):
        return type(self).__name__ + "()"


class Cartesian(ElementSet):
    """Inertial position and velocity ``(x, y, z, vx, vy, vz)``."""

    name = "cartesian"
    states = (Variable("x", Dim.LENGTH), Variable("y", Dim.LENGTH), Variable("z", Dim.LENGTH),
              Variable("vx", Dim.VELOCITY), Variable("vy", Dim.VELOCITY), Variable("vz", Dim.VELOCITY))

    def to_rv(self, xp, x, mu):
        return xp.stack([x[0], x[1], x[2]]), xp.stack([x[3], x[4], x[5]])

    def from_rv(self, xp, r, v, mu):
        return xp.concatenate([r, v])

    def rates(self, xp, x, a_pert, mu):
        r, v = self.to_rv(xp, x, mu)
        return xp.concatenate([v, -mu * r / xp.norm(r) ** 3 + a_pert])


class ModifiedEquinoctial(ElementSet):
    """Modified equinoctial elements ``(p, f, g, h, k, L)`` (Walker, Ireland &
    Owens 1985), non-singular for all orbits except exactly retrograde
    equatorial ones.  ``L`` is the true longitude and grows without bound."""

    name = "mee"
    states = (Variable("p", Dim.LENGTH, "semi-latus rectum"), Variable("f"), Variable("g"),
              Variable("h"), Variable("k"), Variable("L", Dim.NONE, "true longitude [rad]"))

    def to_rv(self, xp, x, mu):
        p, f, g, h, k, L = (x[i] for i in range(6))
        cL, sL = xp.cos(L), xp.sin(L)
        q = 1 + f * cL + g * sL
        r = p / q
        a2 = h * h - k * k
        s2 = 1 + h * h + k * k
        rc = r / s2
        vc = xp.sqrt(mu / p) / s2
        rv = xp.stack([rc * (cL + a2 * cL + 2 * h * k * sL),
                       rc * (sL - a2 * sL + 2 * h * k * cL),
                       2 * rc * (h * sL - k * cL)])
        vv = xp.stack([-vc * (sL + a2 * sL - 2 * h * k * cL + g - 2 * f * h * k + a2 * g),
                       -vc * (-cL + a2 * cL + 2 * h * k * sL - f + 2 * g * h * k + a2 * f),
                       2 * vc * (h * cL + k * sL + f * h + g * k)])
        return rv, vv

    def from_rv(self, xp, r, v, mu):
        hv = xp.cross(r, v)
        hn = xp.norm(hv)
        w = hv / hn
        p = hn * hn / mu
        rn = xp.norm(r)
        e = xp.cross(v, hv) / mu - r / rn
        h = -w[1] / (1 + w[2])
        k = w[0] / (1 + w[2])
        s2 = 1 + h * h + k * k
        fhat = xp.stack([1 - k * k + h * h, 2 * k * h, -2 * k]) / s2
        ghat = xp.stack([2 * k * h, 1 + k * k - h * h, 2 * h]) / s2
        return xp.stack([p, xp.dot(e, fhat), xp.dot(e, ghat), h, k,
                         xp.arctan2(xp.dot(r, ghat), xp.dot(r, fhat))])

    def rates(self, xp, x, a_pert, mu):
        p, f, g, h, k, L = (x[i] for i in range(6))
        r, v = self.to_rv(xp, x, mu)
        rhat = r / xp.norm(r)
        hv = xp.cross(r, v)
        nhat = hv / xp.norm(hv)
        that = xp.cross(nhat, rhat)
        ar, at, an = xp.dot(a_pert, rhat), xp.dot(a_pert, that), xp.dot(a_pert, nhat)
        cL, sL = xp.cos(L), xp.sin(L)
        q = 1 + f * cL + g * sL
        sp = xp.sqrt(p / mu)
        s2 = 1 + h * h + k * k
        hk = h * sL - k * cL
        return xp.stack([
            2 * p / q * sp * at,
            sp * (ar * sL + ((q + 1) * cL + f) * at / q - g * hk * an / q),
            sp * (-ar * cL + ((q + 1) * sL + g) * at / q + f * hk * an / q),
            sp * s2 * cL * an / (2 * q),
            sp * s2 * sL * an / (2 * q),
            xp.sqrt(mu * p) * (q / p) ** 2 + sp * hk * an / q,
        ])


class PerturbedOrbit(Dynamics):
    """One body orbiting a central body under perturbing forces.

    Parameters
    ----------
    forces : list of Force
        Perturbations (inertial).  Forces with controls (e.g.
        :class:`~ssapy.dynamics.forces.ControlAcceleration`) make the
        dynamics controlled.
    central : str or None
        Central body; its GM is the runtime parameter ``mu_<central>``
        (``mu_earth`` by default), shared with that body's
        :class:`~ssapy.dynamics.forces.SphericalHarmonics`.  ``None`` drops
        the central term (perturbations only; Cartesian elements only).
    mu : float, optional
        Default of that parameter (SSAPy's constant for named bodies).
    elements : ElementSet
        :class:`Cartesian` (default) or :class:`ModifiedEquinoctial`.
    """

    component_attrs = ("force_sum",)

    def __init__(self, forces=(), central="earth", mu=None, elements=None):
        self.force_sum = ForceSum(forces)
        self.elements = Cartesian() if elements is None else elements
        if central is None:
            if not isinstance(self.elements, Cartesian):
                raise ValueError("central=None (no central gravity) needs Cartesian elements")
            self.mu_name, self.mu = None, 0.0
        else:
            self.mu_name, self.mu = central_parameter(central, mu)
        self.states = tuple(self.elements.states)
        self.controls = self.force_sum.controls

    @property
    def forces(self):
        return self.force_sum.forces

    def own_parameters(self):
        if self.mu_name is None:
            return ()
        return (Parameter(self.mu_name, self.mu, Dim.GM, "central body gravitational parameter"),)

    def __repr__(self):
        return f"PerturbedOrbit({self.elements!r}, forces={self.forces!r})"

    def perturbation(self, xp, t, r, v, u, p):
        return self.force_sum.accel(xp, t, r, v, self.force_sum.context(p, u))

    def rhs(self, xp, t, x, u, p):
        mu = 0.0 if self.mu_name is None else p[self.mu_name]
        r, v = self.elements.to_rv(xp, x, mu)
        return self.elements.rates(xp, x, self.perturbation(xp, t, r, v, u, p), mu)

    # conversions (NumPy by default; mu defaults to the parameter default) ------
    def to_rv(self, x, xp="numpy", mu=None):
        from ..backends import get_backend
        xp = get_backend(xp)
        return self.elements.to_rv(xp, x, self.mu if mu is None else mu)

    def from_rv(self, r, v, xp="numpy", mu=None):
        from ..backends import get_backend
        xp = get_backend(xp)
        if xp.name == "numpy":
            r, v = np.asarray(r, dtype=float), np.asarray(v, dtype=float)
        return self.elements.from_rv(xp, r, v, self.mu if mu is None else mu)
