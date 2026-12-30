"""Cislunar formulations in the Earth-Moon rotating (synodic) frame.

All are nondimensional: length unit the Earth-Moon distance, time unit
``1/n`` (the mean motion), mass unit the Earth-Moon mass.  :attr:`units`
gives the dimensional values for the Earth-Moon system.  The x axis points
from the barycentre to the Moon; the Earth is at ``(-mu, 0, 0)`` and the Moon
at ``(1 - mu, 0, 0)``.

* :class:`CR3BP` -- circular restricted three-body problem, Cartesian.
* :class:`CR3BPHamiltonian` -- the same problem in canonical rotating
  coordinates; equations derived from the Hamiltonian by AD.
* :class:`BCR4BP` -- bicircular four-body problem (adds the Sun).

For high fidelity cislunar work use :class:`~ssapy.dynamics.PerturbedOrbit`
with ephemeris :class:`~ssapy.dynamics.forces.ThirdBody` forces, and
:func:`synodic_from_inertial` to view results in this frame.
"""

from dataclasses import dataclass

import numpy as np

from ..core import Dim, Dynamics, Parameter, Variable
from .hamiltonian import HamiltonianSystem

__all__ = ["SynodicUnits", "EARTH_MOON", "CR3BP", "CR3BPHamiltonian", "BCR4BP",
           "synodic_from_inertial", "inertial_from_synodic"]


@dataclass(frozen=True)
class SynodicUnits:
    mass_ratio: float  # m2 / (m1 + m2)
    length: float      # metres
    time: float        # seconds (1 / mean motion)

    @property
    def velocity(self):
        return self.length / self.time


#: Earth-Moon system (mu from SSAPy's constants, mean distance 384,400 km).
def _earth_moon():
    from ...constants import EARTH_MU, MOON_MU
    L = 384400e3
    return SynodicUnits(MOON_MU / (EARTH_MU + MOON_MU), L, float(np.sqrt(L ** 3 / (EARTH_MU + MOON_MU))))


EARTH_MOON = _earth_moon()

_POS = (Variable("x"), Variable("y"), Variable("z"))
_VEL = (Variable("vx"), Variable("vy"), Variable("vz"))


class _SynodicBase:
    def _controls(self, controlled):
        return (Variable("ux"), Variable("uy"), Variable("uz")) if controlled else ()

    def _mu_param(self):
        return Parameter("mass_ratio", self.mass_ratio, Dim.NONE, "mass ratio m2 / (m1 + m2)")

    def jacobi_constant(self, xp, x, mass_ratio=None):
        """Jacobi constant ``2 U - v^2`` of a Cartesian synodic state."""
        mu = self.mass_ratio if mass_ratio is None else mass_ratio
        r1 = xp.sqrt((x[0] + mu) ** 2 + x[1] ** 2 + x[2] ** 2)
        r2 = xp.sqrt((x[0] - 1 + mu) ** 2 + x[1] ** 2 + x[2] ** 2)
        U = 0.5 * (x[0] ** 2 + x[1] ** 2) + (1 - mu) / r1 + mu / r2
        return 2 * U - (x[3] ** 2 + x[4] ** 2 + x[5] ** 2)


class CR3BP(_SynodicBase, Dynamics):
    """Circular restricted three-body problem in the rotating frame.

    Parameters
    ----------
    mass_ratio : float
        Default of the runtime parameter ``mass_ratio``; Earth-Moon.
    controlled : bool
        Add a nondimensional control acceleration ``(ux, uy, uz)``.
    """

    def __init__(self, mass_ratio=None, controlled=False):
        self.mass_ratio = EARTH_MOON.mass_ratio if mass_ratio is None else float(mass_ratio)
        self.states = _POS + _VEL
        self.controls = self._controls(controlled)

    def own_parameters(self):
        return (self._mu_param(),)

    def __repr__(self):
        return f"CR3BP(mass_ratio={self.mass_ratio:.9g})"

    def gravity(self, xp, t, x, p):
        mu = p["mass_ratio"]
        d1 = xp.stack([x[0] + mu, x[1], x[2]])
        d2 = xp.stack([x[0] - 1 + mu, x[1], x[2]])
        return -(1 - mu) * d1 / xp.norm(d1) ** 3 - mu * d2 / xp.norm(d2) ** 3

    def rhs(self, xp, t, x, u, p):
        g = self.gravity(xp, t, x, p)
        a = xp.stack([2 * x[4] + x[0] + g[0], -2 * x[3] + x[1] + g[1], g[2]])
        if self.nu:
            a = a + u
        return xp.concatenate([x[3:6], a])


class BCR4BP(CR3BP):
    """Bicircular restricted four-body problem: CR3BP plus the Sun on a
    circular orbit in the Earth-Moon plane (Simo et al. 1995).

    Parameters
    ----------
    sun_mass, sun_phase : float
        Defaults of the runtime parameters ``sun_mass`` (nondimensional) and
        ``sun_phase`` (Sun angle at ``t = 0`` [rad], often a design variable).
    sun_distance, sun_rate : float
        Nondimensional Sun distance from the barycentre and angular rate in
        the rotating frame (defaults: the usual Earth-Moon values).
    """

    def __init__(self, mass_ratio=None, controlled=False, sun_mass=328900.5614, sun_distance=388.811143,
                 sun_rate=-0.925195985, sun_phase=0.0):
        super().__init__(mass_ratio, controlled)
        self.ms, self.a_s, self.w_s, self.th0 = float(sun_mass), float(sun_distance), float(sun_rate), float(sun_phase)

    def own_parameters(self):
        return (self._mu_param(), Parameter("sun_mass", self.ms, Dim.NONE, "nondimensional Sun mass"),
                Parameter("sun_phase", self.th0, Dim.NONE, "Sun angle at t = 0 [rad]"))

    def __repr__(self):
        return f"BCR4BP(mass_ratio={self.mass_ratio:.9g})"

    def sun_position(self, xp, t, p):
        th = p["sun_phase"] + self.w_s * t
        return xp.stack([self.a_s * xp.cos(th), self.a_s * xp.sin(th), 0.0])

    def gravity(self, xp, t, x, p):
        s = self.sun_position(xp, t, p)
        d = xp.stack([x[0], x[1], x[2]]) - s
        ms = p["sun_mass"]
        return super().gravity(xp, t, x, p) - ms * d / xp.norm(d) ** 3 - ms * s / self.a_s ** 3


class CR3BPHamiltonian(_SynodicBase, HamiltonianSystem):
    """CR3BP in canonical rotating coordinates ``q = (x, y, z)``,
    ``p = (vx - y, vy + x, vz)``:

    ``H = |p|^2 / 2 + p_x y - p_y x - (1 - mu) / r1 - mu / r2`` (``mu`` the mass ratio)

    The equations of motion are derived from ``H`` (AD for JAX/CasADi,
    :meth:`hamiltonian_gradient` for NumPy).  ``H = -C / 2`` with ``C`` the
    Jacobi constant.  Controls are Cartesian accelerations in the rotating
    frame, entering as generalized forces.
    """

    coordinates = _POS
    momenta = (Variable("px"), Variable("py"), Variable("pz"))

    def __init__(self, mass_ratio=None, controlled=False):
        self.mass_ratio = EARTH_MOON.mass_ratio if mass_ratio is None else float(mass_ratio)
        self.controls = self._controls(controlled)

    def own_parameters(self):
        return (self._mu_param(),)

    def __repr__(self):
        return f"CR3BPHamiltonian(mass_ratio={self.mass_ratio:.9g})"

    def _r12(self, xp, q, mu):
        r1 = xp.sqrt((q[0] + mu) ** 2 + q[1] ** 2 + q[2] ** 2)
        r2 = xp.sqrt((q[0] - 1 + mu) ** 2 + q[1] ** 2 + q[2] ** 2)
        return r1, r2

    def hamiltonian(self, xp, t, q, p, params):
        mu = params["mass_ratio"]
        r1, r2 = self._r12(xp, q, mu)
        return (0.5 * (p[0] ** 2 + p[1] ** 2 + p[2] ** 2) + p[0] * q[1] - p[1] * q[0]
                - (1 - mu) / r1 - mu / r2)

    def hamiltonian_gradient(self, xp, t, q, p, params):
        if xp.name != "numpy":
            return None      # exercise AD on the symbolic/traced backends
        mu = params["mass_ratio"]
        r1, r2 = self._r12(xp, q, mu)
        k1, k2 = (1 - mu) / r1 ** 3, mu / r2 ** 3
        dq = xp.stack([-p[1] + k1 * (q[0] + mu) + k2 * (q[0] - 1 + mu),
                       p[0] + k1 * q[1] + k2 * q[1],
                       k1 * q[2] + k2 * q[2]])
        dp = xp.stack([p[0] + q[1], p[1] - q[0], p[2]])
        return dq, dp

    def generalized_force(self, xp, t, q, p, u, params):
        return u if self.nu else None

    @staticmethod
    def from_cartesian(x):
        x = np.asarray(x, dtype=float)
        return np.array([x[0], x[1], x[2], x[3] - x[1], x[4] + x[0], x[5]])

    @staticmethod
    def to_cartesian(z):
        z = np.asarray(z, dtype=float)
        return np.array([z[0], z[1], z[2], z[3] + z[1], z[4] - z[0], z[5]])


def _synodic_frame(moon_r, moon_v, moon_a=None):
    """Axes (rows) of the Earth-Moon rotating frame and its angular velocity.

    The frame rotates about z at ``|h| / r^2``; the orbit plane itself turns
    about x at ``r (a . z) / |h|``, which needs the Moon's acceleration
    (omitted, a ~1e-4 relative effect, if ``moon_a`` is None)."""
    xh = moon_r / np.linalg.norm(moon_r)
    h = np.cross(moon_r, moon_v)
    hn = np.linalg.norm(h)
    zh = h / hn
    C = np.array([xh, np.cross(zh, xh), zh])
    w = hn / (moon_r @ moon_r) * zh
    if moon_a is not None:
        w = w + np.linalg.norm(moon_r) * (np.asarray(moon_a, float) @ zh) / hn * xh
    return C, w


def synodic_from_inertial(r, v, moon_r, moon_v, moon_a=None, units=None):
    """Geocentric inertial state [m, m/s] -> nondimensional Earth-Moon
    rotating-frame state, using the instantaneous Moon state, e.g. from
    ``SpkBody("moon")``'s ``position_numpy``, ``velocity_numpy`` and
    ``acceleration_numpy``.  The frame follows the instantaneous Earth-Moon
    line and orbit plane; lengths use the constant ``units.length`` so the real
    Moon wanders around ``(1 - mass_ratio, 0, 0)``.  Pass ``moon_a`` for exact
    velocities (it supplies the rotation of the orbit plane).
    """
    units = EARTH_MOON if units is None else units
    r, v, moon_r, moon_v = (np.asarray(a, float) for a in (r, v, moon_r, moon_v))
    C, w = _synodic_frame(moon_r, moon_v, moon_a)
    rb, vb = units.mass_ratio * moon_r, units.mass_ratio * moon_v          # barycentre, geocentric
    d = r - rb
    pos = C @ d / units.length
    vel = C @ (v - vb - np.cross(w, d)) / units.velocity
    return np.concatenate([pos, vel])


def inertial_from_synodic(x, moon_r, moon_v, moon_a=None, units=None):
    """Inverse of :func:`synodic_from_inertial`: returns geocentric ``(r, v)``."""
    units = EARTH_MOON if units is None else units
    x, moon_r, moon_v = (np.asarray(a, float) for a in (x, moon_r, moon_v))
    C, w = _synodic_frame(moon_r, moon_v, moon_a)
    rb, vb = units.mass_ratio * moon_r, units.mass_ratio * moon_v
    d = C.T @ (x[:3] * units.length)
    return rb + d, vb + C.T @ (x[3:] * units.velocity) + np.cross(w, d)
