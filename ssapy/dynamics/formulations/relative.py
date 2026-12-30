"""Relative motion of a deputy with respect to a chief.

Local frame convention (Hill / LVLH): x radial (outward), y along-track,
z cross-track (along the chief's orbit normal).

* :class:`ClohessyWiltshire` -- linearised, circular chief.
* :class:`RelativeTwoBodyLVLH` -- exact two-body relative motion in the
  rotating LVLH frame, elliptic chief (chief radius, radial rate and angular
  rate are states).
* :class:`RelativePerturbed` -- chief inertial state plus deputy offset in
  inertial axes, with *any* SSAPy force list applied to both bodies.  Exact,
  well scaled (offsets are small numbers) and reuses every force model.
"""

import numpy as np

from ...constants import EARTH_MU
from ..core import Dim, Dynamics, Parameter, Variable
from ..forces.base import ForceSum, central_parameter

__all__ = ["ClohessyWiltshire", "RelativeTwoBodyLVLH", "RelativePerturbed", "lvlh_from_inertial", "inertial_from_lvlh"]

_REL = (Variable("x", Dim.LENGTH), Variable("y", Dim.LENGTH), Variable("z", Dim.LENGTH),
        Variable("vx", Dim.VELOCITY), Variable("vy", Dim.VELOCITY), Variable("vz", Dim.VELOCITY))


def _lvlh_controls(controlled, prefix="u"):
    if not controlled:
        return ()
    return tuple(Variable(f"{prefix}{a}", Dim.ACCELERATION, "LVLH control acceleration") for a in "xyz")


class ClohessyWiltshire(Dynamics):
    """Hill-Clohessy-Wiltshire equations for a circular chief.  ``n`` [rad/s]
    is the default of the runtime parameter ``n`` (mean motion).  Optional
    LVLH control acceleration ``(ux, uy, uz)``."""

    def __init__(self, n, controlled=False):
        self.n = float(n)
        self.states = _REL
        self.controls = _lvlh_controls(controlled)

    def own_parameters(self):
        return (Parameter("n", self.n, Dim(0, -1, 0), "chief mean motion [rad/s]"),)

    @classmethod
    def from_radius(cls, radius, mu=EARTH_MU, **kw):
        return cls(np.sqrt(mu / radius ** 3), **kw)

    def __repr__(self):
        return f"ClohessyWiltshire(n={self.n:.6g})"

    def rhs(self, xp, t, x, u, p):
        n = p["n"]
        a = xp.stack([3 * n * n * x[0] + 2 * n * x[4], -2 * n * x[3], -n * n * x[2]])
        if self.nu:
            a = a + u
        return xp.concatenate([x[3:6], a])


class RelativeTwoBodyLVLH(Dynamics):
    """Nonlinear two-body relative motion in the rotating LVLH frame.

    States: chief ``(rc, rc_dot, theta_dot)`` then deputy LVLH position and
    velocity.  Exact for Keplerian chief and deputy, any eccentricity.
    """

    def __init__(self, central="earth", mu=None, controlled=False):
        self.mu_name, self.mu = central_parameter(central, mu)
        self.states = (Variable("rc", Dim.LENGTH), Variable("rc_dot", Dim.VELOCITY),
                       Variable("theta_dot", Dim(0, -1, 0))) + _REL
        self.controls = _lvlh_controls(controlled)

    def own_parameters(self):
        return (Parameter(self.mu_name, self.mu, Dim.GM, "central body gravitational parameter"),)

    def __repr__(self):
        return "RelativeTwoBodyLVLH()"

    def rhs(self, xp, t, s, u, p):
        mu = p[self.mu_name]
        rc, rcd, thd = s[0], s[1], s[2]
        x, y, z, vx, vy, vz = (s[i] for i in range(3, 9))
        thdd = -2 * rcd * thd / rc
        rd3 = ((rc + x) ** 2 + y ** 2 + z ** 2) ** 1.5
        ax = 2 * thd * vy + thdd * y + thd ** 2 * x - mu * (rc + x) / rd3 + mu / rc ** 2
        ay = -2 * thd * vx - thdd * x + thd ** 2 * y - mu * y / rd3
        az = -mu * z / rd3
        a = xp.stack([ax, ay, az])
        if self.nu:
            a = a + u
        return xp.concatenate([xp.stack([rcd, rc * thd ** 2 - mu / rc ** 2, thdd]), xp.stack([vx, vy, vz]), a])

    @staticmethod
    def chief_state(r, v):
        """``(rc, rc_dot, theta_dot)`` from a chief inertial state."""
        r, v = np.asarray(r, float), np.asarray(v, float)
        rn = np.linalg.norm(r)
        return np.array([rn, r @ v / rn, np.linalg.norm(np.cross(r, v)) / rn ** 2])


class RelativePerturbed(Dynamics):
    """Chief inertial state plus deputy offset, both under the same forces.

    States: chief ``(x, y, z, vx, vy, vz)`` and deputy offset
    ``(dx, dy, dz, dvx, dvy, dvz)`` in inertial axes.

    Parameters
    ----------
    forces : list of Force
        Perturbations acting on both bodies (no controls).
    deputy_forces : list of Force
        Acting on the deputy only, e.g. ``ControlAcceleration("rtn")``.
    central, mu :
        Central body and default of its GM parameter ``mu_<central>``.
    """

    component_attrs = ("common", "deputy")

    def __init__(self, forces=(), deputy_forces=(), central="earth", mu=None):
        self.common, self.deputy = ForceSum(forces), ForceSum(deputy_forces)
        if self.common.controls:
            raise ValueError("controlled forces must go in deputy_forces")
        self.mu_name, self.mu = central_parameter(central, mu)
        chief = (Variable("x", Dim.LENGTH), Variable("y", Dim.LENGTH), Variable("z", Dim.LENGTH),
                 Variable("vx", Dim.VELOCITY), Variable("vy", Dim.VELOCITY), Variable("vz", Dim.VELOCITY))
        self.states = chief + tuple(Variable("d" + v.name, v.dim) for v in chief)
        self.controls = self.deputy.controls

    @property
    def forces(self):
        return self.common.forces

    @property
    def deputy_forces(self):
        return self.deputy.forces

    def own_parameters(self):
        return (Parameter(self.mu_name, self.mu, Dim.GM, "central body gravitational parameter"),)

    def __repr__(self):
        return f"RelativePerturbed(forces={self.forces!r}, deputy_forces={self.deputy_forces!r})"

    def rhs(self, xp, t, s, u, p):
        mu = p[self.mu_name]
        rc, vc = s[0:3], s[3:6]
        dr, dv = s[6:9], s[9:12]
        rd, vd = rc + dr, vc + dv
        ctx = self.deputy.context(p, u)
        ac = self.common.accel(xp, t, rc, vc, ctx)
        ad = self.common.accel(xp, t, rd, vd, ctx) + self.deputy.accel(xp, t, rd, vd, ctx)
        g_c = -mu * rc / xp.norm(rc) ** 3
        g_d = -mu * rd / xp.norm(rd) ** 3
        return xp.concatenate([vc, g_c + ac, dv, (g_d - g_c) + (ad - ac)])


def _lvlh_axes(r, v):
    xh = r / np.linalg.norm(r)
    h = np.cross(r, v)
    zh = h / np.linalg.norm(h)
    return np.array([xh, np.cross(zh, xh), zh]), h


def lvlh_from_inertial(rc, vc, rd, vd):
    """Deputy position/velocity in the chief's rotating LVLH frame (NumPy)."""
    rc, vc, rd, vd = (np.asarray(a, float) for a in (rc, vc, rd, vd))
    C, h = _lvlh_axes(rc, vc)
    w = np.array([0.0, 0.0, np.linalg.norm(h) / (rc @ rc)])
    rho = C @ (rd - rc)
    return rho, C @ (vd - vc) - np.cross(w, rho)


def inertial_from_lvlh(rc, vc, rho, rho_dot):
    """Inverse of :func:`lvlh_from_inertial`."""
    rc, vc, rho, rho_dot = (np.asarray(a, float) for a in (rc, vc, rho, rho_dot))
    C, h = _lvlh_axes(rc, vc)
    w = np.array([0.0, 0.0, np.linalg.norm(h) / (rc @ rc)])
    return rc + C.T @ rho, vc + C.T @ (rho_dot + np.cross(w, rho))
