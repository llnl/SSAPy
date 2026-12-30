"""Atmospheric drag."""

from ..core import Dim, Parameter
from ..data.atmosphere import Atmosphere, HarrisPriester
from ..data.ephemeris import AnalyticSun
from ..data.orientation import EarthOrientation
from .base import Force

__all__ = ["AtmosphericDrag"]

EARTH_ROTATION_RATE = 7.2921159e-5   # rad/s, MG (3.98), as ssapy.accel.AccelDrag


class AtmosphericDrag(Force):
    """Drag ``-1/2 CD A/m rho |v_rel| v_rel``, as :class:`ssapy.accel.AccelDrag`
    (atmosphere co-rotating in the true-of-date frame).

    Parameters ``CD``, ``area`` [m^2], ``mass`` [kg]; keyword arguments set
    their defaults.

    Parameters
    ----------
    atmosphere : Atmosphere
        :class:`HarrisPriester` (default, exact SSAPy model) or
        :class:`HarrisPriesterSmooth` (for optimisation).
    orientation : EarthOrientation
        Source of the precession-nutation (true-of-date) matrix.
    sun : PositionSource
        Default :class:`AnalyticSun`, as SSAPy.
    """

    component_attrs = ("atmosphere", "orientation", "sun")

    def __init__(self, atmosphere=None, orientation=None, sun=None, **defaults):
        self.atmosphere = HarrisPriester() if atmosphere is None else atmosphere
        self.orientation = EarthOrientation() if orientation is None else orientation
        self.sun = AnalyticSun() if sun is None else sun
        if not isinstance(self.atmosphere, Atmosphere):
            raise TypeError("atmosphere must be an Atmosphere")
        self.defaults = defaults

    def own_parameters(self):
        d = self.defaults
        return (Parameter("CD", d.get("CD"), Dim.NONE, "drag coefficient"),
                Parameter("area", d.get("area"), Dim.AREA, "cross-section area [m^2]"),
                Parameter("mass", d.get("mass"), Dim.MASS, "spacecraft mass [kg]"))

    def accel(self, xp, t, r, v, ctx):
        T = self.orientation.precession_nutation(xp, t)
        r_tod = xp.matmul(T, r)
        v_tod = xp.matmul(T, v)
        s_tod = xp.matmul(T, self.sun.position(xp, t))
        w = EARTH_ROTATION_RATE
        v_rel = v_tod - xp.stack([-w * r_tod[1], w * r_tod[0], 0.0])
        rho = self.atmosphere.density(xp, r_tod, s_tod)
        a_tod = -0.5 * ctx.p["CD"] * ctx.p["area"] / ctx.p["mass"] * rho * v_rel * xp.norm(v_rel)
        return xp.matmul(xp.transpose(T), a_tod)

    def __repr__(self):
        return f"AtmosphericDrag({self.atmosphere!r})"
