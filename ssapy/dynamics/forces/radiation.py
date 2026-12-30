"""Solar and Earth radiation pressure."""

from ...constants import EARTH_RADIUS
from ..core import Component, Dim, Parameter
from ..data.ephemeris import AnalyticSun, PositionSource
from .base import Force

__all__ = ["SolarRadiationPressure", "EarthRadiationPressure", "CylindricalShadow",
           "SmoothCylindricalShadow", "NoShadow"]

P0 = 4.56e-6                     # solar radiation pressure at 1 AU [N/m^2], MG (3.69)
AU2 = 2.2379522708536898e22      # 1 AU squared [m^2]
C_LIGHT = 299792458.0


def _area_mass_params(defaults, coef):
    return (Parameter(coef, defaults.get(coef), Dim.NONE, "radiation pressure coefficient"),
            Parameter("area", defaults.get("area"), Dim.AREA, "cross-section area [m^2]"),
            Parameter("mass", defaults.get("mass"), Dim.MASS, "spacecraft mass [kg]"))


class Shadow(Component):
    """Illuminated fraction of the satellite, ``factor(xp, r, s) in [0, 1]``."""

    def factor(self, xp, r, s):
        raise NotImplementedError


class NoShadow(Shadow):
    def factor(self, xp, r, s):
        return 1.0

    def __repr__(self):
        return "NoShadow()"


class CylindricalShadow(Shadow):
    """Earth's shadow as a cylinder, as :class:`ssapy.accel.AccelSolRad`:
    zero when behind the Earth and within one Earth radius of the axis.
    Discontinuous at the shadow boundary (``smooth = False``)."""

    smooth = False

    def factor(self, xp, r, s):
        shat = s / xp.norm(s)
        axial = xp.dot(r, shat)
        perp = xp.norm(r - axial * shat)
        return xp.where((axial < 0) * (perp <= EARTH_RADIUS) > 0, 0.0, 1.0)

    def __repr__(self):
        return "CylindricalShadow()"


class SmoothCylindricalShadow(Shadow):
    """Cylindrical shadow with logistic edges of ``width`` metres (both the
    cylinder wall and the terminator plane).  Smooth; converges to
    :class:`CylindricalShadow` as ``width -> 0``.  A few km roughly mimics
    the penumbra in LEO."""

    def __init__(self, width=5e3):
        self.width = float(width)

    def factor(self, xp, r, s):
        shat = s / xp.norm(s)
        axial = xp.dot(r, shat)
        perp = xp.norm(r - axial * shat)
        behind = 0.5 * (1 - xp.tanh(axial / self.width))
        inside = 0.5 * (1 - xp.tanh((perp - EARTH_RADIUS) / self.width))
        return 1.0 - behind * inside

    def __repr__(self):
        return f"SmoothCylindricalShadow(width={self.width:g})"


class SolarRadiationPressure(Force):
    """Cannonball solar radiation pressure, as :class:`ssapy.accel.AccelSolRad`.

    Parameters ``CR``, ``area`` [m^2], ``mass`` [kg] are runtime parameters;
    keyword arguments set their defaults.

    Parameters
    ----------
    sun : PositionSource
        Default :class:`AnalyticSun` (SSAPy's choice).
    shadow : Shadow
        :class:`CylindricalShadow` (default, exact SSAPy behaviour),
        :class:`SmoothCylindricalShadow` (for optimisation) or :class:`NoShadow`.
    """

    component_attrs = ("sun", "shadow")

    def __init__(self, sun=None, shadow=None, **defaults):
        self.sun = AnalyticSun() if sun is None else sun
        self.shadow = CylindricalShadow() if shadow is None else shadow
        if not isinstance(self.sun, PositionSource) or not isinstance(self.shadow, Shadow):
            raise TypeError("sun must be a PositionSource and shadow a Shadow")
        self.defaults = defaults

    def own_parameters(self):
        return _area_mass_params(self.defaults, "CR")

    def accel(self, xp, t, r, v, ctx):
        s = self.sun.position(xp, t)
        rr = r - s
        k = P0 * ctx.p["CR"] * ctx.p["area"] / ctx.p["mass"] * AU2
        return self.shadow.factor(xp, r, s) * k * rr / xp.norm(rr) ** 3

    def __repr__(self):
        return f"SolarRadiationPressure(shadow={self.shadow!r})"


class EarthRadiationPressure(Force):
    """Earth albedo + infrared pressure, as :class:`ssapy.accel.AccelEarthRad`:
    ``(459 k + 230) W/m^2`` at the surface, ``k`` the illuminated fraction seen
    from the satellite.  Smooth above the Earth's surface.

    Parameters ``CR``, ``area``, ``mass``; keyword arguments set defaults.
    """

    component_attrs = ("sun",)

    def __init__(self, sun=None, **defaults):
        self.sun = AnalyticSun() if sun is None else sun
        self.defaults = defaults

    def own_parameters(self):
        return _area_mass_params(self.defaults, "CR")

    def accel(self, xp, t, r, v, ctx):
        s = self.sun.position(xp, t)
        d_sun = xp.norm(s)
        normr = xp.norm(r)
        # Below the surface SSAPy evaluates at the surface along r.
        scale = xp.where(normr < EARTH_RADIUS, EARTH_RADIUS / normr, 1.0)
        r = r * scale
        normr = normr * scale
        dss = xp.norm(s - r)
        cosi = (d_sun ** 2 + normr ** 2 - dss ** 2) / (2 * d_sun * normr)
        k = (1 + cosi) / 2
        pressure = (459 * k + 230) / C_LIGHT * EARTH_RADIUS ** 2 / normr ** 3
        return pressure * ctx.p["CR"] * ctx.p["area"] / ctx.p["mass"] * r

    def __repr__(self):
        return "EarthRadiationPressure()"
