"""Time-dependent data for :mod:`ssapy.dynamics`: ephemerides, orientation,
atmosphere tables.  Every time-dependent source is bound to a
:class:`~ssapy.dynamics.TimeSpan` and represented as piecewise Chebyshev
series, either ``Exact()`` (native kernel segments) or ``Smooth(tol)``.
"""
from .chebyshev import Exact, Smooth, ChebyshevSeries, fit_chebyshev  # noqa: F401
from .ephemeris import PositionSource, SpkBody, AnalyticSun, AnalyticMoon, Origin  # noqa: F401
from .orientation import OrientationSource, FixedOrientation, EarthOrientation, MoonOrientation  # noqa: F401
from .atmosphere import Atmosphere, HarrisPriester, HarrisPriesterSmooth, geodetic_height  # noqa: F401
