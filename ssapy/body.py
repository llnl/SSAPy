"""
Classes representing celestial bodies.
"""

import math
import os

import erfa
import numpy as np
from .utils import _gpsToTT, iers_interp as _iers_interp
from .constants import EARTH_MU, EARTH_RADIUS, MOON_MU, SUN_MU, MERCURY_MU, VENUS_MU, MARS_MU, JUPITER_MU, SATURN_MU, URANUS_MU, NEPTUNE_MU, MERCURY_RADIUS, VENUS_RADIUS, MARS_RADIUS, JUPITER_RADIUS, SATURN_RADIUS, URANUS_RADIUS, NEPTUNE_RADIUS
from .gravity import HarmonicCoefficients as _HarmonicCoefficients


def _close_if_possible(obj):
    close = getattr(obj, "close", None)
    if close is not None:
        close()


def _planetary_ephemeris_path(family=None):
    """Path of the shipped kernel of the selected planetary ephemeris."""
    from .ephemeris import PlanetaryEphemeris
    return PlanetaryEphemeris(family).shipped_path()


# --------------------------------------------------------------------------
# Fast Chebyshev evaluation of the shipped SPK / PCK kernels
# --------------------------------------------------------------------------
# JPL SPK (type 2) and PCK (type 2) segments are uniform piecewise Chebyshev
# polynomials. jplephem evaluates them with a Python/NumPy Clenshaw recurrence
# that costs ~70 us per Moon lookup. The tables below read the same segments
# once and evaluate them with a short scalar recurrence (one time) or a
# vectorized basis-matrix product (many times). Results agree with jplephem
# to rounding of the polynomial sum; see tests/test_fast_ephemeris.py.

_METHODS = ("chebyshev", "jplephem")

# Seconds from the MJD origin to J2000 (MJD 51544.5). Times are mapped GPS -> MJD(TT) -> seconds
# exactly as the jplephem path does (TT treated as TDB, ``(2400000.5 - 2451545.0 + mjd) * 86400``),
# including its ~1 us rounding of ``mjd * 86400``, so both methods see the same epoch and
# agree to the rounding of the polynomial sum rather than to the (position-dependent) time rounding.
_MJD_J2000_SECONDS = 51544.5 * 86400.0

# Largest number of times evaluated in one vectorized block (bounds temporaries).
_CHUNK = 1 << 15

_TABLE_CACHE = {}


def _resolve_method(method):
    """Validate an ephemeris method, defaulting from ``SSAPY_EPHEMERIS_METHOD``."""
    if method is None:
        method = os.environ.get("SSAPY_EPHEMERIS_METHOD", "chebyshev")
    method = str(method).lower()
    if method not in _METHODS:
        raise ValueError(f"Unknown ephemeris method {method!r}; choose from {list(_METHODS)}")
    return method


class _ChebTable:
    """Uniform piecewise Chebyshev coefficients of one SPK/PCK segment.

    Parameters
    ----------
    init, intlen : float
        Segment start (seconds past J2000) and the length of each record.
    coef : `numpy.ndarray`
        Coefficients, shape ``(n, ncoef, 3)``, increasing degree.
    clenshaw : bool
        Evaluate as jplephem's PCK segments do (same operations in the same order,
        so values match it bit for bit): the Clenshaw recurrence and one rounded
        subtraction for the time from the segment start, instead of the exact
        offset and Chebyshev basis product used for SPK. Needed for the lunar
        libration angles: the third is ~4e4 rad, where one rounding difference
        is already 7e-12 rad.
    """

    def __init__(self, init, intlen, coef, clenshaw=False):
        self.clenshaw = clenshaw
        self.intlen = float(intlen)
        self.coef = np.ascontiguousarray(coef, dtype=float)
        self.n, self.ncoef, _ = self.coef.shape
        # Segment start in the units of ``_mjd_seconds`` (seconds from the MJD origin). Segment
        # starts are whole seconds, so ``q - (base + k * intlen)`` is formed without
        # cancellation error.
        self.base = float(init) + _MJD_J2000_SECONDS
        self.lo = self.base
        self.hi = self.base + self.n * self.intlen

    def _record(self, q):
        """Record index and (-1, 1) argument for times ``q`` (array, ``_mjd_seconds``)."""
        if self.clenshaw:  # jplephem PCK: one rounded subtraction, then divmod
            seconds = q - self.base
            k = np.clip(np.floor(seconds / self.intlen), 0, self.n - 1)
            offset = seconds - k * self.intlen
        else:
            k = np.clip(np.floor((q - self.base) / self.intlen), 0, self.n - 1)
            offset = q - (self.base + k * self.intlen)
        return k.astype(np.intp), 2.0 * offset / self.intlen - 1.0

    def evaluate_scalar(self, q):
        """Value at one time ``q`` (float, ``_mjd_seconds``), shape (3,)."""
        seconds = q - self.base
        k = int(math.floor(seconds / self.intlen))
        k = 0 if k < 0 else (self.n - 1 if k >= self.n else k)
        offset = seconds - k * self.intlen if self.clenshaw else q - (self.base + k * self.intlen)
        s = 2.0 * offset / self.intlen - 1.0
        s2 = 2.0 * s
        if self.clenshaw:
            rows = self.coef[k].tolist()
            w0 = [0.0] * 3
            w1 = [0.0] * 3
            for row in rows[:0:-1]:
                w2 = w1
                w1 = w0
                w0 = [row[c] + (s2 * w1[c] - w2[c]) for c in range(3)]
            return np.array([rows[0][c] + (s * w0[c] - w1[c]) for c in range(3)])
        basis = [1.0, s]
        for j in range(2, self.ncoef):
            basis.append(s2 * basis[j - 1] - basis[j - 2])
        return np.dot(basis[:self.ncoef], self.coef[k])

    def evaluate(self, t):
        """Values at times ``t`` (1-D array, ``_mjd_seconds``), shape (3, len(t))."""
        out = np.empty((3, t.size))
        for start in range(0, t.size, _CHUNK):
            tt = t[start:start + _CHUNK]
            k, s = self._record(tt)
            if self.clenshaw:
                coef = self.coef[k]
                s2 = (2.0 * s)[:, None]
                s = s[:, None]
                w0 = w1 = 0.0
                for j in range(self.ncoef - 1, 0, -1):
                    w0, w1 = coef[:, j] + (s2 * w0 - w1), w0
                out[:, start:start + tt.size] = (coef[:, 0] + (s * w0 - w1)).T
                continue
            basis = np.empty((tt.size, self.ncoef))
            basis[:, 0] = 1.0
            if self.ncoef > 1:
                basis[:, 1] = s
            s2 = 2.0 * s
            for j in range(2, self.ncoef):
                basis[:, j] = s2 * basis[:, j - 1] - basis[:, j - 2]
            out[:, start:start + tt.size] = np.einsum("mj,mjc->cm", basis, self.coef[k])
        return out


class _ChebChain:
    """Signed sum of :class:`_ChebTable` objects, evaluated as the legacy path sums them."""

    def __init__(self, tables, signs):
        self.tables = tables
        self.signs = signs
        self.lo = max(table.lo for table in tables)
        self.hi = min(table.hi for table in tables)

    def covers(self, t):
        return (t >= self.lo) & (t <= self.hi)

    def evaluate_scalar(self, t):
        total = 0.0
        for sign, table in zip(self.signs, self.tables):
            total = total + sign * table.evaluate_scalar(t)
        return total

    def evaluate(self, t):
        total = 0.0
        for sign, table in zip(self.signs, self.tables):
            total = total + sign * table.evaluate(t)
        return total


def _spk_chain(path, chain):
    """Cached :class:`_ChebChain` of an SPK ``(center, target, sign)`` chain, in km."""
    key = ("spk", os.path.abspath(path), tuple(chain))
    if key not in _TABLE_CACHE:
        from jplephem.spk import SPK

        tables = []
        kernel = SPK.open(path)
        try:
            for center, target, _ in chain:
                seg = kernel[center, target]
                init, intlen = float(seg._data[0]), float(seg._data[1])
                _, _, coef = seg.load_array()  # (3, n, ncoef), increasing degree
                tables.append(_ChebTable(init, intlen, np.transpose(coef, (1, 2, 0))))
        finally:
            kernel.close()
        _TABLE_CACHE[key] = _ChebChain(tables, [float(sign) for _, _, sign in chain])
    return _TABLE_CACHE[key]


def _pck_chain(path):
    """Cached single-table :class:`_ChebChain` of the first PCK segment (radians)."""
    key = ("pck", os.path.abspath(path))
    if key not in _TABLE_CACHE:
        from jplephem.pck import PCK

        kernel = PCK.open(path)
        try:
            init, intlen, coef = kernel.segments[0]._load()  # (ncoef, 3, n), decreasing degree
            coef = np.array(coef[::-1])
        finally:
            kernel.close()
        _TABLE_CACHE[key] = _ChebChain([_ChebTable(init, intlen, np.transpose(coef, (2, 0, 1)), clenshaw=True)], [1.0])
    return _TABLE_CACHE[key]


def _mjd_seconds(t):
    """Seconds (float or float array) that jplephem derives from GPS time(s) ``t``.

    ``t`` may be a float, array or astropy Time. The value is ``MJD(TT) * 86400``,
    as jplephem forms it from ``_gpsToTT(t)``; segment starts are measured from the
    same origin (see ``_ChebTable``).
    """
    if hasattr(t, "gps"):
        t = t.gps
    return (44244.0 + (np.asarray(t, dtype=float) + 51.184) / 86400) * 86400.0


class _KernelBacked:
    # Instances built without __init__ (tests, subclasses) use the jplephem path.
    method = "jplephem"
    _ephemeris = None
    _kernel_path = None

    def _fast_positions(self, chain, t):
        """Position in metres of an SPK chain at GPS time(s) ``t`` by Chebyshev
        evaluation of the shipped kernel, delegating epochs it does not cover to
        the jplephem path (longer kernels, download warnings)."""
        cheb = _spk_chain(self._kernel_path, chain)
        q = _mjd_seconds(t)
        if q.ndim == 0:
            qf = float(q)
            if cheb.lo <= qf <= cheb.hi:
                return cheb.evaluate_scalar(qf) * 1e3
            return self._positions(chain, _gpsToTT(t)) * 1e3
        flat = q.ravel()
        inside = cheb.covers(flat)
        if inside.all():
            out = cheb.evaluate(flat)
        else:
            tt = _gpsToTT(np.asarray(t.gps if hasattr(t, "gps") else t, dtype=float)).ravel()
            out = np.empty((3, flat.size))
            if inside.any():
                out[:, inside] = cheb.evaluate(flat[inside])
            outside = ~inside
            out[:, outside] = self._positions(chain, tt[outside]).reshape(3, -1)
        return out.reshape((3,) + q.shape) * 1e3

    def _positions(self, chain, mjd_tt):
        """Sum of SPK segment chains at TT/TDB MJDs, in km, choosing a longer
        kernel of the selected ephemeris for epochs the shipped one lacks."""
        if self._ephemeris is None:
            from .ephemeris import PlanetaryEphemeris
            self._ephemeris = PlanetaryEphemeris()
        return self._ephemeris.compute(chain, 2400000.5, mjd_tt, self.kernel)

    def close(self):
        kernel = getattr(self, "kernel", None)
        if kernel is not None:
            _close_if_possible(kernel)
            self.kernel = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class EarthOrientation:
    """Orientation of earth in GCRF.  This is a callable class that returns the
    orientation matrix at a given time.

    Parameters
    ----------
    recalc_threshold : float
        Seconds after which the precession-nutation matrix and UT1 - TT are
        recomputed; Earth rotation itself is evaluated at every call. Default
        1 hour, which bounds the frame error at 0.003 arcsec. The previous
        30-day default let the frame drift 1.0 arcsec in a week and 5.1 arcsec
        in 29 days (172 m at 7000 km, 1 km at GEO).

    """
    def __init__(self, recalc_threshold=3600.0):
        self.recalc_threshold = recalc_threshold
        self._t = None

    def __call__(self, t, _E=None):
        """Return the orientation matrix at time t.

        Parameters
        ----------
        t : float
            Time in GPS seconds.

        Returns
        -------
        E : `numpy.ndarray`
            Orientation matrix at time t.
        """
        if _E is None:
            mjd_tt = _gpsToTT(t)
            if self._t is None or np.abs(t - self._t) > self.recalc_threshold:
                self._t = t
                self._dut1, _, _ = _iers_interp(t)
                self._T = erfa.pnm80(2400000.5, mjd_tt)
            gst = erfa.gst94(2400000.5, mjd_tt + self._dut1)
            _E = erfa.rxr(erfa.rv2m([0, 0, gst]), self._T)
        return _E


class MoonOrientation(_KernelBacked):
    """Orientation of moon in GCRF.  This is a callable class that returns the
    orientation matrix at a given time.

    Parameters
    ----------
    method : {"chebyshev", "jplephem"}, optional
        ``"chebyshev"`` (default) evaluates the kernel's Chebyshev records
        directly with NumPy, much faster than ``"jplephem"`` and equal to it to
        rounding; ``"jplephem"`` calls the jplephem segment. Default can be set
        with the ``SSAPY_EPHEMERIS_METHOD`` environment variable.
    """
    def __init__(self, method=None):
        from jplephem.pck import PCK
        from .utils import find_file

        self.method = _resolve_method(method)
        fn = find_file("moon_pa_de440_200625.bpc")
        self._kernel_path = fn
        self.kernel = PCK.open(fn)

    def __call__(self, t, _E=None):
        """Return the orientation matrix at time t.

        Parameters
        ----------
        t : float
            Time in GPS seconds.

        Returns
        -------
        E : `numpy.ndarray`
            Orientation matrix at time t; shape (3, 3), or (N, 3, 3) for an
            array of N times with the default ``"chebyshev"`` method.
        """
        if self.method == "chebyshev":
            return self._fast_matrix(t)
        mjd_tt = _gpsToTT(t)
        value, _ = self.kernel.segments[0].compute(2400000.5, mjd_tt)

        return (self._Rz(-value[0]) @ self._Rx(-value[1]) @ self._Rz(-value[2])).T

    def _fast_matrix(self, t):
        """Orientation by Chebyshev evaluation; epochs outside the PCK segment
        go to the jplephem path (which raises, as it always has)."""
        cheb = _pck_chain(self._kernel_path)
        q = _mjd_seconds(t)
        if q.ndim == 0:
            qf = float(q)
            if not cheb.lo <= qf <= cheb.hi:
                return self._legacy_matrix(t)
            a0, a1, a2 = cheb.evaluate_scalar(qf)
            c0, s0, c1, s1, c2, s2 = (math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1),
                                      math.cos(a2), math.sin(a2))
            return np.array([
                [c0 * c2 - s0 * c1 * s2, s0 * c2 + c0 * c1 * s2, s1 * s2],
                [-c0 * s2 - s0 * c1 * c2, -s0 * s2 + c0 * c1 * c2, s1 * c2],
                [s0 * s1, -c0 * s1, c1],
            ])
        flat = q.ravel()
        if not cheb.covers(flat).all():
            times = np.asarray(t.gps if hasattr(t, "gps") else t, dtype=float).ravel()
            return np.array([self._fast_matrix(ti) for ti in times]).reshape(q.shape + (3, 3))
        a0, a1, a2 = cheb.evaluate(flat)
        c0, s0, c1, s1, c2, s2 = np.cos(a0), np.sin(a0), np.cos(a1), np.sin(a1), np.cos(a2), np.sin(a2)
        out = np.empty((flat.size, 3, 3))
        out[:, 0, 0] = c0 * c2 - s0 * c1 * s2
        out[:, 0, 1] = s0 * c2 + c0 * c1 * s2
        out[:, 0, 2] = s1 * s2
        out[:, 1, 0] = -c0 * s2 - s0 * c1 * c2
        out[:, 1, 1] = -s0 * s2 + c0 * c1 * c2
        out[:, 1, 2] = s1 * c2
        out[:, 2, 0] = s0 * s1
        out[:, 2, 1] = -c0 * s1
        out[:, 2, 2] = c1
        return out.reshape(q.shape + (3, 3))

    def _legacy_matrix(self, t):
        value, _ = self.kernel.segments[0].compute(2400000.5, _gpsToTT(t))
        return (self._Rz(-value[0]) @ self._Rx(-value[1]) @ self._Rz(-value[2])).T

    @staticmethod
    def _Rx(alpha):
        ca, sa = np.cos(alpha), np.sin(alpha)
        out = np.eye(3)
        out[1, 1] = ca
        out[1, 2] = sa
        out[2, 1] = -sa
        out[2, 2] = ca
        return out

    @staticmethod
    def _Rz(alpha):
        ca, sa = np.cos(alpha), np.sin(alpha)
        out = np.eye(3)
        out[0, 0] = ca
        out[0, 1] = sa
        out[1, 0] = -sa
        out[1, 1] = ca
        return out


class MoonPosition(_KernelBacked):
    """Position of moon in GCRF.  This is a callable class that returns the
    position vector at a given time.

    Uses the planetary ephemeris selected with
    ``ssapy.ephemeris.set_planetary_ephemeris`` (DE440 by default), switching
    to a longer kernel for epochs outside the shipped one.

    Parameters
    ----------
    method : {"chebyshev", "jplephem"}, optional
        ``"chebyshev"`` (default) evaluates the shipped kernel's Chebyshev
        records with NumPy (much faster, agrees with jplephem to well under a
        millimetre) and uses the jplephem path for epochs the shipped kernel
        does not cover; ``"jplephem"`` always calls jplephem. Default can be
        set with the ``SSAPY_EPHEMERIS_METHOD`` environment variable.
    """
    def __init__(self, method=None):
        from jplephem.spk import SPK
        from .ephemeris import PlanetaryEphemeris

        self.method = _resolve_method(method)
        self._ephemeris = PlanetaryEphemeris()
        fn = _planetary_ephemeris_path(self._ephemeris.family)
        self._kernel_path = fn
        self.kernel = SPK.open(fn)

    def __call__(self, t):
        """Return the position vector at time t.

        Parameters
        ----------
        t : float
            Time in GPS seconds.

        Returns
        -------
        pos : `numpy.ndarray`
            Position vector at time t in meters; shape (3,) for scalar t,
            (3, N) for an array of N times.
        """
        if self.method == "chebyshev":
            return self._fast_positions(((3, 301, 1), (3, 399, -1)), t)
        mjd_tt = _gpsToTT(t)
        # Earth-moon barycenter -> moon, minus Earth-moon barycenter -> earth
        pos = self._positions(((3, 301, 1), (3, 399, -1)), mjd_tt)
        return pos * 1e3


class SunPosition(_KernelBacked):
    """Position of sun in GCRF.  This is a callable class that returns the
    position vector at a given time.

    Parameters
    ----------
    method : {"chebyshev", "jplephem"}, optional
        ``"chebyshev"`` (default) evaluates the shipped kernel's Chebyshev
        records with NumPy (much faster, agrees with jplephem to well under a
        millimetre) and uses the jplephem path for epochs the shipped kernel
        does not cover; ``"jplephem"`` always calls jplephem. Default can be
        set with the ``SSAPY_EPHEMERIS_METHOD`` environment variable.
    """
    def __init__(self, method=None):
        from jplephem.spk import SPK
        from .ephemeris import PlanetaryEphemeris

        self.method = _resolve_method(method)
        self._ephemeris = PlanetaryEphemeris()
        fn = _planetary_ephemeris_path(self._ephemeris.family)
        self._kernel_path = fn
        self.kernel = SPK.open(fn)

    def __call__(self, t):
        """Return the position vector at time t.

        Parameters
        ----------
        t : float
            Time in GPS seconds.

        Returns
        -------
        pos : `numpy.ndarray`
            Position vector at time t in meters; shape (3,) for scalar t,
            (3, N) for an array of N times.
        """
        if self.method == "chebyshev":
            return self._fast_positions(((0, 10, 1), (0, 3, -1), (3, 399, -1)), t)
        mjd_tt = _gpsToTT(t)
        # SS bary -> sun, minus SS bary -> Earth-moon bary, minus Earth-moon bary -> Earth
        pos = self._positions(((0, 10, 1), (0, 3, -1), (3, 399, -1)), mjd_tt)
        return pos * 1e3


class PlanetPosition(_KernelBacked):
    """Position of a planet in GCRF.  This is a callable class that returns the
    position vector at a given time.

    Parameters
    ----------
    planet_index : int
        NAIF barycenter index (1 Mercury, 2 Venus, 4 Mars, ... 8 Neptune).
    method : {"chebyshev", "jplephem"}, optional
        See :class:`MoonPosition`.
    """
    def __init__(self, planet_index, method=None):
        from jplephem.spk import SPK
        from .ephemeris import PlanetaryEphemeris

        self.method = _resolve_method(method)
        self._ephemeris = PlanetaryEphemeris()
        fn = _planetary_ephemeris_path(self._ephemeris.family)
        self._kernel_path = fn
        self.kernel = SPK.open(fn)
        self.planet_index = planet_index

    def __call__(self, t):
        """Return the position vector at time t.

        Parameters
        ----------
        t : float
            Time in GPS seconds.

        Returns
        -------
        pos : `numpy.ndarray`
            Position vector at time t in meters; shape (3,) for scalar t,
            (3, N) for an array of N times.
        """
        # SS bary -> planet barycenter, minus SS bary -> Earth-moon bary, minus Earth-moon bary -> Earth
        chain = ((0, self.planet_index, 1), (0, 3, -1), (3, 399, -1))
        if self.method == "chebyshev":
            return self._fast_positions(chain, t)
        mjd_tt = _gpsToTT(t)
        pos = self._positions(chain, mjd_tt)
        return pos * 1e3


class Body:
    """A celestial body.

    Parameters
    ----------
    mu : `float`
        Gravitational parameter of the body in m^3/s^2.
    radius : `float`
        Radius of the body in meters.
    position : callable, optional
        A callable that returns the position vector of the body in GCRF at a
        given time.  [default: zero vector]
    orientation : callable, optional
        A callable that returns the orientation matrix of the body in GCRF at a
        given time.  [default: identity matrix]
    harmonics : `HarmonicCoefficients`, optional
        Harmonic coefficients for the body.  [default: None]
    """
    def __init__(
        self,
        mu,
        radius,
        position=lambda t: np.zeros(3),
        orientation=lambda t: np.eye(3),
        harmonics=None
    ):
        self.mu = mu
        self.radius = radius
        self.position = position
        self.orientation = orientation
        self.harmonics = harmonics

    def close(self):
        _close_if_possible(self.position)
        if self.orientation is not self.position:
            _close_if_possible(self.orientation)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    # No __del__: a Body does not own its position/orientation providers
    # exclusively (``get_body("moon").position`` hands one out), so closing them
    # when the Body is collected broke ``get_body(name).position(t)`` -- the
    # temporary Body was collected before the call. Each kernel-backed provider
    # closes itself when it is collected; use ``close()`` or ``with`` to release
    # kernels deterministically.


def get_body(name, model=None):
    """
    Get a Body object for a named body.

    Parameters
    ----------
    name : str
        Name of the body. Must be one of "earth", "moon", "sun", or other supported planets.
    model : str, optional only available for Earth
        Name of the Earth harmonic model to use. Default is EGM84. options: EGM96, EGM2008.

    Returns
    -------
    body : Body
        Body object for the named body.
    """
    if name.lower() == "earth":
        if model is None:
            return Body(
                mu=EARTH_MU,
                radius=EARTH_RADIUS,
                orientation=EarthOrientation(),
                harmonics=_HarmonicCoefficients.fromEGM("EGM84")
            )
        else:
            if model == "1984" or model == "84":
                model = "EGM84"
            elif model == "1996" or model == "96":
                model = "EGM96"
            elif model == "2008" or model == "08":
                model = "EGM2008"
            return Body(
                mu=EARTH_MU,
                radius=EARTH_RADIUS,
                orientation=EarthOrientation(),
                harmonics=_HarmonicCoefficients.fromEGM(model)
            )
    elif name.lower() == "moon":
        return Body(
            mu=MOON_MU,
            radius=1737.4e3,
            position=MoonPosition(),
            orientation=MoonOrientation(),
            harmonics=_HarmonicCoefficients.fromTAB("gggrx_1200a_sha.tab")
        )
    elif name.lower() == "sun":
        return Body(
            mu=SUN_MU,
            radius=695700000.0,
            position=SunPosition(),
        )
    elif name.lower() == "mercury":
        return Body(
            mu=MERCURY_MU,
            radius=MERCURY_RADIUS,
            position=PlanetPosition(planet_index=1),
        )
    elif name.lower() == "venus":
        return Body(
            mu=VENUS_MU,
            radius=VENUS_RADIUS,
            position=PlanetPosition(planet_index=2),
        )
    elif name.lower() == "mars":
        return Body(
            mu=MARS_MU,
            radius=MARS_RADIUS,
            position=PlanetPosition(planet_index=4),
        )
    elif name.lower() == "jupiter":
        return Body(
            mu=JUPITER_MU,
            radius=JUPITER_RADIUS,
            position=PlanetPosition(planet_index=5),
        )
    elif name.lower() == "saturn":
        return Body(
            mu=SATURN_MU,
            radius=SATURN_RADIUS,
            position=PlanetPosition(planet_index=6),
        )
    elif name.lower() == "uranus":
        return Body(
            mu=URANUS_MU,
            radius=URANUS_RADIUS,
            position=PlanetPosition(planet_index=7),
        )
    elif name.lower() == "neptune":
        return Body(
            mu=NEPTUNE_MU,
            radius=NEPTUNE_RADIUS,
            position=PlanetPosition(planet_index=8),
        )
    else:
        raise ValueError(f"Unknown body {name}")
