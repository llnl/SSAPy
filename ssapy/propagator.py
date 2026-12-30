"""
Classes for propagating orbits.
"""

from abc import ABC, abstractmethod
import numpy as np
from astropy.time import Time

from .utils import LRU_Cache, moonPos, norm, teme_to_gcrf
from .constants import EARTH_RADIUS, LD, MOON_RADIUS

# Set up a cache for propagation interpolants.  Useful in case one wants to
# propagate using the same Propagator and Orbit multiple times, such as when
# optimizing a position along an orbit to find a rise-time, set-time,
# highest-elevation, etc., or when computing topocentric quantities for one
# orbit and many observers.

# The cache will be a map (orbit, propagator) -> interpolant.  One slight
# wrinkle is that we need to be able to extend the domain of a previously cached
# interpolant.  An easy way to implement this is to have the return object be a
# mutable container (such as a python list) instead of the raw interpolant.  We
# can then mutate the interpolant without invalidating the cached container.


def _getInterpolantContainer(orbit, propagator):
    # The default contained interpolant is empty.  Calling code should mutate
    # the container to hold a useful interpolant.  Because the list is mutated
    # in-place, it remains in the cache in the same position.
    return []


_InterpolantCache = LRU_Cache(_getInterpolantContainer)


__all__ = [
    "KeplerianPropagator",
    "Leapfrog4Propagator",
    "LeapfrogPropagator",
    "Propagator",
    "RK4Propagator",
    "RK78Propagator",
    "RK8Propagator",
    "RKPropagator",
    "SGP4Propagator",
    "SciPyPropagator",
    "SeriesPropagator",
    "default_numerical",
    "impact_event",
    "moon_impact_event",
]


_BURNUP_RADIUS = EARTH_RADIUS + 100e3
_MOON_CHECK_MARGIN = 50e6


#: Factor by which the JAX engine tightens SciPy-style rtol/atol (see SciPyPropagator).
_SCIPY_TOL_FACTOR = 30.0
#: Typical adaptive step [s] used only to size jobs for ``backend="auto"``.
_ADAPTIVE_TYPICAL_STEP = 200.0


def _check_backend(backend):
    if backend not in ("auto", "jax", "legacy"):
        raise ValueError("backend must be 'auto', 'jax' or 'legacy'")
    return backend


def _positive_step(h):
    h = float(h)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be finite and positive")
    return h


def _check_step_progress(t, h):
    if not np.isfinite(h) or not np.isfinite(t + h) or t + h == t:
        raise RuntimeError("integration step cannot advance the epoch at the requested step size")


def _burnup_event(t, s):
    return np.linalg.norm(s[0:3]) - _BURNUP_RADIUS


_burnup_event.terminal = True
_burnup_event.direction = -1


def moon_impact_event(t, s):
    radius = np.linalg.norm(s[0:3])
    if abs(radius - LD) > _MOON_CHECK_MARGIN:
        return MOON_RADIUS
    return np.linalg.norm(s[0:3] - moonPos(t)) - MOON_RADIUS


moon_impact_event.terminal = True
moon_impact_event.direction = -1


def _safe_accel(accel, r, v, t, propkw):
    if np.linalg.norm(r) <= _BURNUP_RADIUS:
        return np.zeros(3)
    return accel(r, v, t, **propkw)


def _termination_hit(state, t):
    radius = np.linalg.norm(state[0:3])
    if radius <= EARTH_RADIUS:
        print("Collision with Earth detected. Propagation stopped at t =", t)
        return True
    if radius <= _BURNUP_RADIUS:
        print("Atmospheric burn-up detected. Propagation stopped at t =", t)
        return True
    if moon_impact_event(t, state) <= 0.0:
        print("Collision with Moon detected. Propagation stopped at t =", t)
        return True
    return False


class Propagator(ABC):
    """ Abstract base class for orbit propagators.

    Note, the interface for propagators is through functions in ssapy.compute.
    """
    # Essentially no public interface.
    # Interface is instead through compute.rv

    @abstractmethod
    def _getRVOne(self, orbit, time):
        ...  # Subclasses must override

    # def _getRVMany(self, orbit, time):
    #     # Computes positions, velocities broadcasting both over orbits and
    #     # times.  Base class version is just a for-loop, but subclasses may
    #     # override if they can be more efficient (e.g., KeplerianPropagator).
    #     nOrbit = len(orbit)
    #     nTime = len(time)
    #     outR = np.empty((nOrbit, nTime, 3,), dtype=float)
    #     outV = np.empty_like(outR)
    #     for j, orb in enumerate(orbit):
    #         outR[j], outV[j] = self._getRVOne(orb, time)
    #     return outR, outV
    def _getRVMany(self, orbit, time):
        r, v, _ = self._getRVManyWithMask(orbit, time)
        return r, v

    def _getRVOneWithMask(self, orbit, time):
        """Legacy subclasses return prefixes; truncating subclasses override."""
        r, v = self._getRVOne(orbit, time)
        return r, v, np.arange(len(time)) < len(r)

    def _getRVManyWithMask(self, orbit, time):
        """Keep only requested epochs valid for every orbit, in query order."""
        results = [self._getRVOneWithMask(orb, time) for orb in orbit]
        common = np.ones(len(time), dtype=bool)
        for r, v, valid in results:
            if valid.shape != common.shape or len(r) != valid.sum() or v.shape != r.shape:
                raise ValueError("propagator returned inconsistent state/time coverage")
            common &= valid
        if not results:
            empty = np.empty((0, len(time), 3))
            return empty, empty.copy(), common
        r = np.stack([r[common[valid]] for r, _, valid in results])
        v = np.stack([v[common[valid]] for _, v, valid in results])
        return r, v, common

class KeplerianPropagator(Propagator):
    """ A basic Keplerian propagator for finding the position and velocity of an
    orbiting object at some future or past time.
    """
    def __repr__(self):
        return "KeplerianPropagator()"

    def _getRVOne(self, orbit, time):
        from .orbit import _ellipticalMeanToEccentricLongitude
        from .orbit import _hyperbolicMeanToEccentricLongitude
        dts = np.atleast_1d(time - orbit.t)
        lM = orbit.lM + orbit.meanMotion * dts
        if orbit.a > 0:
            lE = _ellipticalMeanToEccentricLongitude(lM, orbit.ex, orbit.ey)
        else:
            lE = _hyperbolicMeanToEccentricLongitude(lM, orbit.ex, orbit.ey)
        r, v = orbit._rvFromEquinoctial(lE=np.atleast_2d(lE))
        return r[0], v[0]

    def _getRVMany(self, orbit, time):
        from .orbit import _ellipticalMeanToEccentricLongitudeMany
        from .orbit import _hyperbolicMeanToEccentricLongitudeMany
        # expect a Vector orbit.
        dts = np.atleast_2d(time[None, :] - orbit.t[:, None])  # (nOrbit, nTime)
        lM = orbit.lM[:, None] + orbit.meanMotion[:, None] * dts
        wBound = np.atleast_1d(orbit.a) > 0
        lE = np.empty_like(lM)
        if np.any(wBound):
            ex, ey = orbit.ex[wBound], orbit.ey[wBound]
            lE[wBound] = _ellipticalMeanToEccentricLongitudeMany(
                lM[wBound], ex, ey
            )
        if np.any(~wBound):
            ex, ey = orbit.ex[~wBound], orbit.ey[~wBound]
            lE[~wBound] = _hyperbolicMeanToEccentricLongitudeMany(
                lM[~wBound], ex, ey
            )
        r, v = orbit._rvFromEquinoctial(lE=lE)
        return r, v

    def __hash__(self):
        return hash("KeplerianPropagator")

    def _getRVManyWithMask(self, orbit, time):
        r, v = self._getRVMany(orbit, time)
        return r, v, np.ones(len(time), dtype=bool)

    def __eq__(self, rhs):
        return isinstance(rhs, KeplerianPropagator)


class SeriesPropagator(Propagator):
    """ Propagate using Taylor series expansion of Keplerian motion.  This is
    quite a bit faster than the full Keplerian propagator, but only valid for
    short time intervals.  Using order=2 for a few seconds of time though is
    definitely reasonable.

    Parameters
    ----------
    order : int, optional
        Order of series expansion.  1 = constant velocity, 2 = constant
        acceleration
    """
    def __init__(self, order=2):
        self.order = order

    def __repr__(self):
        if self.order == 2:
            return "SeriesPropagator()"
        return "SeriesPropagator({})".format(self.order)

    def _getRVOne(self, orbit, time):
        dts = np.atleast_1d(time - orbit.t)
        if self.order == 0:
            # Just constant position.  Weird, but allowed.
            rs = np.broadcast_to(orbit.r, (len(time), 3))
            # Or should I use 0 here?
            vs = np.broadcast_to(orbit.v, (len(time), 3))
            return rs, vs
        if self.order == 1:
            # Constant velocity
            rs = orbit.r + orbit.v * dts[:, None]
            vs = np.broadcast_to(orbit.v, (len(time), 3))
            return rs, vs
        if self.order == 2:
            # Constant acceleration
            accel = -orbit.mu * orbit.r / norm(orbit.r)**3
            rs = orbit.r + dts[:, None] * (orbit.v + 0.5 * dts[:, None] * accel)
            vs = orbit.v + dts[:, None] * accel
            return rs, vs
        if self.order == 3:
            accel = -orbit.mu * orbit.r / norm(orbit.r)**3
            jerk = -orbit.mu * (
                orbit.r * (-3 * np.dot(orbit.r, orbit.v) / norm(orbit.r)**5) + orbit.v / norm(orbit.r)**3
            )
            rs = orbit.r + dts[:, None] * (
                orbit.v + 0.5 * dts[:, None] * (
                    accel + dts[:, None] * jerk / 3.
                )
            )
            vs = orbit.v + dts[:, None] * (accel + 0.5 * dts[:, None] * jerk)
            return rs, vs
        else:
            # I think this is basically the f and g series idea in Escobal
            # (1965) section 3.9.1
            raise NotImplementedError("order>3 not yet implemented")

    def __hash__(self):
        return hash(("SeriesPropagator", self.order))

    def __eq__(self, rhs):
        if not isinstance(rhs, SeriesPropagator):
            return False
        return self.order == rhs.order


class SGP4Propagator(Propagator):
    """Propagate using simplified perturbation model SGP4.

    Parameters
    ----------
    t : float or astropy.time.Time, optional
        Reference time at which to compute the frame transformation between GCRF
        and TEME.  SGP4 calculations occur in the TEME frame, but useful input
        and output is in the GCRF frame.

        If None (default), the transformation is computed at every output time.
        This is the correct treatment: the rate of change is small (~0.15 arcsec
        per day) but not negligible for precise work, and using a single epoch
        leaves a growing frame error of ~2 m/day at LEO and ~27 m/day at GEO.

        If a time is supplied, a single transformation at that fixed epoch is
        used for the whole arc (faster, but only approximate).  Pass the orbit
        epoch here to recover the legacy single-transformation behaviour.

        If float, then should correspond to GPS seconds;
        i.e., seconds since 1980-01-06 00:00:00 UTC
    truncate : bool, optional
        Truncate elements to precision of TLE ASCII format?  This may be
        required in order to reproduce the results of running sgp4 directly from
        a TLE.
    """
    def __init__(self, t=None, truncate=False):
        if isinstance(t, Time):
            t = t.gps
        self.t = t
        self.truncate = truncate

    def __repr__(self):
        return "SGP4Propagator()"

    def _getRVOne(self, orbit, time):
        from sgp4.api import Satrec, WGS72
        from .orbit import _ellipticalEccentricToMeanAnomaly, _ellipticalTrueToEccentricAnomaly
        from .constants import WGS72_EARTH_MU
        from .io import make_tle

        sat_epoch = orbit.t
        if self.truncate:
            # Keep the drag terms of the TLE the orbit came from, so truncation
            # changes only the precision of the mean elements.
            source = getattr(orbit, "_tle", None)
            drag_fields = source[0][33:61] if source is not None else None
            line1, line2 = make_tle(*orbit.kozaiMeanKeplerianElements, orbit.t, drag_fields=drag_fields)
            sat = Satrec.twoline2rv(line1, line2)
        elif getattr(orbit, "_sat", None) is not None:
            # Path A: the orbit was built from a TLE and still carries its
            # native SGP4 record.  Propagating with it reproduces direct sgp4
            # exactly, because B* and the mean-motion-rate terms are retained.
            # (The reconstruction branch below rebuilds from drag-free Kozai
            # elements with bstar=0 and therefore cannot match sgp4 for
            # drag-sensitive LEO objects.)
            sat = orbit._sat
            sat_epoch = getattr(orbit, "_sat_epoch", orbit.t)
        else:
            a, e, i, pa, raan, trueAnomaly = orbit.kozaiMeanKeplerianElements
            meanAnomaly = _ellipticalEccentricToMeanAnomaly(
                _ellipticalTrueToEccentricAnomaly(
                    trueAnomaly % (2 * np.pi), e
                ),
                e
            )
            meanMotion = np.sqrt(WGS72_EARTH_MU / np.abs(a**3)) * 60.0  # rad/m
            tt = Time(orbit.t, format='gps').utc
            epoch = tt.mjd - 33281.0
            sat = Satrec()
            sat.sgp4init(
                WGS72,        # gravity model
                'i',          # 'a' = old AFSPC mode, 'i' = improved mode
                0,            # satnum: Satellite number
                epoch,        # epoch: days since 1949 December 31 00:00 UT
                0.0,          # bstar: drag coefficient (kg/m2er)
                0.0,          # ndot: ballistic coefficient (revs/day)
                0.0,          # nddot: second derivative of mean motion (revs/day^3)
                e,            # ecco: eccentricity
                pa,           # argpo: argument of perigee (radians)
                i,            # inclo: inclination (radians)
                meanAnomaly,  # mo: mean anomaly (radians)
                meanMotion,   # no_kozai: mean motion (radians/minute)
                raan,         # nodeo: right ascension of ascending node (radians)
            )

        rs, vs = [], []
        for t in time:
            e, r, v = sat.sgp4_tsince((t - sat_epoch) / 60.0)
            rs.append(r)
            vs.append(v)
        rs = np.array(rs)
        vs = np.array(vs)
        # SGP4 output is TEME *of date*, so the TEME->GCRF precession-nutation
        # rotation must be evaluated at each output time.  Using one epoch-time
        # rotation for the whole arc leaves a slowly growing frame error
        # (~2 m/day at LEO, ~27 m/day at GEO) that would masquerade as
        # propagator error when comparing against a GCRF ephemeris.  When
        # ``self.t`` is set the caller has explicitly asked for a single fixed
        # reference epoch (faster, approximate); honour it.
        if self.t is not None:
            rot = teme_to_gcrf(self.t)
            rs = np.dot(rot, rs.T).T
            vs = np.dot(rot, vs.T).T
        else:
            rot = teme_to_gcrf(np.asarray(time, dtype=float))
            rs = np.einsum("nij,nj->ni", rot, rs)
            vs = np.einsum("nij,nj->ni", rot, vs)
        rs *= 1e3  # km -> m
        vs *= 1e3  # km/s -> m/s
        return rs, vs

    def __hash__(self):
        t = self.t.gps if isinstance(self.t, Time) else self.t
        return hash(("SGP4Propagator", t, self.truncate))

    def __eq__(self, rhs):
        if not isinstance(rhs, SGP4Propagator):
            return False
        return np.all(self.t == rhs.t) and self.truncate == rhs.truncate


def impact_event(t, s):
    r = s[0:3]
    return np.linalg.norm(r) - EARTH_RADIUS

impact_event.terminal = True
impact_event.direction = -1


class _EngineDispatch:
    """Run a numerical propagator on the compiled JAX engine
    (:mod:`ssapy.fast_propagation`) when possible, else its legacy loop.

    Subclasses implement :meth:`_engine_spec` and
    ``_getRVOneWithMaskLegacy``.  ``backend`` is ``"auto"`` (engine when the
    force model converts and the job is big enough to repay compilation), ``"jax"`` (always; raises if impossible) or
    ``"legacy"``.
    """

    backend = "legacy"

    def _engine_spec(self):
        """``(h, method, kwargs, typical_step)`` for the engine, or None."""
        return None

    def __getstate__(self):
        # The compiled engine holds jitted functions; it is rebuilt on demand.
        state = self.__dict__.copy()
        state.pop("_fast_engine", None)
        return state

    def _fast(self):
        """The (cached) engine for this propagator, or None when it cannot
        be used.  Raises instead under ``backend="jax"``."""
        spec = self._engine_spec()
        if self.backend == "legacy" or spec is None:
            if self.backend == "jax":
                raise ValueError(f"{self!r} cannot run on the JAX engine")
            return None
        from . import fast_propagation as fp
        from .dynamics.legacy import UnsupportedAccelError
        if not fp.jax_available():
            if self.backend == "jax":
                raise ImportError("backend='jax' needs JAX, a dependency of SSAPy: pip install 'jax>=0.4.30'")
            return None
        eng = self.__dict__.get("_fast_engine")
        if eng is None:
            h, method, kwargs, _ = spec
            eng = fp.Engine(self.accel, h, method, **kwargs)
            try:
                eng.check_supported()
            except (UnsupportedAccelError, TypeError, ValueError):
                if self.backend == "jax":
                    raise
                eng = False
            self.__dict__["_fast_engine"] = eng
        return eng or None

    def _engine(self, orbits, times):
        """The engine to use for this request, or None for the legacy loop."""
        eng = self._fast()
        if eng is None:
            return None
        if self.backend == "auto":
            from . import fast_propagation as fp
            times = np.asarray(times, dtype=float)
            t0 = np.array([float(o.t) for o in orbits])
            span = np.max(np.abs(times[None, :] - t0[:, None])) if times.size else 0.0
            if len(orbits) * span / self._engine_spec()[3] < fp.AUTO_MIN_STEPS:
                return None
        return eng

    def _engine_rv(self, eng, orbits, times):
        """(r, v, valid) arrays of shape (n, m, 3), (n, m, 3), (n, m) from the engine."""
        times = np.asarray(times, dtype=float)
        n = len(orbits)
        states = np.empty((n, times.size, 6))
        valid = np.zeros((n, times.size), dtype=bool)
        t0s = np.array([float(o.t) for o in orbits])
        for t0 in np.unique(t0s):
            members = np.nonzero(t0s == t0)[0]
            r0 = np.array([orbits[i].r for i in members], dtype=float)
            v0 = np.array([orbits[i].v for i in members], dtype=float)
            kws = [dict(getattr(orbits[i], "propkw", None) or {}) for i in members]
            states[members], valid[members] = eng.propagate(r0, v0, t0, times, kws)
        for i in np.nonzero(~valid.all(axis=1))[0]:
            print("Impact or atmospheric burn-up detected; propagation stopped for orbit", i)
        return states[..., :3], states[..., 3:], valid

    def _getRVManyWithMask(self, orbit, time):
        orbits = list(orbit)
        eng = self._engine(orbits, time)
        if eng is None:
            return super()._getRVManyWithMask(orbit, time)
        r, v, valid = self._engine_rv(eng, orbits, time)
        common = valid.all(axis=0)
        return r[:, common], v[:, common], common

    def _getRVOneWithMask(self, orbit, tQuery):
        eng = self._engine([orbit], np.atleast_1d(tQuery))
        if eng is None:
            return self._getRVOneWithMaskLegacy(orbit, tQuery)
        r, v, valid = self._engine_rv(eng, [orbit], np.atleast_1d(np.asarray(tQuery, dtype=np.float64)))
        return r[0][valid[0]], v[0][valid[0]], valid[0]

    def _require_fast(self):
        eng = self._fast()
        if eng is None:
            raise ValueError(f"{self!r} cannot run on the JAX engine (needs JAX, a supported "
                             "force model and backend other than 'legacy')")
        return eng

    def sensitivities(self, orbit, times, wrt=()):
        """States at ``times`` and their derivatives with respect to the
        initial state and force-model parameters, by forward-mode automatic
        differentiation through the JAX engine.

        Parameters
        ----------
        orbit : Orbit
            Scalar orbit; its ``propkw`` supplies parameter values.
        times : array_like (m,)
            GPS seconds.
        wrt : sequence of str
            Parameter names to differentiate with respect to, e.g.
            ``("area", "CR")`` or ``("mu_earth",)``; see
            :meth:`parameter_names`.

        Returns
        -------
        states : ndarray (m, 6)
            ``[r, v]`` at ``times``.
        valid : ndarray (m,) of bool
            False after impact or burn-up.
        jac : ndarray (m, 6, 6 + len(wrt))
            ``d [r, v](t) / d [r, v](orbit.t), wrt...``.
        """
        eng = self._require_fast()
        return eng.sensitivities(orbit.r, orbit.v, float(orbit.t), np.atleast_1d(times),
                                 getattr(orbit, "propkw", None), wrt)

    def stm(self, orbit, times):
        """State transition matrices ``d x(t) / d x(orbit.t)`` at ``times``,
        shape ``(m, 6, 6)`` with ``x = [r, v]``; see :meth:`sensitivities`."""
        return self.sensitivities(orbit, times)[2][..., :6]

    def parameter_names(self):
        """Runtime parameters of the force model (``propkw`` keys and valid
        ``wrt`` names for :meth:`sensitivities`)."""
        return self._require_fast().parameter_names()

    def linearize(self, orbit, times, wrt=()):
        """A propagator reproducing this one, to first order, for orbits near
        ``orbit`` (same epoch) at exactly ``times``: one sensitivity
        propagation replaces any number of nearby propagations, e.g. for
        finite-difference Jacobians of observation models.  Other times or
        epochs fall back to this propagator."""
        states, valid, jac = self.sensitivities(orbit, times, wrt)
        return _LinearizedPropagator(self, orbit, times, states, valid, jac, wrt)


class _LinearizedPropagator(Propagator):
    """First-order replay of one sensitivity propagation; see
    :meth:`_EngineDispatch.linearize`."""

    def __init__(self, base, orbit, times, states, valid, jac, wrt):
        self.base = base
        self.t = float(orbit.t)
        self.times = np.atleast_1d(np.asarray(times, dtype=float)).copy()
        self.wrt = tuple(wrt)
        self.z0 = self._z(orbit)
        self.states, self.valid, self.jac = states, valid, jac

    def _z(self, orbit):
        kw = getattr(orbit, "propkw", None) or {}
        return np.concatenate([np.asarray(orbit.r, float), np.asarray(orbit.v, float),
                               [float(kw[w]) for w in self.wrt]])

    def _covers(self, orbit, time):
        time = np.atleast_1d(np.asarray(time, dtype=float))
        return float(orbit.t) == self.t and np.array_equal(time, self.times)

    def _getRVOneWithMask(self, orbit, time):
        if not self._covers(orbit, time):
            return self.base._getRVOneWithMask(orbit, time)
        x = self.states + self.jac @ (self._z(orbit) - self.z0)
        return x[self.valid, :3], x[self.valid, 3:], self.valid.copy()

    def _getRVOne(self, orbit, time):
        r, v, _ = self._getRVOneWithMask(orbit, time)
        return r, v


class SciPyPropagator(_EngineDispatch, Propagator):
    """Propagate using the scipy.integrate.solve_ivp ODE solver.

    Parameters
    ----------
    accel : ssapy.Accel
        Accel object containing the acceleration model by which to propagate.
    ode_kwargs : dict
        Keyword arguments to pass to `scipy.integrate.solve_ivp`.  Of particular
        interest may be the kwarg `rtol`, which usually yields reasonable
        results when set ~1e-7.  For best results, check for convergence.
    backend : {"auto", "jax", "legacy"}
        ``"auto"`` (default) runs the compiled adaptive JAX engine
        (embedded RK7(8) honouring ``rtol``/``atol``/``first_step``) when the
        force model is supported, ``method`` is an explicit
        Runge-Kutta method (RK45, DOP853, RK23), no other ``ode_kwargs`` are
        given and the job is large enough; otherwise ``scipy.integrate.solve_ivp``
        exactly as before.  ``"jax"`` forces the engine, ``"legacy"`` SciPy.
    """
    def __init__(self, accel, ode_kwargs=None, backend="auto"):
        self.accel = accel
        self.backend = _check_backend(backend)
        if ode_kwargs is None:
            ode_kwargs = {'rtol': 1e-7}
        self.ode_kwargs = dict(ode_kwargs)
        # Component tolerances are documented solve_ivp inputs and must also
        # form stable, hashable interpolant-cache keys. Copy caller-owned data.
        for name in ('rtol', 'atol'):
            if name in self.ode_kwargs:
                value = np.asarray(self.ode_kwargs[name], dtype=float)
                self.ode_kwargs[name] = float(value) if value.ndim == 0 else tuple(value)

    def __repr__(self):
        if self.backend == "auto":
            return "SciPyPropagator({!r}, {!r})".format(self.accel, self.ode_kwargs)
        return "SciPyPropagator({!r}, {!r}, backend={!r})".format(self.accel, self.ode_kwargs, self.backend)

    def _engine_spec(self):
        kw = dict(self.ode_kwargs)
        method = kw.pop("method", "RK45")
        if method not in ("RK45", "DOP853", "RK23") or set(kw) - {"rtol", "atol", "first_step"}:
            return None
        h = float(kw.get("first_step") or 60.0)
        # RK7(8) step control is looser than DOP853's at equal nominal
        # tolerances; tighten so the engine is at least as accurate as SciPy.
        f = _SCIPY_TOL_FACTOR
        return (h, "rk78", {"rtol": float(kw.get("rtol", 1e-3)) / f,
                            "atol": np.asarray(kw.get("atol", 1e-6), dtype=float) / f},
                _ADAPTIVE_TYPICAL_STEP)

    @staticmethod
    def _concatenateOdeSolutions(sol0, sol1):
        from scipy.integrate._ivp.common import OdeSolution
        # Ensure solutions are ascending
        if not sol0.ascending:
            sol0 = OdeSolution(sol0.ts[::-1], sol0.interpolants[::-1])
        if not sol1.ascending:
            sol1 = OdeSolution(sol1.ts[::-1], sol1.interpolants[::-1])

        # Just eliminate degenerate solutions
        if sol0.ts.size == 2 and sol0.ts[0] == sol0.ts[1]:
            return sol1
        if sol1.ts.size == 2 and sol1.ts[0] == sol1.ts[1]:
            return sol0

        # Merge non-degenerate solutions
        assert sol0.ts[-1] == sol1.ts[0]
        ts = np.concatenate([sol0.ts[:-1], sol1.ts])
        interpolants = sum([s.interpolants for s in [sol0, sol1]], [])
        return OdeSolution(ts, interpolants)

    def _solve_piecewise_ivp(self, fp, t_span, sol):
        from scipy.integrate import solve_ivp
        # solve from t_span[0] to t_span[1]
        # we need to cut this into pieces at each time in
        # self.accel.time_breakpoints.
        tbreak = self.accel.time_breakpoints
        # make infinities finite but outside the range t_span
        tbreak = np.clip(tbreak, np.min(t_span) - 1, np.max(t_span) + 1)
        tbreakind = np.arange(len(tbreak))
        t_span_ind = np.interp(t_span, tbreak, tbreakind)
        tbreak = tbreak[(tbreakind > np.min(t_span_ind)) & (tbreakind < np.max(t_span_ind))]
        if t_span[1] < t_span[0]:
            tbreak = tbreak[::-1]
        alltimes = np.concatenate([[t_span[0]], tbreak, [t_span[1]]])
        for t0, t1 in zip(alltimes[:-1], alltimes[1:]):
            soln = solve_ivp(
                fp,
                [t0, t1],
                sol(t0),
                dense_output=True,
                events=(impact_event, _burnup_event, moon_impact_event),
                **self.ode_kwargs
            )
            if not soln.success:
                raise ValueError(soln.message)
            terminated = any(events.size > 0 for events in soln.t_events)
            if t1 > t0:
                sol = self._concatenateOdeSolutions(sol, soln.sol)
            else:
                sol = self._concatenateOdeSolutions(soln.sol, sol)
            if terminated:
                event_index = next(index for index, events in
                                   enumerate(soln.t_events)
                                   if events.size > 0)
                event_time = soln.t_events[event_index][0]
                label = {
                    0: "Impact",
                    1: "Atmospheric burn-up",
                    2: "Moon impact",
                }[event_index]
                print(f"{label} detected at t = {event_time:.2f} s")
                # Retain termination even if rounding puts the final state
                # slightly inside the event surface, where restarting would
                # not produce another zero crossing.
                sol._ssapy_stopped_direction = 1 if t1 > t0 else -1
                return sol
        return sol

    def _getRVOne(self, orbit, tQuery):
        r, v, _ = self._getRVOneWithMask(orbit, tQuery)
        return r, v

    def _getRVOneWithMaskLegacy(self, orbit, tQuery):
        from scipy.integrate._ivp.base import ConstantDenseOutput
        from scipy.integrate._ivp.common import OdeSolution
        # Cache the dense solution and whether each end is terminal.
        tQuery = np.asarray(tQuery, dtype=float)
        if tQuery.ndim != 1 or not np.all(np.isfinite(tQuery)):
            raise ValueError("query times must be a finite one-dimensional array")
        if tQuery.size == 0:
            return np.empty((0, 3)), np.empty((0, 3)), np.zeros(0, dtype=bool)
        container = _InterpolantCache(orbit, self)
        
        def fp(t, s):
            r = s[0:3]
            v = s[3:6]
            return np.hstack([v, _safe_accel(self.accel, r, v, t, orbit.propkw)])

        tmin, tmax = np.min(tQuery), np.max(tQuery)
        update = False
        stopped_before = stopped_after = False
        if len(container) == 0:
            ts = np.array([orbit.t, orbit.t])
            interpolants = [ConstantDenseOutput(
                orbit.t,
                orbit.t,
                np.hstack([orbit.r, orbit.v])
            )]
            sol = OdeSolution(ts, interpolants)
            update = True
        else:
            sol = container[0]
            if len(container) == 3:
                _, stopped_before, stopped_after = container
        if tmin < sol.ts[0] and not stopped_before:
            sol = self._solve_piecewise_ivp(
                fp,
                [sol.ts[0], tmin],
                sol)
            stopped_before = (getattr(sol, '_ssapy_stopped_direction', 0) == -1
                              or sol.ts[0] > tmin)
            update = True
        if tmax > sol.ts[-1] and not stopped_after:
            sol = self._solve_piecewise_ivp(
                fp,
                [sol.ts[-1], tmax],
                sol)
            stopped_after = (getattr(sol, '_ssapy_stopped_direction', 0) == 1
                             or sol.ts[-1] < tmax)
            update = True
        if update:
            container.clear()
            container.extend([sol, stopped_before, stopped_after])
        
        # A terminating event truncates the dense solution at whichever end
        # the integration was running towards, so both ends must be checked.
        # scipy's OdeSolution will happily evaluate outside its interpolation
        # interval, and gives no accuracy guarantee when it does; a backward
        # reentry that terminates mid-arc otherwise returns extrapolated
        # garbage (|r| ~ 1e18 km) for the earlier requested times, with no
        # mask, NaN or exception to mark it.
        valid = (tQuery >= sol.ts[0]) & (tQuery <= sol.ts[-1])
        tQuery = tQuery[valid]
        if len(tQuery) == 0:
            return np.empty((0, 3)), np.empty((0, 3)), valid
    
        out = sol(tQuery).T
        return out[:, 0:3], out[:, 3:6], valid

    def __hash__(self):
        return hash((
            "SciPyPropagator",
            self.accel,
            frozenset(self.ode_kwargs.items()),
            self.backend
        ))

    def __eq__(self, rhs):
        if not isinstance(rhs, SciPyPropagator):
            return False
        return (
            self.accel == rhs.accel and self.ode_kwargs == rhs.ode_kwargs and self.backend == rhs.backend
        )


class _StateInterpolant:
    """Piecewise quintic Hermite interpolant through cached RK states.

    Positions are interpolated from position, velocity and acceleration at
    each step boundary, and velocities are the derivative of that quintic, so
    the interpolation error is O(h^6) in position. The cubic spline through
    positions and velocities that this replaces was O(h^4): an RK8 arc
    accurate to 1e-8 m at its steps was only 2.5 cm accurate between them at
    h = 40 s in LEO. Accelerations are evaluated once per step boundary and
    reused when the cache grows.
    """

    def __init__(self, interpolant, accels):
        self._interpolant = interpolant
        self.accels = accels

    @classmethod
    def build(cls, propagator, times, states, propkw, previous=None, fallback=None):
        accels = dict(previous.accels) if isinstance(previous, cls) else {}
        accel = getattr(propagator, "accel", None)
        if accel is not None and len(times) >= 2:
            try:
                from scipy.interpolate import BPoly
                derivs = np.empty((len(times), 3, 3), dtype=np.float64)
                for k, (t, state) in enumerate(zip(times, states)):
                    key = float(t)
                    if key not in accels:
                        accels[key] = np.asarray(
                            _safe_accel(accel, state[0:3], state[3:6], t, propkw), dtype=np.float64
                        ).reshape(3)
                    derivs[k, 0] = state[0:3]
                    derivs[k, 1] = state[3:6]
                    derivs[k, 2] = accels[key]
                return cls(BPoly.from_derivatives(times, derivs), accels)
            except Exception:  # fall back to the cubic spline below
                pass
        k = min(3, len(times) - 1)
        return fallback(times, states, k=k)

    def __call__(self, t):
        position = self._interpolant(t)
        velocity = self._interpolant.derivative()(t)
        return np.concatenate([position, velocity], axis=-1)


class RKPropagator(_EngineDispatch, Propagator, ABC):
    """Abstract base class for Runge-Kutta-based orbit propagators.

    Subclasses implement :meth:`_prop` to define the propagation logic and set
    ``_minPoints`` to the minimum number of cached states needed for spline
    interpolation.

    Notes
    -----
    The :meth:`_getRVOne` method uses an interpolation cache to store computed
    states, times, and spline objects, reducing redundant propagation work.
    Spline interpolation is used for smooth querying of position and velocity.

    Examples
    --------
    Subclasses provide a fixed-step propagation implementation::

        class RK4Propagator(RKPropagator):
            _minPoints = 4

            def _prop(self, times, states, h, t_target, propkw):
                ...
    """
    _minPoints = None  # subclass should override
    #: Runge-Kutta method of the compiled JAX engine, or None (legacy loop only).
    _jax_method = None

    @abstractmethod
    def _prop(self):
        ...  # Subclasses must override

    def _getRVOne(self, orbit, tQuery):
        r, v, _ = self._getRVOneWithMask(orbit, tQuery)
        return r, v

    def _getRVOneWithMaskLegacy(self, orbit, tQuery):
        from collections import deque
        from scipy.interpolate import make_interp_spline
        # Pattern for RK interpolant is:
        # times, states, h_pre, h_app, spline
        container = _InterpolantCache(orbit, self)

        tQuery = np.asarray(tQuery, dtype=np.float64)
        tmin, tmax = np.min(tQuery), np.max(tQuery)

        if len(container) == 0:
            times = deque([np.float64(orbit.t)])
            states = deque([np.asarray(np.hstack([orbit.r, orbit.v]), dtype=np.float64)])
            h_pre = -np.float64(self.h)
            h_app = np.float64(self.h)
            spline = None
        else:
            times, states, h_pre, h_app, spline = container

        remake_spline = False
        if times[0] >= tmin:
            h_pre = self._prop(times, states, h_pre, tmin, orbit.propkw)
            remake_spline = True
        if times[-1] <= tmax:
            h_app = self._prop(times, states, h_app, tmax, orbit.propkw)
            remake_spline = True

        # Always materialize arrays for trimming / lookup
        times_arr = np.asarray(times, dtype=np.float64)
        states_arr = np.asarray(states, dtype=np.float64)
        if times_arr.size == 1:
            # Only defined exactly at the single cached time
            valid = tQuery == times_arr[0]
            tQuery = tQuery[valid]
            if tQuery.size == 0:
                return np.empty((0, 3)), np.empty((0, 3)), valid
            out = np.repeat(states_arr, tQuery.size, axis=0)
            return out[:, 0:3], out[:, 3:6], valid

        if remake_spline or spline is None:
            spline = _StateInterpolant.build(
                self, times_arr, states_arr, orbit.propkw,
                previous=spline, fallback=make_interp_spline,
            )
            container.clear()
            container.extend([times, states, h_pre, h_app, spline])
            times_arr = np.asarray(times, dtype=np.float64)
            states_arr = np.asarray(states, dtype=np.float64)

        valid = (tQuery >= times_arr[0]) & (tQuery <= times_arr[-1])
        tQuery = tQuery[valid]
        if tQuery.size == 0:
            return np.empty((0, 3)), np.empty((0, 3)), valid

        # Exact knot lookup (prevents tiny spline-at-knot drift)
        idx = np.searchsorted(times_arr, tQuery)
        exact = np.zeros(tQuery.size, dtype=bool)
        ok = idx < times_arr.size
        exact[ok] = np.isclose(times_arr[idx[ok]], tQuery[ok], rtol=0.0, atol=1e-9)

        out = np.empty((tQuery.size, 6), dtype=np.float64)
        if np.all(exact):
            out[:] = states_arr[idx]
        else:
            out[exact] = states_arr[idx[exact]]
            out[~exact] = spline(tQuery[~exact])

        return out[:, 0:3], out[:, 3:6], valid


class RK4Propagator(RKPropagator):
    """Runge-Kutta 4th order numerical integrator.

    Parameters
    ----------
    accel : ssapy.Accel
        Accel object containing the acceleration model by which to propagate.
    h : float
        Step size in seconds.  Reasonable values are ~50s for LEO propagations
        over a ~day for ~meter accuracy, or 1000s for GEO propagations over a
        few days with ~meter accuracy.  For best results, check for convergence.
    backend : {"auto", "jax", "legacy"}
        ``"auto"`` (default) runs the compiled JAX engine
        (:mod:`ssapy.fast_propagation`) when the force model is supported
        and the job is large enough; otherwise the legacy Python loop.  ``"jax"`` forces the engine, ``"legacy"`` the loop.  The engine
        steps exactly onto each requested time instead of interpolating.
    """
    _minPoints = 3
    _jax_method = "rk4"

    def _engine_spec(self):
        return (self.h, "rk4", {}, self.h)

    def __init__(self, accel, h, backend="auto"):
        self.accel = accel
        self.h = _positive_step(h)
        self.backend = _check_backend(backend)

    def __repr__(self):
        if self.backend == "auto":
            return "RK4Propagator({!r}, {!r})".format(self.accel, self.h)
        return "RK4Propagator({!r}, {!r}, backend={!r})".format(self.accel, self.h, self.backend)

    def _prop(self, times, states, h, tthresh, propkw):
        """Propagate in one direction.

        Parameters
        ----------
        times : collections.deque of float
            Known times.  Must be non-empty.  Will be mutated.
        states : collections.deque of ndarray
            Known states.  Must be non-empty.  Will be mutated.
        h : float
            time increment
        tthresh : float
            Stop when crossing this boundary
        propkw : dict
            orbit.propkw arguments

        Returns
        -------
        h : float
            final time increment
        """
        def fp(s, t):
            r = s[0:3]
            v = s[3:6]
            return np.hstack([v, _safe_accel(self.accel, r, v, t, propkw)])

        if h > 0:
            t = times[-1]
            state = states[-1]
            pred = lambda t: t <= tthresh
        else:
            t = times[0]
            state = states[0]
            pred = lambda t: t >= tthresh

        keepGoing = True
        while keepGoing:
            _check_step_progress(t, h)
            # test here so we always get 1 extra iteration...
            if not pred(t) and len(times) >= self._minPoints:
                keepGoing = False
            k1 = fp(state, t)
            k2 = fp(state + 0.5 * h * k1, t + 0.5 * h)
            k3 = fp(state + 0.5 * h * k2, t + 0.5 * h)
            k4 = fp(state + h * k3, t + h)
            state = state + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            t = t + h
            
            if _termination_hit(state, t):
                break
            if h > 0:
                states.append(state)
                times.append(t)
            else:
                states.appendleft(state)
                times.appendleft(t)

        return h

    def __hash__(self):
        return hash((
            "RK4Propagator",
            self.accel,
            self.h,
            self.backend
        ))

    def __eq__(self, rhs):
        if not isinstance(rhs, RK4Propagator):
            return False
        return (
            self.accel == rhs.accel and self.h == rhs.h and self.backend == rhs.backend
        )


class RK8Propagator(RKPropagator):
    """Runge-Kutta 8th order numerical integrator.

    Parameters
    ----------
    accel : ssapy.Accel
        Accel object containing the acceleration model by which to propagate.
    h : float
        Step size in seconds.  ~70s yields accuracy of ~1e-6 meters at GEO over
        a couple of days.  ~20s yields accuracy of ~1e-5 meters at LEO over a
        few hours.
    backend : {"auto", "jax", "legacy"}
        ``"auto"`` (default) runs the compiled JAX engine
        (:mod:`ssapy.fast_propagation`) when the force model is supported
        and the job is large enough; otherwise the legacy Python loop.  ``"jax"`` forces the engine, ``"legacy"`` the loop.  The engine
        steps exactly onto each requested time instead of interpolating.
    """
    _minPoints = 7
    _jax_method = "rk8"

    def _engine_spec(self):
        return (self.h, self._jax_method, {}, self.h) if self._jax_method else None

    def __init__(self, accel, h, backend="auto"):
        self.accel = accel
        self.h = _positive_step(h)
        self.backend = _check_backend(backend)

    # Class level variables for Butcher tableau
    c = np.array([0, 1 / 18, 1 / 12, 1 / 8, 5 / 16, 3 / 8, 59 / 400, 93 / 200, 5490023248 / 9719169821, 13 / 20, 1201146811 / 1299019798, 1, 1], dtype=np.float64)
    a = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [1 / 18, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [1 / 48, 1 / 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [1 / 32, 0, 3 / 32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [5 / 16, 0, -75 / 64, 75 / 64, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                  [3 / 80, 0, 0, 3 / 16, 3 / 20, 0, 0, 0, 0, 0, 0, 0, 0],
                  [29443841 / 614563906, 0, 0, 77736538 / 692538347, -28693883 / 1125000000, 23124283 / 1800000000, 0, 0, 0, 0, 0, 0, 0],
                  [16016141 / 946692911, 0, 0, 61564180 / 158732637, 22789713 / 633445777, 545815736 / 2771057229, -180193667 / 1043307555, 0, 0, 0, 0, 0, 0],
                  [39632708 / 573591083, 0, 0, -433636366 / 683701615, -421739975 / 2616292301, 100302831 / 723423059, 790204164 / 839813087, 800635310 / 3783071287, 0, 0, 0, 0, 0],
                  [246121993 / 1340847787, 0, 0, -37695042795 / 15268766246, -309121744 / 1061227803, -12992083 / 490766935, 6005943493 / 2108947869, 393006217 / 1396673457, 123872331 / 1001029789, 0, 0, 0, 0],
                  [-1028468189 / 846180014, 0, 0, 8478235783 / 508512852, 1311729495 / 1432422823, -10304129995 / 1701304382, -48777925059 / 3047939560, 15336726248 / 1032824649, -45442868181 / 3398467696, 3065993473 / 597172653, 0, 0, 0],
                  [185892177 / 718116043, 0, 0, -3185094517 / 667107341, -477755414 / 1098053517, -703635378 / 230739211, 5731566787 / 1027545527, 5232866602 / 850066563, -4093664535 / 808688257, 3962137247 / 1805957418, 65686358 / 487910083, 0, 0],
                  [403863854 / 491063109, 0, 0, -5068492393 / 434740067, -411421997 / 543043805, 652783627 / 914296604, 11173962825 / 925320556, -13158990841 / 6184727034, 3936647629 / 1978049680, -160528059 / 685178525, 248638103 / 1413531060, 0, 0]], dtype=np.float64)
    b8 = np.array([14005451 / 335480064, 0, 0, 0, 0, -59238493 / 1068277825, 181606767 / 758867731, 561292985 / 797845732, -1041891430 / 1371343529, 760417239 / 1151165299, 118820643 / 751138087, -528747749 / 2220607170, 1 / 4], dtype=np.float64)

    def __repr__(self):
        if self.backend == "auto":
            return "RK8Propagator({!r}, {!r})".format(self.accel, self.h)
        return "RK8Propagator({!r}, {!r}, backend={!r})".format(self.accel, self.h, self.backend)

    def _prop(self, times, states, h, tthresh, propkw):
        """Propagate in one direction.

        Parameters
        ----------
        times : collections.deque of float
            Know times.  Must be non-empty.  Will be mutated.
        state : collections.deque of ndarray
            Known states.  Must be non-empty.  Will be mutated.
        h : float
            time increment
        tthresh : float
            Stop when crossing this boundary
        propkw : dict
            orbit.propkw arguments

        Returns
        -------
        h : float
            final time increment
        """
        # Make local to save typing, and dot lookups.
        c = self.c
        a = self.a
        b8 = self.b8

        # Can go forward or backward depending on sign of h
        def fp(s, t):
            r = s[0:3]
            v = s[3:6]
            return np.hstack([v, _safe_accel(self.accel, r, v, t, propkw)])

        if h > 0:
            t = times[-1]
            state = states[-1]
            pred = lambda t: t <= tthresh
        else:
            t = times[0]
            state = states[0]
            pred = lambda t: t >= tthresh
        keepGoing = True
        while keepGoing:
            _check_step_progress(t, h)
            # test here so we always get 1 extra iteration, which seems to
            # interpolate better
            if not pred(t) and len(times) >= self._minPoints:
                keepGoing = False
            k = np.zeros((13, 6), dtype=np.float64)
            for i in range(13):
                k[i] = h * fp(state + np.dot(a[i], k), t + c[i] * h)
            state = state + np.dot(b8, k)
            t = t + h
            if _termination_hit(state, t):
                break
            if h > 0:
                states.append(state)
                times.append(t)
            else:
                states.appendleft(state)
                times.appendleft(t)

        return h

    def __hash__(self):
        return hash((
            "RK8Propagator",
            self.accel,
            self.h,
            self.backend
        ))

    def __eq__(self, rhs):
        if not isinstance(rhs, RK8Propagator):
            return False
        return (
            self.accel == rhs.accel and self.h == rhs.h and self.backend == rhs.backend
        )


class RK78Propagator(RK8Propagator):
    """Runge-Kutta 8th order numerical integrator with adaptive step size
    computed from embedded 7th order integrator error estimate.

    Parameters
    ----------
    accel : ssapy.Accel
        Accel object containing the acceleration model by which to propagate.
    h : float
        Initial step size in seconds.  A few 10s of seconds is usually a good
        starting point here; it'll automatically be adjusted by the algorithm.
    tol : float or array of float.
        Tolerance for a single integrator step.  Used to adaptively change the
        integrator step size.  Broadcasts to 6-dimensions.  A good target is
        usually ~[1e-6, 1e-6, 1e-6, 1e-9, 1e-9, 1e-9] for cm accuracy at GEO
        over a few days, or around LEO over a few hours.
    backend : {"auto", "jax", "legacy"}
        ``"auto"`` (default) runs the compiled adaptive JAX engine (same
        tableau and step control, stepping exactly onto requested times) when
        the force model is supported and the job is large enough; ``"jax"`` forces it, ``"legacy"`` keeps the Python loop.
    """
    _minPoints = 7
    _jax_method = "rk78"

    def _engine_spec(self):
        return (self.h, "rk78", {"atol": self.tol}, _ADAPTIVE_TYPICAL_STEP)

    def __init__(self, accel, h, tol=(1e-6,) * 3 + (1e-9,) * 3, backend="auto"):
        self.accel = accel
        self.h = _positive_step(h)
        tolerance = np.broadcast_to(np.asarray(tol, dtype=float), (6,))
        if not np.all(np.isfinite(tolerance)) or np.any(tolerance <= 0):
            raise ValueError("tol must contain finite positive tolerances")
        self.tol = tuple(float(value) for value in tolerance)
        self.backend = _check_backend(backend)

    # Inherit most class vars from RK8Propagator, but need b7 coefficients
    b7 = np.array([13451932 / 455176623, 0, 0, 0, 0, -808719846 / 976000145, 1757004468 / 5645159321, 656045339 / 265891186, -3867574721 / 1518517206, 465885868 / 322736535, 53011238 / 667516719, 2 / 45, 0])

    def __repr__(self):
        if self.backend == "auto":
            return "RK78Propagator({!r}, {!r}, {!r})".format(self.accel, self.h, self.tol)
        return "RK78Propagator({!r}, {!r}, {!r}, backend={!r})".format(self.accel, self.h, self.tol, self.backend)

    def _prop(self, times, states, h, tthresh, propkw):
        """Propagate in one direction.

        Parameters
        ----------
        times : collections.deque of float
            Know times.  Must be non-empty.  Will be mutated.
        state : collections.deque of ndarray
            Known states.  Must be non-empty.  Will be mutated.
        h : float
            time increment
        tthresh : float
            Stop when crossing this boundary
        propkw : dict
            orbit.propkw arguments

        Returns
        -------
        h : float
            final time increment
        """
        # Make local to save typing, and dot lookups.
        c = self.c
        a = self.a
        b8 = self.b8
        b7 = self.b7

        # Can go forward or backward depending on sign of h
        def fp(s, t):
            r = s[0:3]
            v = s[3:6]
            return np.hstack([v, _safe_accel(self.accel, r, v, t, propkw)])

        def step(h, t, state):
            while True:
                _check_step_progress(t, h)
                k = np.zeros((13, 6), dtype=np.float64)
                for i in range(13):
                    k[i] = h * fp(state + np.dot(a[i], k), t + c[i] * h)
                result7 = state + np.dot(b7, k)
                result8 = state + np.dot(b8, k)
                errmax = np.max(np.abs(result7 - result8) / self.tol)
                if not np.isfinite(errmax) or not np.all(np.isfinite(result8)):
                    raise RuntimeError("RK78 encountered a non-finite state or error estimate")
                if errmax > (1.0):
                    h *= max(0.1, 0.9 * errmax**(-1 / 7))
                    continue
                else:
                    # reset size for next step and break
                    errmax = max(errmax, 1e-15)  # avoid underflow
                    hnext = h * min(5.0, 0.9 * errmax**(-1 / 8))
                    return h, result8, hnext

        if h > 0:
            t = times[-1]
            state = states[-1]
            pred = lambda t: t <= tthresh
        else:
            t = times[0]
            state = states[0]
            pred = lambda t: t >= tthresh

        keepGoing = True
        while keepGoing:
            # test here so we always get 1 extra iteration...
            if not pred(t) and len(times) >= self._minPoints:
                keepGoing = False
            h, state, h_next = step(h, t, state)
            t = t + h
            h = h_next
            if _termination_hit(state, t):
                break
            if h > 0:
                states.append(state)
                times.append(t)
            else:
                states.appendleft(state)
                times.appendleft(t)

        return h

    def __hash__(self):
        return hash((
            "RK78Propagator",
            self.accel,
            self.h,
            self.tol,
            self.backend
        ))

    def __eq__(self, rhs):
        if not isinstance(rhs, RK78Propagator):
            return False
        return (
            self.accel == rhs.accel and self.h == rhs.h and self.tol == rhs.tol and self.backend == rhs.backend
        )


class LeapfrogPropagator(RKPropagator):
    """Second-order symplectic leapfrog propagator.

    This propagator uses a fixed-step kick-drift-kick update, also known as
    velocity Verlet / leapfrog integration. It is especially well-suited for
    conservative dynamical systems, where long-term energy behavior is often
    better than with non-symplectic fixed-step methods of similar cost.

    Parameters
    ----------
    accel : ssapy.Accel
        Accel object containing the acceleration model by which to propagate.
    h : float
        Fixed time step in seconds.

    Notes
    -----
    This method is most appropriate for conservative force models. It can still
    be used with non-conservative or time-dependent accelerations, but some of
    the desirable symplectic properties may no longer hold.
    """

    _minPoints = 3

    def __init__(self, accel, h):
        self.accel = accel
        self.h = _positive_step(h)

    def __repr__(self):
        return "LeapfrogPropagator({!r}, {!r})".format(
            self.accel, self.h
        )

    def _prop(self, times, states, h, tthresh, propkw):
        def accel_fn(r, v, t):
            return _safe_accel(self.accel, r, v, t, propkw)

        if h > 0:
            t = times[-1]
            state = states[-1]
            pred = lambda t: t <= tthresh
        else:
            t = times[0]
            state = states[0]
            pred = lambda t: t >= tthresh

        keepGoing = True
        while keepGoing:
            _check_step_progress(t, h)
            if not pred(t) and len(times) >= self._minPoints:
                keepGoing = False

            r = state[0:3]
            v = state[3:6]

            a0 = accel_fn(r, v, t)
            v_half = v + 0.5 * h * a0
            r_new = r + h * v_half
            a1 = accel_fn(r_new, v_half, t + h)
            v_new = v_half + 0.5 * h * a1

            state = np.hstack([r_new, v_new])
            t = t + h

            if _termination_hit(state, t):
                break
            if h > 0:
                states.append(state)
                times.append(t)
            else:
                states.appendleft(state)
                times.appendleft(t)

        return h

    def __hash__(self):
        return hash((
            "LeapfrogPropagator",
            self.accel,
            self.h
        ))

    def __eq__(self, rhs):
        if not isinstance(rhs, LeapfrogPropagator):
            return False
        return (
            self.accel == rhs.accel and self.h == rhs.h
        )


class Leapfrog4Propagator(RKPropagator):
    """Fourth-order symplectic leapfrog propagator.

    This propagator uses a Yoshida-style composition of second-order leapfrog
    steps to achieve fourth-order accuracy while preserving the symplectic
    structure for conservative systems.

    Parameters
    ----------
    accel : ssapy.Accel
        Accel object containing the acceleration model by which to propagate.
    h : float
        Fixed time step in seconds.

    Notes
    -----
    This method is most appropriate for conservative force models. It can still
    be used with non-conservative or time-dependent accelerations, but some of
    the desirable symplectic properties may no longer hold.
    """

    _minPoints = 3

    def __init__(self, accel, h):
        self.accel = accel
        self.h = _positive_step(h)

    def __repr__(self):
        return "Leapfrog4Propagator({!r}, {!r})".format(
            self.accel, self.h
        )

    @staticmethod
    def _leapfrog_step(accel, r, v, t, h, propkw):
        a0 = _safe_accel(accel, r, v, t, propkw)
        v_half = v + 0.5 * h * a0
        r_new = r + h * v_half
        a1 = _safe_accel(accel, r_new, v_half, t + h, propkw)
        v_new = v_half + 0.5 * h * a1
        return r_new, v_new

    def _prop(self, times, states, h, tthresh, propkw):
        w1 = 1.0 / (2.0 - 2.0**(1.0 / 3.0))
        w0 = -2.0**(1.0 / 3.0) / (2.0 - 2.0**(1.0 / 3.0))

        if h > 0:
            t = times[-1]
            state = states[-1]
            pred = lambda t: t <= tthresh
        else:
            t = times[0]
            state = states[0]
            pred = lambda t: t >= tthresh

        keepGoing = True
        while keepGoing:
            _check_step_progress(t, h)
            if not pred(t) and len(times) >= self._minPoints:
                keepGoing = False

            r = state[0:3]
            v = state[3:6]

            h1 = w1 * h
            h0 = w0 * h

            # Substep epochs are offsets from t, and t itself advances by
            # exactly one h per step. Chaining t + h1 + h0 + h1 rounds three
            # times at the ulp of t (2.4e-7 s at GPS 1.4e9), and the bias
            # accumulates: the stored epochs drifted from the integrated
            # states and capped the method near 2 m over 6000 s.
            r, v = self._leapfrog_step(self.accel, r, v, t, h1, propkw)
            t1 = t + h1

            r, v = self._leapfrog_step(self.accel, r, v, t1, h0, propkw)
            t2 = t + (h1 + h0)

            r, v = self._leapfrog_step(self.accel, r, v, t2, h1, propkw)
            t = t + h

            state = np.hstack([r, v])

            if _termination_hit(state, t):
                break
            if h > 0:
                states.append(state)
                times.append(t)
            else:
                states.appendleft(state)
                times.appendleft(t)

        return h

    def __hash__(self):
        return hash((
            "Leapfrog4Propagator",
            self.accel,
            self.h
        ))

    def __eq__(self, rhs):
        if not isinstance(rhs, Leapfrog4Propagator):
            return False
        return (
            self.accel == rhs.accel and self.h == rhs.h
        )


def default_numerical(*args, cls=None, accel=None, extra_accel=None):
    """Construct a numerical propagator with sensible default acceleration.

    Parameters
    ----------
    *args : list
        Arguments to Propagator
    cls : Propagator
        class to use.  Default of None means SciPyPropagator (DOP853), which
        runs on the compiled JAX engine for large jobs;
        pass ``cls=partial(SciPyPropagator, ode_kwargs=..., backend="legacy")``
        for SciPy itself.
    accel : Accel
        acceleration model to use.  Default of None means Earth(4, 4), sun, moon.
    extra_accel : Accel or list of Accel, optional
        Additional accelerations to add to `accel`.

    Returns
    -------
    Instance of Propagator with desired Accel model.
    """
    from .accel import AccelKepler, AccelSum
    from .gravity import AccelHarmonic, AccelThirdBody
    from .body import get_body
    if accel is None:
        earth = get_body("earth")
        aK = AccelKepler(earth.mu)
        aH = AccelHarmonic(earth, 4, 4)
        aSun = AccelThirdBody(get_body("sun"))
        aMoon = AccelThirdBody(get_body("moon"))
        accellist = [aK, aH, aSun, aMoon]
        if extra_accel is not None:
            if not isinstance(extra_accel, list):
                extra_accel = [extra_accel]
            accellist += extra_accel
        accel = AccelSum(accellist)
    if cls is None:
        from functools import partial
        cls = partial(SciPyPropagator, ode_kwargs=dict(method='DOP853', rtol=1e-9, atol=(1e-1, 1e-1, 1e-1, 1e-4, 1e-4, 1e-4)))
    return cls(accel, *args)
