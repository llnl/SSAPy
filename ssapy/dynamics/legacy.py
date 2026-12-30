"""Interoperability with SSAPy's existing :class:`~ssapy.accel.Accel` API.

* :class:`ForceAccel` lets new force models run inside every existing
  propagator (``SciPyPropagator``, ``RK8Propagator``...), and so through
  :func:`ssapy.rv`.
* :func:`from_accel` converts a legacy ``Accel`` composition into an
  equivalent :class:`~ssapy.dynamics.PerturbedOrbit`.  SSAPy's propagators use
  it to run users' existing force models on the fast JAX engine
  (:mod:`ssapy.fast_propagation`) without any change to their code.
"""

import numpy as np

from ..accel import Accel
from .backends import get_backend
from .compile import merge_parameters
from .forces.base import Force, ForceSum

__all__ = ["ForceAccel", "from_accel", "UnsupportedAccelError"]


class UnsupportedAccelError(TypeError):
    """A legacy Accel cannot be represented by ``ssapy.dynamics`` models."""


class ForceAccel(Accel):
    """Wrap forces as a legacy ``Accel``: ``accel(r, v, t_gps, **params)``.

    Parameters
    ----------
    forces : Force or list of Force
        Without controls.
    span : TimeSpan
        Data window; ``t_gps`` must fall inside it (raises otherwise).
    **defaults
        Parameter values used when not passed at call time.  Legacy keyword
        arguments (``area``, ``mass``, ``CR``...) and ``orbit.propkw`` map onto
        parameters by name.
    """

    def __init__(self, forces, span, **defaults):
        super().__init__()
        forces = forces if isinstance(forces, (list, tuple)) else [forces]
        self.forces = ForceSum(forces).bind(span)
        if self.forces.controls:
            raise ValueError("controlled forces cannot be used as a legacy Accel")
        self.span = span
        self._declared = self.forces.parameters()
        self._names = {q.name for q in self._declared}
        self.defaults = {k: v for k, v in defaults.items() if k in self._names}
        self._xp = get_backend("numpy")
        self._ctx = self.forces.context

    def __call__(self, r, v, t, **kwargs):
        tm = float(t) - self.span.epoch
        self.forces.check_time(tm)
        given = dict(self.defaults)
        given.update({k: val for k, val in kwargs.items() if k in self._names})   # ignore unrelated propkw
        p = merge_parameters(self._declared, given)
        return np.asarray(self.forces.accel(self._xp, tm, np.asarray(r, float), np.asarray(v, float),
                                            self._ctx(p, np.zeros(0))))

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other


class _ScaledForce(Force):
    """``factor * force`` (legacy ``AccelProd``)."""

    component_attrs = ("force",)

    def __init__(self, force, factor):
        self.force, self.factor = force, float(factor)
        self.controls = force.controls

    def accel(self, xp, t, r, v, ctx):
        return self.factor * self.force.accel(xp, t, r, v, ctx)

    def __repr__(self):
        return f"{self.factor:g} * {self.force!r}"


def _flatten(accel, factor=1.0):
    """Yield ``(leaf_accel, factor)`` for sums and constant products."""
    from ..accel import AccelProd, AccelSum
    if isinstance(accel, AccelSum):
        for a in accel.accels:
            yield from _flatten(a, factor)
    elif isinstance(accel, AccelProd):
        if not np.isscalar(accel.factor):
            raise UnsupportedAccelError("AccelProd with a non-scalar factor")
        yield from _flatten(accel.accel, factor * float(accel.factor))
    else:
        yield accel, factor


def _position_source(body, t_probe):
    from .. import body as B
    from .data.ephemeris import Origin, SpkBody
    pos = body.position
    family = getattr(getattr(pos, "_ephemeris", None), "family", None)
    if isinstance(pos, B.MoonPosition):
        return SpkBody("moon", ephemeris=family), "moon"
    if isinstance(pos, B.SunPosition):
        return SpkBody("sun", ephemeris=family), "sun"
    if isinstance(pos, B.PlanetPosition):
        names = {1: "mercury", 2: "venus", 4: "mars", 5: "jupiter", 6: "saturn", 7: "uranus", 8: "neptune"}
        if pos.planet_index not in names:
            raise UnsupportedAccelError(f"planet index {pos.planet_index}")
        name = names[pos.planet_index]
        return SpkBody(name, ephemeris=family), name
    # A custom callable: only the (default) fixed origin is representable.
    try:
        at_rest = all(np.allclose(np.asarray(pos(t), float), 0.0) for t in (t_probe, t_probe + 86400.0))
    except Exception as exc:
        raise UnsupportedAccelError(f"body position {pos!r}") from exc
    if not at_rest:
        raise UnsupportedAccelError(f"custom body position {pos!r}")
    return Origin(), None


def _orientation_source(body, t_probe):
    from .. import body as B
    from .data.orientation import EarthOrientation, FixedOrientation, MoonOrientation
    ori = body.orientation
    if isinstance(ori, B.EarthOrientation):
        return EarthOrientation()
    if isinstance(ori, B.MoonOrientation):
        return MoonOrientation()
    try:
        E = np.asarray(ori(t_probe), float)
        constant = np.allclose(np.asarray(ori(t_probe + 86400.0), float), E)
    except Exception as exc:
        raise UnsupportedAccelError(f"body orientation {ori!r}") from exc
    if not constant:
        raise UnsupportedAccelError(f"custom body orientation {ori!r}")
    return FixedOrientation(E)


def from_accel(accel, epoch):
    """Equivalent :class:`~ssapy.dynamics.PerturbedOrbit` (Cartesian, unbound)
    of a legacy ``Accel`` composition, for model time measured from GPS
    ``epoch`` (needed for scheduled maneuvers).

    Supported: ``AccelKepler`` (at most one: the central term),
    ``AccelHarmonic`` (Earth/Moon bodies from :func:`ssapy.get_body`, or
    bodies at the origin with constant orientation), ``AccelThirdBody`` (SPK
    bodies), ``AccelSolRad``, ``AccelEarthRad``, ``AccelDrag``,
    ``AccelConstNTW``, :class:`ForceAccel`, and sums / constant products of
    these.  Anything else raises :class:`UnsupportedAccelError`.

    The result reproduces the legacy model: harmonics keep their model GM
    (their ``mu_<body>`` default is the body's GM), radiation/drag keep the
    legacy analytic Sun and their keyword defaults.  Runtime parameters are
    named as in ``ssapy.dynamics`` (``area``, ``mass``, ``CR``, ``CD``,
    ``mu_<body>``) and so map onto ``orbit.propkw`` keys.
    """
    from .. import accel as A
    from .. import gravity as G
    from .formulations.orbit import PerturbedOrbit
    from .forces.drag import AtmosphericDrag
    from .forces.gravity import SphericalHarmonics, ThirdBody
    from .forces.radiation import EarthRadiationPressure, SolarRadiationPressure
    from .forces.thrust import ScheduledAcceleration

    leaves = list(_flatten(accel))
    kepler = [float(leaf.mu) * factor for leaf, factor in leaves if isinstance(leaf, A.AccelKepler)]
    if len(kepler) > 1:
        raise UnsupportedAccelError("more than one AccelKepler term")
    central_mu = kepler[0] if kepler else None
    forces = []
    for leaf, factor in leaves:
        if isinstance(leaf, A.AccelKepler):
            continue
        if isinstance(leaf, G.AccelHarmonic):
            body = leaf.body
            position, name = _position_source(body, epoch)
            orientation = _orientation_source(body, epoch)
            gm_name = name or "earth"          # a body at the origin is the central body
            # The harmonics' GM default must equal the central GM default (one
            # shared parameter); at the default the legacy model-GM value results.
            gm_mu = central_mu if (gm_name == "earth" and central_mu is not None) else body.mu
            force = SphericalHarmonics(body.harmonics, leaf.n_max, leaf.m_max, orientation=orientation,
                                       position=position, body=gm_name, mu=gm_mu)
        elif isinstance(leaf, G.AccelThirdBody):
            source, name = _position_source(leaf.body, epoch)
            if name is None:
                raise UnsupportedAccelError("third body at the origin")
            force = ThirdBody(source, mu=leaf.body.mu, name=name)
        elif isinstance(leaf, A.AccelSolRad):
            force = SolarRadiationPressure(**leaf.defaultkw)
        elif isinstance(leaf, A.AccelEarthRad):
            force = EarthRadiationPressure(**leaf.defaultkw)
        elif isinstance(leaf, A.AccelDrag):
            force = AtmosphericDrag(**leaf.defaultkw)
        elif isinstance(leaf, A.AccelConstNTW):
            force = ScheduledAcceleration.from_gps(leaf.accelntw, leaf.time_breakpoints, epoch, frame="ntw")
        elif isinstance(leaf, ForceAccel):
            if leaf.defaults:
                raise UnsupportedAccelError("ForceAccel with call-level defaults (set them on the forces)")
            force = ForceSum(leaf.forces.forces)
        else:
            raise UnsupportedAccelError(f"no ssapy.dynamics equivalent for {type(leaf).__name__}")
        forces.append(force if factor == 1.0 else _ScaledForce(force, factor))
    if central_mu is None:
        return PerturbedOrbit(forces, central=None)
    return PerturbedOrbit(forces, central="earth", mu=central_mu)
