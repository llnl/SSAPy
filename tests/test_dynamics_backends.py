"""Cross-backend edge-case registry.

Every component is evaluated at its awkward points -- shadow and switch
boundaries, atmosphere table heights and limits, ephemeris segment joins,
span ends, near-singular element sets -- with NumPy, JAX and CasADi (SX and
MX), which must agree.  Random-sample tests rarely hit these points, and they
are where backend-specific behaviour (``where`` vs ``if_else`` semantics,
index clipping, comparison edge cases) would diverge.

Add an entry to CASES for every new component.
"""

import numpy as np
import pytest

import ssapy.dynamics as sd
from ssapy.constants import EARTH_RADIUS
from ssapy.dynamics.data import HarrisPriester, HarrisPriesterSmooth, Smooth, SpkBody
from ssapy.dynamics.forces import (AtmosphericDrag, ControlAcceleration, CylindricalShadow,
                                   EarthRadiationPressure, ScheduledAcceleration,
                                   SmoothCylindricalShadow, SolarRadiationPressure, SphericalHarmonics,
                                   ThirdBody)

EPOCH = 1.4e9
SPAN = sd.TimeSpan(EPOCH, 0.0, 10 * 86400.0)
V_LEO = np.array([0.0, 7.5e3, 1.0e3])


def _sun_dir(t):
    s = sd.data.AnalyticSun().bind(SPAN).position(sd.get_backend("numpy"), t)
    return s / np.linalg.norm(s)


def _shadow_states():
    """Points on and either side of the cylindrical shadow wall and terminator."""
    t = 3600.0
    s = _sun_dir(t)
    perp = np.cross(s, [0, 0, 1.0])
    perp /= np.linalg.norm(perp)
    out = []
    for axial in (-7e6, -1.0, 0.0, 1.0):
        for d in (EARTH_RADIUS - 1.0, EARTH_RADIUS, EARTH_RADIUS + 1.0):
            out.append((t, np.concatenate([axial * s + d * perp, V_LEO])))
    return out


def _altitude_states(heights_km):
    return [(1800.0, np.concatenate([[EARTH_RADIUS + h * 1e3, 0.0, 0.0], V_LEO])) for h in heights_km]


def _segment_times(body):
    s = SpkBody(body).bind(SPAN).series[0][1]
    joins = s.t0 + s.dt * np.arange(1, s.npiece)
    joins = joins[(joins > SPAN.start) & (joins < SPAN.end)][:3]
    return [SPAN.start, SPAN.end] + [t for j in joins for t in (j - 1e-3, j, j + 1e-3)]


_HP_EDGES = [99.0, 100.0, 120.0, 300.0, 300.000001, 999.999, 1000.0, 1000.001, 1200.0]

CASES = {
    "srp-exact-shadow": (lambda: [SolarRadiationPressure(shadow=CylindricalShadow(), CR=1.3, area=2.0, mass=500.0)],
                         _shadow_states),
    "srp-smooth-shadow": (lambda: [SolarRadiationPressure(shadow=SmoothCylindricalShadow(1e3), CR=1.3, area=2.0,
                                                          mass=500.0)], _shadow_states),
    "earth-radiation-inside": (lambda: [EarthRadiationPressure(CR=1.3, area=2.0, mass=500.0)],
                               lambda: _altitude_states([-100.0, 0.0, 1.0, 400.0])),
    "drag-exact-table": (lambda: [AtmosphericDrag(HarrisPriester(), CD=2.2, area=2.0, mass=500.0)],
                         lambda: _altitude_states(_HP_EDGES)),
    "drag-smooth-table": (lambda: [AtmosphericDrag(HarrisPriesterSmooth(), CD=2.2, area=2.0, mass=500.0)],
                          lambda: _altitude_states(_HP_EDGES)),
    "moon-exact-segment-joins": (lambda: [ThirdBody("moon")],
                                 lambda: [(t, np.concatenate([[7e6, 1e6, 0], V_LEO])) for t in _segment_times("moon")]),
    "sun-exact-segment-joins": (lambda: [ThirdBody("sun")],
                                lambda: [(t, np.concatenate([[7e6, 1e6, 0], V_LEO])) for t in _segment_times("sun")]),
    "moon-smooth-span-ends": (lambda: [ThirdBody(SpkBody("moon", fit=Smooth(1e-3)))],
                              lambda: [(t, np.concatenate([[7e6, 1e6, 0], V_LEO])) for t in (SPAN.start, SPAN.end)]),
    "harmonics-pole-and-equator": (lambda: [SphericalHarmonics("EGM84", 8)],
                                   lambda: [(100.0, np.concatenate([p, V_LEO])) for p in
                                            ([0, 0, 7e6], [0, 0, -7e6], [7e6, 0, 0], [1e-3, 0, 7e6])]),
    "burn-switch-times": (lambda: [ScheduledAcceleration([1e-3, 2e-3, 0], [1000.0, 2000.0])],
                          lambda: [(t, np.concatenate([[7e6, 0, 0], V_LEO])) for t in
                                   (999.999, 1000.0, 1000.001, 1999.999, 2000.0, 2000.001)]),
    "rtn-control": (lambda: [ControlAcceleration("rtn")],
                    lambda: [(0.0, np.concatenate([[7e6, 0, 0], V_LEO]))]),
}


@pytest.fixture(scope="module")
def evaluators():
    pytest.importorskip("jax")
    pytest.importorskip("casadi")
    out = {}
    for name, (forces, states) in CASES.items():
        dyn = sd.PerturbedOrbit(forces(), central=None).bind(SPAN)
        p = sd.merge_parameters(dyn.parameters(), {})
        u = np.array([1e-4, -2e-4, 3e-4]) if dyn.nu else None
        f_np, f_jx = dyn.numpy(), dyn.jax()
        F_sx, F_mx = dyn.casadi("SX"), dyn.casadi("MX")
        uargs = [u] if dyn.nu else []
        evals = {
            "numpy": lambda t, x, f=f_np, u=u, p=p: f(t, x, u, p),
            "jax": lambda t, x, f=f_jx, u=u, p=p: np.asarray(f(t, x, u, p)),
            "casadi-sx": lambda t, x, F=F_sx, ua=uargs: np.array(F(t, x, *ua)).ravel(),
            "casadi-mx": lambda t, x, F=F_mx, ua=uargs: np.array(F(t, x, *ua)).ravel(),
        }
        out[name] = (evals, states())
    return out


@pytest.mark.parametrize("name", sorted(CASES))
def test_backends_agree_at_edges(evaluators, name):
    evals, states = evaluators[name]
    for t, x in states:
        ref = evals["numpy"](t, x)[3:]
        scale = max(np.max(np.abs(ref)), 1e-300)
        for backend in ("jax", "casadi-sx", "casadi-mx"):
            got = evals[backend](t, x)[3:]
            assert np.array_equal(np.isnan(got), np.isnan(ref)), (backend, t, x)
            ok = ~np.isnan(ref)
            # 1e-17 m/s^2 floor: third-body terms cancel ~6e-3 m/s^2 accelerations
            assert np.all(np.abs(got[ok] - ref[ok]) <= 1e-12 * scale + 1e-17), (backend, t, x, got, ref)
