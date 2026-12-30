"""ssapy.dynamics force models and data sources against SSAPy's legacy
implementations (NumPy backend), and JAX / CasADi against NumPy."""

import numpy as np
import pytest

import ssapy.dynamics as sd
from ssapy import accel as LA
from ssapy import gravity as LG
from ssapy.body import EarthOrientation as LegacyEarthOrientation
from ssapy.body import MoonOrientation as LegacyMoonOrientation
from ssapy.body import MoonPosition, PlanetPosition, SunPosition, get_body
from ssapy.constants import EARTH_MU
from ssapy.dynamics.data import (AnalyticMoon, AnalyticSun, EarthOrientation, HarrisPriester,
                                 HarrisPriesterSmooth, MoonOrientation, Smooth, SpkBody)
from ssapy.dynamics.forces import (AtmosphericDrag, ControlAcceleration, CylindricalShadow,
                                   EarthRadiationPressure, ScheduledAcceleration,
                                   SmoothCylindricalShadow, SolarRadiationPressure,
                                   SphericalHarmonics, ThirdBody)
from ssapy.utils import moonPos, sunPos

EPOCH = 1.4e9
SPAN = sd.TimeSpan(EPOCH, 0.0, 3 * 86400.0)
KW = dict(area=2.0, mass=500.0, CR=1.3, CD=2.2)
TOL = 1e-10      # observed agreement with legacy is 1e-11 or better


def _states(n, radii, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        rad = rng.choice(radii)
        d = rng.standard_normal(3)
        d /= np.linalg.norm(d)
        v = np.cross(d, rng.standard_normal(3))
        v = v / np.linalg.norm(v) * np.sqrt(EARTH_MU / rad)
        out.append((rng.uniform(SPAN.start, SPAN.end), rad * d, v))
    return out


LEO_TO_CISLUNAR = _states(20, [6.8e6, 7.2e6, 2.6e7, 4.2e7, 3.0e8])
LOW_LEO = _states(20, [6.6e6, 6.7e6, 6.8e6, 6.9e6], seed=1)


def _earth():
    e = get_body("earth")
    e.orientation = LegacyEarthOrientation(recalc_threshold=0.0)
    return e


def _cases():
    return [
        ("harmonics-earth", lambda: SphericalHarmonics("EGM84", 8),
         lambda: LG.AccelHarmonic(_earth(), 8, 8), TOL, LEO_TO_CISLUNAR),
        ("harmonics-egm96-20", lambda: SphericalHarmonics("EGM96", 20),
         lambda: LG.AccelHarmonic(_earth_egm96(), 20, 20), TOL, LEO_TO_CISLUNAR),
        ("harmonics-earth-8x3", lambda: SphericalHarmonics("EGM84", 8, 3),
         lambda: LG.AccelHarmonic(_earth(), 8, 3), TOL, LEO_TO_CISLUNAR),
        ("harmonics-moon", lambda: SphericalHarmonics("GRGM1200A", 6),
         lambda: LG.AccelHarmonic(get_body("moon"), 6, 6), TOL, LEO_TO_CISLUNAR),
        ("third-sun", lambda: ThirdBody("sun"), lambda: LG.AccelThirdBody(get_body("sun")), TOL, LEO_TO_CISLUNAR),
        ("third-moon", lambda: ThirdBody("moon"), lambda: LG.AccelThirdBody(get_body("moon")), TOL, LEO_TO_CISLUNAR),
        ("third-jupiter", lambda: ThirdBody("jupiter"),
         lambda: LG.AccelThirdBody(get_body("jupiter")), TOL, LEO_TO_CISLUNAR),
        ("srp", lambda: SolarRadiationPressure(), lambda: LA.AccelSolRad(), TOL, LEO_TO_CISLUNAR),
        ("earth-radiation", lambda: EarthRadiationPressure(), lambda: LA.AccelEarthRad(), TOL, LEO_TO_CISLUNAR),
        ("drag", lambda: AtmosphericDrag(), lambda: LA.AccelDrag(recalc_threshold=0.0), TOL, LOW_LEO),
        ("burn-ntw", lambda: ScheduledAcceleration([1e-3, 2e-3, -1e-3], [1e4, 1.5e5]),
         lambda: LA.AccelConstNTW([1e-3, 2e-3, -1e-3], [EPOCH + 1e4, EPOCH + 1.5e5]), TOL, LEO_TO_CISLUNAR),
    ]


def _earth_egm96():
    e = get_body("earth", model="EGM96")
    e.orientation = LegacyEarthOrientation(recalc_threshold=0.0)
    return e


@pytest.fixture(scope="module")
def bound_cases():
    out = {}
    for name, new, old, tol, pts in _cases():
        dyn = sd.PerturbedOrbit([new()], central=None).bind(SPAN)
        out[name] = (dyn, old(), tol, pts)
    return out


def _params(dyn):
    """Legacy keyword values where they apply, declared defaults otherwise."""
    return sd.merge_parameters(dyn.parameters(), {p.name: KW[p.name] for p in dyn.parameters() if p.name in KW})


def _scale(vals):
    return max(np.max(np.linalg.norm(vals, axis=1)), 1e-300)


@pytest.mark.parametrize("name", [c[0] for c in _cases()])
def test_force_matches_legacy(bound_cases, name):
    dyn, legacy, tol, pts = bound_cases[name]
    f = dyn.numpy()
    p = _params(dyn)
    new = np.array([f(t, np.concatenate([r, v]), params=p)[3:] for t, r, v in pts])
    old = np.array([legacy(r, v, EPOCH + t, **KW) for t, r, v in pts])
    err = np.max(np.linalg.norm(new - old, axis=1) / np.maximum(np.linalg.norm(old, axis=1), 1e-9 * _scale(old)))
    assert err < tol, err


@pytest.mark.parametrize("backend", ["jax", "casadi"])
@pytest.mark.parametrize("name", [c[0] for c in _cases()])
def test_force_backends_agree(bound_cases, name, backend):
    pytest.importorskip(backend)
    dyn, _, _, pts = bound_cases[name]
    f = dyn.numpy()
    p = _params(dyn)
    if backend == "jax":
        g = dyn.jax()
        other = lambda t, x: np.asarray(g(t, x, params=p))  # noqa: E731
    else:
        F = dyn.casadi(params=p)
        other = lambda t, x: np.array(F(t, x)).ravel()  # noqa: E731
    ref = np.array([f(t, np.concatenate([r, v]), params=p)[3:] for t, r, v in pts])
    got = np.array([other(t, np.concatenate([r, v]))[3:] for t, r, v in pts])
    assert np.max(np.abs(got - ref)) <= 1e-9 * _scale(ref)


# -- data sources ---------------------------------------------------------------------------

TIMES = np.linspace(SPAN.start, SPAN.end, 25)


@pytest.mark.parametrize("name,legacy", [("moon", MoonPosition), ("sun", SunPosition),
                                         ("mars", lambda: PlanetPosition(4)), ("saturn", lambda: PlanetPosition(6))])
def test_spk_exact_and_smooth(name, legacy):
    leg = legacy()
    ref = np.array([leg(SPAN.gps(t)) for t in TIMES])
    exact = SpkBody(name).bind(SPAN)
    assert not exact.smooth
    assert np.max(np.linalg.norm(exact.position_numpy(TIMES) - ref, axis=1)) < 1e-3
    smooth = SpkBody(name, fit=Smooth(tol=1e-2)).bind(SPAN)
    assert smooth.smooth and smooth.series[0][1].npiece <= 4
    assert np.max(np.linalg.norm(smooth.position_numpy(TIMES) - ref, axis=1)) < 1e-2


def test_analytic_sun_moon_match_utils():
    xp = sd.get_backend("numpy")
    s, m = AnalyticSun().bind(SPAN), AnalyticMoon().bind(SPAN)
    for t in TIMES:
        np.testing.assert_allclose(s.position(xp, t), sunPos(SPAN.gps(t)), rtol=1e-12)
        np.testing.assert_allclose(m.position(xp, t), moonPos(SPAN.gps(t)), rtol=1e-11)


def test_earth_orientation_fit():
    xp = sd.get_backend("numpy")
    eo = EarthOrientation().bind(SPAN)
    leg = LegacyEarthOrientation(recalc_threshold=0.0)
    err = max(np.max(np.abs(eo.matrix(xp, t) - leg(SPAN.gps(t)))) for t in TIMES)
    assert err < 2e-9
    tight = EarthOrientation(Smooth(tol=1e-10, max_degree=60)).bind(sd.TimeSpan(EPOCH, 0, 86400))
    err = max(np.max(np.abs(tight.matrix(xp, t) - leg(EPOCH + t))) for t in np.linspace(0, 86400, 13))
    assert err < 3e-10


def test_moon_orientation_exact():
    xp = sd.get_backend("numpy")
    mo = MoonOrientation().bind(SPAN)
    leg = LegacyMoonOrientation()
    for t in TIMES:
        np.testing.assert_allclose(mo.matrix(xp, t), leg(SPAN.gps(t)), atol=1e-14)


def test_unbound_raises():
    dyn = sd.PerturbedOrbit([ThirdBody("moon")])
    assert dyn.requires_span() and not dyn.is_bound
    with pytest.raises(sd.NotBoundError):
        dyn.numpy()


# -- smooth variants ------------------------------------------------------------------------

def test_smoothness_flags_and_assert():
    exact = sd.PerturbedOrbit([SolarRadiationPressure(), AtmosphericDrag(), ThirdBody("moon")])
    names = {type(c).__name__ for c in exact.nonsmooth_components()}
    assert names == {"CylindricalShadow", "HarrisPriester", "SpkBody"}
    with pytest.raises(sd.NonSmoothError):
        exact.assert_smooth()
    smooth = sd.PerturbedOrbit([SolarRadiationPressure(shadow=SmoothCylindricalShadow()),
                                AtmosphericDrag(HarrisPriesterSmooth()),
                                ThirdBody(SpkBody("moon", fit=Smooth(1e-2)), mu=4.9e12),
                                ControlAcceleration("rtn")])
    smooth.assert_smooth()


def test_smooth_shadow_limits():
    xp = sd.get_backend("numpy")
    s = np.array([1.5e11, 0, 0])
    sh, hard = SmoothCylindricalShadow(width=1e3), CylindricalShadow()
    for r in ([-7e6, 0, 0], [-7e6, 6.5e6, 0], [7e6, 0, 0], [-4.2e7, 0, 3e6]):
        r = np.array(r, float)
        assert abs(sh.factor(xp, r, s) - hard.factor(xp, r, s)) < 1e-6


def test_smooth_atmosphere_close_and_continuous():
    xp = sd.get_backend("numpy")
    sun = np.array([1.5e11, 2e10, 1e10])
    hp, hs = HarrisPriester(), HarrisPriesterSmooth()
    for h_km in (150.0, 300.0, 400.0, 600.0, 900.0):
        r = np.array([6378137.0 + h_km * 1e3, 0, 0])
        assert abs(hs.density(xp, r, sun) / hp.density(xp, r, sun) - 1) < 0.1
    # derivative jump across a table height: kinked for the exact model only

    def slope_jump(model, h=300e3, d=1.0):
        rho = [model.density(xp, np.array([6378137.0 + hh, 0, 0]), sun) for hh in (h - d, h, h + d)]
        left, right = rho[1] - rho[0], rho[2] - rho[1]
        return abs(right - left) / abs(left)
    assert slope_jump(hp) > 1e-2
    assert slope_jump(hs) < 1e-4


def test_ramped_burn_converges_to_exact():
    xp = sd.get_backend("numpy")
    exact = ScheduledAcceleration([1.0, 0, 0], [100.0, 200.0], frame="inertial")
    ramp = ScheduledAcceleration([1.0, 0, 0], [100.0, 200.0], frame="inertial", ramp=1.0)
    assert ramp.smooth and not exact.smooth
    for t in (50.0, 150.0, 250.0):
        assert abs(exact._switch(xp, t) - ramp._switch(xp, t)) < 1e-12


def test_legacy_adapter_in_legacy_propagator():
    """New forces run inside SSAPy's existing RK8Propagator via ForceAccel."""
    from ssapy import Orbit, rv
    from ssapy.propagator import RK8Propagator
    span = sd.TimeSpan(EPOCH, -3600.0, 7200.0)
    new = LA.AccelKepler() + sd.ForceAccel([SphericalHarmonics("EGM84", 4), ThirdBody("moon")], span)
    old = LA.AccelKepler() + LG.AccelHarmonic(_earth(), 4, 4) + LG.AccelThirdBody(get_body("moon"))
    orbit = Orbit(np.array([7.0e6, 0, 0]), np.array([0, 5.5e3, 5.0e3]), EPOCH)
    times = EPOCH + np.array([600.0, 3600.0])
    r_new, _ = rv(orbit, times, propagator=RK8Propagator(new, 30.0))
    r_old, _ = rv(orbit, times, propagator=RK8Propagator(old, 30.0))
    assert np.max(np.abs(r_new - r_old)) < 1e-4


def test_evaluation_outside_span_raises():
    dyn = sd.PerturbedOrbit([SphericalHarmonics("EGM84", 4), ThirdBody("moon")]).bind(SPAN)
    x = np.array([7e6, 0, 0, 0, 7.5e3, 0])
    dyn.numpy()(SPAN.end, x)
    with pytest.raises(ValueError, match="outside the bound span"):
        dyn.numpy()(SPAN.end + 3600.0, x)
    with pytest.raises(ValueError, match="outside the bound span"):
        sd.ForceAccel([ThirdBody("moon")], SPAN)(x[:3], x[3:], EPOCH - 3600.0)
    scaled = sd.Scaled(dyn, 6378137.0, 806.81)
    scaled.numpy()(SPAN.end / 806.81, x / scaled.state_scale)
    with pytest.raises(ValueError):
        scaled.numpy()(SPAN.end / 806.81 + 1.0, x / scaled.state_scale)


def test_conflicting_parameter_defaults_raise():
    with pytest.raises(ValueError, match="conflicting defaults"):
        sd.PerturbedOrbit([SolarRadiationPressure(mass=500.0), AtmosphericDrag(mass=1000.0)]).parameters()
    same = sd.PerturbedOrbit([SolarRadiationPressure(mass=500.0), AtmosphericDrag(mass=500.0, CD=2.2)])
    assert {p.name: p.default for p in same.parameters()}["mass"] == 500.0


def test_burn_off_is_zero_for_degenerate_state():
    """Legacy returns zeros while off even where the NTW basis is undefined."""
    f = sd.PerturbedOrbit([ScheduledAcceleration([1e-3, 0, 0], [1e4, 2e4])], central=None).bind(SPAN).numpy()
    with np.errstate(invalid="ignore", divide="ignore"):    # the basis itself is undefined here
        np.testing.assert_array_equal(f(0.0, np.array([7e6, 0, 0, 0, 0, 0]))[3:], np.zeros(3))
        np.testing.assert_array_equal(f(0.0, np.array([7e6, 0, 0, 10.0, 0, 0]))[3:], np.zeros(3))


def test_casadi_mx_gather_matches_numpy():
    """Long exact tables use the MX gather path (> 16 pieces)."""
    pytest.importorskip("casadi")
    span = sd.TimeSpan(EPOCH, 0.0, 90 * 86400.0)
    moon = SpkBody("moon").bind(span)
    assert moon.series[0][1].npiece > 16
    dyn = sd.PerturbedOrbit([ThirdBody(moon, mu=4.9e12)], central=None).bind(span)
    F, f = dyn.casadi(sym="MX"), dyn.numpy()
    x = np.array([7e6, 1e6, -2e6, 0, 7e3, 1e3])
    for t in np.linspace(0, 90 * 86400.0, 11):
        np.testing.assert_allclose(np.array(F(t, x)).ravel(), f(t, x), rtol=1e-12, atol=1e-18)
