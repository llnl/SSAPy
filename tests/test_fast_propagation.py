"""The compiled JAX propagation engine behind SSAPy's numerical propagators,
checked against the legacy Python loops it replaces by default."""

import numpy as np
import pytest

from ssapy import Orbit, rv
from ssapy.accel import AccelConstNTW, AccelDrag, AccelKepler, AccelSolRad
from ssapy.body import EarthOrientation, get_body
from ssapy.gravity import AccelHarmonic, AccelThirdBody
from ssapy.propagator import (KeplerianPropagator, LeapfrogPropagator, RK4Propagator, RK8Propagator,
                              RK78Propagator, SciPyPropagator, default_numerical)

jax = pytest.importorskip("jax")

EPOCH = 1.4e9
R0 = np.array([7.0e6, 0.0, 0.0])
V0 = np.array([0.0, 5.5e3, 5.0e3])


@pytest.fixture(scope="module")
def accel():
    earth = get_body("earth")
    earth.orientation = EarthOrientation(recalc_threshold=0.0)    # legacy without its 1-hour PN cache
    return AccelKepler() + AccelHarmonic(earth, 8, 8) + AccelThirdBody(get_body("sun")) + AccelThirdBody(get_body("moon"))


def _rv(prop, orbit, times):
    return rv(orbit, times, propagator=prop)


@pytest.mark.parametrize("cls,h,tol", [(RK8Propagator, 20.0, 1e-3), (RK4Propagator, 5.0, 2e-2)])
def test_fixed_step_matches_legacy(accel, cls, h, tol):
    orbit = Orbit(R0, V0, EPOCH)
    times = EPOCH + np.array([-1800.0, 0.0, 600.0, 3600.0, 3 * 3600.0])
    r_l, v_l = _rv(cls(accel, h, backend="legacy"), orbit, times)
    r_j, v_j = _rv(cls(accel, h, backend="jax"), orbit, times)
    assert np.abs(r_j - r_l).max() < tol
    assert np.abs(v_j - v_l).max() < tol * 1e-2


def test_rk78_matches_legacy(accel):
    orbit = Orbit(R0, V0, EPOCH)
    times = EPOCH + np.linspace(-3600.0, 86400.0, 9)
    r_l, _ = _rv(RK78Propagator(accel, 30.0, backend="legacy"), orbit, times)
    r_j, _ = _rv(RK78Propagator(accel, 30.0, backend="jax"), orbit, times)
    assert np.abs(r_j - r_l).max() < 0.1


def test_scipy_semantics_at_least_as_accurate(accel):
    """At equal nominal tolerances the engine is at least as close as SciPy's
    DOP853 to a tight reference."""
    orbit = Orbit(R0, V0, EPOCH)
    times = EPOCH + np.linspace(0.0, 86400.0, 7)
    ref, _ = _rv(SciPyPropagator(accel, dict(method="DOP853", rtol=1e-13, atol=1e-6), backend="legacy"), orbit, times)
    for kw in (dict(method="DOP853", rtol=1e-9, atol=1e-6), dict(method="RK45", rtol=1e-10, atol=1e-6)):
        r_s, _ = _rv(SciPyPropagator(accel, kw, backend="legacy"), orbit, times)
        r_j, _ = _rv(SciPyPropagator(accel, kw, backend="jax"), orbit, times)
        assert np.abs(r_j - ref).max() <= max(np.abs(r_s - ref).max(), 1e-3)


def test_batches_equal_single_orbits(accel):
    prop = RK8Propagator(accel, 30.0, backend="jax")
    times = EPOCH + np.linspace(0.0, 7200.0, 5)
    orbits = [Orbit(R0 * (1 + 1e-3 * k), V0 * (1 - 1e-4 * k), EPOCH) for k in range(23)]    # odd size: padding
    R, V = rv(orbits, times, propagator=prop)
    for k in (0, 7, 22):
        r, v = rv(orbits[k], times, propagator=prop)
        np.testing.assert_allclose(R[k], r, rtol=0, atol=1e-9)
        np.testing.assert_allclose(V[k], v, rtol=0, atol=1e-12)


def test_mixed_epochs_and_unsorted_times(accel):
    prop = RK8Propagator(accel, 30.0, backend="jax")
    times = EPOCH + np.array([3600.0, -600.0, 0.0, 1800.0, 3600.0])
    orbits = [Orbit(R0, V0, EPOCH), Orbit(R0 * 1.01, V0, EPOCH + 300.0)]
    R, _ = rv(orbits, times, propagator=prop)
    for k, o in enumerate(orbits):
        r_l, _ = rv(o, times, propagator=RK8Propagator(accel, 30.0, backend="legacy"))
        assert np.abs(R[k] - r_l).max() < 1e-3


def test_termination_matches_legacy():
    orbit = Orbit(np.array([6.778e6, 0, 0]), np.array([0, 7.67e3 - 400.0, 0]), EPOCH)   # re-entering
    times = EPOCH + np.linspace(0, 6000, 61)
    out = {}
    for be in ("legacy", "jax"):
        r, v, t = rv(orbit, times, propagator=RK8Propagator(AccelKepler(), 10.0, backend=be), return_times=True)
        out[be] = (r, t)
    np.testing.assert_array_equal(out["jax"][1], out["legacy"][1])
    np.testing.assert_allclose(out["jax"][0], out["legacy"][0], atol=1e-6)


def test_propkw_parameters_and_maneuver(accel):
    """Per-orbit propkw values reach SRP; NTW burns switch at their breakpoints."""
    burn = AccelConstNTW([0.0, 1e-3, 0.0], [EPOCH + 600.0, EPOCH + 1800.0])
    acc = accel + AccelSolRad(CR=1.3) + burn
    times = EPOCH + np.array([0.0, 900.0, 3600.0])
    orbits = [Orbit(R0, V0, EPOCH, propkw={"area": a, "mass": 100.0}) for a in (1.0, 50.0)]
    R_j, _ = rv(orbits, times, propagator=RK8Propagator(acc, 20.0, backend="jax"))
    R_l, _ = rv(orbits, times, propagator=RK8Propagator(acc, 20.0, backend="legacy"))
    # The legacy fixed step straddles the burn edges; the engine stops on them.
    assert np.abs(R_j - R_l).max() < 0.5
    assert np.linalg.norm(R_j[1, -1] - R_j[0, -1]) > 1e-3                       # area changes the result


def test_drag_through_engine():
    acc = AccelKepler() + AccelDrag(recalc_threshold=0.0, CD=2.2, area=10.0, mass=100.0)
    orbit = Orbit(np.array([6.678e6, 0, 0]), np.array([0, 7.73e3, 0]), EPOCH)
    times = EPOCH + np.array([0.0, 3000.0])
    r_l, _ = rv(orbit, times, propagator=RK8Propagator(acc, 10.0, backend="legacy"))
    r_j, _ = rv(orbit, times, propagator=RK8Propagator(acc, 10.0, backend="jax"))
    assert np.abs(r_j - r_l).max() < 1e-3


def test_stm_matches_finite_differences(accel):
    prop = RK8Propagator(accel, 30.0, backend="jax")
    orbit = Orbit(R0, V0, EPOCH)
    times = EPOCH + np.array([1800.0, 3600.0])
    phi = prop.stm(orbit, times)
    steps = np.array([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3])
    fd = np.empty((2, 6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = steps[j]
        hi = np.concatenate(rv(Orbit(R0 + e[:3], V0 + e[3:], EPOCH), times, propagator=prop), axis=-1)
        lo = np.concatenate(rv(Orbit(R0 - e[:3], V0 - e[3:], EPOCH), times, propagator=prop), axis=-1)
        fd[:, :, j] = (hi - lo) / (2 * steps[j])
    np.testing.assert_allclose(phi, fd, rtol=1e-5, atol=1e-8)
    assert abs(np.linalg.det(phi[-1]) - 1) < 1e-10
    adaptive = RK78Propagator(accel, 30.0, backend="jax").stm(orbit, times)
    np.testing.assert_allclose(adaptive, phi, rtol=1e-4, atol=1e-7)


def test_auto_backend_rules(accel):
    from ssapy import fast_propagation as fp
    orbit = Orbit(R0, V0, EPOCH)
    small = EPOCH + np.array([0.0, 60.0])
    big = EPOCH + np.array([0.0, fp.AUTO_MIN_STEPS * 30.0])
    p = RK8Propagator(accel, 30.0)
    assert p.backend == "auto"
    assert p._engine([orbit], small) is None                      # too small to repay compilation
    assert p._engine([orbit], big) is not None
    assert RK8Propagator(accel, 30.0, backend="legacy")._engine([orbit], big) is None
    # unsupported force models fall back silently under auto, raise under jax
    custom = AccelKepler() + AccelThirdBody(get_body("sun").__class__(mu=1e10, radius=1.0,
                                                                      position=lambda t: np.array([1e11, 0, 0])))
    assert RK8Propagator(custom, 30.0)._engine([orbit], big) is None
    with pytest.raises(Exception):
        RK8Propagator(custom, 30.0, backend="jax")._engine([orbit], big)
    # adaptive propagators with non-RK SciPy methods or extra options stay on SciPy
    assert SciPyPropagator(accel, dict(method="LSODA"))._engine([orbit], big) is None
    assert SciPyPropagator(accel, dict(method="DOP853", max_step=10.0))._engine([orbit], big) is None
    assert LeapfrogPropagator(accel, 30.0)._engine([orbit], big) is None
    assert default_numerical().backend == "auto"
    with pytest.raises(ValueError):
        RK8Propagator(accel, 30.0, backend="fast")


def test_hash_distinguishes_backend(accel):
    a, b = RK8Propagator(accel, 30.0), RK8Propagator(accel, 30.0, backend="legacy")
    assert a != b and hash(a) != hash(b)
    assert repr(a) == f"RK8Propagator({accel!r}, 30.0)"
    assert "backend='legacy'" in repr(b)


def test_keplerian_default_untouched():
    """The analytic default propagator is unaffected (already vectorised NumPy)."""
    orbit = Orbit(R0, V0, EPOCH)
    r, _ = rv(orbit, EPOCH + np.array([0.0, 3600.0]))
    r2, _ = rv(orbit, EPOCH + np.array([0.0, 3600.0]), propagator=KeplerianPropagator())
    np.testing.assert_array_equal(r, r2)


# -- engine plumbing ------------------------------------------------------------

SRP_KW = {"area": 2.0, "mass": 100.0, "CR": 1.3}


def test_pickle_after_engine_use():
    import pickle
    prop = RK8Propagator(AccelKepler() + AccelSolRad(), 30.0, backend="jax")
    orbit = Orbit(R0, V0, EPOCH, propkw=SRP_KW)
    times = EPOCH + np.array([0.0, 600.0])
    r, _ = rv(orbit, times, propagator=prop)
    clone = pickle.loads(pickle.dumps(prop))
    assert clone == prop
    np.testing.assert_array_equal(rv(orbit, times, propagator=clone)[0], r)


@pytest.mark.parametrize("cls", [RK8Propagator, RK78Propagator])
def test_no_recompile_for_new_time_counts(cls):
    prop = cls(AccelKepler(), 30.0, backend="jax")
    orbit = Orbit(R0, V0, EPOCH)
    for n in (3, 5, 9, 17):
        rv(orbit, EPOCH + np.linspace(0.0, 3600.0, n), propagator=prop)
    for _ in range(3):
        prop.stm(orbit, EPOCH + np.array([600.0, 1800.0]))
    programs = prop._fast()._compiled
    if not all(hasattr(run, "_cache_size") for run in programs.values()):
        pytest.skip("this JAX version does not expose jit cache sizes")
    assert len(programs) == 2                               # propagation + its STM
    assert all(run._cache_size() == 1 for run in programs.values())


def test_engine_leaves_global_x64_alone_and_stays_float64():
    """The engine scopes float64 to its own calls; a fresh process must not
    see jax_enable_x64 switched on, and results must still be float64-exact."""
    import subprocess
    import sys
    code = """
import numpy as np, jax
from ssapy import Orbit, rv
from ssapy.accel import AccelKepler
from ssapy.propagator import RK8Propagator, RK78Propagator
o = Orbit(np.array([7.0e6, 0, 0]), np.array([0, 5.5e3, 5.0e3]), 1.4e9)
T = 1.4e9 + np.linspace(0, 7200, 5)
for cls in (RK8Propagator, RK78Propagator):
    rj = rv(o, T, propagator=cls(AccelKepler(), 30.0, backend="jax"))[0]
    rl = rv(o, T, propagator=cls(AccelKepler(), 30.0, backend="legacy"))[0]
    assert np.abs(rj - rl).max() < 1e-2, (cls, np.abs(rj - rl).max())
assert not jax.config.jax_enable_x64
print("ok")
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("ok")


def test_parameter_sensitivities_match_finite_differences():
    prop = RK8Propagator(AccelKepler() + AccelSolRad(), 30.0, backend="jax")
    assert set(prop.parameter_names()) == {"mu_earth", "CR", "area", "mass"}
    orbit = Orbit(R0, V0, EPOCH, propkw=SRP_KW)
    times = EPOCH + np.array([1800.0, 7200.0])
    wrt = ("area", "CR", "mu_earth")
    states, valid, jac = prop.sensitivities(orbit, times, wrt=wrt)
    assert jac.shape == (2, 6, 9) and valid.all()
    np.testing.assert_allclose(states[:, :3], rv(orbit, times, propagator=prop)[0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(jac[..., :6], prop.stm(orbit, times), rtol=1e-12)
    # SRP displacements are metres on 1e7 m positions, so the finite-difference
    # reference needs fairly large steps to rise above roundoff
    for j, (name, step) in enumerate([("area", 1e-2), ("CR", 1e-2), ("mu_earth", 1e7)]):
        mu = {"mu_earth": 3.986004418e14}
        kw_hi = {**SRP_KW, **({name: (SRP_KW | mu)[name] + step})}
        kw_lo = {**SRP_KW, **({name: (SRP_KW | mu)[name] - step})}
        hi = np.concatenate(rv(Orbit(R0, V0, EPOCH, propkw=kw_hi), times, propagator=prop), axis=-1)
        lo = np.concatenate(rv(Orbit(R0, V0, EPOCH, propkw=kw_lo), times, propagator=prop), axis=-1)
        fd = (hi - lo) / (2 * step)
        np.testing.assert_allclose(jac[..., 6 + j], fd, rtol=0, atol=1e-4 * np.abs(fd).max())
    with pytest.raises(ValueError, match="unknown parameters"):
        prop.sensitivities(orbit, times, wrt=("CD",))
    with pytest.raises(ValueError):
        RK8Propagator(AccelKepler(), 30.0, backend="legacy").stm(orbit, times)


# -- orbit determination --------------------------------------------------------

def _geo_problem(prop):
    import astropy.units as u
    from astropy.coordinates import Latitude, Longitude
    from astropy.table import QTable
    from astropy.time import Time
    import ssapy
    from ssapy.constants import RGEO, VGEO
    from ssapy.rvsampler import RVProbability
    t0 = Time(2458316., format="jd")
    r0 = np.array([RGEO * 0.98, RGEO * 0.2, RGEO * 0.05])
    v0 = np.array([-VGEO * 0.2, VGEO * 0.97, VGEO * 0.01])
    truth = Orbit(r0, v0, t0.gps, propkw={"area": 20.0})
    observer = ssapy.EarthObserver(100.0, 33.0, 1300.0)
    times = t0 + np.linspace(0, 12, 25) * u.h
    ra, dec, _ = ssapy.radec(truth, times, observer=observer, propagator=prop)
    rs, vs = observer.getRV(times)
    arc = QTable()
    arc["ra"] = Longitude(ra * u.rad)
    arc["dec"] = Latitude(dec * u.rad)
    arc["rStation_GCRF"] = rs * u.m
    arc["vStation_GCRF"] = vs * u.m / u.s
    arc["time"] = Time(times)
    arc["sigma"] = np.ones(len(times)) * u.arcsec
    return RVProbability(arc, t0, priors=[], propagator=prop), truth


def test_least_squares_uses_exact_propagation_jacobian():
    from scipy.optimize._numdiff import approx_derivative
    from ssapy.rvsampler import LeastSquaresOptimizer, ParamOrbitRV
    acc = AccelKepler() + AccelSolRad(CR=1.5, mass=10.0)
    prob, truth = _geo_problem(RK8Propagator(acc, 60.0, backend="jax"))
    p = np.concatenate([truth.r + [2e3, -1e3, 5e2], truth.v + [0.1, -0.2, 0.05], [np.log10(15.0)]])
    opt = LeastSquaresOptimizer(prob, p, ParamOrbitRV, orbitattr=["log10area"])
    assert opt._ad_setup(p) is not None
    J = opt.jac(p)
    J_fd = approx_derivative(opt.resid, p, method="3-point",
                             abs_step=np.r_[[1.0] * 3, [1e-4] * 3, [1e-4]])
    np.testing.assert_allclose(J, J_fd, rtol=1e-4, atol=1e-6 * np.abs(J_fd).max())
    fit = opt.optimize()
    np.testing.assert_allclose(fit[:3], truth.r, atol=1.0)
    assert abs(10 ** fit[6] - 20.0) < 0.5
    # without the engine the optimiser keeps SciPy's finite differences
    legacy = LeastSquaresOptimizer(_geo_problem(RK8Propagator(acc, 60.0, backend="legacy"))[0], p,
                                   ParamOrbitRV, orbitattr=["log10area"])
    assert legacy._ad_setup(p) is None
