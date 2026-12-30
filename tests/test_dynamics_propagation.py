"""ssapy.dynamics with integrators the user brings (SciPy, diffrax) against
SSAPy's propagators; AD through integration; the CasADi contract."""

import json
import shutil

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import ssapy.dynamics as sd
from ssapy import Orbit, rv
from ssapy.accel import AccelKepler
from ssapy.body import EarthOrientation, get_body
from ssapy.dynamics.forces import (ControlAcceleration, SmoothCylindricalShadow, SolarRadiationPressure,
                                   SphericalHarmonics, ThirdBody)
from ssapy.gravity import AccelHarmonic, AccelThirdBody
from ssapy.propagator import RK8Propagator

EPOCH = 1.4e9
SPAN = sd.TimeSpan(EPOCH, -7200.0, 6 * 3600.0)
R0 = np.array([7.0e6, 0.0, 0.0])
V0 = np.array([0.0, 5.5e3, 5.0e3])
X0 = np.concatenate([R0, V0])
T1 = 6 * 3600.0 - 600.0
FORCES = lambda: [SphericalHarmonics("EGM84", 8), ThirdBody("sun"), ThirdBody("moon")]  # noqa: E731
TIGHT = dict(rtol=1e-12, atol=1e-6)


@pytest.fixture(scope="module")
def dyn():
    return sd.PerturbedOrbit(FORCES()).bind(SPAN)


@pytest.fixture(scope="module")
def legacy_final():
    earth = get_body("earth")
    earth.orientation = EarthOrientation(recalc_threshold=0.0)
    acc = (AccelKepler() + AccelHarmonic(earth, 8, 8)
           + AccelThirdBody(get_body("sun")) + AccelThirdBody(get_body("moon")))
    r, v = rv(Orbit(R0, V0, EPOCH), np.array([EPOCH + T1]), propagator=RK8Propagator(acc, 10.0))
    return np.concatenate([r[0], v[0]])


def _diffrax_solve(f, x0, t1, params=None, forward=False, dtmax=None):
    """The documented diffrax recipe.  ``forward=True`` selects
    ``diffrax.ForwardMode()``, needed for ``jax.jacfwd`` (diffrax's default
    adjoint supports reverse mode only)."""
    diffrax = pytest.importorskip("diffrax")
    term = diffrax.ODETerm(lambda t, y, args: f(t, y, None, args))
    kw = {"adjoint": diffrax.ForwardMode()} if forward else {}
    return diffrax.diffeqsolve(term, diffrax.Dopri8(), 0.0, t1, 30.0, x0, args=params,
                               saveat=diffrax.SaveAt(t1=True),
                               stepsize_controller=diffrax.PIDController(rtol=1e-12, atol=1e-6, dtmax=dtmax),
                               max_steps=100000, **kw)


# -- propagation with user-chosen integrators ------------------------------------------

def test_scipy_matches_legacy_rk8(dyn, legacy_final):
    sol = solve_ivp(dyn.numpy(), (0.0, T1), X0, method="DOP853", **TIGHT)
    assert np.linalg.norm(sol.y[:3, -1] - legacy_final[:3]) < 1e-3


def test_diffrax_matches_legacy_rk8(dyn, legacy_final):
    pytest.importorskip("jax")
    sol = _diffrax_solve(dyn.jax(), X0, T1)
    assert np.linalg.norm(np.asarray(sol.ys[-1, :3]) - legacy_final[:3]) < 1e-3


def test_mee_through_scipy(dyn):
    """Every formulation integrates the same way -- here equinoctial elements."""
    mee = sd.PerturbedOrbit(FORCES(), elements=sd.ModifiedEquinoctial()).bind(SPAN)
    sol_m = solve_ivp(mee.numpy(), (0.0, T1), mee.from_rv(R0, V0), method="DOP853", rtol=1e-12, atol=1e-12)
    sol_c = solve_ivp(dyn.numpy(), (0.0, T1), X0, method="DOP853", **TIGHT)
    r, _ = mee.to_rv(sol_m.y[:, -1])
    assert np.linalg.norm(r - sol_c.y[:3, -1]) < 1e-3


def test_legacy_propagators_accept_new_forces(legacy_final):
    acc = AccelKepler() + sd.ForceAccel(FORCES(), SPAN)
    r, _ = rv(Orbit(R0, V0, EPOCH), np.array([EPOCH + T1]), propagator=RK8Propagator(acc, 10.0))
    assert np.linalg.norm(r[0] - legacy_final[:3]) < 1e-3


# -- automatic differentiation through integration ---------------------------------------

def test_stm_by_ad_matches_finite_differences(dyn):
    jax = pytest.importorskip("jax")
    f = dyn.jax()
    T = 3000.0
    phi = np.asarray(jax.jit(jax.jacfwd(lambda x: _diffrax_solve(f, x, T, forward=True).ys[-1]))(X0))
    phi_rev = np.asarray(jax.jit(jax.jacrev(lambda x: _diffrax_solve(f, x, T).ys[-1]))(X0))
    np.testing.assert_allclose(phi_rev, phi, rtol=1e-10, atol=1e-12)
    fn = dyn.numpy()
    steps = np.array([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3])
    fd = np.empty((6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = steps[j]
        hi = solve_ivp(fn, (0, T), X0 + e, method="DOP853", rtol=1e-13, atol=1e-9).y[:, -1]
        lo = solve_ivp(fn, (0, T), X0 - e, method="DOP853", rtol=1e-13, atol=1e-9).y[:, -1]
        fd[:, j] = (hi - lo) / (2 * steps[j])
    np.testing.assert_allclose(phi, fd, rtol=1e-5, atol=1e-7)
    assert abs(np.linalg.det(phi) - 1) < 1e-8


@pytest.mark.parametrize("name,value,step", [("CR", 1.3, 0.01), ("mu_earth", 3.986004418e14, 1e9)])
def test_parameter_sensitivity_by_ad(name, value, step):
    """d(final state)/d(parameter) -- including the gravitational parameter.
    The finite-difference reference uses tight SciPy solves: differencing
    adaptive diffrax solves picks up step-selection noise."""
    jax = pytest.importorskip("jax")
    srp = SolarRadiationPressure(shadow=SmoothCylindricalShadow(), area=10.0, mass=100.0, CR=1.3)
    d = sd.PerturbedOrbit([srp]).bind(SPAN)
    f, fn = d.jax(), d.numpy()
    g = float(jax.grad(lambda v: _diffrax_solve(f, X0, 3600.0, params={name: v}, dtmax=5.0).ys[-1, 0])(value))

    def x_scipy(v):
        # max_step: without it SciPy steps over the 5 km shadow edge (~0.7 s at LEO speed)
        return solve_ivp(fn, (0, 3600.0), X0, method="DOP853", rtol=1e-13, atol=1e-9, max_step=5.0,
                         args=(None, {name: v})).y[0, -1]

    fd = (x_scipy(value + step) - x_scipy(value - step)) / (2 * step)
    assert abs(g - fd) < 1e-5 * abs(fd)


# -- CasADi contract ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def controlled():
    pytest.importorskip("casadi")
    return sd.PerturbedOrbit(FORCES() + [ControlAcceleration("rtn"),
                                         SolarRadiationPressure(shadow=SmoothCylindricalShadow(), area=1.0)]).bind(SPAN)


def test_casadi_signature_and_values(controlled):
    F = controlled.casadi(params={"CR": 1.2, "mass": 50.0})
    assert F.name_in() == ["t", "x", "u"] and F.name_out() == ["xdot"]
    names = [q.name for q in controlled.parameters()]
    expected = ["t", "x", "u", "mu_earth", "mu_sun", "mu_moon", "CR", "area", "mass"]
    assert controlled.casadi(free=names).name_in() == expected
    u = np.array([1e-4, 2e-4, -1e-4])
    ref = controlled.numpy()(100.0, X0, u, params={"CR": 1.2, "mass": 50.0})
    np.testing.assert_allclose(np.array(F(100.0, X0, u)).ravel(), ref, rtol=1e-12)
    Fm = controlled.casadi(sym="MX", params={"CR": 1.2, "mass": 50.0})
    np.testing.assert_allclose(np.array(Fm(100.0, X0, u)).ravel(), ref, rtol=1e-12)


def test_casadi_derivatives_match_jax(controlled):
    jax = pytest.importorskip("jax")
    import casadi as ca
    F = controlled.casadi(params={"CR": 1.2, "mass": 50.0})
    x, u = ca.SX.sym("x", 6), ca.SX.sym("u", 3)
    expr = F(100.0, x, u)
    J = ca.Function("J", [x, u], [ca.jacobian(expr, x)])
    H = ca.Function("H", [x, u], [ca.hessian(ca.sumsqr(expr), x)[0]])
    uu = np.array([1e-4, 2e-4, -1e-4])
    g = controlled.jax()
    params = {"CR": 1.2, "mass": 50.0}
    Jj = np.asarray(jax.jacfwd(lambda z: g(100.0, z, uu, params))(X0))
    np.testing.assert_allclose(np.array(J(X0, uu)), Jj, rtol=1e-9, atol=1e-20)
    Hj = np.asarray(jax.hessian(lambda z: jax.numpy.sum(g(100.0, z, uu, params) ** 2))(X0))
    np.testing.assert_allclose(np.array(H(X0, uu)), Hj, rtol=1e-7, atol=1e-25)


def test_export_casadi(controlled, tmp_path):
    """export_casadi writes the function and metadata from the same choices."""
    import casadi as ca
    sc = sd.Scaled(controlled, 6378137.0, 806.81)
    path = str(tmp_path / "eom.casadi")
    sd.export_casadi(sc, path, free=("CR",), params={"mass": 1.0})
    F = ca.Function.load(path)
    with open(path + ".json") as fh:
        md = json.load(fh)
    assert md["inputs"] == F.name_in() == ["t", "x", "u", "CR"]
    assert md["fixed_parameters"]["mass"] == 1.0 and "CR" not in md["fixed_parameters"]
    assert md["states"] == ["x", "y", "z", "vx", "vy", "vz"] and md["controls"] == ["ux", "uy", "uz"]
    assert md["units"]["length"] == 6378137.0 and md["span"]["epoch_gps"] == EPOCH
    assert md["time_unit"] == pytest.approx(806.81)
    assert md["smooth"] is False and any("SpkBody" in c for c in md["nonsmooth_components"])
    xs = X0 / sc.state_scale
    np.testing.assert_allclose(np.array(F(0.1, xs, np.zeros(3), 1.2)).ravel(),
                               sc.numpy()(0.1, xs, np.zeros(3), {"CR": 1.2, "mass": 1.0}), rtol=1e-12)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
def test_codegen_recipe_with_hessian(tmp_path):
    """The documented C-codegen recipe, including second derivatives."""
    import subprocess
    import casadi as ca
    d = sd.FixedParameters(sd.PerturbedOrbit([SphericalHarmonics("EGM84", 4), ControlAcceleration()]).bind(SPAN))
    F = d.casadi(name="eom")
    cg = ca.CodeGenerator("eom.c")
    cg.add(F)
    cg.add(F.jacobian())
    cg.add(F.jacobian().jacobian())
    cg.generate(str(tmp_path) + "/")
    so = str(tmp_path / "eom.so")
    subprocess.check_call(["gcc", "-O2", "-fPIC", "-shared", str(tmp_path / "eom.c"), "-o", so])
    ext = ca.external("eom", so)
    u = np.array([1e-4, 0, 0])
    np.testing.assert_allclose(np.array(ext(5.0, X0, u)).ravel(), d.numpy()(5.0, X0, u), rtol=1e-12)
