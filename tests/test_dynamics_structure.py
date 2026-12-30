"""Structural guarantees of ssapy.dynamics: binding, kernels, units, parameters."""

import numpy as np
import pytest

import ssapy.dynamics as sd
from ssapy.dynamics import Component, Variable, kernel
from ssapy.dynamics.data import SpkBody
from ssapy.dynamics.forces import Force, SphericalHarmonics, ThirdBody

SPAN = sd.TimeSpan(1.4e9, 0.0, 86400.0)


def test_bind_rebinds_declared_children_and_leaves_original():
    dyn = sd.PerturbedOrbit([ThirdBody("moon"), SphericalHarmonics("EGM84", 2)])
    bound = dyn.bind(SPAN)
    assert not dyn.is_bound and bound.is_bound
    assert bound.forces[0] is not dyn.forces[0]
    assert {type(c).__name__ for c in bound.walk()} >= {"SpkBody", "EarthOrientation", "Origin"}


def test_undeclared_component_attribute_is_caught():
    class Sneaky(Force):                       # holds a data source but forgets component_attrs
        def __init__(self):
            self.body = SpkBody("moon")

        def accel(self, xp, t, r, v, ctx):
            return self.body.position(xp, t) * 0.0

    with pytest.raises(TypeError, match="component_attrs"):
        sd.PerturbedOrbit([Sneaky()]).bind(SPAN)

    class Declared(Sneaky):
        component_attrs = ("body",)

    sd.PerturbedOrbit([Declared()]).bind(SPAN).numpy()(0.0, np.array([7e6, 0, 0, 0, 7.5e3, 0]))


def test_kernel_registry():
    class Square(Component):
        def value(self, xp, x):
            k = self.kernel(xp)
            return k(x) if k is not None else ("generic", x * x)

        @kernel("jax")
        def _jax(self, x):
            return ("jax", x * x)

    class Child(Square):
        pass

    xp_np = sd.get_backend("numpy")
    assert Square().value(xp_np, 3.0) == ("generic", 9.0)
    pytest.importorskip("jax")
    assert Child().value(sd.get_backend("jax"), 3.0)[0] == "jax"     # inherited registration
    assert SphericalHarmonics("EGM84", 2).kernel(xp_np) is not None   # C++ path for NumPy


def test_time_unit_composes():
    orbit = sd.PerturbedOrbit()
    assert orbit.time_unit == 1.0
    sc = sd.Scaled(sd.WithMass(sd.PerturbedOrbit([sd.forces.ControlAcceleration()]), isp=300), 6.4e6, 800.0)
    assert sc.time_unit == 800.0
    assert sd.Scaled(sd.Scaled(orbit, 1.0, 2.0), 1.0, 3.0).time_unit == 6.0


def test_wrappers_do_not_forward_model_helpers():
    sc = sd.Scaled(sd.PerturbedOrbit(elements=sd.ModifiedEquinoctial()), 6.4e6, 800.0)
    with pytest.raises(AttributeError):
        sc.to_rv                                        # noqa: B018 -- use sc.inner.to_rv explicitly
    assert callable(sc.inner.to_rv)


def test_gravitational_parameters_are_parameters():
    names = {p.name: p.default for p in sd.PerturbedOrbit([ThirdBody("moon"), ThirdBody("sun")]).parameters()}
    assert set(names) == {"mu_earth", "mu_moon", "mu_sun"}
    assert {p.name for p in sd.CR3BP().parameters()} == {"mass_ratio"}
    assert {p.name for p in sd.BCR4BP().parameters()} == {"mass_ratio", "sun_mass", "sun_phase"}
    assert {p.name for p in sd.PerturbedOrbit(central="moon").parameters()} == {"mu_moon"}
    # harmonics share the body's GM parameter with the central / third-body term
    both = sd.PerturbedOrbit([SphericalHarmonics("EGM84", 2), SphericalHarmonics("GRGM1200A", 2), ThirdBody("moon")])
    assert {p.name for p in both.parameters()} == {"mu_earth", "mu_moon"}
    assert {p.name for p in sd.ClohessyWiltshire(1e-3).parameters()} == {"n"}
    # scaling makes mu O(1) when the time unit is the Kepler unit
    DU = 6378137.0
    TU = np.sqrt(DU ** 3 / 3.986004418e14)
    scaled = {p.name: p.default for p in sd.Scaled(sd.PerturbedOrbit(), DU, TU).parameters()}
    assert scaled["mu_earth"] == pytest.approx(1.0)


@pytest.mark.parametrize("model", ["cr3bp", "hamiltonian", "bcr4bp"])
def test_derivative_with_respect_to_mass_ratio(model):
    jax = pytest.importorskip("jax")
    dyn = {"cr3bp": sd.CR3BP(), "hamiltonian": sd.CR3BPHamiltonian(), "bcr4bp": sd.BCR4BP()}[model]
    x = np.array([0.8234, 0.01, -0.0224, 0.0, 0.1343, 0.0])
    if model == "hamiltonian":
        x = sd.CR3BPHamiltonian.from_cartesian(x)
    g = dyn.jax()
    mu0 = dyn.mass_ratio
    d_ad = np.asarray(jax.jacfwd(lambda m: g(0.3, x, None, {"mass_ratio": m}))(mu0))
    f = dyn.numpy() if model != "hamiltonian" else (lambda t, z, u, p: np.asarray(g(t, z, u, p)))
    h = 1e-7
    d_fd = (f(0.3, x, None, {"mass_ratio": mu0 + h}) - f(0.3, x, None, {"mass_ratio": mu0 - h})) / (2 * h)
    np.testing.assert_allclose(d_ad, d_fd, rtol=1e-6, atol=1e-9)


def test_bcr4bp_sun_phase_is_a_design_variable():
    jax = pytest.importorskip("jax")
    g = sd.BCR4BP().jax()
    x = np.array([0.8234, 0.0, -0.0224, 0.0, 0.1343, 0.0])
    d = np.asarray(jax.jacfwd(lambda ph: g(0.0, x, None, {"sun_phase": ph}))(0.4))
    assert np.all(np.isfinite(d)) and np.any(d != 0)


def test_variable_dimensions_drive_scaling():
    v = Variable("p", sd.Dim.LENGTH)
    assert v.dim.scale(10.0, 2.0) == 10.0
    assert sd.Dim.GM.scale(10.0, 2.0) == 1000.0 / 4.0


def test_harmonics_scale_with_the_shared_gm():
    """Changing mu_earth scales central and harmonic terms together."""
    dyn = sd.PerturbedOrbit([SphericalHarmonics("EGM84", 4)]).bind(SPAN)
    f = dyn.numpy()
    x = np.array([7e6, 1e6, 2e6, 0, 7e3, 1e3])
    a0 = f(0.0, x)[3:]
    mu = dyn.parameters()[0].default
    a1 = f(0.0, x, params={"mu_earth": 1.1 * mu})[3:]
    np.testing.assert_allclose(a1, 1.1 * a0, rtol=1e-14)


def test_casadi_free_and_fixed_parameters():
    pytest.importorskip("casadi")
    from ssapy.dynamics.forces import SolarRadiationPressure
    dyn = sd.PerturbedOrbit([SolarRadiationPressure(CR=1.3, area=2.0)]).bind(SPAN)   # mass has no default
    with pytest.raises(ValueError, match="mass"):
        dyn.casadi()
    F = dyn.casadi(params={"mass": 500.0})
    assert F.name_in() == ["t", "x"]
    G = dyn.casadi(free=("mass", "CR"))
    assert G.name_in() == ["t", "x", "CR", "mass"]                 # declaration order
    x = np.array([7e6, 1e6, 2e6, 0, 7e3, 1e3])
    ref = dyn.numpy()(10.0, x, params={"mass": 500.0})
    np.testing.assert_allclose(np.array(F(10.0, x)).ravel(), ref, rtol=1e-14)
    np.testing.assert_allclose(np.array(G(10.0, x, 1.3, 500.0)).ravel(), ref, rtol=1e-14)
    with pytest.raises(ValueError, match="unknown"):
        dyn.casadi(free=("nope",))
    with pytest.raises(ValueError, match="both free and fixed"):
        dyn.casadi(free=("mass",), params={"mass": 1.0})


def test_metadata_matches_function_and_finds_nested_units():
    pytest.importorskip("casadi")
    inner = sd.Scaled(sd.PerturbedOrbit([sd.forces.ControlAcceleration()]), 6378137.0, 806.81)
    dyn = sd.FixedParameters(inner, mu_earth=1.0)
    md = sd.metadata(dyn)
    assert md["units"]["length"] == 6378137.0                    # Scaled found below the outer wrapper
    md = sd.metadata(inner, free=("mu_earth",))
    F = inner.casadi(free=("mu_earth",))
    assert md["inputs"] == F.name_in() and md["fixed_parameters"] == {}


def test_single_time_tolerance():
    dyn = sd.PerturbedOrbit([ThirdBody("moon")]).bind(SPAN)
    f = dyn.numpy()
    x = np.array([7e6, 0, 0, 0, 7.5e3, 0])
    f(SPAN.end + 0.5 * dyn.TIME_TOLERANCE, x)
    with pytest.raises(ValueError, match="outside"):
        f(SPAN.end + 2 * dyn.TIME_TOLERANCE, x)
    with pytest.raises(ValueError, match="outside"):
        dyn.check_time(SPAN.end + 2 * dyn.TIME_TOLERANCE)


def test_force_accel_ignores_unrelated_kwargs_and_has_no_fake_mu():
    acc = sd.ForceAccel([ThirdBody("moon")], SPAN)
    assert [q.name for q in acc.forces.parameters()] == ["mu_moon"]
    a = acc(np.array([7e6, 0, 0]), np.zeros(3), SPAN.epoch + 100.0, unrelated=3.0)
    assert np.all(np.isfinite(a))
