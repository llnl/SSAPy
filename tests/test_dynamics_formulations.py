"""Consistency of ssapy.dynamics formulation families with each other."""

import numpy as np
import pytest

import ssapy.dynamics as sd
from ssapy.constants import EARTH_MU
from ssapy.dynamics.forces import ControlAcceleration, SphericalHarmonics, ThirdBody

EPOCH = 1.4e9
SPAN = sd.TimeSpan(EPOCH, 0.0, 86400.0)
R0 = np.array([7.0e6, 1.0e5, -3.0e5])
V0 = np.array([-150.0, 6.2e3, 4.4e3])

BACKENDS = ["numpy", "jax", "casadi"]


def _fn(dyn, backend):
    """Uniform f(t, x, u, params) -> ndarray for any backend."""
    if backend == "numpy":
        return dyn.numpy()
    pytest.importorskip(backend)
    if backend == "jax":
        g = dyn.jax()
        return lambda t, x, u=None, params=None: np.asarray(g(t, x, u, params))
    names = [p.name for p in dyn.parameters()]
    F = dyn.casadi(free=names)                     # every parameter as an input

    def f(t, x, u=None, params=None):
        args = [t, x] + ([np.zeros(dyn.nu) if u is None else u] if dyn.nu else [])
        args += [(params or {}).get(n, p.default) for n, p in zip(names, dyn.parameters())]
        return np.array(F(*args)).ravel()
    return f


def _prop(dyn, x0, t1, params=None):
    """Tight-tolerance SciPy integration of the NumPy dynamics (users bring
    their own integrator; SSAPy only provides f)."""
    from scipy.integrate import solve_ivp
    sol = solve_ivp(dyn.numpy(), (0.0, t1), np.asarray(x0, float), method="DOP853",
                    rtol=1e-13, atol=1e-12 * np.maximum(np.abs(x0), 1e-6), args=(None, params))
    assert sol.success
    return sol.y[:, -1]


# -- element sets -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def orbit_pair():
    forces = [SphericalHarmonics("EGM84", 4), ThirdBody("moon")]
    cart = sd.PerturbedOrbit(forces).bind(SPAN)
    mee = sd.PerturbedOrbit(forces, elements=sd.ModifiedEquinoctial()).bind(SPAN)
    return cart, mee


def test_mee_roundtrip(orbit_pair):
    _, mee = orbit_pair
    x = mee.from_rv(R0, V0)
    r, v = mee.to_rv(x)
    np.testing.assert_allclose(r, R0, rtol=1e-13)
    np.testing.assert_allclose(v, V0, rtol=1e-13)


@pytest.mark.parametrize("backend", BACKENDS)
def test_mee_rates_are_cartesian_rates(orbit_pair, backend):
    """d(rv)/dt from MEE rates (chain rule, by AD) equals the Cartesian rhs."""
    jax = pytest.importorskip("jax")
    cart, mee = orbit_pair
    x = np.asarray(mee.from_rv(R0, V0))
    xp = sd.get_backend("jax")
    J = np.asarray(jax.jacfwd(lambda z: xp.concatenate(list(mee.elements.to_rv(xp, z, mee.mu))))(x))
    lhs = J @ _fn(mee, backend)(1234.0, x)
    rhs = _fn(cart, backend)(1234.0, np.concatenate([R0, V0]))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-11, atol=1e-14)


def test_mee_and_cartesian_propagate_alike(orbit_pair):
    cart, mee = orbit_pair
    xc = _prop(cart, np.concatenate([R0, V0]), 6 * 3600.0)
    xm = _prop(mee, mee.from_rv(R0, V0), 6 * 3600.0)
    r, _ = mee.to_rv(xm)
    assert np.linalg.norm(r - xc[:3]) < 1e-3


# -- cislunar -----------------------------------------------------------------------------

L1_HALO = np.array([0.8234, 0.0, -0.0224, 0.0, 0.1343, 0.0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_cr3bp_hamiltonian_equals_cartesian(backend):
    cr, ham = sd.CR3BP(), sd.CR3BPHamiltonian()
    z = ham.from_cartesian(L1_HALO)
    zdot = _fn(ham, backend)(0.0, z)
    # transform zdot to xdot: x = q, v = p + (y, -x, 0)
    qd, pd = zdot[:3], zdot[3:]
    xdot = np.concatenate([qd, pd + np.array([qd[1], -qd[0], 0.0])])
    np.testing.assert_allclose(xdot, _fn(cr, "numpy")(0.0, L1_HALO), rtol=1e-12, atol=1e-14)
    # H = -C / 2
    xp = sd.get_backend("numpy")
    assert abs(ham.energy(xp, 0.0, z) + cr.jacobi_constant(xp, L1_HALO) / 2) < 1e-14


def test_cr3bp_conserves_jacobi():
    cr = sd.CR3BP()
    xp = sd.get_backend("numpy")
    xf = _prop(cr, L1_HALO, 3.0)
    assert abs(cr.jacobi_constant(xp, xf) - cr.jacobi_constant(xp, L1_HALO)) < 1e-11


def test_bcr4bp_reduces_to_cr3bp():
    a = _fn(sd.BCR4BP(sun_mass=0.0), "numpy")(0.3, L1_HALO)
    b = _fn(sd.CR3BP(), "numpy")(0.3, L1_HALO)
    np.testing.assert_allclose(a, b, rtol=0, atol=0)
    assert np.any(_fn(sd.BCR4BP(), "numpy")(0.3, L1_HALO) != b)


def test_synodic_transform():
    from ssapy.dynamics.data import SpkBody
    from ssapy.body import MoonPosition
    moon = SpkBody("moon").bind(SPAN)
    t = 4 * 3600.0
    mr, mv = moon.position_numpy(t)[0], moon.velocity_numpy(t)[0]
    leg = MoonPosition()
    fd = (leg(SPAN.gps(t) + 1.0) - leg(SPAN.gps(t) - 1.0)) / 2.0
    np.testing.assert_allclose(mv, fd, rtol=1e-8)
    mu, L = sd.EARTH_MOON.mass_ratio, sd.EARTH_MOON.length
    x_moon = sd.synodic_from_inertial(mr, mv, mr, mv)
    np.testing.assert_allclose(x_moon[:3], [(1 - mu) * np.linalg.norm(mr) / L, 0, 0], atol=1e-12)
    np.testing.assert_allclose(sd.synodic_from_inertial(np.zeros(3), np.zeros(3), mr, mv)[:3],
                               [-mu * np.linalg.norm(mr) / L, 0, 0], atol=1e-12)
    r, v = np.array([3e8, 1e8, 2e7]), np.array([-200.0, 800.0, 30.0])
    # independent check of the synodic velocity: differentiate synodic positions in time
    dt = 10.0
    pos = []
    for s_ in (-dt, dt):
        mr_s, mv_s = moon.position_numpy(t + s_)[0], moon.velocity_numpy(t + s_)[0]
        pos.append(sd.synodic_from_inertial(r + v * s_, v, mr_s, mv_s)[:3])
    fd_vel = (pos[1] - pos[0]) / (2 * dt) * sd.EARTH_MOON.time
    ma = moon.acceleration_numpy(t)[0]
    x_syn = sd.synodic_from_inertial(r, v, mr, mv, ma)
    np.testing.assert_allclose(x_syn[3:], fd_vel, rtol=0, atol=1e-8 * np.linalg.norm(fd_vel))
    r2, v2 = sd.inertial_from_synodic(x_syn, mr, mv, ma)
    np.testing.assert_allclose(r2, r, rtol=1e-13)
    np.testing.assert_allclose(v2, v, rtol=1e-12)


def test_custom_hamiltonian_by_ad():
    """A new canonical formulation is one function; AD supplies the EOM."""
    from ssapy.dynamics import Variable

    class Kepler2D(sd.HamiltonianSystem):
        coordinates = (Variable("x"), Variable("y"))
        momenta = (Variable("px"), Variable("py"))

        def hamiltonian(self, xp, t, q, p, params):
            return 0.5 * (p[0] ** 2 + p[1] ** 2) - 1.0 / xp.sqrt(q[0] ** 2 + q[1] ** 2)

    k = Kepler2D()
    z = np.array([1.0, 0.0, 0.0, 1.1])
    expect = np.array([0.0, 1.1, -1.0, 0.0])
    for backend in ("jax", "casadi"):
        np.testing.assert_allclose(_fn(k, backend)(0.0, z), expect, atol=1e-15)
    with pytest.raises(NotImplementedError):
        k.numpy()(0.0, z)


# -- relative motion ----------------------------------------------------------------------

def _circular_chief(radius=7.0e6):
    vc = np.sqrt(EARTH_MU / radius)
    return np.array([radius, 0, 0]), np.array([0, vc * np.cos(0.5), vc * np.sin(0.5)])


def test_relative_two_body_lvlh_is_exact():
    rc, vc = _circular_chief()
    vc = vc * 1.02                                   # eccentric chief
    rho, rhod = np.array([100.0, -2000.0, 300.0]), np.array([0.1, -0.2, 0.05])
    rd, vd = sd.inertial_from_lvlh(rc, vc, rho, rhod)
    rel = sd.RelativeTwoBodyLVLH()
    s0 = np.concatenate([rel.chief_state(rc, vc), rho, rhod])
    sf = _prop(rel, s0, 5400.0)
    kep = sd.PerturbedOrbit()
    xc = _prop(kep, np.concatenate([rc, vc]), 5400.0)
    xd = _prop(kep, np.concatenate([rd, vd]), 5400.0)
    rho_f, rhod_f = sd.lvlh_from_inertial(xc[:3], xc[3:], xd[:3], xd[3:])
    np.testing.assert_allclose(sf[3:6], rho_f, atol=1e-6)
    np.testing.assert_allclose(sf[6:9], rhod_f, atol=1e-9)


def test_cw_matches_nonlinear_for_small_offsets():
    rc, vc = _circular_chief()
    n = np.sqrt(EARTH_MU / 7.0e6 ** 3)
    rho, rhod = np.array([10.0, -50.0, 5.0]), np.array([0.01, -0.02, 0.0])
    cw = _prop(sd.ClohessyWiltshire(n), np.concatenate([rho, rhod]), 3000.0)
    rel = sd.RelativeTwoBodyLVLH()
    nl = _prop(rel, np.concatenate([rel.chief_state(rc, vc), rho, rhod]), 3000.0)
    assert np.linalg.norm(cw[:3] - nl[3:6]) < 1e-3 * np.linalg.norm(nl[3:6])


def test_relative_perturbed_matches_two_independent_orbits():
    forces = [SphericalHarmonics("EGM84", 4), ThirdBody("moon")]
    rel = sd.RelativePerturbed(forces).bind(SPAN)
    one = sd.PerturbedOrbit(forces).bind(SPAN)
    dr, dv = np.array([500.0, -200.0, 100.0]), np.array([0.2, 0.1, -0.1])
    s = _prop(rel, np.concatenate([R0, V0, dr, dv]), 3600.0)
    xc = _prop(one, np.concatenate([R0, V0]), 3600.0)
    xd = _prop(one, np.concatenate([R0 + dr, V0 + dv]), 3600.0)
    np.testing.assert_allclose(s[:6], xc, rtol=1e-11)        # adaptive steps differ per system
    np.testing.assert_allclose(s[6:9], xd[:3] - xc[:3], atol=1e-6)


def test_relative_perturbed_rejects_duplicate_controls():
    with pytest.raises(ValueError, match="duplicate control"):
        sd.RelativePerturbed([], deputy_forces=[ControlAcceleration("rtn"), ControlAcceleration("inertial")])


def test_relative_perturbed_deputy_control():
    rel = sd.RelativePerturbed([], deputy_forces=[ControlAcceleration("rtn")])
    assert rel.control_names == ("ux", "uy", "uz")
    xdot = rel.numpy()(0.0, np.concatenate([R0, V0, np.zeros(6)]), u=np.array([1e-3, 0, 0]))
    np.testing.assert_allclose(np.linalg.norm(xdot[9:12]), 1e-3, rtol=1e-9)
    np.testing.assert_allclose(xdot[9:12] / 1e-3, R0 / np.linalg.norm(R0), atol=1e-6)


# -- wrappers -------------------------------------------------------------------------------

@pytest.mark.parametrize("backend", BACKENDS)
def test_scaled_is_unit_change(backend):
    from ssapy.dynamics.forces import SolarRadiationPressure, SmoothCylindricalShadow
    srp = SolarRadiationPressure(shadow=SmoothCylindricalShadow(), CR=1.2, area=1.0, mass=100.0)
    dyn = sd.PerturbedOrbit([SphericalHarmonics("EGM84", 4), ControlAcceleration(), srp]).bind(SPAN)
    DU, TU = 6378137.0, np.sqrt(6378137.0 ** 3 / EARTH_MU)
    sc = sd.Scaled(dyn, DU, TU, mass=100.0).bind(SPAN)
    x = np.concatenate([R0, V0])
    u = np.array([1e-3, -2e-3, 5e-4])
    phys = _fn(dyn, "numpy")(300.0, x, u)
    nd = _fn(sc, backend)(300.0 / TU, x / sc.state_scale, u / sc.control_scale)
    np.testing.assert_allclose(nd * sc.state_scale / TU, phys, rtol=1e-11)
    assert {p.name: p.default for p in sc.parameters()}["mass"] == 1.0


def test_fixed_parameters_and_with_mass():
    from ssapy.dynamics.forces import SolarRadiationPressure
    dyn = sd.PerturbedOrbit([SolarRadiationPressure(), ControlAcceleration()]).bind(SPAN)
    fixed = sd.FixedParameters(dyn, CR=1.5, area=2.0, mass=300.0)
    assert [p.name for p in fixed.parameters()] == ["mu_earth"]
    with pytest.raises(ValueError):
        sd.FixedParameters(dyn, nonsense=1.0)
    # WithMass drives the SRP 'mass' parameter from the mass state
    wm = sd.WithMass(sd.FixedParameters(dyn, CR=1.5, area=2.0), isp=300.0)
    assert wm.state_names[-1] == "mass" and [p.name for p in wm.parameters()] == ["mu_earth"]
    assert not wm.is_smooth()
    F = np.array([0.4, 0.0, 0.3])
    for m in (400.0, 200.0):
        xdot = wm.numpy()(10.0, np.concatenate([R0, V0, [m]]), F)
        ref = dyn.numpy()(10.0, np.concatenate([R0, V0]), F / m, {"CR": 1.5, "area": 2.0, "mass": m})
        np.testing.assert_allclose(xdot[:6], ref, rtol=1e-14)
        np.testing.assert_allclose(xdot[6], -0.5 / (9.80665 * 300.0), rtol=1e-14)
    f = wm.numpy()
    srp = [f(10.0, np.concatenate([R0, V0, [m]]), np.zeros(3))[3:6]
           - sd.PerturbedOrbit().numpy()(10.0, np.concatenate([R0, V0]))[3:6] for m in (100.0, 50.0)]
    np.testing.assert_allclose(srp[1], 2 * srp[0], rtol=1e-6)


def test_capability_errors():
    with pytest.raises(ValueError):
        sd.WithMass(sd.CR3BP(), isp=300.0)            # no acceleration controls
    with pytest.raises(TypeError):
        sd.PerturbedOrbit(["not a force"])
