"""The vectorized RVProbability / sampler / optimizer paths must reproduce the
original one-orbit-at-a-time results exactly (bitwise)."""
import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import Latitude, Longitude
from astropy.table import QTable
from astropy.time import Time

import ssapy
from ssapy.constants import RGEO, VGEO
from ssapy.propagator import SeriesPropagator
from ssapy.rvsampler import (
    APrior, EPrior, EmceeSampler, EquinoctialExEyPrior, EquinoctialLMOptimizer,
    GaussianRVInitializer, LMOptimizer, LMOptimizerAngular, RPrior,
    RVProbability, VPrior,
)

T0 = Time(2458316., format='jd')
R0 = np.array([RGEO*0.98, RGEO*0.2, RGEO*0.05])
V0 = np.array([-VGEO*0.2, VGEO*0.97, VGEO*0.01])
ALL_PRIORS = [RPrior(RGEO, 1e6), VPrior(VGEO, 100.), APrior(RGEO, 1e6),
              EPrior(0.1, 0.1), EquinoctialExEyPrior(0.1)]


def make_prob(n=15, meanpm=False, **kw):
    """RVProbability for a simulated noisy GEO angles-only arc."""
    rng = np.random.default_rng(3)
    observer = ssapy.EarthObserver(100.0, 33.0, 1300.0)
    times = T0 + np.linspace(0, 6, n)*u.h
    ra, dec, _ = ssapy.radec(ssapy.Orbit(R0, V0, T0), times, observer=observer)
    rs, vs = observer.getRV(times)
    arc = QTable()
    arc['ra'] = Longitude((ra + rng.normal(size=n)*1e-5)*u.rad)
    arc['dec'] = Latitude((dec + rng.normal(size=n)*1e-5)*u.rad)
    arc['rStation_GCRF'] = rs*u.m
    arc['vStation_GCRF'] = vs*u.m/u.s
    arc['time'] = Time(times)
    arc['sigma'] = np.ones(n)*u.arcsec
    if meanpm:
        arc['dra'] = np.ones(n)*u.arcsec
        arc['ddec'] = np.ones(n)*u.arcsec
        arc['pmra'] = np.ones(n)*1e-8*u.rad/u.s
        arc['pmdec'] = np.ones(n)*1e-8*u.rad/u.s
        arc['dpmra'] = np.ones(n)*1e-9*u.rad/u.s
        arc['dpmdec'] = np.ones(n)*1e-9*u.rad/u.s
    return RVProbability(arc, T0, meanpm=meanpm, **kw)


def random_params(n=300, seed=0, scale=0.15, bad=True):
    rng = np.random.default_rng(seed)
    P = np.hstack([R0 + rng.normal(size=(n, 3))*scale*RGEO,
                   V0 + rng.normal(size=(n, 3))*scale*VGEO])
    if bad:
        P[0] = [0.1, 0, 0, 1e5, 0, 0]       # |r| < 1, huge v
        P[1, :3] = [0.2, 0.3, 0.1]          # |r| < 1
        P[2, 3:] = 1e6                      # hyperbolic, velocity clamp
        P[3, 3:] = [0, 0, 5e4]
        P[4, :3] = 0                        # r == 0
        P[5] = 0
        P[6, 3:] = 0                        # at rest, falls radially
    return P


def rowwise(prob, P):
    out = []
    for p in P:
        try:
            out.append(prob.lnprob(p))
        except Exception as exc:  # the vector path must raise the same way
            out.append(type(exc))
    return out


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("kw", [
    {},
    {'priors': None},
    {'priors': []},
    {'priors': ALL_PRIORS},
    {'damp': 3.0},
    {'meanpm': True},
    {'meanpm': True, 'damp': 2.0, 'priors': ALL_PRIORS},
], ids=lambda kw: ",".join(kw) or "default")
def test_lnprob_many_matches_lnprob(kw):
    prob = make_prob(**kw)
    assert prob.vectorizable
    P = random_params()
    ref = rowwise(prob, P)
    assert not any(isinstance(x, type) for x in ref)
    lnp, lnpr = prob.lnprob_many(P)
    assert lnp.shape == lnpr.shape == (len(P),)
    np.testing.assert_array_equal(lnp, [x[0] for x in ref])
    np.testing.assert_array_equal(lnpr, [x[1] for x in ref])
    # Some orbits must actually exercise the bad-orbit branches.
    assert np.isfinite(lnp).sum() > 0.9*len(P)
    chi, chiprior = prob.chi_many(ssapy.Orbit(P[:, :3].copy(), P[:, 3:].copy(),
                                              T0))
    for i in range(0, len(P), 7):
        c, cp = prob.chi(ssapy.Orbit(P[i, :3], P[i, 3:], T0))
        np.testing.assert_array_equal(chi[i], c)
        np.testing.assert_array_equal(chiprior[i], cp)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_lnprob_many_penalty_branches_are_hit():
    prob = make_prob()
    P = random_params(n=8)
    chi, _ = prob.chi_many(ssapy.Orbit(P[:, :3].copy(), P[:, 3:].copy(), T0))
    # +-1e5 penalty applied to clamped rows only
    assert np.all(np.abs(chi[[2, 3]]) > 9e4)
    assert np.all(np.abs(chi[7]) < 9e4)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_lnprob_many_nonfinite_and_batch_independence():
    prob = make_prob()
    P = random_params(n=40, bad=False)
    P[5, 0] = np.nan
    P[9, 4] = np.inf
    # Rows the scalar path rejects with an exception raise from the vector
    # path too (same exception type), exactly as lnprob would.
    ref = rowwise(prob, P)
    assert ref[5] is RuntimeError and ref[9] is RuntimeError
    with pytest.raises(RuntimeError):
        prob.lnprob_many(P)
    keep = [i for i in range(len(P)) if i not in (5, 9)]
    lnp, lnpr = prob.lnprob_many(P[keep])
    np.testing.assert_array_equal(lnp, [ref[i][0] for i in keep])
    # batch size/position must not matter
    full, _ = prob.lnprob_many(P[10:30])
    part, _ = prob.lnprob_many(P[10:11])
    assert full[0] == part[0]
    empty = prob.lnprob_many(np.empty((0, 6)))
    assert empty[0].shape == (0,)
    with pytest.raises(ValueError):
        prob.lnprob_many(np.zeros(6))


class _CustomPrior:
    def __call__(self, orbit, distance=None, chi=False):
        return (np.linalg.norm(orbit.r) - RGEO)/1e6


def test_lnprob_many_falls_back():
    P = random_params(n=30, bad=False)
    custom = make_prob(priors=[_CustomPrior()])
    assert not custom.vectorizable
    series = make_prob(propagator=SeriesPropagator())
    assert not series.vectorizable
    for prob in (custom, series):
        lnp, lnpr = prob.lnprob_many(P)
        ref = [prob.lnprob(p) for p in P]
        np.testing.assert_array_equal(lnp, [x[0] for x in ref])
        np.testing.assert_array_equal(lnpr, [x[1] for x in ref])


@pytest.mark.parametrize("meanpm", [False, True])
def test_emcee_chains_identical(meanpm):
    prob = make_prob(meanpm=meanpm)
    init = GaussianRVInitializer(R0, V0, rSigma=0.02*RGEO, vSigma=0.02*VGEO)
    out = {}
    for vectorize in (False, True, None):
        np.random.seed(11)
        sampler = EmceeSampler(prob, init, nWalker=20, vectorize=vectorize)
        out[vectorize] = sampler.sample(nBurn=15, nStep=10)
    assert EmceeSampler(prob, init).vectorize is True
    assert EmceeSampler(prob, init, vectorize=False).vectorize is False
    for vectorize in (True, None):
        for a, b in zip(out[False], out[vectorize]):
            np.testing.assert_array_equal(a, b)
    assert out[False][0].shape == (10, 20, 6)
    assert out[False][2].shape == (10, 20)


def test_emcee_vectorize_requires_lnprob_many():
    init = GaussianRVInitializer(R0, V0)
    with pytest.raises(ValueError):
        EmceeSampler(lambda p: (0.0, 0.0), init, vectorize=True)
    assert EmceeSampler(lambda p: (0.0, 0.0), init).vectorize is False


def _novec(opt):
    """Same optimizer, but forced down the one-at-a-time Jacobian loop."""
    opt._resid_many = lambda P: None
    return opt


def _optimizer_cases():
    prob = make_prob(priors=ALL_PRIORS[:3])
    x0 = np.hstack([R0, V0])*(1 + 3e-5)
    yield 'rv', prob, lambda: LMOptimizer(prob, x0), x0
    eq = ssapy.Orbit(x0[:3], x0[3:], T0).equinoctialElements
    yield 'eq', prob, lambda: EquinoctialLMOptimizer(prob, eq), np.array(
        [eq[0]/1e7, *eq[1:]])
    obs = ssapy.EarthObserver(100.0, 33.0, 1300.0)
    rs, vs = obs.getRV(T0)
    ang = ssapy.compute.rvObsToRaDecRate(x0[:3], x0[3:], rs, vs)
    yield 'ang', prob, lambda: LMOptimizerAngular(prob, ang, rs, vs), \
        np.array(ang)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("case", ['rv', 'eq', 'ang'])
def test_lm_jacobians_and_fits_identical(case):
    name, prob, factory, p = next(c for c in _optimizer_cases()
                                  if c[0] == case)
    fast, slow = factory(), _novec(factory())
    assert fast._resid_many(
        p + np.diag(np.full(6, 1e-3)*np.maximum(np.abs(p), 1e-12))
    ) is not None
    for scale in (1.0, 1.0 + 1e-4):
        jf, js = fast._jac(p*scale), slow._jac(p*scale)
        assert jf.shape == js.shape
        np.testing.assert_array_equal(jf, js)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rf, rs_ = fast.optimize(), slow.optimize()
    np.testing.assert_array_equal(rf, rs_)
    np.testing.assert_array_equal(fast.result.covar, slow.result.covar)
    assert fast.result.nfev == slow.result.nfev


def test_lm_jacobian_without_vector_support_loops():
    # Non-vectorizable probability falls back to the loop transparently.
    prob = make_prob(propagator=SeriesPropagator())
    x0 = np.hstack([R0, V0])*(1 + 3e-5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        opt = LMOptimizer(prob, x0)
    assert opt._resid_many(x0[None, :]) is None
    jac = opt._jac(x0)
    assert jac.shape == (2*15 + 1, 6) or jac.shape[1] == 6
