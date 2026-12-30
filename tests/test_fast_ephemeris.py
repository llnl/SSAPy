"""The default Chebyshev evaluation of the shipped kernels versus jplephem."""
import os

import numpy as np
import pytest

from ssapy import body
from ssapy.body import MoonOrientation, MoonPosition, PlanetPosition, SunPosition
from ssapy.ephemeris import EphemerisUnavailableError, PlanetaryEphemeris

# GPS seconds of 1850-01-01 and 2150-01-01 (well inside DE440s and the Moon PCK)
_GPS_1850 = (1850 - 1980) * 365.25 * 86400
_GPS_2150 = (2150 - 1980) * 365.25 * 86400

PROVIDERS = {
    "moon": MoonPosition,
    "sun": SunPosition,
    "mercury": lambda **kw: PlanetPosition(1, **kw),
    "jupiter": lambda **kw: PlanetPosition(5, **kw),
    "neptune": lambda **kw: PlanetPosition(8, **kw),
}


@pytest.fixture(scope="module")
def times():
    rng = np.random.default_rng(7)
    return rng.uniform(_GPS_1850, _GPS_2150, 400)


@pytest.mark.parametrize("name", sorted(PROVIDERS))
def test_positions_match_jplephem(name, times):
    fast, slow = PROVIDERS[name](method="chebyshev"), PROVIDERS[name](method="jplephem")
    vector = fast(times)
    assert vector.shape == (3, times.size)
    np.testing.assert_allclose(vector, slow(times), rtol=0, atol=2e-3)
    for t in times[:50]:
        result = fast(t)
        assert result.shape == (3,)
        np.testing.assert_allclose(result, slow(t), rtol=0, atol=2e-3)
    np.testing.assert_allclose(fast(float(times[0])), vector[:, 0], rtol=0, atol=2e-3)


def test_moon_position_is_sub_millimetre(times):
    np.testing.assert_allclose(MoonPosition()(times), MoonPosition(method="jplephem")(times), rtol=0, atol=1e-3)


def test_orientation_matches_jplephem(times):
    fast, slow = MoonOrientation(method="chebyshev"), MoonOrientation(method="jplephem")
    matrices = fast(times)
    assert matrices.shape == (times.size, 3, 3)
    for t, matrix in zip(times[:100], matrices):
        assert fast(t).shape == (3, 3)
        np.testing.assert_allclose(fast(t), slow(t), rtol=0, atol=1e-13)
        np.testing.assert_allclose(matrix, slow(t), rtol=0, atol=1e-13)
    # rotation matrices
    np.testing.assert_allclose(matrices @ matrices.transpose(0, 2, 1), np.broadcast_to(np.eye(3), matrices.shape),
                               atol=1e-14)


def _gps_of_seconds(q):
    """Invert ``q = (44244 + (t_gps + 51.184) / 86400) * 86400`` (seconds from the MJD origin)."""
    return q - 44244.0 * 86400.0 - 51.184


def test_segment_boundaries():
    from ssapy.body import _pck_chain, _spk_chain

    moon, slow = MoonPosition(), MoonPosition(method="jplephem")
    chain = _spk_chain(moon._kernel_path, ((3, 301, 1), (3, 399, -1)))
    for table in chain.tables:
        # interior record boundaries (the first and last are the coverage edges, tested below)
        starts = _gps_of_seconds(table.lo + table.intlen * np.arange(1, table.n, max(1, table.n // 40)))
        edges = np.concatenate([starts, np.nextafter(starts, np.inf), np.nextafter(starts, -np.inf)])
        np.testing.assert_allclose(moon(edges), slow(edges), rtol=0, atol=2e-3)
        for t in edges[::7]:
            np.testing.assert_allclose(moon(t), slow(t), rtol=0, atol=2e-3)
    table = _pck_chain(MoonOrientation()._kernel_path).tables[0]
    starts = _gps_of_seconds(table.lo + table.intlen * np.arange(1, table.n, table.n // 50))
    orient, orient_slow = MoonOrientation(), MoonOrientation(method="jplephem")
    for t in np.concatenate([starts, np.nextafter(starts, np.inf), np.nextafter(starts, -np.inf)]):
        np.testing.assert_allclose(orient(t), orient_slow(t), rtol=0, atol=1e-13)


def test_array_shapes_follow_the_input():
    moon = MoonPosition()
    grid = np.linspace(1.4e9, 1.5e9, 6).reshape(2, 3)
    assert moon(grid).shape == (3, 2, 3)
    np.testing.assert_array_equal(moon(grid).reshape(3, -1), moon(grid.ravel()))
    assert MoonOrientation()(grid).shape == (2, 3, 3, 3)
    assert moon(np.array([1.4e9])).shape == (3, 1)


def test_coverage_edges():
    from ssapy.body import _spk_chain

    chain_spec = ((3, 301, 1), (3, 399, -1))
    moon, slow = MoonPosition(), MoonPosition(method="jplephem")
    chain = _spk_chain(moon._kernel_path, chain_spec)
    first, last = _gps_of_seconds(chain.lo), _gps_of_seconds(chain.hi)
    inside = np.array([first, np.nextafter(first, np.inf), first + 10.0, last - 10.0,
                       np.nextafter(last, -np.inf), last])
    np.testing.assert_allclose(moon(inside), slow(inside), rtol=0, atol=2e-3)
    for t in inside:
        np.testing.assert_allclose(moon(t), slow(t), rtol=0, atol=2e-3)


def test_default_method_is_chebyshev(monkeypatch):
    monkeypatch.delenv("SSAPY_EPHEMERIS_METHOD", raising=False)
    for provider in (MoonPosition(), SunPosition(), PlanetPosition(5), MoonOrientation()):
        assert provider.method == "chebyshev"
    assert MoonPosition(method="jplephem").method == "jplephem"
    assert body.get_body("sun").position.method == "chebyshev"


def test_environment_variable_selects_method(monkeypatch):
    monkeypatch.setenv("SSAPY_EPHEMERIS_METHOD", "jplephem")
    assert SunPosition().method == "jplephem"
    assert SunPosition(method="chebyshev").method == "chebyshev"


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="Unknown ephemeris method"):
        MoonPosition(method="spline")
    with pytest.raises(ValueError, match="Unknown ephemeris method"):
        MoonOrientation(method="spline")


def test_tables_are_cached_and_shared():
    first, second = MoonPosition(), MoonPosition()
    first(1.4e9)
    second(1.4e9)
    chain = ((3, 301, 1), (3, 399, -1))
    assert body._spk_chain(first._kernel_path, chain) is body._spk_chain(second._kernel_path, chain)


def test_close_does_not_break_chebyshev_evaluation():
    moon = MoonPosition()
    expected = moon(1.4e9)
    moon.close()
    assert moon.kernel is None
    np.testing.assert_array_equal(moon(1.4e9), expected)


def test_outside_shipped_kernel_delegates_to_the_legacy_path(monkeypatch):
    monkeypatch.setenv("SSAPY_EPHEMERIS_DOWNLOAD", "0")
    calls = []

    def fake_positions(self, chain, mjd_tt):
        calls.append(np.atleast_1d(mjd_tt).copy())
        mjd_tt = np.asarray(mjd_tt, dtype=float)
        return np.full((3,) + mjd_tt.shape, 5.0)

    monkeypatch.setattr(body._KernelBacked, "_positions", fake_positions)
    moon = MoonPosition()
    too_early, too_late, inside = _GPS_1850 - 5 * 365.25 * 86400, _GPS_2150 + 5 * 365.25 * 86400, 1.4e9
    np.testing.assert_allclose(moon(too_early), [5e3] * 3)
    mixed = moon(np.array([too_early, inside, too_late]))
    assert mixed.shape == (3, 3)
    np.testing.assert_allclose(mixed[:, [0, 2]], 5e3)
    np.testing.assert_allclose(mixed[:, 1], moon(inside))
    assert len(calls) == 2 and calls[1].size == 2
    # Within coverage the legacy path is not touched
    calls.clear()
    moon(np.array([inside, inside + 1000.0]))
    assert not calls


def test_outside_shipped_kernel_without_long_kernel_raises_like_before(monkeypatch):
    monkeypatch.setenv("SSAPY_EPHEMERIS_DOWNLOAD", "0")
    from ssapy.ephemeris import _local_path

    ephemeris = PlanetaryEphemeris()
    if _local_path(ephemeris.kernels[1]) is not None:
        pytest.skip("long kernel is available locally")
    moon = MoonPosition()
    t = _GPS_1850 - 20 * 365.25 * 86400
    with pytest.raises(EphemerisUnavailableError):
        moon(t)
    with pytest.raises(EphemerisUnavailableError):
        moon(np.array([1.4e9, t]))
    assert os.environ["SSAPY_EPHEMERIS_DOWNLOAD"] == "0"
