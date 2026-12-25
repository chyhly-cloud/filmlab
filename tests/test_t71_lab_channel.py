"""T71: 冲印店扫描的各通道反差 (lab_channel, 代际 t71_base)。只影响在 C-41 里冲的 ECN-2 乳剂; 中灰不变。"""
import numpy as np
import pytest

from filmlab import engine, generation
from filmlab.engine import Engine, Params
from filmlab.recipes import recipe


@pytest.fixture(autouse=True)
def _restore_generation():
    prev = generation.active()
    yield
    generation.use(prev)


def _eng(gen, film="cinestill_800t", **kw):
    generation.use(gen)
    return Engine(Params(**{**recipe(film), "timing": "frame", "roll": None, "frame": 0, "grain": 0, **kw}))


def test_generation_is_t70_plus_one_flag():
    wb, corr, rev = generation.GENERATIONS["t71_base"]
    assert (wb, corr[:-1], rev) == generation.GENERATIONS["t70_base"] and corr[-1] == "lab_channel"
    for g, c in generation.GENERATIONS.items():
        assert g == "t71_base" or "lab_channel" not in c[1]


def test_slopes_pivot_at_design_grey():
    a, b = _eng("t70_base"), _eng("t71_base")
    r = np.asarray(engine.LAB_CHANNEL_CONTRAST)
    assert r[1] == 1.0 and np.abs(r - 1).max() <= 0.15                 # 灰平衡斜率变化限 ±15%
    g = a._lab_gray
    D = g + np.linspace(-0.4, 0.8, 7)[:, None]
    xa, xb = a._lab_base.paper_exposure(D), b._lab_base.paper_exposure(D)
    xg = a._lab_base.paper_exposure(g)
    assert np.allclose(b._lab_base.paper_exposure(g), xg)              # 中灰不变
    assert np.allclose(xb - xg, (xa - xg) * r)


@pytest.mark.parametrize("kw, same", [({}, False), ({"push": 1.0}, False), ({"process": "ECN-2"}, True)])
def test_only_c41_developed_800t(kw, same):
    a, b = _eng("t70_base", **kw)._lab_base, _eng("t71_base", **kw)._lab_base
    assert (b.M is None) == same and np.array_equal(a.K, b.K)


@pytest.mark.parametrize("film", ["kodak_portra_400", "kodak_portra_800", "fujifilm_velvia_100"])
def test_other_films_bit_identical(film):
    x = np.random.default_rng(0).uniform(0.02, 0.9, (24, 36, 3))
    a, b = (_eng(g, film).render(x) for g in ("t62_base", "t71_base"))
    assert np.array_equal(a, b)
