"""T68: 片基光晕总能量由已知亮度的光源定标 (halo_known_source, 代际 t68_base)。研究候选, 默认链不变。"""
import numpy as np
import pytest

from filmlab import engine, film, generation
from filmlab.engine import Engine, Params
from filmlab.recipes import recipe


@pytest.fixture(autouse=True)
def _restore_generation():
    prev = generation.active()
    yield
    generation.use(prev)


def _eng(gen, stock="cinestill_800t"):
    generation.use(gen)
    return Engine(Params(**{**recipe(stock), "timing": "frame", "roll": None, "frame": 0, "grain": 0}))


def test_generation_is_t62_plus_one_flag():
    wb, corr, rev = generation.GENERATIONS["t68_base"]
    assert (wb, corr[:-1], rev) == generation.GENERATIONS["t62_base"] and corr[-1] == "halo_known_source"
    for g, c in generation.GENERATIONS.items():
        assert g == "t68_base" or "halo_known_source" not in c[1]


def test_total_scaled_and_bounces_only_absorb():
    a, b = _eng("t62_base"), _eng("t68_base")
    assert a.v.bounce_turbidity is None and b.v.bounce_turbidity == 0.0
    assert np.isclose(b.v.diffuse_fraction, a.v.diffuse_fraction * engine.HALO_KNOWN_SOURCE)
    ra, rb = (np.asarray(film.bounce_retention(e.e.stock, e.v)) for e in (a, b))
    assert (rb >= ra - 1e-12).all()                                    # 散射不算损失 → 每次往返剩得更多
    assert np.isclose(rb[0], 0.341, atol=0.01) and np.isclose(ra[0], 0.094, atol=0.01)


def test_neutral_grey_without_halation_unchanged():
    x = np.full((4, 4, 3), 0.184)
    a, b = _eng("t62_base"), _eng("t68_base")
    assert np.array_equal(a._expose_lin(x, a.M_ref, compensation=False), b._expose_lin(x, b.M_ref, compensation=False))
