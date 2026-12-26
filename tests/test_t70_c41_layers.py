"""T70: 800T 在 C-41 里的每层显影响应 (c41_layers, 代际 t70_base)。只改 "ECN-2 乳剂 × C-41 显影液", 其余逐位不变。"""
import numpy as np
import pytest

from filmlab import chemistry, generation
from filmlab.engine import Engine, Params
from filmlab.recipes import recipe

X = np.arange(-3.0, 3.01, 0.1)


@pytest.fixture(autouse=True)
def _restore_generation():
    prev = generation.active()
    yield
    generation.use(prev)


def _dye(gen, film="cinestill_800t", **kw):
    """中性灰阶 (各层同一 logH 轴) 显影后的染料量"""
    generation.use(gen)
    e = Engine(Params(**{**recipe(film), "timing": "frame", "roll": None, "frame": 0, "grain": 0, **kw}))
    return e, e._develop(np.repeat(X[:, None], 3, 1)).dye


def test_generation_is_t62_plus_one_flag():
    wb, corr, rev = generation.GENERATIONS["t70_base"]
    assert (wb, corr[:-1], rev) == generation.GENERATIONS["t62_base"] and corr[-1] == "c41_layers"
    for d in (generation.METERING, generation.HIGHLIGHT_RECON, generation.MASK_PLACEMENT, generation.RECON_COLOUR,
              generation.APERTURE_RANGE, generation.STOPS_SIZE):
        assert d.get("t70_base") == d.get("t62_base")
    assert {g for g, c in generation.GENERATIONS.items() if "c41_layers" in c[1]} == {"t70_base", "t71_base"}     # t71 建立在 t70 上


def test_curve_is_gain_and_shift_of_native_curve():
    e, _ = _dye("t70_base")
    x, S = e.e.log_exposure, e.e.S_nom
    g, s = chemistry.C41_ON_ECN2
    want = np.stack([g[c] * np.interp(x + s[c], x, S[:, c]) for c in range(3)], 1)
    assert np.allclose(chemistry.layer_response(S, x, g, s), want)
    # DIR 按中性灰阶反推: 三层都曝光 x 时回到这条曲线 (离曲线两端的截断处远一些)
    got = e._develop(np.repeat(x[:, None], 3, 1)).dye
    mid = (want > 0.15).all(1) & (want < 0.8 * want.max(0)).all(1)
    assert mid.sum() > 20 and np.abs(got - np.minimum(want, e.e.coupler_cap))[mid].max() < 0.03


def test_other_processes_and_films_unchanged():
    for film, kw in (("cinestill_800t", {"process": "ECN-2"}), ("kodak_portra_400", {}), ("kodak_portra_800", {"push": 1.0})):
        assert np.array_equal(_dye("t70_base", film, **kw)[1], _dye("t62_base", film, **kw)[1])


def test_changes_800t_in_c41_and_push_still_works():
    a, b = _dye("t62_base")[1], _dye("t70_base")[1]
    assert np.abs(a - b).max() > 0.03
    p = _dye("t70_base", push=1.0)[1]
    assert (p >= b - 1e-9).all() and (p - b).max() > 0.1               # 推冲只增不减
