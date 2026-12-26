"""T62: 多曝光只改变光量, 不改变反射率 (docs/tasks/T62_EXPOSURE_LINEARITY.md)。"""
import numpy as np
import pytest

from filmlab import generation
from filmlab.engine import Engine, Params
from filmlab.recipes import recipe

RED = np.array([0.399, 0.045, 0.013])              # 日光下的红盘子: 原来 +2 档时蓝层多出 4 档


@pytest.fixture(autouse=True)
def _restore():
    b = generation.active(); yield; generation.use(b)


def _logh(gen, film, img, **kw):
    generation.use(gen); got = {}; f = Engine._develop

    def spy(self, lh, blur_px=0.0):
        if lh.ndim == 3: got["h"] = lh.copy()
        return f(self, lh, blur_px)
    Engine._develop = spy
    try: out = Engine(Params(**{**recipe(film), "roll": None, "grain": 0, **kw})).render(img)
    finally: Engine._develop = f
    return got["h"], out


@pytest.mark.parametrize("light", [dict(scene_illuminant="D55", scene_lights=None), {}])
@pytest.mark.parametrize("key", ["exposure_ev", "scene_ev"])
def test_every_layer_gets_exactly_n_stops(light, key):
    rng = np.random.default_rng(1); img = rng.uniform(0.01, 0.9, (40, 48, 3)); img[:8, :8] = RED
    a, _ = _logh("t62_base", "kodak_portra_400", img, **light)
    for n in (-1.0, 1.0, 2.0, 3.0):
        b, _ = _logh("t62_base", "kodak_portra_400", img, **light, **{key: n})
        assert np.abs(b - a - n * np.log10(2)).max() < 1e-6
    if light:                                                                                   # 旧代际的缺陷 (保留, 不改)
        o, p = (_logh("t59_base", "kodak_portra_400", img, **light, exposure_ev=e)[0][2, 2] for e in (0.0, 2.0))
        assert (p - o)[2] / np.log10(2) > 3.5


@pytest.mark.parametrize("new,old,film", [("t62_base", "t59_base", "kodak_portra_400"), ("t62_base", "t59_base", "fujifilm_velvia_100"), ("t62_bw", "t59_bw", "kodak_trix_400")])
def test_identical_without_compensation(new, old, film):
    img = np.random.default_rng(2).uniform(0.01, 1.5, (40, 48, 3)); kw = dict(exposure_ev=0.0)
    for light in (dict(scene_illuminant="D55", scene_lights=None), {}):
        assert np.array_equal(_logh(new, film, img, **light, **kw)[1], _logh(old, film, img, **light, **kw)[1])


def test_scene_ev_needs_t62():
    generation.use("t59_base")
    with pytest.raises(ValueError):
        Engine(Params(**{**recipe("kodak_portra_400"), "scene_ev": 1.0})).render(np.full((40, 40, 3), 0.2))
