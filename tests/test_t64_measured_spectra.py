"""T64: 日光下 RGB → 三层曝光的映射用实测反射光谱训练 (docs/tasks/T64_MEASURED_SPECTRA.md)。"""
import colour
import numpy as np
import pytest

from filmlab import film, generation, lights, spectral
from filmlab.engine import Engine, Params
from filmlab.recipes import recipe


@pytest.fixture(autouse=True)
def _gen():
    b = generation.active(); generation.use("t64_base"); yield; generation.use(b)


def _ces():
    from colour.quality.cfi2017 import load_TCS_CIE2017
    return np.clip(load_TCS_CIE2017(colour.SpectralShape(380, 780, 5)).values.T, 1e-4, None)


def _err(key, ill, method, R):
    st, L = Engine(Params(**{**recipe(key), "roll": None})).e.stock, spectral.illuminant(ill); L = L / (lights.camera_rgb(L) @ np.array([0.2126, 0.7152, 0.0722])); f = film.exposure_response(st, ill, None, method)
    return np.log10(np.maximum(f(lights.camera_rgb(R * L)), 1e-9)) - np.log10(R * L @ 10.0 ** st.log_sensitivity)


def test_training_set_and_white_exact_nonnegative_homogeneous():
    assert lights.measured_reflectances().shape == (210, 81)
    x = np.random.default_rng(1).uniform(-0.2, 3.0, (500, 3)); st = Engine(Params(**{**recipe("kodak_portra_400"), "roll": None})).e.stock
    for ill in ("D55", "D65"):
        assert np.abs(_err("kodak_portra_400", ill, "measured", np.array([[0.05], [0.18], [0.9]]) * np.ones((1, 81)))).max() < 1e-3
        f = film.exposure_response(st, ill, None, "measured"); assert f(x).min() >= 0 and np.allclose(f(x * 8.0), f(x) * 8.0)


@pytest.mark.parametrize("key", ["kodak_portra_400", "cinestill_800t", "fujifilm_velvia_100"])
def test_closer_on_real_objects_not_used_for_training(key):
    R = _ces(); a, b = (np.sqrt((np.clip(_err(key, "D55", m, R), -2, 2) ** 2).mean()) for m in ("spectral", "measured")); assert b < a


def test_saturated_yellow_stays_yellow_on_slide_film():
    """旧映射把超出 sRGB 色域的黄 (蓝为负) 的红层算低, Velvia 上变绿。"""
    ill = lights.light_rgb(spectral.illuminant("D55")); img = np.ones((40, 60, 3)) * np.array([0.55, 0.36, -0.03]) * ill; o = {}
    for g in ("t62_base", "t64_base"):
        generation.use(g); o[g] = Engine(Params(**{**recipe("fujifilm_velvia_100"), "roll": None, "grain": 0, "scene_lights": None, "scene_illuminant": "D55"})).render(img)[20, 30]
    assert o["t64_base"][0] > o["t64_base"][1] > o["t64_base"][2] and o["t64_base"][0] / o["t64_base"][1] > o["t62_base"][0] / o["t62_base"][1]


def test_artificial_light_and_lens_filters_keep_the_old_mapping():
    img = np.random.default_rng(0).uniform(0.02, 0.8, (40, 60, 3))
    for film_key, kw, base, new in (("kodak_portra_400", dict(scene_lights=None, scene_illuminant="BB3200"), "t62_base", "t64_base"), ("kodak_trix_400+w25", dict(scene_lights=None, scene_illuminant="D55"), "t62_bw", "t64_bw")):
        o = []
        for g in (base, new):
            generation.use(g); e = Engine(Params(**{**recipe(film_key), "roll": None, "grain": 0, **kw})); tr = {}; e.develop_negative(img, trace=tr); o.append(np.log10(tr["direct_exposure"]))
        assert np.allclose(o[0], o[1], atol=2e-3) if "w25" not in film_key else np.array_equal(*o)
