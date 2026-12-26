"""T63: 由 RAW 颜色矩阵推算相机敏感度; 日光类不修正 (docs/tasks/T63_CAMERA_FROM_MATRIX.md)。"""
import numpy as np
import pytest

from filmlab import camera, generation, lights, spectral
from filmlab.engine import Engine, Params
from filmlab.recipes import recipe

G8 = np.array([[7610, -2780, -576], [-4614, 12195, 2733], [-1375, 2393, 6490]]) / 1e4        # LibRaw: Panasonic DMC-G8 / G81


@pytest.fixture(autouse=True)
def _gen():
    b = generation.active(); generation.use("t62_base"); yield; generation.use(b)


def test_leave_one_out_beats_mean_sensitivity():
    known, mats = camera._prior(); assert len(known) == 52 and len(mats) == 49; e = []
    for c in list(mats)[::4]:
        rest = {k: v for k, v in known.items() if k != c}; s = camera.infer(mats[c], rest, {k: v for k, v in mats.items() if k != c})
        assert s.shape == (81, 3) and s.min() >= 0 and np.allclose(spectral.illuminant("D65") @ s, 1)
        e.append([np.sqrt(((q - known[c]) ** 2).mean() / (known[c] ** 2).mean()) for q in (np.mean(list(rest.values()), 0), s)])
    e = np.median(e, 0); assert e[1] < 0.75 * e[0] and e[1] < 0.1


def test_matrix_operator_is_the_white_exact_fit():
    s = camera._prior()[0]["Nikon D700"]; D, T = spectral.illuminant("D65"), lights.training_reflectances(); N = camera._matrix_operator() @ s; N = np.vstack([N, 1 - N.sum(0)]).T
    x = lights.camera_rgb(T * D) / lights.camera_rgb(D); y = T * D @ s; assert np.allclose(N.sum(1), 1) and np.corrcoef((x @ N.T).ravel(), y.ravel())[0, 1] > 0.99


def test_only_matrices_inside_the_measured_range():
    assert camera.covered(camera.raw_to_cam(G8)) and all(camera.covered(N) for N in camera._prior()[1].values())
    N = camera.raw_to_cam(G8).copy(); N[0] = [0.1, 0.8, 0.1]; assert not camera.covered(N)             # CMY 类滤色片


def test_daylight_is_left_alone_and_artificial_light_is_not():
    N = camera.raw_to_cam(G8); cam = camera.Camera("DMC-G81 (推算)", N, camera.infer(N, *camera._prior())); img = np.random.default_rng(0).uniform(0.02, 0.8, (40, 60, 3))
    for film in ("kodak_portra_400", "cinestill_800t"):
        kw = {**recipe(film), "roll": None, "grain": 0, "scene_lights": None}; r = lambda ill, c: Engine(Params(**{**kw, "scene_illuminant": ill, "camera": c})).render(img)
        assert np.array_equal(r("D55", None), r("D55", cam)) and 1e-4 < np.abs(r("BB3200", None) - r("BB3200", cam)).mean() < 0.1
