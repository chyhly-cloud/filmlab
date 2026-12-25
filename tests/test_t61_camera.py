"""T61: 相机光谱敏感度层 (filmlab.camera; docs/tasks/T61_CAMERA_SPECTRAL.md)。"""
import numpy as np
import pytest

from filmlab import camera, generation, lights, spectral
from filmlab.engine import Engine, Params
from filmlab.recipes import recipe


@pytest.fixture(autouse=True)
def _d65():
    b = generation.active(); generation.use("t59_base"); yield; generation.use(b)


def _cam(name):
    """to_cam 用该相机在 D65 下的保白最小二乘矩阵的逆 (与 libraw 的 Adobe 矩阵同类)。"""
    S = camera._table()[name]; D = spectral.illuminant("D65"); T = lights.training_reflectances(800, 5)
    x = np.vstack([T * D @ S / (D @ S), 1e4 * np.ones((1, 3))]); y = np.vstack([lights.camera_rgb(T * D), 1e4 * np.ones((1, 3))])
    return camera.Camera(name, np.linalg.inv(np.linalg.lstsq(x, y, rcond=None)[0]).T, S), S, D


def test_find_by_exif_name():
    assert len(camera.names()) == 52
    for exif, name in (("NIKON D700", "Nikon D700"), ("Canon EOS 5D Mark II", "Canon EOS 5D Mark II"), ("ILCE-7M3", "Sony ILCE-7M3"), ("DC-GX9", "Panasonic DC-GX9"),
                       ("Canon EOS 250D", "Canon EOS 200D II"), ("Canon EOS REBEL T3i", "Canon EOS 600D"), ("Canon EOS R6 Mark II", "Canon EOS R6m2"), ("NIKON Z f", "Nikon Z f")):
        assert camera.find(exif) == name
    for exif in ("DMC-G81", "NIKON D7100", "Canon EOS 5D Mark II N", "ILCE-7M2", "", "iPhone 15 Pro"):       # 不用相近机型代替
        assert camera.find(exif) is None


def test_raw_matrix_white_and_degenerate():
    N = camera.raw_to_cam(np.array([[0.8139, -0.2171, -0.0663], [-0.8747, 1.6541, 0.2295], [-0.1925, 0.2008, 0.8093], [0, 0, 0]]))
    assert np.allclose(N.sum(1), 1)
    assert camera.raw_to_cam(np.zeros((4, 3))) is None


@pytest.mark.parametrize("name", ["Nikon D700", "Sony ILCE-7M3", "Canon EOS 5D Mark II"])
def test_white_exact_homogeneous_and_closer_to_ideal(name):
    c, S, D = _cam(name); R = lights.training_reflectances(300, 99)
    for key in ("daylight", "tungsten", "hps", "led"):
        L = next(k for k in lights.classes() if k.key == key).members[0][1]
        x = lambda q: (q * L @ S / (D @ S)) @ np.linalg.inv(c.to_cam).T                       # libraw 会给出的 sRGB
        assert np.allclose(c.observe(x(np.ones(81)), L), lights.camera_rgb(L), rtol=1e-5, atol=1e-6)
        rgb, ideal = x(R), lights.camera_rgb(R * L); out = c.observe(rgb, L)
        assert np.allclose(c.observe(rgb * 37.0, L), out * 37.0, rtol=1e-9, atol=1e-9)
        assert np.abs(out - ideal).mean() < (0.6 if key != "daylight" else 1.0) * np.abs(rgb - ideal).mean(), key


def test_engine_uses_it_only_when_given():
    img = np.random.default_rng(0).uniform(0.02, 0.8, (40, 60, 3)); kw = {**recipe("kodak_portra_400"), "roll": None, "grain": 0}; c, _, _ = _cam("Nikon D700")
    a = Engine(Params(**kw)).render(img); assert np.array_equal(a, Engine(Params(**kw, camera=None)).render(img))
    for extra in ({}, dict(scene_lights=None, scene_illuminant="BB3200")):
        b, d = Engine(Params(**{**kw, **extra})), Engine(Params(**{**kw, **extra}, camera=c)); y, z = b.render(img), d.render(img)
        assert np.isfinite(z).all() and 1e-4 < np.abs(y - z).mean() < 0.1 and np.allclose(b.log_k, d.log_k)          # 灰卡标定不变
