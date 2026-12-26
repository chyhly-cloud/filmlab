"""T73: 从光子到显影的物理模拟 (film800t)。查的是守恒关系与整图路径同单点计算一致, 不查它像不像真 800T。"""
import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="需要 gcc 编译光子追踪与显影")
from film800t import develop as V, image as M, optics as O, recipe as R                    # noqa: E402

REC = {"快青": 2400., "中青": 430., "慢青": 120., "快品": 1500., "中品": 330., "慢品": 40., "快黄-三维": 1050., "快黄-平板": 350., "慢黄-大": 250., "慢黄-中": 86., "慢黄-小": 21.}
KIN = V.Kinetics(k_d=3e-3, i50=7e-4, k_s=300.)


@pytest.fixture(scope="module")
def film():
    return V.Film(R.STACK, V.COUPLERS, REC, sig_q=.8)


def _grey(film, stops, shape=(1,)):
    H = 10.0 ** (np.asarray(stops) * np.log10(2) + V.LOGH_0); return film.silver({n: np.broadcast_to(H, shape).astype(float) for n in film.absorbed})


def test_photons_are_conserved():
    r = O.trace(650, 40_000, seed=3)
    assert r["hist"].sum() + r["escape"].sum() == pytest.approx(1.0, abs=2e-3)               # 吸收 + 逃出 = 入射 (含滤光层等的吸收)
    n = r["names"]
    assert r["hist"][n.index("快青"), 0].sum() > 20 * r["hist"][n.index("快品"), 0].sum()     # 红光基本只被红层吸收


def test_mtf_starts_at_one():
    h = O.trace(550, 20_000, seed=1)["hist"]; m = O.mtf(h.sum(0)[0], [.01, 5, 50])
    assert m[0] == pytest.approx(1.0, abs=1e-3) and m[0] > m[1] > m[2] > 0


def test_dye_never_exceeds_the_oxidised_developer(film):
    """每 2 个银离子一个氧化显影剂; 每个氧化显影剂最多生成 1 份染料, 其余被清除剂和亚硫酸盐消耗"""
    S = _grey(film, np.linspace(-6, 8, 15), (15,)); o = V.develop(film, S, KIN, V.ECN2)
    qdi = o["silver"].sum(-1) / 2; used = (film.c0[:, None] - o["coupler"]).sum(0)
    assert (o["silver"] <= S + 1e-9).all() and (o["dye"].sum(0) <= qdi * (1 + 1e-6)).all() and (used <= qdi * (1 + 1e-6)).all() and (o["coupler"] >= 0).all()


def test_density_rises_with_exposure(film):
    D = V.density(V.develop(film, _grey(film, np.linspace(-6, 8, 30), (30,)), KIN))
    assert (np.diff(D, axis=0) > -1e-6).all() and D[-1].min() > .5


def test_inhibitor_lowers_the_neighbouring_layers(film):
    """层间效应: 只曝光绿层时品密度, 高于三层一起曝光时的品密度"""
    H = np.full(1, 10.0 ** (V.LOGH_0 + .6)); z = np.full(1, 1e-9); green = film.silver({n: H if n in ("快品", "中品", "慢品") else z for n in film.absorbed}); all_ = film.silver({n: H for n in film.absorbed})
    a, b = (V.density(V.develop(film, S, KIN))[0, 1] for S in (green, all_)); assert a > b * 1.02


def test_image_path_equals_the_uniform_result(film):
    """均匀画面: 逐像素的显影 (含抑制剂横向扩散) 与单点计算相同"""
    S = _grey(film, 1.0, (40, 56)).astype(np.float32); D = M.develop_image(film, KIN, S, 7.0, V.ECN2, tile=24, procs=1)
    one = V.density(V.develop(film, _grey(film, 1.0), KIN))[0] - V.density(V.develop(film, _grey(film, -60.0), KIN))[0]
    assert np.abs(D - one).max() < 2e-3


def test_edge_effect(film):
    """亮暗交界: 抑制剂在画面方向扩散, 亮侧边缘比远处更浓"""
    S = np.where((np.arange(200) >= 100)[None, :, None], _grey(film, 3.0), _grey(film, -4.0)).astype(np.float32); D = M.develop_image(film, KIN, np.repeat(S, 6, 0), 3.0, V.ECN2, procs=1)[3]
    assert (D[101:104].mean(0) > D[185:195].mean(0) * 1.005).all()


def test_grain_is_the_crystal_count(film):
    """每像素显影银的起伏 = 晶体个数的起伏: 方差 ÷ 均值 = 有效个体 × 排布压缩; 均值不变; 像素大一倍, 方差小四倍"""
    H = {n: np.full((300, 300), 10.0 ** V.LOGH_0) for n in film.absorbed}; S = M.silver(film, H, 5.0, np.random.default_rng(1)); S2 = M.silver(film, H, 10.0, np.random.default_rng(2)); S0 = M.silver(film, H, 5.0)[0, 0]; pk = M.packing(film)
    for j, (_, c) in enumerate(film.classes):
        p = S0[j] / (c.ag / R.M_AG * 1e3); g = M.quantum_silver(c, film.absorbed[c.name] * 10.0 ** V.LOGH_0, film.sig_q) * R.RHO_AGBR / R.M_AGBR * 1e3 / 25 * (1 - p * (1 - pk[j]))
        assert S[..., j].mean() == pytest.approx(S0[j], rel=.02) and S[..., j].var() == pytest.approx(g * S0[j], rel=.05) and S2[..., j].var() == pytest.approx(g * S0[j] / 4, rel=.05)
    assert ((pk > .3) & (pk < 1)).all()


def test_transfer_at_zero_frequency():
    h = np.zeros(len(O.EDGES)); h[3] = 2.0; h[-10] = 1.0; t = M.transfer(h, 4.0, np.array([0.0, 1e-4, 30.0])); assert np.isfinite(t).all() and t[0] == pytest.approx(.75, abs=1e-3)


def test_joint_recipe_is_saved_and_shown(tmp_path, capsys):
    """联合反推的收尾: 观测量 → 打印 → 存 → 读回一致 (打印出错曾丢掉一次反推结果)"""
    from film800t import joint as J, store
    pool = type("P", (), {"map": staticmethod(lambda f, a, chunksize=1: list(map(f, a)))})
    b = J.build(J.PRIOR); A = J.optics(pool, [b], None, 400)[0]; q = J.observe(b, A); J.show(J.PRIOR, q); assert "吸收染料" in capsys.readouterr().out
    ab, _ = J.condense(b, A); f = tmp_path / "r.json"; store.save(f, b, ab, optics=b["optics"], edge=b["edge"]); c = store.load(f)
    assert c["stack"] == b["stack"] and c["kin"] == b["kin"] and c["film"] == b["film"] and c["absorbed"] == ab
