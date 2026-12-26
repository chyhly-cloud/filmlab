"""T73 §5.3 的独立核对: 只用柯达专利里的实测数, 不涉及 5219 与 800T 照片。
python3 -m film800t.checks v1 | v2 | v3"""
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from . import optics as O, recipe as R
from .recipe import Crystal as C, Layer as L


def v1(photons=400_000):
    """US 4,439,520 Table XVI: 单层, 银 1.08 g/m², 匹配折射率"""
    want = {"平板": [2, 5, 12, 25, 40], "非平板": [6, 15, 24, 33, 40]}; ok = True
    for name, c in (("平板", C("t", "", 5.4, .22, 1.08, .03)), ("非平板", C("s", "", (6 * 5.57 / np.pi) ** (1 / 3), 0, 1.08, .03))):
        for lam in (550, 650):
            ng = R.n_gel(lam / 1000); r = O.trace(lam, photons, stack=(L("x", 4.3, 0, (c,)),), base_um=10.0, n_top=ng, n_bot=ng, n_base=ng); a = np.r_[0, np.cumsum(r["angle"])]; p = [100 * (1 - a[t] / a[-1]) for t in (60, 40, 20, 10, 6)]
            good = all(abs(x - y) <= max(3, .35 * y) for x, y in zip(p[:3], want[name][:3])); ok &= good if lam == 550 else True
            print(f"{name} {lam} nm: 偏离 > 60/40/20/10/6° 预测", np.round(p, 1).tolist(), "实测", want[name], "通过" if good else "不通过")
    print("V1", "通过" if ok else "不通过")


def v2():
    """US 4,693,964: 同直径非平板 (八面体, 按体积 ÷ 投影面积相等的球) 与平板的直射密度差"""
    tab = {"TC17": (.64, .043), "TE18": (.55, .037), "TE19": (.52, .032), "TE20": (.43, .024), "TC21": (.37, .037), "TC22": (.24, .017)}
    meas = {(550, .27): [.14, .20, .25, .28, .21, .13], (650, .27): [.19, .21, .23, .24, .16, .08], (550, .81): [.62, .77, .85, .89, .65, .35]}; e = []
    for (lam, ag), m in meas.items():
        l = lam / 1000; ng, nc = R.n_gel(l), R.n_agbr(l); vol = ag * R.M_AGBR / R.M_AG / R.RHO_AGBR; out = []
        for D, t in tab.values():
            d = .777 * D; qs, qa, _ = O.sphere(d, complex(nc, 0), ng, l); nt = vol * 1.5 / d * qs / np.log(10); q = O.plate(D, t, complex(nc, 0), ng, l); tb = vol / t * q["ext_optical"][-1] / np.log(10); out.append((nt, tb, nt - tb))
        o = np.array(out); e += list((o[:, 2] - m) / m); print(lam, ag, "非平板", o[:, 0].round(2).tolist(), "平板", o[:, 1].round(2).tolist(), "差", o[:, 2].round(2).tolist(), "实测差", m)
    print("相对误差 RMS %.0f%%" % (100 * np.sqrt(np.mean(np.square(e)))), "通过" if np.sqrt(np.mean(np.square(e))) <= .25 else "不通过")


# US 5,302,499 的多层片, 自上而下。AHU: 黑色胶体银 0.236 g/m², 密度 0.9 [A]
AHU = 0.9; NONE = {"R": 1.0, "G": 1.0, "B": 1.0, "": 1.0}      # 这些 1991 年的片子没有染料分层
def film(no):
    r = lambda D, t, ag, i=.04: C(f"红 {D}×{t}", "R", D, t, ag, i); g = lambda D, t, ag, i=.04: C(f"绿 {D}×{t}", "G", D, t, ag, i); b = lambda D, t, ag, i=.04: C(f"蓝 {D}×{t}", "B", D, t, ag, i); lip = C("Lippmann", "", .06, 0, .108, 0)
    if no in (201, 204):
        A, B = ((2.2, .08), (2.1, .09)) if no == 201 else ((1.7, .15), (2.0, .14))
        return (L("保护层", 1.22, .286, (lip,)), L("快蓝", 1.21, .263, (b(2.0, .35, .75, .06),)), L("慢蓝", 1.61, .898, (b(.4, .18, .16, .06), b(1.1, .36, .22, .06))), L("黄滤光", 1.08, .11, filter="yellow"), L("隔层", .54, .021), L("快绿", 1.51, .143, (g(*A, .97),)), L("中绿", 1.88, .155, (g(1.4, .09, .97),)), L("慢绿", 1.29, .379, (g(.75, .1, .75),)),
                L("隔层2", 1.29, .174), L("快红", 1.61, .309, (r(*B, 1.18),)), L("慢红", 1.61, .696, (r(.65, .09, .43), r(1.7, .08, .54))), L("AHU", 2.44))
    if no in (408, 411, 410):
        A, B, M = {408: ((1.7, .15), (2.0, .14), (1.1, .12)), 410: ((1.7, .15), (2.1, .09), (1.1, .12)), 411: ((2.3, .09), (2.1, .09), (1.4, .09))}[no]
        return (L("保护层", 1.22, .28, (lip,)), L("快蓝", 1.21, .263, (b(3.3, .12, .70, .03),)), L("慢蓝", 1.61, .898, (b(.9, .09, .16), b(1.5, .09, .22))), L("黄滤光", 1.08, .11, filter="yellow"), L("隔层", .54, .021), L("快绿", 1.51, .137, (g(*A, .97),)), L("中绿", 1.51, .155, (g(*M, .97),)), L("慢绿", 1.29, .379, (g(.75, .1, .75),)),
                L("隔层2", 1.29, .14), L("快红", 1.66, .307, (r(*B, 1.18),)), L("慢红", 1.78, .731, (r(.65, .09, .43), r(1.7, .08, .54))), L("AHU", 2.44))
    if no in (101, 103, 105, 107):
        A, B = {101: ((2.0, .08), (2.1, .09)), 103: ((2.0, .08), (1.9, .14)), 105: ((1.7, .15), (1.9, .14)), 107: ((1.7, .15), (2.1, .09))}[no]
        return (L("保护层", .89, .226, (lip,)), L("快蓝", 1.21, .259, (b(2.6, .12, .75, .03),)), L("慢蓝", 1.61, .966, (C("蓝 0.1", "B", .11, 0, .32, .04), b(1.3, .09, .16))), L("黄滤光", 1.61, .086, filter="yellow"), L("快绿", 1.08, .21, (g(*A, 1.08),)), L("慢绿", 1.88, .604, (g(.6, .09, .43), g(1.1, .12, .65))),
                L("隔层2", 1.29, .174), L("快红", 1.61, .29, (r(*B, 1.13),)), L("慢红", 1.61, .573, (r(.6, .09, .54), r(1.7, .08, .43))), L("AHU", 2.44))
    A, B = {514: ((2.3, .09), (2.1, .09)), 517: ((1.7, .15), (2.0, .14))}[no]
    return (L("保护层2", .75, .062), L("保护层", 1.08, 1.526, (lip,)), L("快蓝", 1.72, .253, (b(3.3, .12, .76, .03),)), L("慢蓝", 2.36, .915, (b(.9, .09, .33), b(1.5, .09, .22))), L("黄滤光", .65, .038, filter="yellow"), L("隔层", .65, .16), L("快绿", 1.29, .105, (g(*A, .97),)), L("中绿", .97, .15, (g(1.4, .09, .97),)), L("慢绿", 1.51, .382, (g(.65, .09, .75),)),
            L("隔层2", .65, .29), L("快红", 1.4, .198, (r(*B, .97),)), L("中红", 1.51, .209, (r(1.6, .10, .97),)), L("慢红", 1.5, .479, (r(.65, .09, .75),)), L("AHU", 2.44))


MEAS = {101: (99, 96, 34, 19), 103: (101, 100, 39, 19), 107: (99, 100, 36, 19), 105: (102, 102, 44, 25), 201: (103, 100, 24, 11), 204: (105, 105, 27, 12), 411: (99, 91, 29, 21), 408: (100, 96, 39, 23), 514: (105, 98, 34, 18), 517: (106, 102, 40, 19)}
DYED = [(201, .58, (106, 107, 28, 13)), (201, .32, (106, 107, 33, 16)), (204, .35, (107, 111, 40, 18)), (411, .41, (102, 102, 47, 26)), (408, .56, (105, 106, 52, 28))]
WL = (600, 640, 680); FREQ = (2.5, 5, 50, 80)


def _job(a):
    no, lam, D, photons, kw = a; s = film(no); tot = sum(l.um for l in s); ab = np.full(len(s), D * np.log(10) / tot); ab[-1] += AHU * np.log(10) / s[-1].um
    r = O.trace(lam, photons, seed=no * 1000 + lam + int(D * 100), stack=s, absorb=ab, **{"layering": NONE, "masks": False, **kw}); ix = [i for i, q in enumerate(r["record"]) if q == "R"]; return no, D, lam, [r["names"][i] for i in ix], r["hist"][ix].sum(1), r["hist"][ix].sum((1, 2))


def v3(photons=60_000, only=None, **kw):
    Ds = (0.0, .25, .5, .8); nos = only or list(MEAS); jobs = [(n, w, d, photons, kw) for n in nos for w in WL for d in (Ds if any(n == x[0] for x in DYED) else Ds[:1])]
    with Pool(4) as p: out = p.map(_job, jobs, chunksize=1)
    T = {}
    for no, D, lam, names, h, a in out: T.setdefault((no, D), []).append(h)
    T = {k: np.sum(v, 0) for k, v in T.items()}; m = lambda h: 100 * O.mtf(h, FREQ); res = {}
    print("没有吸收染料: 片号, 预测 MTF (2.5/5/50/80), 实测, 红层吸收份额")
    for n in nos: h = T[n, 0.0]; res[n] = m(h.sum(0)); print(n, res[n].round(0).tolist(), list(MEAS[n]), "| 快层", m(h[0]).round(0).tolist(), "| 吸收", (h.sum(1) / len(WL)).round(3).tolist())
    e = []
    for n, sp, me in DYED:
        if n not in nos: continue
        f = np.array([T[n, d][0].sum() for d in Ds]) / T[n, 0.0][0].sum(); D = np.interp(-sp, -f, Ds); q = np.array([m(T[n, d].sum(0)) for d in Ds]); p = np.array([np.interp(D, Ds, q[:, i]) for i in range(4)]); pr, mr = np.log2(p / q[0]), np.log2(np.array(me) / MEAS[n]); e += [pr[1] - mr[1], pr[2] - mr[2]]
        print(f"{n} 加染料到感光度 {sp:.0%} (密度 {D:.2f}): log2 变化 预测", pr.round(2).tolist(), "实测", mr.round(2).tolist())
    r = float(np.sqrt(np.mean(np.square(e)))); print("V3 RMS %.3f" % r, "通过" if r <= .15 else "不通过"); return res, r


if __name__ == "__main__": {"v1": v1, "v2": v2, "v3": v3}[sys.argv[1]]()
