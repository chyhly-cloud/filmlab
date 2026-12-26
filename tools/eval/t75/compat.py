"""T75 第 2 节: 灯泡 (EPFL) 与色卡 (Athanor) 两份光晕测量是否相容。快 / 中 / 慢青层的 "返回 ÷ 直接" 直接当未知数。
    FILMLAB_DATA=… python3 tools/eval/t75/compat.py grid|boot ATHANOR目录 输出.json"""
import itertools, json, sys
from dataclasses import replace
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent / "t73"), str(HERE.parent / "t74")]
import halo as HL, washed as W                                                                                                # noqa: E402
from film800t import develop as V, store                                                                                     # noqa: E402

F, M, S = (.01, .02, .04, .08, .16), (.02, .04, .08, .16, .32, .48), (.05, .1, .2, .4, .8, 1.2); ROOT = None
HL.frames = lru_cache(None)(HL.frames)


@lru_cache(1)
def base(root):
    import c41
    b = store.load("5219_a"); film, k = store.make(b); s = store.load_optics("5219_a"); return film, k, s, W.reference(s), HL.summary(s, 3200)[0], c41.setup(), replace(V.C41, rate=b["info"]["cd4_ratio"]), W.Chart(root), {}


def scaled(s, ratio, e):
    """红层各类晶体的返回光整体乘倍数, 使 3200 K 的返回 ÷ 直接 = e (空间分布不变); 亚微米晶体跟随慢青"""
    h = s["hist"].copy()
    for n, x in zip(HL.RED, (e[0], e[1], e[2], None, None)): h[:, s["names"].index(n), 1] *= (x / ratio[n] if x else e[2] / ratio["慢青"])
    return dict(s, hist=h)


def evaluate(a):
    root, e = a; film, k, s0, ref, ratio, eng, pr, c, memo = base(root); s = scaled(s0, ratio, e); E = c.exposures(s, ref, film); p, rms = c.match(E, film, k, pr, eng, memo.get("p")); memo["p"] = p
    D = c.negative(E, film, k, pr, eng, p[:3], np.arange(len(c.P))) * p[3:6] + np.random.default_rng(0).normal(0, .005, (5, len(c.P), 3)); eps = [float(c.C.solve(c.x, c.P, d[None], iters=4)[0][0]) for d in D]
    lamp = [HL.bulbs(s, film, k, lv, verbose=False) for lv in ((2,), (3,))]; return dict(e=e, eps=eps, rms=rms, chart=float(np.abs(np.log2(np.maximum(eps, 1e-4) / W.REAL)).mean()), mid=lamp[0][0], bright=lamp[1][0], sites={f"{a}{b}": round(v, 2) for (a, b), v in lamp[0][1].items()})


def show(o): return f"e {o['e']} | 色卡 {np.round(o['eps'], 3).tolist()} 差 {o['chart']:.2f} | 灯泡 中 {o['mid']:.2f} 亮 {o['bright']:.2f} {o['sites']}"


def boot(a): root, f, i = a; _, _, _, _, _, _, _, c, _ = base(root); return c.C.solve(c.x, c.P, c.D[f][None], keep=c.C.blocks(c.P, np.random.default_rng(i)), iters=3)[0][0]


if __name__ == "__main__":
    what, root, out = sys.argv[1:4]
    with Pool(4) as pool:
        if what == "boot":
            r = np.array(pool.map(boot, [(root, f, i) for f in range(5) for i in range(60)], chunksize=5)).reshape(5, 60); [print(f"{f - 1:+d} 档 ε 红 95% [{np.percentile(q, 2.5):.3f}, {np.percentile(q, 97.5):.3f}] 中位 {np.median(q):.3f}") for f, q in enumerate(r)]; sys.exit()
        G = [(root, e) for e in itertools.product(F, M, S) if e[0] <= e[1] <= e[2]]; print(len(G), "组", flush=True); R = []
        for o in pool.imap_unordered(evaluate, G, chunksize=2): R.append(o); json.dump(R, open(out, "w"), ensure_ascii=False)
    ok = [o for o in R if o["chart"] <= .35 and o["mid"] <= .5 and o["bright"] <= .5 and np.all(np.diff(o["eps"]) > 0)]; print("同时满足三项的:", len(ok)); [print("  ", show(o)) for o in ok]
    for t, key in (("色卡最好", lambda o: o["chart"]), ("灯泡最好", lambda o: o["mid"] + o["bright"]), ("合起来最好", lambda o: max(o["chart"] / .35, o["mid"] / .5, o["bright"] / .5))): print(t); [print("  ", show(o)) for o in sorted(R, key=key)[:5]]
