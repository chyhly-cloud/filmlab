"""T75 第 6 节 (诊断, 无判据): 样品 200 → 5219_a, 逐组换层 (黄 / 品 / 青), 看快青层的光晕与光学 MTF 各由谁决定。"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from film800t import joint as J, optics as O, recipe as R                                                                      # noqa: E402

Y, G, C = ("快黄", "慢黄"), ("快品", "中品", "慢品"), ("快青", "中青", "慢青")
if __name__ == "__main__":
    from multiprocessing import get_context
    v = J.start("5219_a"); J._dyes("CD-3"); O.official_sensitivity(); O.mask_density(); b = J.build(v); new = {l.name: l for l in b["stack"]}; mix = lambda s: tuple(new[l.name] if l.name in s else l for l in R.STACK)
    noR = {**b["absorber"], "R": 1e-3}; cases = [("样品 200", mix(())), ("+ 黄层", mix(Y)), ("+ 品层", mix(G)), ("+ 青层", mix(C)), ("全部 = 5219_a", mix(Y + G + C))]
    with get_context("fork").Pool(4) as p:
        for D in (1e-3, .35, .577):
            for n, st in cases:
                q = dict(b, stack=st, absorber={**b["absorber"], "R": D}); sh = None
                for _ in range(3): sh, _e = J.reshape(q, J.optics(p, [q], sh, 30_000)[0], sh)
                A = J.optics(p, [q], sh, 150_000)[0]; _, om = J.condense(q, A); print(f"红染料 {D:.2f} D | {n:14s} | 快青光晕 {np.exp(J.halo(q, A)[0]):.4f} 慢青 {np.exp(J.halo(q, A, layer='慢青')[0]):.3f} | 光学 MTF 快青 50 c/mm {om['快青'][5]:.2f}", flush=True)
