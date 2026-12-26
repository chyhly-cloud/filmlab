"""T67 甲: 由影调形状估计 EPFL 底片的曝光 (相对 SESSION_LOG_SCALE 的档数)。逐帧光号 (K, R, B) 放开, 不看颗粒。
python3 shape.py 目录(含 ev0, ev-1, …) 输出.json"""
import json, sys, warnings
from pathlib import Path
from dataclasses import replace
import numpy as np
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0), str(R0 / "tools/eval"), str(R0 / "tools/eval/t58")]
from refit import HOLD, TRAIN, load                                      # noqa: E402
GEN, ALL = "t62_base", TRAIN + HOLD


def main(d, out):
    import oracle_timing as ot
    from scipy.optimize import least_squares
    from filmlab import generation
    from filmlab.engine import Engine, Params
    from filmlab.recipes import recipe
    generation.use(GEN); e = Engine(Params(**{**recipe("cinestill_800t"), "timing": "frame", "roll": None, "grain": 0})); t0 = e._lab_base; off, r = t0.M if t0.M is not None else (np.zeros(3), np.ones(3))
    EV = sorted(float(p.name[2:]) for p in Path(d).glob("ev*") if len(list(p.glob("*.npz"))) == len(ALL)); CS = (.8, .9, 1.0, 1.1, 1.2, 1.35, 1.5); C = np.zeros((len(ALL), len(EV), len(CS))); LL = np.zeros_like(C)
    for j, ev in enumerate(EV):
        for i, s in enumerate(ALL):
            f = load(f"{d}/ev{ev:g}", s, GEN); keep = f["rc"][:, 0] > 5; x0 = np.zeros(3)
            for k, c in enumerate(CS):
                def res(x):
                    e.scanner.timing = replace(t0, K=np.asarray(t0.K, float) + x[0], s=np.asarray(t0.s, float) * c, M=(np.asarray(off) + [x[1], 0.0, x[2]], r)); return (np.nan_to_num(ot.lab_lin(e.scanner.to_rgb(f["dc"])), nan=50.0) - f["rc"])[keep]
                q = min((least_squares(lambda x: res(x).ravel(), [k0, 0, 0], loss="soft_l1", f_scale=5.0) for k0 in (0.0, -ev * .15)), key=lambda q: q.cost); C[i, j, k] = q.cost / keep.sum(); LL[i, j, k] = np.median(np.abs(res(q.x)[:, 0]))
        print(f"EV {ev:+.1f}  代价/格 反差固定 {C[:, j, 2].mean():.3f}  各反差 {C[:, j].mean(0).round(2)}  |ΔL| 中位 {LL[:, j, 2].mean():.2f}", flush=True)
    E, i2 = np.array(EV), CS.index(1.0)

    def opt(c):                                                         # c (EV,) → 抛物线细化的最小处
        k = int(c.argmin())
        if 0 < k < len(E) - 1: a, b, g = c[k - 1:k + 2]; return E[k] + .5 * (a - g) / (a - 2 * b + g) * (E[k + 1] - E[k])
        return E[k]
    n = C / C[:, [EV.index(0.0)], :][:, :, [i2]]                        # 每帧以现行条件归一, 免得大残差帧独大
    a1 = lambda I: opt(n[I][:, :, i2].mean(0)); a2 = lambda I: opt(n[I].mean(0).min(1)); I = np.arange(len(ALL)); rng = np.random.default_rng(0); B = [rng.integers(0, len(I), len(I)) for _ in range(2000)]
    for nm, f in (("甲1 反差固定", a1), ("甲2 反差共用放开", a2)): b = np.array([f(q) for q in B]); print(f"{nm}: 最优 {f(I):+.2f} 档, 95% [{np.quantile(b, .025):+.2f}, {np.quantile(b, .975):+.2f}]")
    print("甲2 每档 EV 的最优反差", [CS[k] for k in n.mean(0).argmin(1)], "归一代价", n.mean(0).min(1).round(3), "固定反差", n[:, :, i2].mean(0).round(3))
    for i, s in enumerate(ALL): print(f"{s:9s} 单帧最优 {opt(C[i, :, i2]):+.2f}   归一代价 " + " ".join(f"{v:.2f}" for v in n[i, :, i2]))
    json.dump(dict(frames=ALL, EV=EV, contrast=CS, cost=C.round(4).tolist(), absL=LL.round(3).tolist()), open(out, "w"))


if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
