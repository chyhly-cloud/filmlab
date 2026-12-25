"""T67 甲的对照: 用模型自己在已知曝光下的成片冒充真实扫描 (随机光号, 反差 ±10%, 加 24 px 格子误差), 看能否找回曝光。
python3 control.py 目录 真值EV…"""
import sys, warnings
from pathlib import Path
from dataclasses import replace
import numpy as np
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0), str(R0 / "tools/eval"), str(R0 / "tools/eval/t58")]
from refit import HOLD, TRAIN, load                                      # noqa: E402
import oracle_timing as ot                                               # noqa: E402
from scipy.optimize import least_squares                                 # noqa: E402
from filmlab import generation                                           # noqa: E402
from filmlab.engine import Engine, Params                                # noqa: E402
from filmlab.recipes import recipe                                       # noqa: E402
GEN, ALL = "t62_base", TRAIN + HOLD

if __name__ == "__main__":
    d = sys.argv[1]; generation.use(GEN); e = Engine(Params(**{**recipe("cinestill_800t"), "timing": "frame", "roll": None, "grain": 0})); t0 = e._lab_base; off, r = t0.M if t0.M is not None else (np.zeros(3), np.ones(3))
    EV = sorted(float(p.name[2:]) for p in Path(d).glob("ev*") if len(list(p.glob("*.npz"))) == len(ALL)); D = {(s, v): load(f"{d}/ev{v:g}", s, GEN) for s in ALL for v in EV}; rng = np.random.default_rng(1)

    def look(x, c, dc):
        e.scanner.timing = replace(t0, K=np.asarray(t0.K, float) + x[0], s=np.asarray(t0.s, float) * c, M=(np.asarray(off) + [x[1], 0.0, x[2]], r)); return np.nan_to_num(ot.lab_lin(e.scanner.to_rgb(dc)), nan=50.0)
    for true in map(float, sys.argv[2:]):
        for c0 in (0.9, 1.0, 1.1):
            C = np.zeros((len(ALL), len(EV)))
            for i, s in enumerate(ALL):
                dc = D[s, true]["dc"]; y = look([rng.normal(0, .05), rng.normal(0, .05), rng.normal(0, .06)], c0, dc); y = y + rng.normal(0, 4.0, y.shape); k = y[:, 0] > 5
                for j, v in enumerate(EV): C[i, j] = min(least_squares(lambda x: (look(x, 1.0, D[s, v]["dc"]) - y)[k].ravel(), [k0, 0, 0], loss="soft_l1", f_scale=5.0).cost for k0 in (0.0, (true - v) * .15)) / k.sum()
            m = (C / C[:, [EV.index(0.0)]]).mean(0); print(f"真值 {true:+.1f} 档, 真实反差 ×{c0}: 找回 {EV[int(m.argmin())]:+.1f}   " + " ".join(f"{q:.2f}" for q in m), flush=True)
