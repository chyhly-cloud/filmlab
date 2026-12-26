"""T67 上限: 即使每帧取自己的最优曝光, 青蓝色相差与 800T 颗粒差距各能缩小多少。python3 bound.py 目录 shape.json"""
import gzip, json, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0), str(R0 / "tools/eval"), str(R0 / "tools/eval/t58")]
from refit import load, timing                                           # noqa: E402
import oracle_timing as ot, colour                                       # noqa: E402
from filmlab import generation                                           # noqa: E402
from filmlab.engine import LAB_MEASURED_COLOUR as T07, Engine, Params    # noqa: E402
from filmlab.recipes import recipe                                       # noqa: E402
HUES = (("黄", 90), ("绿", 150), ("青", 210), ("蓝", 270))

if __name__ == "__main__":
    J = json.load(open(sys.argv[2])); EV = J["EV"]; C = np.array(J["cost"])[:, :, J["contrast"].index(1.0)]; generation.use("t62_base"); e = Engine(Params(**{**recipe("cinestill_800t"), "timing": "frame", "roll": None, "grain": 0})); T = {}
    for i, s in enumerate(J["frames"]):
        for n, ev in (("0", 0.0), ("−0.5", -0.5), ("−1", -1.0), ("每帧最优", EV[int(C[i].argmin())])):
            f = load(f"{sys.argv[1]}/ev{ev:g}", s, "t62_base"); v = f["mean"] - e._lab_gray; e.scanner.timing = timing(e, [float(v[0] - v[1]), float(v[2] - v[1])], T07); M = ot.lab_lin(e.scanner.to_rgb(f["dn"])); T.setdefault(("dE", n), []).append(float(np.median(colour.delta_E(M, f["real"], method="CIE 2000"))))
            m, r = ot.lab_lin(e.scanner.to_rgb(f["dc"])), f["rc"]; cr = np.hypot(r[:, 1], r[:, 2]); hr = np.degrees(np.arctan2(r[:, 2], r[:, 1])); dh = (np.degrees(np.arctan2(m[:, 2], m[:, 1])) - hr + 180) % 360 - 180
            for h, h0 in HUES:
                q = (np.abs((hr - h0 + 180) % 360 - 180) < 30) & (cr >= 10) & (r[:, 0] > 5)
                if q.sum() >= 10: T.setdefault((h, n), []).append(float(np.median(dh[q])))
    for k in ("dE", *[h for h, _ in HUES]): print(f"{k:3s} " + "   ".join(f"{n}: {np.mean(T[k, n]):+.2f} ({len(T[k, n])} 帧)" for n in ("0", "−0.5", "−1", "每帧最优")))
    U = json.load(gzip.open(R0 / "tools/eval/t54/uniform_model.json.gz")); print("颗粒模型数据:", list(U)[:6] if isinstance(U, dict) else (len(U), U[0]))
