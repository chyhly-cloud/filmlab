"""T70 判据 2–4 (docs/tasks/T70_C41_LAYER_RESPONSE.md 第 3 节): 高光色偏 X、最合适光号下的 ΔE、默认定光 (留一重测常数) 的 ΔE。
第一步 (胶片段): CAMERA=1 GENERATION=t62_base / t70_base python3 ../t32_epfl_trace.py 目录 18 帧
第二步: python3 score.py 基准目录 候选目录 输出.json [基准代际 候选代际]
X: 5×5 平滑后每 4 px 抽一点, 离过曝块 ≥ 250 µm, 按绿层曝光 (相对灰卡, 档) 分 −2…+4 六档, 每档 ≥ 50 点, 取 sRGB 编码值
(R − G)、(B − G) 的 模型 − 真实 的中位, 对各档与两个色差求均方根。两代的 S1 相同, 所以分档相同。"""
import json, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0), str(R0 / "tools/eval"), str(R0 / "tools/eval/t58")]
from refit import HOLD, TRAIN, load, timing                              # noqa: E402
ALL = TRAIN + HOLD
NIGHT = ["R1-00-1", "R1-01-2", "R1-02-3", "R1-03-4", "R1-04-5", "R1-05-6", "R1-06-7", "R1-07-8"]
BINS = np.arange(-2, 5)


def far(d, sid, gen):
    """与 refit.load 相同的抽样点: 离过曝块的距离 ≥ 250 µm; 以及真实扫描的线性值"""
    import glob
    from scipy.ndimage import distance_transform_edt, uniform_filter
    z = np.load(glob.glob(f"{d}/{sid}_{gen}*.npz")[0]); core, real = z["core"], z["real"]
    dist = distance_transform_edt(~core) * float(z["px_um"]) if core.any() else np.full(core.shape, 1e9)
    ok = uniform_filter(np.isfinite(real).all(-1).astype(float), 5) > 0.999; ok &= ~core
    s = (slice(2, None, 4), slice(2, None, 4)); m = ok[s]
    f = np.stack([uniform_filter(np.nan_to_num(real[..., c].astype(float)), 5) for c in range(3)], -1)
    return (dist >= 250)[s][m], f[s][m]


def engine(gen):
    from filmlab import generation
    from filmlab.engine import Engine, Params
    from filmlab.recipes import recipe
    generation.use(gen); e = Engine(Params(**{**recipe("cinestill_800t"), "timing": "frame", "roll": None, "grain": 0}))
    lh = lambda: e._log_exposure(e._expose_lin(np.full((1, 3), 0.184), e.M_ref, compensation=False))[0]
    return e, lh()


def evaluate(runs):
    """[(存档目录, 代际, 存档文件名里的代际)] → {代际: 逐帧结果}"""
    import colour, oracle_timing as ot
    from scipy.optimize import least_squares
    from filmlab.engine import LAB_MEASURED_COLOUR as T07
    enc = lambda x: colour.models.eotf_inverse_sRGB(np.clip(x, 0, 1))
    res = {}
    for d, g, stem in runs:
        e, gray = engine(g); F = {}; R = res[g] = dict(X={}, bins={}, oracle={}, now={}, near={}, x={}, cast={}, loo={}, loo_near={})
        for s in ALL:
            f = F[s] = load(d, s, stem); v = f["mean"] - e._lab_gray; f["cast"] = [float(v[0] - v[1]), float(v[2] - v[1])]; keep = f["rc"][:, 0] > 5

            def render(x, dn): e.scanner.timing = timing(e, [0, 0], {"R": (x[1], 0), "B": (x[2], 0)}, x[0]); return e.scanner.to_rgb(dn)
            x = least_squares(lambda x: np.nan_to_num((ot.lab_lin(render(x, f["dc"])) - f["rc"])[keep].ravel(), nan=50.0), [0.0, 0, 0], loss="soft_l1", f_scale=5.0).x
            m = render(x, f["dn"]); R["x"][s], R["cast"][s] = x.tolist(), f["cast"]; R["oracle"][s] = float(np.median(colour.delta_E(ot.lab_lin(m), f["real"], method="CIE 2000")))
            q, real = far(d, s, stem); st = (f["lh"][:, 1] - gray[1]) / np.log10(2); a, b = enc(m), enc(real); D = np.stack([(a[:, 0] - a[:, 1]) - (b[:, 0] - b[:, 1]), (a[:, 2] - a[:, 1]) - (b[:, 2] - b[:, 1])], 1); t = []
            for lo in BINS[:-1]:
                k = q & (st >= lo) & (st < lo + 1); t.append(np.median(D[k], 0).tolist() if k.sum() >= 50 else [np.nan, np.nan])
            R["bins"][s] = t; R["X"][s] = float(np.sqrt(np.nanmean(np.array(t) ** 2)))
        fit = lambda S: {c: (lambda p: (float(p[1]), float(-p[0])))(np.polyfit([R["cast"][s][j] for s in S], [R["x"][s][j + 1] for s in S], 1)) for j, c in enumerate("RB")}
        R["const"] = fit(ALL)
        for n, c in (("now", lambda s: T07), ("loo", lambda s: fit([t for t in ALL if t != s]))):
            for s in ALL:
                f = F[s]; e.scanner.timing = timing(e, f["cast"], c(s)); dE = colour.delta_E(ot.lab_lin(e.scanner.to_rgb(f["dn"])), f["real"], method="CIE 2000"); R[n][s] = float(np.median(dE)); nk = "near" if n == "now" else "loo_near"
                R[nk][s] = float(np.median(dE[f["near"]])) if f["near"].sum() > 200 else None
    return res


def crossover(res, groups):
    for n, S in groups:
        for c, j in (("R−G", 0), ("B−G", 1)): print(n, c, "模型−真实, 各档中位:", " | ".join(f"{g} " + " ".join(f"{v:+.3f}" for v in np.nanmedian([[t[j] for t in res[g]['bins'][s]] for s in S], 0)) for g in res))


def main(da, db, out, ga="t62_base", gb="t70_base"):
    res = evaluate([(da, ga, ga), (db, gb, gb)]); json.dump(res, open(out, "w"), ensure_ascii=False, indent=1); A, B = res[ga], res[gb]; mean = lambda r, k, S=ALL: float(np.mean([r[k][s] for s in S]))
    print("帧        X 基准  候选 | 最合适光号 ΔE 基准  候选 | 默认 ΔE 基准  候选(现行常数)  候选(留一)")
    for s in ALL: print(f"{s:9s} {A['X'][s]:.3f}  {B['X'][s]:.3f} | {A['oracle'][s]:6.2f} {B['oracle'][s]:6.2f} | {A['now'][s]:6.2f} {B['now'][s]:6.2f} {B['loo'][s]:6.2f}")
    xa, xb = mean(A, "X", NIGHT), mean(B, "X", NIGHT); ok2 = xb <= .8 * xa and mean(B, "X") <= mean(A, "X"); print(f"判据 2: 夜景 X {xa:.4f} → {xb:.4f} ({xb / xa - 1:+.1%}, 要求 ≤ −20%), 18 帧 {mean(A, 'X'):.4f} → {mean(B, 'X'):.4f}:", "通过" if ok2 else "不过")
    print(f"判据 3: 最合适光号 18 帧 ΔE {mean(A, 'oracle'):.3f} → {mean(B, 'oracle'):.3f}:", "通过" if mean(B, "oracle") <= mean(A, "oracle") else "不过")
    dd = {s: B["loo"][s] - A["now"][s] for s in ALL}; w = max(dd, key=dd.get); print(f"判据 4: 默认 18 帧 ΔE {mean(A, 'now'):.3f} → {mean(B, 'loo'):.3f} (候选用现行常数 {mean(B, 'now'):.3f}, 基准留一重测 {mean(A, 'loo'):.3f}), 最大变差 {w} {dd[w]:+.2f}:", "通过" if mean(B, "loo") - mean(A, "now") <= .2 and dd[w] <= .8 else "不过")
    nr = [s for s in ALL if A["near"][s] is not None]; print(f"灯旁 ({len(nr)} 帧, 只报告) {mean(A, 'near', nr):.2f} → {mean(B, 'loo_near', nr):.2f}"); print("常数 (全部 18 帧):", {g: {k: np.round(v, 4).tolist() for k, v in res[g]["const"].items()} for g in res})
    crossover(res, (("夜景", NIGHT), ("其余", [s for s in ALL if s not in NIGHT])))


if __name__ == "__main__": main(*sys.argv[1:])
