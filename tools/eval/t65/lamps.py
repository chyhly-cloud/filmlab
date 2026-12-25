"""T65 诊断: 灯箱是什么灯。只用相机: 空灯箱的 G81 读数 对 已知灯光谱 × G81 敏感度 (T63 推算), 再比较相符的灯在胶片三层上的曝光。python3 lamps.py"""
import sys, warnings, zlib
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
R0 = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R0), str(R0 / "tools/eval")]
import colour, oracle_timing as ot, pair_compare as pc
from filmlab import camera, film, generation, lights, spectral
from filmlab.engine import Engine, Params
from filmlab.rawio import film_metering
from filmlab.recipes import recipe
generation.use("t64_base")


def candidates():
    o = {}
    for src in (colour.SDS_ILLUMINANTS, colour.SDS_LIGHT_SOURCES):
        for n in src:
            try: o[n] = lights._sd(n)
            except Exception: pass
    for T in range(2200, 6600, 200): o[f"黑体 {T}K"] = lights._blackbody(T)
    return {n: v for n, v in o.items() if np.isfinite(v).all() and (v > 0).sum() > 20}


if __name__ == "__main__":
    L = candidates(); D65 = spectral.illuminant("D65"); st = Engine(Params(**{**recipe("cinestill_800t"), "roll": None, "grain": 0})).e.stock; sens = 10.0 ** st.log_sensitivity
    f = {n: np.log10(v @ sens) - np.log10(D65 @ sens) for n, v in L.items()}
    for sid, what in (("R1-29-30", "暖光"), ("R1-34-35", "白光灯管"), ("R1-24-25", "偏品红灯管")):
        rawp, _, bias = ot.sources(sid); cam = camera.for_raw(rawp); rgb = pc.load_digital(rawp, 1400)[0]; h, w = rgb.shape[:2]; wall = np.median(rgb[int(h * .3):int(h * .7), int(w * .3):int(w * .7)].reshape(-1, 3), 0) @ cam.to_cam.T; y = np.log10(np.maximum(wall, 1e-6)); y = np.array([y[0] - y[1], y[2] - y[1]])
        c = {}
        for n, v in L.items(): q = np.log10(np.maximum((v @ cam.sensitivity) / (D65 @ cam.sensitivity), 1e-6)); c[n] = np.array([q[0] - q[1], q[2] - q[1]])
        d = sorted(L, key=lambda n: np.hypot(*(c[n] - y)))
        m, _ = film_metering(rgb, rng=np.random.default_rng(zlib.crc32(sid.encode()) % 1000), bias_ev=bias); e = Engine(Params(**{**recipe("cinestill_800t"), "camera": cam, "timing": "frame", "roll": None, "frame": 0, "grain": 0})); lh = e.develop_negative(m).log_exposure; k = np.median(lh[int(h * .3):int(h * .7), int(w * .3):int(w * .7)].reshape(-1, 3), 0) - np.log10(D65 @ sens)
        print(f"\n{sid} {what}: 相机墙面 log10 R/G {y[0]:+.3f} B/G {y[1]:+.3f}   模型给胶片的 R-G {k[0] - k[1]:+.3f} B-G {k[2] - k[1]:+.3f} (相对 D65)")
        for n in d[:14]: print(f"   距离 {np.hypot(*(c[n] - y)):.3f}  {n[:44]:44s} 相机 {c[n][0]:+.3f} {c[n][1]:+.3f}   胶片 R-G {f[n][0] - f[n][1]:+.3f} B-G {f[n][2] - f[n][1]:+.3f}")
    # 灯光谱的不确定范围折算成底片密度: Dn 对三层曝光的局部斜率由 18 帧存档回归 (sys.argv[1] = 带修正目录), 相机读数误差取 0.06 (log10, 约为 T63 推算敏感度的误差)
    if len(sys.argv) > 1:
        import glob
        P, Q = [], []
        for g in sorted(glob.glob(sys.argv[1] + "/*.npz")):
            z = np.load(g); l, D = z["logH"].reshape(-1, 3)[::97], z["Dn"].reshape(-1, 3)[::97]; q = np.isfinite(D).all(-1) & (D.mean(-1) > .4) & (D.mean(-1) < 1.4); P.append(np.c_[l[q], np.ones(q.sum())]); Q.append(D[q])
        J = np.linalg.lstsq(np.concatenate(P), np.concatenate(Q), rcond=None)[0][:3].T; print("\nDn 对 logH 的斜率 (行 = 扫描通道):\n", np.round(J, 2))
        for sid, what in (("R1-29-30", "暖光"), ("R1-34-35", "白光灯管"), ("R1-24-25", "偏品红灯管")):
            rawp = ot.sources(sid)[0]; cam = camera.for_raw(rawp); rgb = pc.load_digital(rawp, 1400)[0]; h, w = rgb.shape[:2]; y = np.log10(np.median(rgb[int(h * .3):int(h * .7), int(w * .3):int(w * .7)].reshape(-1, 3), 0) @ cam.to_cam.T)
            q = {n: np.log10(np.maximum((v @ cam.sensitivity) / (D65 @ cam.sensitivity), 1e-6)) for n, v in L.items()}; ok = [n for n in L if np.hypot(q[n][0] - q[n][1] - y[0] + y[1], q[n][2] - q[n][1] - y[2] + y[1]) < .06]
            d = np.array([J @ (f[n] - f[n].mean()) for n in ok]); r, b = d[:, 0] - d[:, 1], d[:, 2] - d[:, 1]; print(f"{what}: 相符的灯 {len(ok)} 种  底片 R-G 范围 {r.min():+.3f} … {r.max():+.3f}  B-G 范围 {b.min():+.3f} … {b.max():+.3f} (宽 {np.ptp(b):.3f}, 标准差 {b.std():.3f})")
